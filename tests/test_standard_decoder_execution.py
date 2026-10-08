import copy
import hashlib
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_execution as execution
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_execution import (
    execute_candidate_instruction,
    make_bfloat16_snapshot,
    make_instruction_profile,
    verify_candidate_instruction,
)
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic
from tests.test_deconstructor import QWEN_CONFIG, _manifest, _parameters


ONE = 0x3F80


def _nested(shape, value):
    return value if not shape else [_nested(shape[1:], value) for _ in range(shape[0])]


def _fixture(q_norm=False):
    snapshots, descriptors = {}, []
    tensors = _parameters()
    if q_norm:
        tensors.append({"name": "model.layers.0.self_attn.q_norm.weight", "shape": [4]})
    for descriptor in tensors:
        name, shape = descriptor["name"], descriptor["shape"]
        snapshot = make_bfloat16_snapshot(_nested(shape, ONE), shape)
        snapshots[name] = snapshot
        descriptors.append({"name": name, **{key: snapshot[key] for key in ("shape", "dtype", "numel", "sha256")}})
    config = dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0)
    return compile_gemma_ir(_manifest(config=config, parameters=descriptors)), snapshots


def _rehash(value, key):
    body = {name: item for name, item in value.items() if name != key}
    value[key] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    return value


class StandardDecoderExecutionTests(unittest.TestCase):
    def setUp(self):
        self.program, self.snapshots = _fixture()

    def _case(self, opcode, bindings=None):
        node = next(node for node in self.program["instructions"] if node["opcode"] == opcode)
        profile = make_instruction_profile(self.program, node["id"], bindings or {"B": 1, "S": 2})
        name, shape = next(iter(profile["input_shapes"].items()))
        bits = _nested(shape, ONE)
        inputs = {name: make_bfloat16_snapshot(bits, shape)}
        parameters = {name: copy.deepcopy(self.snapshots[name]) for name in node["parameter_refs"]}
        return node, profile, inputs, parameters

    def test_snapshot_hash_matches_little_endian_tensor_contract(self):
        snapshot = make_bfloat16_snapshot([ONE, ONE], [2])
        expected = hashlib.sha256(b"(2,)|torch.bfloat16|torch.strided" + bytes.fromhex("803f803f")).hexdigest()
        self.assertEqual(snapshot["sha256"], expected)
        other_shape = make_bfloat16_snapshot([[ONE, ONE]], [1, 2])
        self.assertNotEqual(snapshot["sha256"], other_shape["sha256"])
        for bits, shape in (([True], [1]), ([ONE], [True]), ([], [0]), ([ONE], [2]),
                            ([0x7F80], [1]), ([0x7FC0], [1]), ([ONE], [])):
            with self.assertRaises(ValueError):
                make_bfloat16_snapshot(bits, shape)

    def test_three_instruction_candidates_bind_and_execute(self):
        expected = {"LINEAR_BIAS": 0x4110, "RMS_NORM_PLAIN": 0x3F35, "SILU": 0x3F3B}
        for opcode, bits in expected.items():
            with self.subTest(opcode=opcode):
                node, profile, inputs, parameters = self._case(opcode)
                before = copy.deepcopy((self.program, profile, inputs, parameters))
                report = execute_candidate_instruction(self.program, profile, inputs, parameters, retain_steps=True)
                output_name, output_shape = next(iter(profile["output_shapes"].items()))
                self.assertEqual(report["output_snapshots"][output_name]["bits"], _nested(output_shape, bits))
                self.assertTrue(verify_candidate_instruction(self.program, profile, inputs, parameters, report)["valid"])
                self.assertEqual((self.program, profile, inputs, parameters), before)
                self.assertEqual(report["trace"]["instruction_sha256"], node["instruction_sha256"])
                self.assertEqual(report["trace"]["program_sha256"], self.program["program_sha256"])
                self.assertEqual(report["trace"]["profile_sha256"], profile["profile_sha256"])
                self.assertEqual(set(report["trace"]["parameters"]), set(node["parameter_refs"]))
                self.assertTrue(report["selected_parameter_snapshots_verified"])
                self.assertEqual(report["input_origin"], "caller_supplied_boundary_not_upstream_verified")
                for flag in ("upstream_execution_established", "framework_arithmetic_fallback_used",
                             "primitive_semantics_qualified", "full_model_qualified",
                             "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
                    self.assertIs(report[flag], False)

    def test_multibatch_shape_resolution_and_flattening(self):
        _, profile, inputs, parameters = self._case("LINEAR_BIAS", {"B": 2, "S": 2})
        name, shape = next(iter(profile["input_shapes"].items()))
        inputs[name] = make_bfloat16_snapshot([_nested(shape[1:], ONE), _nested(shape[1:], 0xBF80)], shape)
        report = execute_candidate_instruction(self.program, profile, inputs, parameters)
        output = next(iter(report["output_snapshots"].values()))
        self.assertEqual(output["shape"], [2, 2, 8])
        self.assertEqual(output["bits"], [_nested([2, 8], 0x4110), _nested([2, 8], 0xC0E0)])

    def test_head_normalization_preserves_four_dimensional_shape(self):
        program, bank = _fixture(q_norm=True)
        node = next(node for node in program["instructions"] if node["outputs"] == ["layer.0.query.normalized"])
        profile = make_instruction_profile(program, node["id"], {"B": 2, "S": 2})
        name, shape = next(iter(profile["input_shapes"].items()))
        self.assertEqual(shape, [2, 2, 2, 4])
        inputs = {name: make_bfloat16_snapshot(_nested(shape, ONE), shape)}
        parameters = {name: bank[name] for name in node["parameter_refs"]}
        report = execute_candidate_instruction(program, profile, inputs, parameters)
        output = report["output_snapshots"]["layer.0.query.normalized"]
        self.assertEqual(output["shape"], shape)
        self.assertEqual(output["bits"], _nested(shape, 0x3F35))

    def test_epsilon_is_bound_and_rounded_from_ir(self):
        node, profile, _, _ = self._case("RMS_NORM_PLAIN")
        self.assertEqual(profile["epsilon_f32_bits"], 0x3F800000)
        changed = copy.deepcopy(self.program)
        changed["instructions"][int(node["id"][1:])]["attributes"]["epsilon"] = 0.1
        _rehash(changed["instructions"][int(node["id"][1:])], "instruction_sha256")
        _rehash(changed, "program_sha256")
        other = make_instruction_profile(changed, node["id"], {"B": 1, "S": 2})
        self.assertEqual(other["epsilon_f32_bits"], 0x3DCCCCCD)
        self.assertNotEqual(profile["profile_sha256"], other["profile_sha256"])
        for epsilon in (0, -1, 1e-100, True, float("inf")):
            with self.assertRaises(ValueError):
                execution._epsilon_bits(epsilon)

    def test_parameter_bytes_must_match_frozen_ir(self):
        _, profile, inputs, parameters = self._case("LINEAR_BIAS")
        name = next(iter(parameters))
        changed = copy.deepcopy(parameters)
        shape = changed[name]["shape"]
        changed[name] = make_bfloat16_snapshot(_nested(shape, 0), shape)
        with self.assertRaises(ValueError):
            execute_candidate_instruction(self.program, profile, inputs, changed)
        changed = copy.deepcopy(parameters)
        changed[name]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            execute_candidate_instruction(self.program, profile, inputs, changed)
        for bank in ({}, {**parameters, "extra": parameters[name]}):
            with self.assertRaises(ValueError):
                execute_candidate_instruction(self.program, profile, inputs, bank)

    def test_input_snapshots_require_exact_coverage_shape_and_hash(self):
        _, profile, inputs, parameters = self._case("SILU")
        name, snapshot = next(iter(inputs.items()))
        for bank in ({}, {**inputs, "extra": snapshot}):
            with self.assertRaises(ValueError):
                execute_candidate_instruction(self.program, profile, bank, parameters)
        for field, value in (("sha256", "0" * 64), ("numel", True),
                             ("dtype", "torch.float32"), ("shape", [1, 1, 12])):
            changed = copy.deepcopy(inputs)
            changed[name][field] = value
            with self.assertRaises(ValueError):
                execute_candidate_instruction(self.program, profile, changed, parameters)

    def test_forged_rehashed_profiles_rejected(self):
        _, profile, inputs, parameters = self._case("SILU")
        for key, value in (("program_sha256", "1" * 64), ("profile_id", "forged"),
                           ("limits", {"max_elements": 9999, "max_terms": 192}),
                           ("full_model_qualified", True), ("bindings", {"B": True, "S": 2})):
            changed = copy.deepcopy(profile)
            changed[key] = value
            _rehash(changed, "profile_sha256")
            with self.assertRaises(ValueError):
                execute_candidate_instruction(self.program, changed, inputs, parameters)
        changed = copy.deepcopy(profile)
        changed["source_sha256"]["standard_decoder_silu.py"] = "0" * 64
        _rehash(changed, "profile_sha256")
        with self.assertRaises(ValueError):
            execute_candidate_instruction(self.program, changed, inputs, parameters)

    def test_changed_source_after_import_rejected(self):
        original = execution._IMPORTED_SOURCES
        with mock.patch.object(execution, "_IMPORTED_SOURCES", {**original, "standard_decoder_execution.py": "0" * 64}):
            with self.assertRaises(ValueError):
                self._case("SILU")

    def test_invalid_program_instruction_dtype_bindings_and_geometry(self):
        for program in (None, {}, [], "x"):
            with self.assertRaises(ValueError):
                make_instruction_profile(program, "i0000", {"B": 1, "S": 2})
        for instruction_id in ("i9999", "i0000", None):
            with self.assertRaises(ValueError):
                make_instruction_profile(self.program, instruction_id, {"B": 1, "S": 2})
        for bindings in ({}, {"B": 1}, {"B": True, "S": 1}, {"B": 0, "S": 1}, {"B": 1, "S": 1, "X": 1}):
            with self.assertRaises(ValueError):
                self._case("SILU", bindings or {"B": 0, "S": 1})
        with self.assertRaises(ValueError):
            self._case("SILU", {"B": 1, "S": 1000})
        altered = copy.deepcopy(self.program)
        altered["configuration"]["dtype"] = "torch.float32"
        _rehash(altered, "program_sha256")
        node, _, _, _ = self._case("SILU")
        with self.assertRaises(ValueError):
            make_instruction_profile(altered, node["id"], {"B": 1, "S": 2})

    def test_rehashed_semantically_wrong_instruction_rejected(self):
        for opcode in ("LINEAR_BIAS", "RMS_NORM_PLAIN", "SILU"):
            node, _, _, _ = self._case(opcode)
            altered = copy.deepcopy(self.program)
            changed = altered["instructions"][int(node["id"][1:])]
            changed["attributes"] = {"unsupported": True}
            _rehash(changed, "instruction_sha256")
            _rehash(altered, "program_sha256")
            with self.assertRaises(ValueError):
                make_instruction_profile(altered, node["id"], {"B": 1, "S": 2})

    def test_silu_domain_abstention_has_no_fallback(self):
        _, profile, inputs, parameters = self._case("SILU")
        name, shape = next(iter(profile["input_shapes"].items()))
        inputs[name] = make_bfloat16_snapshot(_nested(shape, 0x4181), shape)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            execute_candidate_instruction(self.program, profile, inputs, parameters)

    def test_trace_tampering_and_upstream_claim_cannot_verify(self):
        _, profile, inputs, parameters = self._case("SILU")
        report = execute_candidate_instruction(self.program, profile, inputs, parameters, retain_steps=True)
        for target in ("upstream", "trace", "output"):
            changed = copy.deepcopy(report)
            if target == "upstream":
                changed["upstream_execution_established"] = True
            elif target == "trace":
                changed["trace"]["candidate_result_sha256"] = "0" * 64
            else:
                next(iter(changed["output_snapshots"].values()))["bits"][0][0][0] = 0
            _rehash(changed, "execution_sha256")
            self.assertFalse(verify_candidate_instruction(self.program, profile, inputs, parameters, changed)["valid"])
        self.assertFalse(verify_candidate_instruction(self.program, profile, inputs, parameters, None)["valid"])

    def test_repeated_execution_is_deterministic(self):
        _, profile, inputs, parameters = self._case("RMS_NORM_PLAIN")
        result = execute_candidate_instruction(self.program, profile, inputs, parameters)
        self.assertEqual(result, execute_candidate_instruction(self.program, profile, inputs, parameters))
        self.assertFalse(result["trace_retained"])
        self.assertEqual(result["candidate_result"]["steps"], [])


if __name__ == "__main__":
    unittest.main()
