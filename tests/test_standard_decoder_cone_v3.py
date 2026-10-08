import copy
import hashlib
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v2 as v2
from bioprocess_runtime import standard_decoder_cone_v3 as v3
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone import _connected_fixture
from tests.test_standard_decoder_execution import _nested, _rehash


F32_ONE = 0x3F800000


def _rotary_fixture(scale=None, frequencies=None, local=False):
    _, bank = _connected_fixture()
    frequency = v3.make_float32_snapshot([F32_ONE, 0x3F000000] if frequencies is None else frequencies, [2])
    name = "model.rotary_emb.inv_freq"
    bank[name] = frequency
    buffer_names = [name]
    if local:
        name = "model.rotary_emb_local.inv_freq"
        bank[name] = v3.make_float32_snapshot([0x3F000000, 0x3E800000], [2])
        buffer_names.append(name)
    fields = ("shape", "dtype", "numel", "sha256")
    parameters = [{"name": name, **{key: value[key] for key in fields}}
                  for name, value in bank.items() if name not in buffer_names]
    buffers = [{"name": name, **{key: bank[name][key] for key in fields}} for name in buffer_names]
    config = dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0)
    if scale is not None:
        config["rope_scaling"] = {"rope_type": "linear", "factor": scale}
    return compile_gemma_ir(_manifest(config=config, parameters=parameters, buffers=buffers)), bank


class StandardDecoderConeV3Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.bindings = {"B": 1, "S": 3}

    def _case(self, target="layer.0.query.rotary", bindings=None):
        profile = v3.make_connected_profile(self.program, target, bindings or self.bindings)
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fp32_snapshot_matches_tensor_byte_contract(self):
        snapshot = v3.make_float32_snapshot([F32_ONE, 0x3F000000], [2])
        expected = hashlib.sha256(b"(2,)|torch.float32|torch.strided" + bytes.fromhex("0000803f0000003f")).hexdigest()
        self.assertEqual(snapshot["sha256"], expected)
        self.assertEqual(snapshot["format"], "float32_tensor_bits_le_v1")
        for bits in ([True], [0x7F800000], [0x7FC00000], [1.0], [-1], [0x100000000]):
            with self.assertRaises(ValueError):
                v3.make_float32_snapshot(bits, [1])

    def test_rotary_tables_use_verified_fp32_frequencies_and_fresh_positions(self):
        profile, parameters = self._case("rotary.global.cosine")
        report = v3.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        self.assertEqual(report["target_snapshot"]["bits"], [[[0x3F80] * 4,
                                                              [0x3F0A, 0x3F61, 0x3F0A, 0x3F61],
                                                              [0xBED5, 0x3F0A, 0xBED5, 0x3F0A]]])
        self.assertEqual([record["opcode"] for record in report["trace"]], ["ARANGE", "EMBEDDING", "ROTARY_TABLE"])
        self.assertEqual(report["parameter_descriptors"]["model.rotary_emb.inv_freq"]["dtype"], "torch.float32")
        self.assertTrue(report["rotary_tables_generated_in_this_run"])
        self.assertTrue(v3.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_rotated_query_and_key_match_independent_fixed_bit_cases(self):
        expected_rows = [[0x40D5] * 4, [0x3FB2, 0xBFEE, 0xC0CE, 0xC0CA],
                         [0xBFAA, 0xBE9A, 0x3EFD, 0x3FB0]]
        for target, heads in (("layer.0.query.rotary", 2), ("layer.0.key.rotary", 1)):
            profile, parameters = self._case(target)
            report = v3.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            self.assertEqual(report["target_snapshot"]["bits"], [[expected_rows for _ in range(heads)]])
            self.assertEqual(report["target_snapshot"]["shape"], [1, heads, 3, 4])
            self.assertEqual(report["trace"][-1]["opcode"], "ROTARY_APPLY_PAIR")
            self.assertFalse(report["boundary_activation_inputs_used"])
            self.assertTrue(report["all_target_dependencies_executed"])
            self.assertTrue(v3.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_key_repeat_is_reached_after_fresh_rotation(self):
        profile, parameters = self._case("layer.0.key.repeated")
        report = v3.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["trace"][-1]["opcode"], "REPEAT_KV")
        self.assertEqual(report["target_snapshot"]["shape"], [1, 2, 3, 4])
        self.assertEqual(report["target_snapshot"]["bits"][0][0], report["target_snapshot"]["bits"][0][1])

    def test_multibatch_rotary_generation_and_positions(self):
        profile, parameters = self._case("layer.0.query.rotary", {"B": 2, "S": 3})
        report = v3.execute_connected(self.program, profile, [[0, 1, 2], [0, 1, 2]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 2, 3, 4])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        positions = next(record for record in report["trace"] if record["opcode"] == "ARANGE")
        self.assertEqual(positions["outputs"]["position_ids"]["shape"], [1, 3])

    def test_linear_position_scaling_is_bound_to_ir(self):
        self.program, self.bank = _rotary_fixture(scale=2.0)
        profile, parameters = self._case("rotary.global.cosine")
        report = v3.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        table = next(item["candidate_result"] for item in report["operation_reports"].values()
                     if item.get("candidate_result", {}).get("operation") == "ROTARY_TABLE")
        self.assertEqual(table["steps"][2]["scaled_position_f32_bits"], 0x3F000000)
        self.assertEqual(report["target_snapshot"]["bits"][0][1], [0x3F61, 0x3F78, 0x3F61, 0x3F78])

    def test_position_scale_rejects_nonfinite_underflow_and_huge_integer(self):
        self.assertEqual(v3._position_scale_bits(1), F32_ONE)
        for value in (True, 0, -1, float("nan"), float("inf"), 1e-100, 10 ** 1000):
            with self.assertRaises(ValueError):
                v3._position_scale_bits(value)

    def test_local_table_namespace_binds_separate_frequency_vector(self):
        self.program, self.bank = _rotary_fixture(local=True)
        profile, parameters = self._case("rotary.local.cosine")
        self.assertIn("model.rotary_emb_local.inv_freq", parameters)
        self.assertNotIn("model.rotary_emb.inv_freq", parameters)
        report = v3.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"][0][2], [0x3F0A, 0x3F61, 0x3F0A, 0x3F61])

    def test_frequency_bytes_and_dtype_must_match_frozen_commitment(self):
        profile, parameters = self._case()
        for snapshot in (v3.make_float32_snapshot([0x3F000000, F32_ONE], [2]),
                         make_bfloat16_snapshot([0x3F80, 0x3F00], [2])):
            changed = copy.deepcopy(parameters)
            changed["model.rotary_emb.inv_freq"] = snapshot
            with self.assertRaises(ValueError):
                v3.execute_connected(self.program, profile, self.tokens, changed)
        altered = copy.deepcopy(self.program)
        altered["parameter_commitments"]["model.rotary_emb.inv_freq"]["dtype"] = "torch.bfloat16"
        _rehash(altered, "program_sha256")
        with self.assertRaises(ValueError):
            v3.make_connected_profile(altered, profile["target"], self.bindings)

    def test_no_external_table_or_activation_can_replace_generated_inputs(self):
        profile, parameters = self._case()
        for name in ("rotary.global.cosine", "layer.0.query.heads"):
            changed = {**parameters, name: make_bfloat16_snapshot(_nested([1, 3, 4], 0x3F80), [1, 3, 4])}
            with self.assertRaises(ValueError):
                v3.execute_connected(self.program, profile, self.tokens, changed)

    def test_angle_domain_and_negative_frequencies_fail_before_prefix(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 34})
        with mock.patch.object(v3.rotary, "rotary_table_candidate") as table:
            with mock.patch.object(v3.instruction, "execute_candidate_instruction") as operation:
                with self.assertRaises(UnsupportedCandidateArithmetic):
                    v3.execute_connected(self.program, profile, [[0] * 34], parameters)
                table.assert_not_called()
                operation.assert_not_called()
        self.program, self.bank = _rotary_fixture(frequencies=[0xBF800000, 0x3F000000])
        profile, parameters = self._case()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            v3.execute_connected(self.program, profile, self.tokens, parameters)

    def test_attention_targets_still_fail_closed(self):
        for target in ("layer.0.attention.unscaled_scores", "selected_token_id"):
            with self.assertRaisesRegex(ValueError, "MATMUL_QK"):
                self._case(target)

    def test_pair_requires_matching_table_namespace_and_distinct_outputs(self):
        altered = copy.deepcopy(self.program)
        node = next(node for node in altered["instructions"] if node["opcode"] == "ROTARY_APPLY_PAIR")
        node["attributes"]["rotary_profile"] = "local"
        _rehash(node, "instruction_sha256")
        _rehash(altered, "program_sha256")
        with self.assertRaisesRegex(ValueError, "namespace"):
            v3.make_connected_profile(altered, "layer.0.query.rotary", self.bindings)
        node = copy.deepcopy(next(node for node in self.program["instructions"] if node["opcode"] == "ROTARY_APPLY_PAIR"))
        node["outputs"] = [node["outputs"][0]] * 2
        with self.assertRaisesRegex(ValueError, "distinct"):
            v3._rotary_profile(self.program, node, self.bindings)

    def test_trace_commits_both_table_outputs_and_rotary_pair_outputs(self):
        profile, parameters = self._case()
        report = v3.execute_connected(self.program, profile, self.tokens, parameters)
        descriptors = {"input_ids": report["root_token_descriptor"]}
        previous = report["trace_root_sha256"]
        for record in report["trace"]:
            self.assertEqual(record["previous_trace_sha256"], previous)
            for name, descriptor in record["inputs"].items():
                self.assertEqual(descriptor, descriptors[name])
            if record["opcode"] in {"ROTARY_TABLE", "ROTARY_APPLY_PAIR"}:
                self.assertEqual(len(record["outputs"]), 2)
                operation = report["operation_reports"][record["instruction_id"]]
                body = {key: value for key, value in operation.items() if key != "execution_sha256"}
                self.assertEqual(operation["execution_sha256"], hashlib.sha256(v3.canonical_json(body).encode()).hexdigest())
            descriptors.update(record["outputs"])
            previous = record["trace_sha256"]
        self.assertEqual(previous, report["trace_final_sha256"])

    def test_rehashed_tampering_cannot_promote_or_substitute_tables(self):
        profile, parameters = self._case()
        report = v3.execute_connected(self.program, profile, self.tokens, parameters)
        for target in ("qualification", "output", "provenance"):
            altered = copy.deepcopy(report)
            if target == "qualification":
                altered["full_model_qualified"] = True
            elif target == "output":
                altered["target_snapshot"]["bits"][0][0][0][0] = 0
            else:
                altered["rotary_tables_generated_in_this_run"] = False
            _rehash(altered, "execution_sha256")
            self.assertFalse(v3.verify_connected(self.program, profile, self.tokens, parameters, altered)["valid"])

    def test_v2_remains_valid_and_v3_is_explicitly_separate(self):
        old = v2.make_connected_profile(self.program, "layer.0.query.heads", self.bindings)
        parameters = {name: self.bank[name] for name in old["parameter_commitments"]}
        report = v2.execute_connected(self.program, old, self.tokens, parameters)
        self.assertTrue(v2.verify_connected(self.program, old, self.tokens, parameters, report)["valid"])
        self.assertFalse(v3.verify_connected(self.program, old, self.tokens, parameters, report)["valid"])
        with self.assertRaisesRegex(ValueError, "ROTARY"):
            v2.make_connected_profile(self.program, "layer.0.query.rotary", self.bindings)
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        new_report = v3.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(new_report, v3.execute_connected(self.program, profile, self.tokens, parameters))
        self.assertEqual((self.program, profile, self.tokens, parameters), before)
        for flag in ("native_comparison_performed", "framework_arithmetic_fallback_used",
                     "primitive_semantics_qualified", "full_model_qualified",
                     "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(new_report[flag], False)


if __name__ == "__main__":
    unittest.main()
