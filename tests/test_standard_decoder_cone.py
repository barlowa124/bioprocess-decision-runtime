import copy
import hashlib
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_cone import make_connected_profile, execute_connected, verify_connected
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import _manifest, QWEN_CONFIG
from tests.test_standard_decoder_execution import _fixture, _nested, _rehash


ONE = 0x3F80


def _connected_fixture():
    program, bank = _fixture()
    shape = bank["model.embed_tokens.weight"]["shape"]
    table = _nested(shape, ONE)
    table[1] = [0xBF80] * shape[-1]
    table[2] = [0] * shape[-1]
    bank["model.embed_tokens.weight"] = make_bfloat16_snapshot(table, shape)
    descriptors = [{"name": name, **{key: value[key] for key in ("shape", "dtype", "numel", "sha256")}}
                   for name, value in bank.items()]
    config = dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0)
    program = compile_gemma_ir(_manifest(config=config, parameters=descriptors))
    return program, bank


class StandardDecoderConeTests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _connected_fixture()
        self.tokens = [[0, 1, 2, 0]]
        self.bindings = {"B": 1, "S": 4}

    def _case(self, target="layer.0.query.flat", bindings=None):
        profile = make_connected_profile(self.program, target, bindings or self.bindings)
        parameters = {name: self.bank[name] for name in profile["parameter_commitments"]}
        return profile, parameters

    def test_embedding_is_gathered_from_verified_full_table(self):
        profile, parameters = self._case("hidden.0")
        report = execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"], [[[ONE] * 8, [0xBF80] * 8, [0] * 8, [ONE] * 8]])
        self.assertEqual(len(report["trace"]), 1)
        self.assertEqual(report["operation_reports"], {})
        expected = hashlib.sha256(b"(1, 4)|torch.int64|torch.strided" +
                                  bytes.fromhex("0000000000000000010000000000000002000000000000000000000000000000")).hexdigest()
        self.assertEqual(report["root_token_descriptor"]["sha256"], expected)
        self.assertTrue(verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_normalization_is_computed_from_token_embeddings(self):
        profile, parameters = self._case("layer.0.attention.normalized")
        report = execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        self.assertEqual(report["target_snapshot"]["bits"], [[[0x3F35] * 8, [0xBF35] * 8, [0] * 8, [0x3F35] * 8]])
        self.assertEqual([record["opcode"] for record in report["trace"]], ["EMBEDDING", "RMS_NORM_PLAIN"])
        self.assertTrue(report["all_target_dependencies_executed"])
        self.assertTrue(report["token_rooted_candidate_execution"])
        self.assertFalse(report["boundary_activation_inputs_used"])
        self.assertFalse(report["stored_intermediate_predictions_used"])

    def test_qkv_projections_use_fresh_normalized_states(self):
        for projection, width in (("query", 8), ("key", 4), ("value", 4)):
            profile, parameters = self._case(f"layer.0.{projection}.flat")
            report = execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            self.assertEqual(report["target_snapshot"]["bits"], [[[0x40D5] * width, [0xC095] * width,
                                                                 [ONE] * width, [0x40D5] * width]])
            self.assertEqual([record["opcode"] for record in report["trace"]],
                             ["EMBEDDING", "RMS_NORM_PLAIN", "LINEAR_BIAS"])
            self.assertTrue(verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
            self.assertFalse(report["full_model_qualified"])
            self.assertFalse(report["native_comparison_performed"])
            self.assertFalse(report["global_exactness_activation_allowed"])

    def test_trace_is_chained_and_matches_generated_boundaries(self):
        profile, parameters = self._case()
        report = execute_connected(self.program, profile, self.tokens, parameters)
        previous = report["trace_root_sha256"]
        states = {"input_ids": report["root_token_descriptor"]}
        for record in report["trace"]:
            self.assertEqual(record["previous_trace_sha256"], previous)
            for name, descriptor in record["inputs"].items():
                self.assertEqual(descriptor, states[name])
            states.update(record["outputs"])
            previous = record["trace_sha256"]
        self.assertEqual(previous, report["trace_final_sha256"])
        self.assertEqual(states[profile["target"]]["sha256"], report["target_snapshot"]["sha256"])

    def test_multibatch_and_repeated_tokens(self):
        profile, parameters = self._case("hidden.0", {"B": 2, "S": 2})
        report = execute_connected(self.program, profile, [[1, 1], [0, 2]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 2, 8])
        self.assertEqual(report["target_snapshot"]["bits"], [[[0xBF80] * 8, [0xBF80] * 8], [[ONE] * 8, [0] * 8]])

    def test_unsupported_target_rejected_before_any_arithmetic(self):
        with mock.patch.object(cone.instruction, "execute_candidate_instruction") as operation:
            with self.assertRaisesRegex(ValueError, "Unsupported connected opcodes"):
                make_connected_profile(self.program, "selected_token_id", self.bindings)
            operation.assert_not_called()
        with self.assertRaisesRegex(ValueError, "RESHAPE_TRANSPOSE_HEADS"):
            self._case("layer.0.query.heads")

    def test_tokens_validate_shape_type_and_vocabulary(self):
        profile, parameters = self._case()
        for tokens in (None, [], [[0]], [[0, 1, 2, True]], [[0, 1, 2, -1]],
                       [[0, 1, 2, 16]], [[0, 1, 2, 1.0]]):
            with self.assertRaises(ValueError):
                execute_connected(self.program, profile, tokens, parameters)

    def test_bank_requires_full_reached_parameters_and_no_activations(self):
        profile, parameters = self._case()
        for bank in ({}, {**parameters, "hidden.0": make_bfloat16_snapshot(_nested([1, 4, 8], ONE), [1, 4, 8])},
                     {**parameters, "unreached": self.bank["model.norm.weight"]}):
            with self.assertRaises(ValueError):
                execute_connected(self.program, profile, self.tokens, bank)
        altered = copy.deepcopy(parameters)
        shape = altered["model.embed_tokens.weight"]["shape"]
        altered["model.embed_tokens.weight"] = make_bfloat16_snapshot(_nested(shape, 0), shape)
        with self.assertRaisesRegex(ValueError, "Parameter bytes"):
            execute_connected(self.program, profile, self.tokens, altered)

    def test_parameter_failure_is_detected_before_prefix_runs(self):
        profile, parameters = self._case()
        altered = copy.deepcopy(parameters)
        name = next(name for name in altered if name.endswith("q_proj.bias"))
        altered[name] = make_bfloat16_snapshot([0] * 8, [8])
        with mock.patch.object(cone.instruction, "make_bfloat16_snapshot", wraps=make_bfloat16_snapshot) as snapshot:
            with self.assertRaises(ValueError):
                execute_connected(self.program, profile, self.tokens, altered)
            self.assertFalse(any(call.args[1] == [1, 4, 8] for call in snapshot.call_args_list))

    def test_profile_and_report_tampering_rejected_after_rehash(self):
        profile, parameters = self._case()
        changed = copy.deepcopy(profile)
        changed["required_instruction_ids"] = changed["required_instruction_ids"][:-1]
        _rehash(changed, "profile_sha256")
        with self.assertRaises(ValueError):
            execute_connected(self.program, changed, self.tokens, parameters)
        report = execute_connected(self.program, profile, self.tokens, parameters)
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["trace"][1]["previous_trace_sha256"] = "0" * 64
        _rehash(changed["trace"][1], "trace_sha256")
        _rehash(changed, "execution_sha256")
        self.assertFalse(verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        self.assertFalse(verify_connected(self.program, profile, [[1, 0, 2, 0]], parameters, report)["valid"])

    def test_invalid_ir_targets_bindings_limits_and_source(self):
        for program in (None, {}, []):
            with self.assertRaises(ValueError):
                make_connected_profile(program, "hidden.0", self.bindings)
        for target in ("missing", "input_ids", None):
            with self.assertRaises(ValueError):
                self._case(target)
        for bindings in ({"B": True, "S": 1}, {"B": 1, "S": 0}, {"B": 1}, {"B": 1, "S": 4097}):
            with self.assertRaises(ValueError):
                self._case("hidden.0", bindings)
        with mock.patch.object(cone, "_SOURCE_SHA256", "0" * 64):
            with self.assertRaises(ValueError):
                self._case()

    def test_rehashed_wrong_embedding_contract_rejected(self):
        altered = copy.deepcopy(self.program)
        node = next(node for node in altered["instructions"] if node["opcode"] == "EMBEDDING")
        node["attributes"] = {"scale": 2}
        _rehash(node, "instruction_sha256")
        _rehash(altered, "program_sha256")
        with self.assertRaisesRegex(ValueError, "embedding instruction contract"):
            make_connected_profile(altered, "hidden.0", self.bindings)
        for key, value in (("numel", True), ("sha256", int("1" * 64))):
            altered = copy.deepcopy(self.program)
            altered["parameter_commitments"]["model.embed_tokens.weight"][key] = value
            _rehash(altered, "program_sha256")
            with self.assertRaisesRegex(ValueError, "Embedding commitment"):
                make_connected_profile(altered, "hidden.0", self.bindings)

    def test_deterministic_replay_and_immutable_inputs(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report, execute_connected(self.program, profile, self.tokens, parameters))
        self.assertEqual((self.program, profile, self.tokens, parameters), before)
        self.assertFalse(report["framework_arithmetic_fallback_used"])
        self.assertFalse(report["primitive_semantics_qualified"])
        self.assertFalse(report["deployed_backend_correspondence_established"])


if __name__ == "__main__":
    unittest.main()
