import copy
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v5 as v5
from bioprocess_runtime import standard_decoder_cone_v6 as v6
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_execution import _nested, _rehash


HEAD_TARGET = "layer.0.attention.head_output"
FLAT_TARGET = "layer.0.attention.concatenated"


class StandardDecoderConeV6Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.bindings = {"B": 1, "S": 3}

    def _case(self, target=HEAD_TARGET, bindings=None):
        profile = v6.make_connected_profile(self.program, target, bindings or self.bindings)
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_attention_heads_and_concatenation_match_fixed_bit_cases(self):
        expected_rows = [[0x40D5] * 4, [0xC095] * 4, [0x4014] * 4]
        for target in (HEAD_TARGET, FLAT_TARGET):
            profile, parameters = self._case(target)
            report = v6.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            expected = [[expected_rows, expected_rows]] if target == HEAD_TARGET else [[[value] * 8 for value in (0x40D5, 0xC095, 0x4014)]]
            self.assertEqual(report["target_snapshot"]["bits"], expected)
            self.assertEqual(report["target_snapshot"]["shape"], [1, 2, 3, 4] if target == HEAD_TARGET else [1, 3, 8])
            self.assertTrue(v6.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
            self.assertTrue(report["probabilities_generated_in_this_run"])
            self.assertTrue(report["values_generated_in_this_run"])
            self.assertFalse(report["boundary_activation_inputs_used"])

    def test_probability_prefix_runs_once_and_normalization_is_reused(self):
        profile, parameters = self._case()
        with mock.patch.object(v6.v5, "execute_connected", wraps=v5.execute_connected) as prefix:
            report = v6.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_called_once()
        self.assertTrue(report["normalization_reused_from_same_fresh_prefix"])
        self.assertTrue(report["value_branch_evaluated_after_probability_prefix"])
        self.assertEqual([record["opcode"] for record in report["trace"][-4:]],
                         ["LINEAR_BIAS", "RESHAPE_TRANSPOSE_HEADS", "REPEAT_KV", "MATMUL_AV"])
        self.assertEqual([record["instruction_id"] for record in report["trace"]], profile["required_instruction_ids"])
        self.assertEqual(set(profile["required_instruction_ids"]), set(profile["canonical_required_instruction_ids"]))
        self.assertNotEqual(profile["required_instruction_ids"], profile["canonical_required_instruction_ids"])

    def test_all_value_parameter_bytes_checked_before_prefix_runs(self):
        profile, parameters = self._case()
        changed = copy.deepcopy(parameters)
        name = next(name for name in changed if name.endswith("v_proj.weight"))
        changed[name] = make_bfloat16_snapshot(_nested(changed[name]["shape"], 0), changed[name]["shape"])
        with mock.patch.object(v6.v5, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v6.execute_connected(self.program, profile, self.tokens, changed)
            prefix.assert_not_called()
        self.assertIn("model.layers.0.self_attn.v_proj.weight", profile["parameter_commitments"])
        self.assertIn("model.layers.0.self_attn.v_proj.bias", profile["parameter_commitments"])

    def test_values_come_from_the_value_weights_not_query_or_key_snapshots(self):
        for suffix in ("weight", "bias"):
            name = f"model.layers.0.self_attn.v_proj.{suffix}"
            shape = self.bank[name]["shape"]
            self.bank[name] = make_bfloat16_snapshot(_nested(shape, 0), shape)
        fields = ("shape", "dtype", "numel", "sha256")
        descriptors = [{"name": name, **{key: value[key] for key in fields}}
                       for name, value in self.bank.items() if name != "model.rotary_emb.inv_freq"]
        frequency = self.bank["model.rotary_emb.inv_freq"]
        config = dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0)
        self.program = compile_gemma_ir(_manifest(config=config, parameters=descriptors,
            buffers=[{"name": "model.rotary_emb.inv_freq", **{key: frequency[key] for key in fields}}]))
        profile, parameters = self._case()
        report = v6.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"], _nested([1, 2, 3, 4], 0))
        self.assertEqual(report["prefix_execution"]["target_snapshot"]["bits"][0][0][0], [0x3F80, 0, 0])

    def test_multibatch_head_output_and_concatenation(self):
        profile, parameters = self._case(FLAT_TARGET, {"B": 2, "S": 3})
        report = v6.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 8])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])

    def test_trace_links_normalized_input_generated_values_and_probabilities(self):
        profile, parameters = self._case(FLAT_TARGET)
        report = v6.execute_connected(self.program, profile, self.tokens, parameters)
        descriptors = {"input_ids": report["root_token_descriptor"]}
        previous = report["trace_root_sha256"]
        for record in report["trace"]:
            self.assertEqual(record["previous_trace_sha256"], previous)
            for name, descriptor in record["inputs"].items():
                self.assertEqual(descriptor, descriptors[name])
            descriptors.update(record["outputs"])
            previous = record["trace_sha256"]
        self.assertEqual(previous, report["trace_final_sha256"])
        self.assertEqual(descriptors[FLAT_TARGET]["sha256"], report["target_snapshot"]["sha256"])

    def test_external_values_and_rehashed_tampering_rejected(self):
        profile, parameters = self._case()
        for name in ("layer.0.value.repeated", "layer.0.attention.probability"):
            with self.assertRaises(ValueError):
                v6.execute_connected(self.program, profile, self.tokens, {**parameters, name: {}})
        report = v6.execute_connected(self.program, profile, self.tokens, parameters)
        for field in ("full_attention_qualified", "normalization_reused_from_same_fresh_prefix"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v6.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v6.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])

    def test_output_projection_is_still_blocked_and_bad_av_contract_rejected(self):
        for target in ("layer.0.attention.projected", "selected_token_id"):
            with self.assertRaises(ValueError):
                self._case(target)
        changed = copy.deepcopy(self.program)
        node = next(node for node in changed["instructions"] if node["opcode"] == "MATMUL_AV")
        node["attributes"] = {"fused": True}
        _rehash(node, "instruction_sha256")
        _rehash(changed, "program_sha256")
        with self.assertRaises(ValueError):
            v6.make_connected_profile(changed, HEAD_TARGET, self.bindings)
        with self.assertRaises(ValueError):
            self._case(bindings={"B": 1, "S": 100})

    def test_older_profiles_remain_valid_and_replay_is_deterministic(self):
        old = v5.make_connected_profile(self.program, "layer.0.attention.probability", self.bindings)
        parameters = {name: self.bank[name] for name in old["parameter_commitments"]}
        report = v5.execute_connected(self.program, old, self.tokens, parameters)
        self.assertTrue(v5.verify_connected(self.program, old, self.tokens, parameters, report)["valid"])
        with self.assertRaises(ValueError):
            v5.make_connected_profile(self.program, HEAD_TARGET, self.bindings)
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v6.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report, v6.execute_connected(self.program, profile, self.tokens, parameters))
        self.assertEqual((self.program, profile, self.tokens, parameters), before)
        for flag in ("native_comparison_performed", "framework_arithmetic_fallback_used", "primitive_semantics_qualified",
                     "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[flag], False)


if __name__ == "__main__":
    unittest.main()
