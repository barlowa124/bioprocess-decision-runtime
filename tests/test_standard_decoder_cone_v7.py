import copy
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v6 as v6
from bioprocess_runtime import standard_decoder_cone_v7 as v7
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_execution import _nested, _rehash


TARGET = "layer.0.attention.projected"


def _biased_output_fixture():
    _, bank = _rotary_fixture()
    bank["model.layers.0.self_attn.o_proj.bias"] = make_bfloat16_snapshot([0x3F80] * 8, [8])
    fields = ("shape", "dtype", "numel", "sha256")
    parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in bank.items()
                  if name != "model.rotary_emb.inv_freq"]
    frequency = bank["model.rotary_emb.inv_freq"]
    config = dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0)
    program = compile_gemma_ir(_manifest(config=config, parameters=parameters,
        buffers=[{"name": "model.rotary_emb.inv_freq", **{key: frequency[key] for key in fields}}]))
    return program, bank


class StandardDecoderConeV7Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.bindings = {"B": 1, "S": 3}

    def _case(self, target=TARGET, bindings=None):
        profile = v7.make_connected_profile(self.program, target, bindings or self.bindings)
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fresh_unbiased_attention_output_matches_fixed_bit_cases(self):
        profile, parameters = self._case()
        report = v7.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 8 for bits in (0x4255, 0xC215, 0x4194)]])
        self.assertEqual(report["target_snapshot"]["shape"], [1, 3, 8])
        self.assertEqual(report["trace"][-1]["opcode"], "LINEAR")
        self.assertTrue(report["attention_output_projection_generated_in_this_run"])
        self.assertTrue(v7.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_biased_attention_output_uses_existing_separate_bias_order(self):
        self.program, self.bank = _biased_output_fixture()
        profile, parameters = self._case()
        report = v7.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 8 for bits in (0x4259, 0xC211, 0x419C)]])
        self.assertEqual(report["trace"][-1]["opcode"], "LINEAR_BIAS")
        self.assertIn("model.layers.0.self_attn.o_proj.bias", profile["parameter_commitments"])

    def test_prefix_runs_once_and_projected_input_is_its_fresh_target(self):
        profile, parameters = self._case()
        with mock.patch.object(v7.v6, "execute_connected", wraps=v6.execute_connected) as prefix:
            report = v7.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_called_once()
        previous = report["prefix_execution"]
        record = report["trace"][-1]
        input_name = profile["projection_instruction"]["inputs"][0]
        self.assertEqual(record["inputs"][input_name]["sha256"], previous["target_snapshot"]["sha256"])
        self.assertEqual(record["previous_trace_sha256"], previous["trace_final_sha256"])
        self.assertEqual([record["instruction_id"] for record in report["trace"]], profile["required_instruction_ids"])

    def test_projection_parameter_bytes_checked_before_prefix(self):
        profile, parameters = self._case()
        changed = copy.deepcopy(parameters)
        name = "model.layers.0.self_attn.o_proj.weight"
        changed[name] = make_bfloat16_snapshot(_nested([8, 8], 0), [8, 8])
        with mock.patch.object(v7.v6, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v7.execute_connected(self.program, profile, self.tokens, changed)
            prefix.assert_not_called()

    def test_multibatch_projection_preserves_leading_dimensions(self):
        profile, parameters = self._case(bindings={"B": 2, "S": 3})
        report = v7.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 8])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])

    def test_residual_and_mlp_targets_and_wrong_projection_roles_rejected(self):
        for target in ("layer.0.post_attention_residual", "hidden.1", "selected_token_id"):
            with self.assertRaises(ValueError):
                self._case(target)
        changed = copy.deepcopy(self.program)
        node = next(node for node in changed["instructions"] if node["outputs"] == [TARGET])
        node["parameter_refs"] = ["model.layers.0.self_attn.q_proj.weight"]
        _rehash(node, "instruction_sha256")
        _rehash(changed, "program_sha256")
        with self.assertRaisesRegex(ValueError, "o_proj"):
            v7.make_connected_profile(changed, TARGET, self.bindings)

    def test_external_projection_and_rehashed_tampering_rejected(self):
        profile, parameters = self._case()
        with self.assertRaises(ValueError):
            v7.execute_connected(self.program, profile, self.tokens, {**parameters, TARGET: {}})
        report = v7.execute_connected(self.program, profile, self.tokens, parameters)
        for field in ("full_attention_qualified", "attention_output_projection_generated_in_this_run"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v7.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v7.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])

    def test_older_profiles_and_deterministic_replay_are_preserved(self):
        old = v6.make_connected_profile(self.program, "layer.0.attention.concatenated", self.bindings)
        parameters = {name: self.bank[name] for name in old["parameter_commitments"]}
        report = v6.execute_connected(self.program, old, self.tokens, parameters)
        self.assertTrue(v6.verify_connected(self.program, old, self.tokens, parameters, report)["valid"])
        with self.assertRaises(ValueError):
            v6.make_connected_profile(self.program, TARGET, self.bindings)
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v7.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report, v7.execute_connected(self.program, profile, self.tokens, parameters))
        self.assertEqual((self.program, profile, self.tokens, parameters), before)
        for flag in ("native_comparison_performed", "framework_arithmetic_fallback_used", "primitive_semantics_qualified",
                     "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[flag], False)


if __name__ == "__main__":
    unittest.main()
