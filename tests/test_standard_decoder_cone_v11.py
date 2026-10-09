import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v10 as v10
from bioprocess_runtime import standard_decoder_cone_v11 as v11
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v10 import _mlp_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "hidden.1"
DOWN_TARGET = "layer.0.mlp.down"
DOWN_WEIGHT = "model.layers.0.mlp.down_proj.weight"
DOWN_BIAS = "model.layers.0.mlp.down_proj.bias"


def _down_fixture(biased=False, zero_weight=False, gate_weight=0x3F80):
    _, bank = _mlp_fixture(gate_weight=gate_weight)
    row = ([0] * 12) if zero_weight else ([0x3F80] + [0] * 11)
    bank[DOWN_WEIGHT] = make_bfloat16_snapshot([row[:] for _ in range(8)], [8, 12])
    if biased:
        bank[DOWN_BIAS] = make_bfloat16_snapshot([0x3F80] * 8, [8])
    frequency_name = "model.rotary_emb.inv_freq"
    fields = ("shape", "dtype", "numel", "sha256")
    parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in bank.items() if name != frequency_name]
    frequency = bank[frequency_name]
    program = compile_gemma_ir(_manifest(config=dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0),
        parameters=parameters, buffers=[{"name": frequency_name, **{key: frequency[key] for key in fields}}]))
    return program, bank


class StandardDecoderConeV11Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _down_fixture()
        self.tokens = [[0, 1, 2]]

    def _case(self, target=TARGET, bindings=None):
        profile = v11.make_connected_profile(self.program, target, bindings or {"B": 1, "S": 3})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fixed_bit_down_projection_and_complete_first_layer_output(self):
        for target, expected in ((DOWN_TARGET, (0x3FBB, 0x3F0A, 0x3FBB)), (TARGET, (0x425F, 0xC217, 0x41A0))):
            profile, parameters = self._case(target)
            report = v11.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 8 for bits in expected]], target)
            self.assertEqual(report["target_snapshot"]["shape"], [1, 3, 8])
            self.assertEqual(report["first_layer_output_generated_in_this_run"], target == TARGET)
            self.assertTrue(v11.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_biased_down_projection_rounds_bias_before_residual_merge(self):
        self.program, self.bank = _down_fixture(biased=True)
        for target, expected in ((DOWN_TARGET, (0x401E, 0x3FC5, 0x401E)), (TARGET, (0x4263, 0xC213, 0x41A8))):
            profile, parameters = self._case(target)
            report = v11.execute_connected(self.program, profile, self.tokens, parameters)
            self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 8 for bits in expected]])
            self.assertEqual(profile["suffix_instructions"][0]["opcode"], "LINEAR_BIAS")
            self.assertIn(DOWN_BIAS, parameters)

    def test_prefix_once_and_original_attention_residual_reused(self):
        profile, parameters = self._case()
        with mock.patch.object(v11.v10, "execute_connected", wraps=v10.execute_connected) as prefix:
            report = v11.execute_connected(self.program, profile, self.tokens, parameters)
        prefix.assert_called_once()
        prior = report["prefix_execution"]
        original = prior["prefix_execution"]["prefix_execution"]
        final = report["trace"][-1]
        self.assertEqual(final["inputs"]["layer.0.post_attention_residual"]["sha256"], original["target_snapshot"]["sha256"])
        self.assertEqual(final["retained_residual_execution_sha256"], original["execution_sha256"])
        self.assertEqual(profile["residual_prefix_profile_sha256"], original["profile"]["profile_sha256"])
        self.assertEqual(report["trace"][:len(prior["trace"])], prior["trace"])
        self.assertEqual(report["trace"][len(prior["trace"])]["inputs"]["layer.0.mlp.product"]["sha256"], prior["target_snapshot"]["sha256"])
        self.assertEqual([record["instruction_id"] for record in report["trace"]], profile["required_instruction_ids"])
        self.assertEqual(len(report["trace"]), len(set(profile["required_instruction_ids"])))
        for previous, current in zip(report["trace"], report["trace"][1:]):
            self.assertEqual(current["previous_trace_sha256"], previous["trace_sha256"])
        self.assertEqual(report["trace_root_sha256"], report["root_token_descriptor"]["sha256"])
        self.assertEqual(report["trace_final_sha256"], final["trace_sha256"])

    def test_zero_down_weight_returns_the_retained_residual_bit_for_bit(self):
        self.program, self.bank = _down_fixture(zero_weight=True)
        profile, parameters = self._case()
        report = v11.execute_connected(self.program, profile, self.tokens, parameters)
        original = report["prefix_execution"]["prefix_execution"]["prefix_execution"]["target_snapshot"]
        self.assertEqual(report["target_snapshot"], original)

    def test_complete_parameter_bank_checked_before_prefix(self):
        for biased in (False, True):
            self.program, self.bank = _down_fixture(biased=biased)
            profile, parameters = self._case()
            cases = []
            for name in (DOWN_WEIGHT, DOWN_BIAS) if biased else (DOWN_WEIGHT,):
                altered = copy.deepcopy(parameters)
                bits = ([0] * 8) if name == DOWN_BIAS else ([[0] * 12 for _ in range(8)])
                altered[name] = make_bfloat16_snapshot(bits, parameters[name]["shape"])
                cases.append(altered)
            dtype = copy.deepcopy(parameters)
            dtype[DOWN_WEIGHT]["dtype"] = "torch.float32"
            cases.append(dtype)
            missing = {name: value for name, value in parameters.items() if name != DOWN_WEIGHT}
            cases.append(missing)
            for activation in ("layer.0.post_attention_residual", "layer.0.mlp.product", DOWN_TARGET, TARGET):
                cases.append({**parameters, activation: {}})
            for bank in cases:
                with mock.patch.object(v11.v10, "execute_connected") as prefix:
                    with self.assertRaises(ValueError):
                        v11.execute_connected(self.program, profile, self.tokens, bank)
                    prefix.assert_not_called()

    def test_wrong_roles_and_unsupported_later_targets_rejected(self):
        cases = [(DOWN_TARGET, "parameter_refs", ["model.layers.0.self_attn.o_proj.weight"]),
                 (DOWN_TARGET, "inputs", ["layer.0.mlp.up"]),
                 (TARGET, "inputs", ["layer.0.mlp.normalized", DOWN_TARGET]),
                 (TARGET, "attributes", {"output_dtype": "torch.float32"})]
        for target, field, value in cases:
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"] if item["outputs"] == [target])
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v11.make_connected_profile(changed, TARGET, {"B": 1, "S": 3})
        for target in ("layer.0.mlp.product", "hidden.2", "hidden.final", "hidden.last", "logits", "selected_token_id"):
            with self.assertRaises(ValueError):
                self._case(target)
        with self.assertRaises(ValueError):
            v10.make_connected_profile(self.program, TARGET, {"B": 1, "S": 3})

    def test_silu_abstention_prevents_down_execution(self):
        self.program, self.bank = _down_fixture(gate_weight=0x4200)
        profile, parameters = self._case()
        down_id = profile["suffix_instructions"][0]["id"]
        with mock.patch.object(v11.linear, "execute_linear_instruction", wraps=v11.linear.execute_linear_instruction) as execute:
            with self.assertRaises(ValueError):
                v11.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertNotIn(down_id, [call.args[1]["instruction_id"] for call in execute.call_args_list])

    def test_multibatch_and_old_product_replay_unchanged(self):
        profile, parameters = self._case(bindings={"B": 2, "S": 3})
        tokens = [self.tokens[0], self.tokens[0]]
        report = v11.execute_connected(self.program, profile, tokens, parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 8])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        prefix = profile["prefix_profile"]
        expected = v10.execute_connected(self.program, prefix, tokens, {name: parameters[name] for name in prefix["parameter_commitments"]})
        self.assertEqual(expected, report["prefix_execution"])

    def test_profile_report_tampering_nonmutation_and_false_qualification_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v11.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v11.execute_connected(self.program, profile, self.tokens, parameters))
        altered_profile = copy.deepcopy(profile)
        altered_profile["residual_prefix_profile_sha256"] = "0" * 64
        _rehash(altered_profile, "profile_sha256")
        with self.assertRaises(ValueError):
            v11.execute_connected(self.program, altered_profile, self.tokens, parameters)
        for field in ("first_layer_output_generated_in_this_run", "residual_reused_from_same_fresh_prefix", "full_first_layer_qualified", "global_exactness_activation_allowed"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v11.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v11.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_first_layer_qualified", "full_mlp_qualified", "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)

    def test_source_drift_and_invalid_trace_option_reject_before_prefix(self):
        profile, parameters = self._case()
        with mock.patch.object(v11, "_SOURCE_SHA256", "0" * 64), mock.patch.object(v11.v10, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v11.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_not_called()
        for retain in (1, None, "true"):
            with self.assertRaises(ValueError):
                v11.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=retain)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime import standard_decoder_cone_v11 as v11;from tests.test_standard_decoder_cone_v11 import _down_fixture;p,b=_down_fixture();f=v11.make_connected_profile(p,'hidden.1',{'B':1,'S':3});r=v11.execute_connected(p,f,[[0,1,2]],{n:b[n] for n in f['parameter_commitments']});print(json.dumps(r['target_snapshot']['bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[bits] * 8 for bits in (0x425F, 0xC217, 0x41A0)]])


if __name__ == "__main__":
    unittest.main()
