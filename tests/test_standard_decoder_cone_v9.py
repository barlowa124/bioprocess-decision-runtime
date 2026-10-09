import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v8 as v8
from bioprocess_runtime import standard_decoder_cone_v9 as v9
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone_v7 import _biased_output_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "layer.0.mlp.normalized"
WEIGHT = "model.layers.0.post_attention_layernorm.weight"


class StandardDecoderConeV9Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]

    def _case(self, bindings=None):
        profile = v9.make_connected_profile(self.program, TARGET, bindings or {"B": 1, "S": 3})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fixed_bit_normalization_after_unbiased_and_biased_projection(self):
        for biased in (False, True):
            if biased:
                self.program, self.bank = _biased_output_fixture()
            profile, parameters = self._case()
            report = v9.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            expected = [[[bits] * 8 for bits in (0x3F80, 0xBF80, 0x3F80)]]
            self.assertEqual(report["target_snapshot"]["bits"], expected)
            self.assertEqual(report["target_snapshot"]["shape"], [1, 3, 8])
            steps = report["normalization_execution"]["candidate_result"]["steps"]
            self.assertEqual([row["normalized_bfloat16_bits"] for row in steps], expected[0])
            self.assertTrue(v9.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_nonuniform_weights_multiply_already_cast_normalized_values(self):
        weights = [0x4000, 0x3F00, 0xBF80, 0x8000, 0x0001, 0x3F84, 0x0000, 0x4040]
        snapshot = make_bfloat16_snapshot(weights, [8])
        self.bank[WEIGHT] = snapshot
        self.program["parameter_commitments"][WEIGHT] = {key: value for key, value in snapshot.items() if key != "bits" and key != "format"}
        _rehash(self.program, "program_sha256")
        profile, parameters = self._case()
        report = v9.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        self.assertEqual(report["target_snapshot"]["bits"], [[weights, [bits ^ 0x8000 for bits in weights], weights]])
        self.assertEqual(report["normalization_execution"]["candidate_result"]["steps"][0]["normalized_bfloat16_bits"], [0x3F80] * 8)

    def test_connected_cast_before_weight_order_at_rounding_boundary(self):
        self.bank["model.layers.0.self_attn.o_proj.weight"] = make_bfloat16_snapshot([[0] * 8] * 8, [8, 8])
        self.bank[WEIGHT] = make_bfloat16_snapshot([0x3F84] * 8, [8])
        frequency_name = "model.rotary_emb.inv_freq"
        fields = ("shape", "dtype", "numel", "sha256")
        parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in self.bank.items() if name != frequency_name]
        frequency = self.bank[frequency_name]
        self.program = compile_gemma_ir(_manifest(config=dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=2.0),
            parameters=parameters, buffers=[{"name": frequency_name, **{key: frequency[key] for key in fields}}]))
        profile, parameters = self._case()
        report = v9.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 8 for bits in (0x3F19, 0xBF19, 0)]])
        first = report["normalization_execution"]["candidate_result"]["steps"][0]
        self.assertEqual(first["normalized_f32_bits"], [0x3F13CD3A] * 8)
        self.assertEqual(first["normalized_bfloat16_bits"], [0x3F14] * 8)
        self.assertNotEqual(report["target_snapshot"]["bits"][0][0], [0x3F18] * 8)

    def test_prefix_runs_once_and_its_residual_is_normalization_input(self):
        profile, parameters = self._case()
        with mock.patch.object(v9.v8, "execute_connected", wraps=v8.execute_connected) as prefix:
            report = v9.execute_connected(self.program, profile, self.tokens, parameters)
        prefix.assert_called_once()
        prior = report["prefix_execution"]
        record = report["trace"][-1]
        self.assertEqual(record["inputs"]["layer.0.post_attention_residual"]["sha256"], prior["target_snapshot"]["sha256"])
        self.assertEqual(record["previous_trace_sha256"], prior["trace_final_sha256"])
        self.assertEqual(record["parameters"][WEIGHT]["sha256"], profile["parameter_commitments"][WEIGHT]["sha256"])
        self.assertEqual(report["trace"][:-1], prior["trace"])
        identifiers = [item["instruction_id"] for item in report["trace"]]
        self.assertEqual(identifiers, profile["required_instruction_ids"])
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_complete_parameter_bank_validated_before_prefix(self):
        profile, parameters = self._case()
        wrong_bytes = copy.deepcopy(parameters)
        wrong_bytes[WEIGHT] = make_bfloat16_snapshot([0] * 8, [8])
        wrong_dtype = copy.deepcopy(parameters)
        wrong_dtype[WEIGHT]["dtype"] = "torch.float32"
        missing = copy.deepcopy(parameters)
        del missing["model.embed_tokens.weight"]
        cases = [wrong_bytes, wrong_dtype, missing]
        for activation in ("layer.0.post_attention_residual", TARGET):
            cases.append({**parameters, activation: {}})
        for bank in cases:
            with mock.patch.object(v9.v8, "execute_connected") as prefix:
                with self.assertRaises(ValueError):
                    v9.execute_connected(self.program, profile, self.tokens, bank)
                prefix.assert_not_called()

    def test_rehashed_wrong_normalization_role_and_invalid_epsilon_rejected(self):
        for field, value in (("parameter_refs", ["model.layers.0.input_layernorm.weight"]),
                             ("inputs", ["layer.0.attention.projected"]),
                             ("attributes", {"epsilon": 0}), ("attributes", {"epsilon": True}),
                             ("attributes", {"epsilon": -1})):
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"] if item["outputs"] == [TARGET])
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v9.make_connected_profile(changed, TARGET, {"B": 1, "S": 3})
        for target in ("layer.0.post_attention_residual", "layer.0.mlp.gate", "layer.0.mlp.up", "layer.0.mlp.product", "hidden.1", "selected_token_id", "layer.1.mlp.normalized"):
            with self.assertRaises(ValueError):
                v9.make_connected_profile(self.program, target, {"B": 1, "S": 3})

    def test_multibatch_and_v8_boundary_unchanged(self):
        profile, parameters = self._case({"B": 2, "S": 3})
        report = v9.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 8])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        with self.assertRaises(ValueError):
            v8.make_connected_profile(self.program, TARGET, {"B": 1, "S": 3})
        prefix = profile["prefix_profile"]
        prior = v8.execute_connected(self.program, prefix, [self.tokens[0], self.tokens[0]], {name: parameters[name] for name in prefix["parameter_commitments"]})
        self.assertEqual(prior, report["prefix_execution"])

    def test_profile_and_report_tampering_replay_nonmutation_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v9.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v9.execute_connected(self.program, profile, self.tokens, parameters))
        changed_profile = copy.deepcopy(profile)
        changed_profile["normalization_profile"]["epsilon_f32_bits"] = 0x40000000
        _rehash(changed_profile["normalization_profile"], "profile_sha256")
        _rehash(changed_profile, "profile_sha256")
        with self.assertRaises(ValueError):
            v9.execute_connected(self.program, changed_profile, self.tokens, parameters)
        for field in ("post_attention_normalization_generated_in_this_run", "residual_reused_from_same_fresh_prefix", "global_exactness_activation_allowed", "full_model_qualified"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v9.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v9.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)

    def test_source_drift_and_invalid_trace_option_reject_before_prefix(self):
        profile, parameters = self._case()
        with mock.patch.object(v9, "_SOURCE_SHA256", "0" * 64), mock.patch.object(v9.v8, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v9.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_not_called()
        for retain in (1, None, "yes"):
            with self.assertRaises(ValueError):
                v9.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=retain)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime import standard_decoder_cone_v9 as v9;from tests.test_standard_decoder_cone_v3 import _rotary_fixture;p,b=_rotary_fixture();f=v9.make_connected_profile(p,'layer.0.mlp.normalized',{'B':1,'S':3});r=v9.execute_connected(p,f,[[0,1,2]],{n:b[n] for n in f['parameter_commitments']});print(json.dumps(r['target_snapshot']['bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[bits] * 8 for bits in (0x3F80, 0xBF80, 0x3F80)]])


if __name__ == "__main__":
    unittest.main()
