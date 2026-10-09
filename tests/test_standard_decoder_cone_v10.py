import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v9 as v9
from bioprocess_runtime import standard_decoder_cone_v10 as v10
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "layer.0.mlp.product"
GATE_WEIGHT = "model.layers.0.mlp.gate_proj.weight"
UP_WEIGHT = "model.layers.0.mlp.up_proj.weight"


def _mlp_fixture(biased=False, gate_weight=0x3F80):
    _, bank = _rotary_fixture()
    bank[GATE_WEIGHT] = make_bfloat16_snapshot([[gate_weight] + [0] * 7 for _ in range(12)], [12, 8])
    bank[UP_WEIGHT] = make_bfloat16_snapshot([[0x4000] + [0] * 7 for _ in range(12)], [12, 8])
    if biased:
        bank["model.layers.0.mlp.gate_proj.bias"] = make_bfloat16_snapshot([0] * 12, [12])
        bank["model.layers.0.mlp.up_proj.bias"] = make_bfloat16_snapshot([0x3F80] * 12, [12])
    frequency_name = "model.rotary_emb.inv_freq"
    fields = ("shape", "dtype", "numel", "sha256")
    parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in bank.items() if name != frequency_name]
    frequency = bank[frequency_name]
    program = compile_gemma_ir(_manifest(config=dict(QWEN_CONFIG, torch_dtype="bfloat16", rms_norm_eps=1.0),
        parameters=parameters, buffers=[{"name": frequency_name, **{key: frequency[key] for key in fields}}]))
    return program, bank


class StandardDecoderConeV10Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _mlp_fixture()
        self.tokens = [[0, 1, 2]]

    def _case(self, target=TARGET, bindings=None):
        profile = v10.make_connected_profile(self.program, target, bindings or {"B": 1, "S": 3})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_all_selected_targets_match_fixed_bit_cases(self):
        cases = {"layer.0.mlp.gate": (0x3F80, 0xBF80, 0x3F80), "layer.0.mlp.up": (0x4000, 0xC000, 0x4000),
                 "layer.0.mlp.activated_gate": (0x3F3B, 0xBE8A, 0x3F3B), TARGET: (0x3FBB, 0x3F0A, 0x3FBB)}
        for target, expected in cases.items():
            profile, parameters = self._case(target)
            report = v10.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 12 for bits in expected]], target)
            self.assertEqual(report["target_snapshot"]["shape"], [1, 3, 12])
            self.assertTrue(v10.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
            self.assertEqual(report["gated_product_generated_in_this_run"], target == TARGET)
            self.assertEqual(UP_WEIGHT in parameters, target in {"layer.0.mlp.up", TARGET})
            self.assertEqual(GATE_WEIGHT in parameters, target != "layer.0.mlp.up")

    def test_optional_biases_bound_and_added_before_activation_product(self):
        self.program, self.bank = _mlp_fixture(biased=True)
        profile, parameters = self._case()
        report = v10.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 12 for bits in (0x400C, 0x3E8A, 0x400C)]])
        self.assertEqual([node["opcode"] for node in profile["suffix_instructions"]], ["LINEAR_BIAS", "LINEAR_BIAS", "SILU", "MUL"])
        self.assertIn("model.layers.0.mlp.gate_proj.bias", parameters)
        self.assertIn("model.layers.0.mlp.up_proj.bias", parameters)

    def test_one_prefix_and_shared_normalization_with_trace_chaining(self):
        profile, parameters = self._case()
        with mock.patch.object(v10.v9, "execute_connected", wraps=v9.execute_connected) as prefix:
            report = v10.execute_connected(self.program, profile, self.tokens, parameters)
        prefix.assert_called_once()
        previous = report["prefix_execution"]
        self.assertEqual(report["trace"][:len(previous["trace"])], previous["trace"])
        normalized_hash = previous["target_snapshot"]["sha256"]
        suffix = report["trace"][len(previous["trace"]):]
        for record in suffix[:2]:
            self.assertEqual(record["inputs"]["layer.0.mlp.normalized"]["sha256"], normalized_hash)
        self.assertEqual(suffix[0]["previous_trace_sha256"], previous["trace_final_sha256"])
        for before, after in zip(report["trace"], report["trace"][1:]):
            self.assertEqual(after["previous_trace_sha256"], before["trace_sha256"])
        self.assertEqual([row["instruction_id"] for row in report["trace"]], profile["required_instruction_ids"])
        self.assertEqual(len(report["trace"]), len(set(profile["required_instruction_ids"])))
        self.assertTrue(report["normalization_reused_from_same_fresh_prefix"])

    def test_all_mlp_parameters_and_cached_states_preflight_before_prefix(self):
        profile, parameters = self._case()
        cases = []
        for name in (GATE_WEIGHT, UP_WEIGHT):
            changed = copy.deepcopy(parameters)
            changed[name] = make_bfloat16_snapshot([[0] * 8 for _ in range(12)], [12, 8])
            cases.append(changed)
        missing = copy.deepcopy(parameters)
        del missing[UP_WEIGHT]
        cases.append(missing)
        for activation in ("layer.0.mlp.normalized", "layer.0.mlp.gate", "layer.0.mlp.up", "layer.0.mlp.activated_gate", TARGET):
            cases.append({**parameters, activation: {}})
        for bank in cases:
            with mock.patch.object(v10.v9, "execute_connected") as prefix:
                with self.assertRaises(ValueError):
                    v10.execute_connected(self.program, profile, self.tokens, bank)
                prefix.assert_not_called()

    def test_silu_abstention_does_not_enable_product_or_block_projection_only(self):
        self.program, self.bank = _mlp_fixture(gate_weight=0x4200)
        gate, parameters = self._case("layer.0.mlp.gate")
        report = v10.execute_connected(self.program, gate, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"][0][0], [0x4200] * 12)
        for target in ("layer.0.mlp.activated_gate", TARGET):
            profile, parameters = self._case(target)
            with mock.patch.object(v10.product, "multiply_candidate") as multiply:
                with self.assertRaises(ValueError):
                    v10.execute_connected(self.program, profile, self.tokens, parameters)
                multiply.assert_not_called()

    def test_rehashed_wrong_projection_activation_and_product_roles_reject(self):
        cases = [("layer.0.mlp.gate", "parameter_refs", [UP_WEIGHT]),
                 ("layer.0.mlp.up", "inputs", ["layer.0.attention.normalized"]),
                 ("layer.0.mlp.activated_gate", "inputs", ["layer.0.mlp.up"]),
                 (TARGET, "inputs", ["layer.0.mlp.gate", "layer.0.mlp.up"]),
                 (TARGET, "attributes", {"output_dtype": "torch.float32"})]
        for output, field, value in cases:
            program = copy.deepcopy(self.program)
            node = next(item for item in program["instructions"] if item["outputs"] == [output])
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(program, "program_sha256")
            with self.assertRaises(ValueError):
                v10.make_connected_profile(program, TARGET, {"B": 1, "S": 3})
        for target in ("layer.0.mlp.down", "hidden.1", "hidden.final", "selected_token_id", "layer.1.mlp.product"):
            with self.assertRaises(ValueError):
                self._case(target)

    def test_silu_work_limits_checked_at_admission_without_restricting_gate_only(self):
        with self.assertRaises(ValueError):
            self._case(TARGET, {"B": 100, "S": 4})
        profile, _ = self._case("layer.0.mlp.gate", {"B": 100, "S": 4})
        self.assertEqual(profile["output_shape"], [100, 4, 12])

    def test_multibatch_and_older_boundary_preserved(self):
        profile, parameters = self._case(bindings={"B": 2, "S": 3})
        report = v10.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 12])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        with self.assertRaises(ValueError):
            v9.make_connected_profile(self.program, TARGET, {"B": 1, "S": 3})

    def test_profile_report_tampering_nonmutation_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v10.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v10.execute_connected(self.program, profile, self.tokens, parameters))
        changed_profile = copy.deepcopy(profile)
        changed_profile["required_instruction_ids"] = changed_profile["required_instruction_ids"][::-1]
        _rehash(changed_profile, "profile_sha256")
        with self.assertRaises(ValueError):
            v10.execute_connected(self.program, changed_profile, self.tokens, parameters)
        for field in ("normalization_reused_from_same_fresh_prefix", "gated_product_generated_in_this_run", "full_mlp_qualified", "global_exactness_activation_allowed"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v10.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v10.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_mlp_qualified", "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime import standard_decoder_cone_v10 as v10;from tests.test_standard_decoder_cone_v10 import _mlp_fixture;p,b=_mlp_fixture();f=v10.make_connected_profile(p,'layer.0.mlp.product',{'B':1,'S':3});r=v10.execute_connected(p,f,[[0,1,2]],{n:b[n] for n in f['parameter_commitments']});print(json.dumps(r['target_snapshot']['bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[bits] * 12 for bits in (0x3FBB, 0x3F0A, 0x3FBB)]])


if __name__ == "__main__":
    unittest.main()
