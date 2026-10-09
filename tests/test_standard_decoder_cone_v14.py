import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v13 as v13
from bioprocess_runtime import standard_decoder_cone_v14 as v14
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v13 import _output_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "selected_token_id"


def _selection_fixture(tied=False, head_bias=False, all_equal=False):
    program, bank = _output_fixture(tied=tied, head_bias=head_bias)
    if not all_equal:
        return program, bank
    bank["lm_head.weight"] = make_bfloat16_snapshot([[0] * 8 for _ in range(16)], [16, 8])
    fields = ("shape", "dtype", "numel", "sha256")
    frequency_name = "model.rotary_emb.inv_freq"
    parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in bank.items() if name != frequency_name]
    frequency = bank[frequency_name]
    program = compile_gemma_ir(_manifest(config=dict(QWEN_CONFIG, num_hidden_layers=2, torch_dtype="bfloat16", rms_norm_eps=1.0),
        parameters=parameters, buffers=[{"name": frequency_name, **{key: frequency[key] for key in fields}}]))
    return program, bank


class StandardDecoderConeV14Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0]]

    def _case(self, bindings=None):
        profile = v14.make_connected_profile(self.program, TARGET, bindings or {"B": 1, "S": 1})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fresh_token_selection_and_inherited_budgets(self):
        profile, parameters = self._case()
        report = v14.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        self.assertEqual(report["selected_token_ids"], [1])
        self.assertEqual(report["target_snapshot"]["bits"], [1])
        self.assertEqual(report["target_snapshot"]["dtype"], "torch.int64")
        self.assertEqual(report["target_snapshot"]["shape"], [1])
        self.assertEqual(profile["selection_comparisons"], 15)
        self.assertEqual(report["candidate_result"]["comparison_count"], 15)
        self.assertEqual(profile["matrix_scalar_products"], 1120)
        self.assertEqual(profile["tensor_output_elements"], 411)
        self.assertEqual(len(profile["required_instruction_ids"]), 58)
        self.assertTrue(v14.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_numeric_batch_choices_ties_and_tied_or_biased_heads(self):
        for options, expected in (({}, [1, 2]), ({"tied": True}, [0, 1]), ({"head_bias": True}, [1, 2]), ({"all_equal": True}, [0, 0])):
            self.program, self.bank = _selection_fixture(**options)
            profile, parameters = self._case({"B": 2, "S": 1})
            report = v14.execute_connected(self.program, profile, [[0], [1]], parameters)
            self.assertEqual(report["selected_token_ids"], expected)
            self.assertEqual(report["target_snapshot"]["shape"], [2])

    def test_prefix_once_and_argmax_consumes_its_fresh_logits(self):
        profile, parameters = self._case()
        with mock.patch.object(v14.v13, "execute_connected", wraps=v13.execute_connected) as prefix:
            report = v14.execute_connected(self.program, profile, self.tokens, parameters)
        prefix.assert_called_once()
        prior = report["prefix_execution"]
        record = report["trace"][-1]
        self.assertEqual(record["inputs"]["logits.last"]["sha256"], prior["target_snapshot"]["sha256"])
        self.assertEqual(record["previous_trace_sha256"], prior["trace_final_sha256"])
        self.assertEqual(report["trace"][:-1], prior["trace"])
        self.assertEqual([row["instruction_id"] for row in report["trace"]], profile["required_instruction_ids"])
        self.assertEqual(len(report["trace"]), len(set(profile["required_instruction_ids"])))
        self.assertEqual(report["trace_final_sha256"], record["trace_sha256"])
        self.assertTrue(report["raw_logits_reused_from_same_fresh_prefix"])

    def test_all_model_weights_and_external_states_checked_before_prefix(self):
        profile, parameters = self._case()
        cases = []
        for name in ("model.norm.weight", "lm_head.weight"):
            wrong = copy.deepcopy(parameters)
            original = parameters[name]
            bits = ([[value ^ 1 for value in row] for row in original["bits"]] if len(original["shape"]) == 2 else [value ^ 1 for value in original["bits"]])
            wrong[name] = make_bfloat16_snapshot(bits, original["shape"])
            cases.append(wrong)
        missing = {name: value for name, value in parameters.items() if name != "lm_head.weight"}
        cases.append(missing)
        for cached in ("logits.last", "logits.final", TARGET):
            cases.append({**parameters, cached: {}})
        for bank in cases:
            with mock.patch.object(v14.v13, "execute_connected") as prefix:
                with self.assertRaises(ValueError):
                    v14.execute_connected(self.program, profile, self.tokens, bank)
                prefix.assert_not_called()

    def test_final_softcap_is_rejected_before_any_prefix_execution(self):
        prior_profile, _ = self._case()
        self.program, self.bank = _output_fixture(softcap=True)
        parameters = {name: self.bank[name] for name in prior_profile["parameter_commitments"]}
        with mock.patch.object(v14.v13, "execute_connected") as prefix:
            with self.assertRaisesRegex(ValueError, "softcap"):
                v14.make_connected_profile(self.program, TARGET, {"B": 1, "S": 1})
            with self.assertRaisesRegex(ValueError, "softcap"):
                v14.execute_connected(self.program, prior_profile, self.tokens, parameters)
            prefix.assert_not_called()
        raw = v13.make_connected_profile(self.program, "logits.last", {"B": 1, "S": 1})
        parameters = {name: self.bank[name] for name in raw["parameter_commitments"]}
        self.assertTrue(v13.execute_connected(self.program, raw, self.tokens, parameters)["raw_last_logits_generated_in_this_run"])

    def test_rehashed_wrong_argmax_input_axis_and_output_dtype_reject(self):
        for field, value in (("inputs", ["hidden.last"]), ("attributes", {"axis": 0}), ("parameter_refs", ["lm_head.weight"])):
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"] if item["outputs"] == [TARGET])
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v14.make_connected_profile(changed, TARGET, {"B": 1, "S": 1})
        changed = copy.deepcopy(self.program)
        changed["tensors"][TARGET]["dtype"] = "torch.bfloat16"
        _rehash(changed, "program_sha256")
        with self.assertRaises(ValueError):
            v14.make_connected_profile(changed, TARGET, {"B": 1, "S": 1})
        for target in ("logits.last", "logits.final", "hidden.final"):
            with self.assertRaises(ValueError):
                v14.make_connected_profile(self.program, target, {"B": 1, "S": 1})

    def test_selection_included_in_inherited_aggregate_limits(self):
        prefix = v13.make_connected_profile(self.program, "logits.last", {"B": 1, "S": 1})
        for field, limit in (("MAX_INSTRUCTIONS", len(prefix["required_instruction_ids"])), ("MAX_OUTPUT_ELEMENTS", prefix["tensor_output_elements"])):
            with mock.patch.object(v13.v12, field, limit):
                with self.assertRaises(ValueError):
                    self._case()
        with mock.patch.object(v14.selection, "MAX_LOGIT_VALUES", 1):
            with self.assertRaises(ValueError):
                self._case()

    def test_replay_tampering_nonmutation_source_drift_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v14.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v14.execute_connected(self.program, profile, self.tokens, parameters))
        changed_profile = copy.deepcopy(profile)
        changed_profile["candidate_profile"]["tie_rule"] = "highest_index"
        _rehash(changed_profile, "profile_sha256")
        with self.assertRaises(ValueError):
            v14.execute_connected(self.program, changed_profile, self.tokens, parameters)
        for field in ("token_selection_generated_in_this_run", "raw_logits_reused_from_same_fresh_prefix", "full_selection_qualified", "global_exactness_activation_allowed"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v14.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["selected_token_ids"][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v14.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_selection_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)
        with mock.patch.object(v14, "_SOURCE_SHA256", "0" * 64), mock.patch.object(v14.v13, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v14.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_not_called()

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime import standard_decoder_cone_v14 as v14;from tests.test_standard_decoder_cone_v14 import _selection_fixture;p,b=_selection_fixture();f=v14.make_connected_profile(p,'selected_token_id',{'B':1,'S':1});r=v14.execute_connected(p,f,[[0]],{n:b[n] for n in f['parameter_commitments']});print(json.dumps(r['selected_token_ids']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [1])


if __name__ == "__main__":
    unittest.main()
