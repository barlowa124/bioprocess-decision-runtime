import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v12 as v12
from bioprocess_runtime import standard_decoder_cone_v13 as v13
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v12 import _multi_layer_fixture
from tests.test_standard_decoder_execution import _rehash


HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"


def _output_fixture(layers=2, tied=False, head_bias=False, softcap=False, final_first_weight=0x3F80):
    _, bank = _multi_layer_fixture(layers=layers)
    bank[FINAL_WEIGHT] = make_bfloat16_snapshot([final_first_weight] + [0x3F80] * 7, [8])
    if tied:
        del bank[HEAD_WEIGHT]
    else:
        values = (0x3F80, 0x4000, 0xBF80, 0)
        bank[HEAD_WEIGHT] = make_bfloat16_snapshot([[values[index % 4]] + [0] * 7 for index in range(16)], [16, 8])
        if head_bias:
            bank["lm_head.bias"] = make_bfloat16_snapshot([0x3F80] * 16, [16])
    config = dict(QWEN_CONFIG, num_hidden_layers=layers, torch_dtype="bfloat16", rms_norm_eps=1.0, tie_word_embeddings=tied)
    if softcap:
        config["final_logit_softcapping"] = 8.0
    fields = ("shape", "dtype", "numel", "sha256")
    frequency_name = "model.rotary_emb.inv_freq"
    parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in bank.items() if name != frequency_name]
    frequency = bank[frequency_name]
    program = compile_gemma_ir(_manifest(config=config, parameters=parameters,
        buffers=[{"name": frequency_name, **{key: frequency[key] for key in fields}}]))
    return program, bank


class StandardDecoderConeV13Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _output_fixture()
        self.tokens = [[0]]

    def _case(self, target="logits.last", bindings=None):
        profile = v13.make_connected_profile(self.program, target, bindings or {"B": 1, "S": 1})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_all_output_targets_and_fixed_bit_logits(self):
        for target in ("hidden.final", "hidden.last", "logits.last"):
            profile, parameters = self._case(target)
            report = v13.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            expected = [[[(0x3F80, 0x4000, 0xBF80, 0)[index % 4] for index in range(16)]]] if target == "logits.last" else [[[0x3F80] * 8]]
            self.assertEqual(report["target_snapshot"]["bits"], expected)
            self.assertEqual(report["raw_last_logits_generated_in_this_run"], target == "logits.last")
            self.assertTrue(report["all_model_layers_executed"])
            self.assertTrue(v13.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
            self.assertEqual(HEAD_WEIGHT in parameters, target == "logits.last")
        self.assertEqual(profile["matrix_scalar_products"], 1120)
        self.assertEqual(profile["tensor_output_elements"], 410)
        self.assertEqual(len(profile["required_instruction_ids"]), 57)

    def test_final_normalization_uses_distinct_model_weight_vector(self):
        self.program, self.bank = _output_fixture(final_first_weight=0x4000)
        profile, parameters = self._case()
        report = v13.execute_connected(self.program, profile, self.tokens, parameters)
        norm_id = profile["suffix_instructions"][0]["id"]
        normalized = report["operation_reports"][norm_id]["output_snapshots"]["hidden.final"]
        self.assertEqual(normalized["bits"], [[[0x4000] + [0x3F80] * 7]])
        self.assertEqual(report["target_snapshot"]["bits"], [[[(0x4000, 0x4080, 0xC000, 0)[index % 4] for index in range(16)]]])
        self.assertEqual(report["trace"][-3]["parameters"][FINAL_WEIGHT]["sha256"], parameters[FINAL_WEIGHT]["sha256"])

    def test_last_token_bit_copy_preserves_coordinate_and_special_finite_bits(self):
        bits = [[[0x3F80, 0, 0], [0x8000, 1, 0x7F7F]], [[0, 0, 0], [0x3F80, 0xBF80, 0x8001]]]
        snapshot = make_bfloat16_snapshot(bits, [2, 2, 3])
        before = copy.deepcopy(snapshot)
        result = v13._slice_last_snapshot(snapshot, [2, 2, 3])
        self.assertEqual(result["bits"], [[bits[0][1]], [bits[1][1]]])
        self.assertEqual(result["shape"], [2, 1, 3])
        self.assertEqual(snapshot, before)
        with self.assertRaises(ValueError):
            v13._slice_last_snapshot(snapshot, [2, 3])
        altered = copy.deepcopy(snapshot)
        altered["dtype"] = "torch.float32"
        with self.assertRaises(ValueError):
            v13._slice_last_snapshot(altered, [2, 2, 3])

    def test_complete_layer_prefix_once_and_final_trace_chained(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 3})
        tokens = [[0, 1, 2]]
        with mock.patch.object(v13.v12, "execute_connected", wraps=v12.execute_connected) as prefix:
            report = v13.execute_connected(self.program, profile, tokens, parameters)
        prefix.assert_called_once()
        prior = report["prefix_execution"]
        self.assertEqual(prior["layers_executed"], [0, 1])
        self.assertEqual(report["trace"][:len(prior["trace"])], prior["trace"])
        first = report["trace"][len(prior["trace"])]
        self.assertEqual(first["inputs"]["hidden.2"]["sha256"], prior["target_snapshot"]["sha256"])
        self.assertEqual(first["previous_trace_sha256"], prior["trace_final_sha256"])
        for previous, current in zip(report["trace"], report["trace"][1:]):
            self.assertEqual(current["previous_trace_sha256"], previous["trace_sha256"])
        self.assertEqual([record["instruction_id"] for record in report["trace"]], profile["required_instruction_ids"])
        self.assertEqual(len(report["trace"]), len(set(profile["required_instruction_ids"])))
        sliced = report["operation_reports"][profile["suffix_instructions"][1]["id"]]["output_snapshots"]["hidden.last"]
        normalized = report["operation_reports"][profile["suffix_instructions"][0]["id"]]["output_snapshots"]["hidden.final"]
        self.assertEqual(sliced["bits"], [[normalized["bits"][0][-1]]])
        self.assertEqual(report["trace"][-1]["inputs"]["hidden.last"]["sha256"], sliced["sha256"])

    def test_batched_signed_logits_and_bias_stage(self):
        for biased in (False, True):
            self.program, self.bank = _output_fixture(head_bias=biased)
            profile, parameters = self._case(bindings={"B": 2, "S": 1})
            report = v13.execute_connected(self.program, profile, [[0], [1]], parameters)
            rows = ((0x4000, 0x4040, 0, 0x3F80), (0, 0xBF80, 0x4000, 0x3F80)) if biased else ((0x3F80, 0x4000, 0xBF80, 0), (0xBF80, 0xC000, 0x3F80, 0))
            self.assertEqual(report["target_snapshot"]["bits"], [[[row[index % 4] for index in range(16)]] for row in rows])
            self.assertEqual(report["target_snapshot"]["shape"], [2, 1, 16])
            self.assertEqual(profile["suffix_instructions"][-1]["opcode"], "LINEAR_BIAS" if biased else "LINEAR")

    def test_tied_head_reuses_single_embedding_commitment(self):
        self.program, self.bank = _output_fixture(tied=True)
        profile, parameters = self._case()
        self.assertNotIn(HEAD_WEIGHT, parameters)
        self.assertEqual(profile["head_weight_name"], "model.embed_tokens.weight")
        self.assertTrue(profile["head_uses_embedding_commitment"])
        report = v13.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["bits"], [[[0x4100, 0xC100, 0] + [0x4100] * 13]])
        self.assertEqual(report["trace"][-1]["parameters"]["model.embed_tokens.weight"]["sha256"], report["parameter_descriptors"]["model.embed_tokens.weight"]["sha256"])

    def test_all_final_weights_and_cached_states_rejected_before_prefix(self):
        for biased in (False, True):
            self.program, self.bank = _output_fixture(head_bias=biased)
            profile, parameters = self._case()
            cases = []
            for name in (FINAL_WEIGHT, HEAD_WEIGHT) + (("lm_head.bias",) if biased else ()):
                original = parameters[name]
                values = ([[bits ^ 1 for bits in row] for row in original["bits"]] if len(original["shape"]) == 2 else [bits ^ 1 for bits in original["bits"]])
                wrong = copy.deepcopy(parameters)
                wrong[name] = make_bfloat16_snapshot(values, original["shape"])
                cases.append(wrong)
                dtype = copy.deepcopy(parameters)
                dtype[name]["dtype"] = "torch.float32"
                cases.append(dtype)
            cases.append({name: value for name, value in parameters.items() if name != FINAL_WEIGHT})
            for cached in ("hidden.2", "hidden.final", "hidden.last", "logits.last"):
                cases.append({**parameters, cached: {}})
            for bank in cases:
                with mock.patch.object(v13.v12, "execute_connected") as prefix:
                    with self.assertRaises(ValueError):
                        v13.execute_connected(self.program, profile, self.tokens, bank)
                    prefix.assert_not_called()

    def test_rehashed_wrong_final_norm_slice_and_head_roles_rejected(self):
        cases = [("hidden.final", "inputs", ["hidden.1"]),
                 ("hidden.final", "parameter_refs", ["model.layers.1.post_attention_layernorm.weight"]),
                 ("hidden.last", "inputs", ["hidden.2"]),
                 ("logits.last", "parameter_refs", ["model.embed_tokens.weight"])]
        for output, field, value in cases:
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"] if item["outputs"] == [output])
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v13.make_connected_profile(changed, "logits.last", {"B": 1, "S": 1})
        for target in ("hidden.2", "logits.final", "selected_token_id"):
            with self.assertRaises(ValueError):
                self._case(target)
        with self.assertRaises(ValueError):
            v12.make_connected_profile(self.program, "logits.last", {"B": 1, "S": 1})

    def test_raw_logits_are_not_final_softcap_or_token_selection(self):
        self.program, self.bank = _output_fixture(softcap=True)
        profile, parameters = self._case()
        report = v13.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertTrue(report["raw_last_logits_generated_in_this_run"])
        self.assertFalse(any(record["opcode"] in {"SOFTCAP", "ARGMAX"} for record in report["trace"]))
        for target in ("logits.final", "selected_token_id"):
            with self.assertRaises(ValueError):
                self._case(target)

    def test_final_suffix_included_in_aggregate_budgets(self):
        prefix = v12.make_connected_profile(self.program, "hidden.2", {"B": 1, "S": 1})
        for field, limit in (("MAX_INSTRUCTIONS", len(prefix["required_instruction_ids"])),
                             ("MAX_MATRIX_SCALAR_PRODUCTS", prefix["matrix_scalar_products"]),
                             ("MAX_OUTPUT_ELEMENTS", prefix["tensor_output_elements"])):
            with mock.patch.object(v12, field, limit):
                with self.assertRaises(ValueError):
                    self._case()

    def test_replay_tampering_nonmutation_source_drift_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v13.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v13.execute_connected(self.program, profile, self.tokens, parameters))
        altered = copy.deepcopy(profile)
        altered["slice_profile"]["selection_rule"] = "first_token"
        _rehash(altered, "profile_sha256")
        with self.assertRaises(ValueError):
            v13.execute_connected(self.program, altered, self.tokens, parameters)
        for field in ("all_model_layers_executed", "raw_last_logits_generated_in_this_run", "global_exactness_activation_allowed", "full_logits_qualified"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v13.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v13.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_layer_prefix_qualified", "full_logits_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)
        with mock.patch.object(v13, "_SOURCE_SHA256", "0" * 64), mock.patch.object(v13.v12, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v13.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_not_called()

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime import standard_decoder_cone_v13 as v13;from tests.test_standard_decoder_cone_v13 import _output_fixture;p,b=_output_fixture();f=v13.make_connected_profile(p,'logits.last',{'B':1,'S':1});r=v13.execute_connected(p,f,[[0]],{n:b[n] for n in f['parameter_commitments']});print(json.dumps(r['target_snapshot']['bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[(0x3F80, 0x4000, 0xBF80, 0)[index % 4] for index in range(16)]]])


if __name__ == "__main__":
    unittest.main()
