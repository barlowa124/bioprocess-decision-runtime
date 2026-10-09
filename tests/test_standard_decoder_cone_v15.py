import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v12 as v12
from bioprocess_runtime import standard_decoder_cone_v13 as v13
from bioprocess_runtime import standard_decoder_cone_v14 as v14
from bioprocess_runtime import standard_decoder_cone_v15 as v15
from bioprocess_runtime import standard_decoder_selection as selection
from bioprocess_runtime import standard_decoder_softcap as softcap
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v12 import _multi_layer_fixture
from tests.test_standard_decoder_cone_v13 import _output_fixture
from tests.test_standard_decoder_execution import _rehash


HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"


def _softcap_fixture(cap=8.0, tied=False, head_bias=False, saturated=False):
    _, bank = _multi_layer_fixture(layers=2)
    bank[FINAL_WEIGHT] = make_bfloat16_snapshot([0x3F80] * 8, [8])
    if tied:
        del bank[HEAD_WEIGHT]
    else:
        if saturated:
            rows = ([[0x4170] + [0] * 7, [0x4180] + [0] * 7]
                    + [[0] * 8] * 14)
        else:
            values = (0x3F80, 0x4000, 0xBF80, 0)
            rows = [[values[index % 4]] + [0] * 7
                    for index in range(16)]
        bank[HEAD_WEIGHT] = make_bfloat16_snapshot(rows, [16, 8])
        if head_bias:
            bank["lm_head.bias"] = make_bfloat16_snapshot(
                [0x3F80] * 16, [16])
    config = dict(QWEN_CONFIG, num_hidden_layers=2,
                  torch_dtype="bfloat16", rms_norm_eps=1.0,
                  tie_word_embeddings=tied,
                  final_logit_softcapping=cap)
    fields = ("shape", "dtype", "numel", "sha256")
    frequency_name = "model.rotary_emb.inv_freq"
    parameters = [{"name": name,
                   **{key: value[key] for key in fields}}
                  for name, value in bank.items()
                  if name != frequency_name]
    frequency = bank[frequency_name]
    program = compile_gemma_ir(_manifest(
        config=config, parameters=parameters,
        buffers=[{"name": frequency_name,
                  **{key: frequency[key] for key in fields}}]))
    return program, bank


class StandardDecoderConeV15Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _softcap_fixture()
        self.tokens = [[0]]

    def _case(self, target="selected_token_id", bindings=None):
        profile = v15.make_connected_profile(
            self.program, target, bindings or {"B": 1, "S": 1})
        return profile, {name: self.bank[name]
                         for name in profile["parameter_commitments"]}

    def test_both_targets_fixed_capped_bits_and_budgets(self):
        for target, elements, identifiers in (
                ("logits.final", 426, 58),
                ("selected_token_id", 427, 59)):
            profile, parameters = self._case(target)
            report = v15.execute_connected(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
            self.assertEqual(
                len(profile["required_instruction_ids"]), identifiers)
            self.assertEqual(profile["tensor_output_elements"], elements)
            self.assertEqual(profile["matrix_scalar_products"], 1120)
            self.assertEqual(
                report["softcap_output_snapshot"]["bits"],
                [[[(0x3F7F, 0x3FFB, 0xBF7F, 0)[index % 4]
                   for index in range(16)]]])
            self.assertEqual(
                profile["required_instruction_ids"],
                profile["canonical_required_instruction_ids"])
            self.assertTrue(v15.verify_connected(
                self.program, profile, self.tokens, parameters,
                report)["valid"])
        self.assertEqual(report["target_snapshot"]["dtype"], "torch.int64")
        self.assertEqual(report["target_snapshot"]["shape"], [1])
        self.assertEqual(report["selected_token_ids"], [1])
        self.assertEqual(profile["softcap_values"], 16)
        self.assertEqual(profile["softcap_taylor_term_budget"],
                         16 * softcap.MAX_TAYLOR_TERMS)
        self.assertEqual(profile["selection_comparisons"], 15)
        self.assertEqual(profile["cap_f32_bits"], 0x41000000)

    def test_batched_tied_and_biased_selection(self):
        for fixture_args, expected in (({}, [1, 2]),
                                       ({"tied": True}, [0, 1]),
                                       ({"head_bias": True}, [1, 2])):
            program, bank = _softcap_fixture(**fixture_args)
            profile = v15.make_connected_profile(
                program, "selected_token_id", {"B": 2, "S": 1})
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            report = v15.execute_connected(
                program, profile, [[0], [1]], parameters)
            self.assertEqual(report["selected_token_ids"], expected)
            self.assertEqual(report["target_snapshot"]["shape"], [2])
            self.assertTrue(v15.verify_connected(
                program, profile, [[0], [1]], parameters,
                report)["valid"])

    def test_prefix_once_and_suffix_trace_chain(self):
        profile, parameters = self._case()
        raw_bits = [(0x3F80, 0x4000, 0xBF80, 0)[index % 4]
                    for index in range(16)]
        with mock.patch.object(
                v15.v13, "execute_connected",
                wraps=v13.execute_connected) as prefix, \
                mock.patch.object(
                    v15.softcap, "softcap_candidate",
                    wraps=softcap.softcap_candidate) as cap_run, \
                mock.patch.object(
                    v15.selection, "argmax_candidate",
                    wraps=selection.argmax_candidate) as select:
            report = v15.execute_connected(
                self.program, profile, self.tokens, parameters)
        prefix.assert_called_once()
        cap_run.assert_called_once()
        select.assert_called_once()
        self.assertEqual(cap_run.call_args.args[0], [raw_bits])
        self.assertEqual(cap_run.call_args.args[1],
                         profile["cap_f32_bits"])
        self.assertEqual(select.call_args.args[0],
                         report["softcap_output_snapshot"]["bits"])
        prior = report["prefix_execution"]
        self.assertEqual(report["trace"][:len(prior["trace"])],
                         prior["trace"])
        cap_record = report["trace"][len(prior["trace"])]
        self.assertEqual(cap_record["previous_trace_sha256"],
                         prior["trace_final_sha256"])
        self.assertEqual(cap_record["inputs"]["logits.last"]["sha256"],
                         prior["target_snapshot"]["sha256"])
        self.assertEqual(
            cap_record["outputs"]["logits.final"]["sha256"],
            report["softcap_output_snapshot"]["sha256"])
        self.assertEqual(
            cap_record["candidate_result_sha256"],
            report["operation_reports"][
                cap_record["instruction_id"]]["result_sha256"])
        select_record = report["trace"][-1]
        self.assertEqual(select_record["previous_trace_sha256"],
                         cap_record["trace_sha256"])
        self.assertEqual(
            select_record["inputs"]["logits.final"]["sha256"],
            report["softcap_output_snapshot"]["sha256"])
        self.assertEqual(
            select_record["outputs"]["selected_token_id"]["dtype"],
            "torch.int64")
        for previous, current in zip(report["trace"],
                                     report["trace"][1:]):
            self.assertEqual(current["previous_trace_sha256"],
                             previous["trace_sha256"])
        self.assertEqual(
            [record["instruction_id"] for record in report["trace"]],
            profile["required_instruction_ids"])
        self.assertEqual(len(report["trace"]),
                         len(set(profile["required_instruction_ids"])))

        profile, parameters = self._case("logits.final")
        with mock.patch.object(v15.selection, "argmax_candidate",
                               ) as select:
            capped = v15.execute_connected(
                self.program, profile, self.tokens, parameters)
        select.assert_not_called()
        self.assertNotIn("selected_token_ids", capped)
        self.assertFalse(capped["token_selection_generated_in_this_run"])
        self.assertEqual(capped["target_snapshot"],
                         capped["softcap_output_snapshot"])
        self.assertEqual(capped["target_snapshot"]["shape"], [1, 1, 16])
        self.assertEqual(
            capped["trace"][-1]["outputs"]["logits.final"]["sha256"],
            capped["softcap_output_snapshot"]["sha256"])

    def test_all_final_weights_and_cached_states_rejected_before_prefix(self):
        for biased in (False, True):
            program, bank = _softcap_fixture(head_bias=biased)
            profile = v15.make_connected_profile(
                program, "selected_token_id", {"B": 1, "S": 1})
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            cases = []
            for name in (FINAL_WEIGHT, HEAD_WEIGHT) + (
                    ("lm_head.bias",) if biased else ()):
                original = parameters[name]
                values = (
                    [[bits ^ 1 for bits in row]
                     for row in original["bits"]]
                    if len(original["shape"]) == 2
                    else [bits ^ 1 for bits in original["bits"]])
                wrong = copy.deepcopy(parameters)
                wrong[name] = make_bfloat16_snapshot(
                    values, original["shape"])
                cases.append(wrong)
                dtype = copy.deepcopy(parameters)
                dtype[name]["dtype"] = "torch.float32"
                cases.append(dtype)
            cases.append({name: value for name, value in parameters.items()
                          if name != FINAL_WEIGHT})
            for cached in ("hidden.2", "hidden.final", "hidden.last",
                           "logits.last", "logits.final",
                           "selected_token_id"):
                cases.append({**parameters, cached: {}})
            for case in cases:
                with mock.patch.object(
                        v15.v13, "execute_connected") as prefix:
                    with self.assertRaises(ValueError):
                        v15.execute_connected(
                            program, profile, self.tokens, case)
                    prefix.assert_not_called()

    def test_malformed_softcap_and_selection_nodes_rejected(self):
        for field, value in (("inputs", ["hidden.last"]),
                             ("parameter_refs", [HEAD_WEIGHT]),
                             ("layer", 0),
                             ("attributes",
                              {"cap": 8.0, "extra": 1})):
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"]
                        if item["opcode"] == "SOFTCAP")
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v15.make_connected_profile(
                    changed, "selected_token_id", {"B": 1, "S": 1})
        for field, value in (("inputs", ["logits.last"]),
                             ("attributes", {"axis": 0}),
                             ("parameter_refs", [HEAD_WEIGHT]),
                             ("layer", 0)):
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"]
                        if item["opcode"] == "ARGMAX")
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v15.make_connected_profile(
                    changed, "selected_token_id", {"B": 1, "S": 1})
        for tensor, field, value in (
                ("logits.final", "dtype", "torch.float32"),
                ("logits.final", "shape", ["B", 1, 15]),
                ("logits.last", "dtype", "torch.float32"),
                ("selected_token_id", "dtype", "torch.bfloat16"),
                ("selected_token_id", "shape", ["B", 1])):
            changed = copy.deepcopy(self.program)
            changed["tensors"][tensor][field] = value
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v15.make_connected_profile(
                    changed, "selected_token_id", {"B": 1, "S": 1})

    def test_bindings_validated_before_arithmetic(self):
        for bindings in (None, {}, {"B": 1}, {"B": 1, "S": 1, "X": 1},
                         {"B": True, "S": 1}, {"B": 1.0, "S": 1},
                         {"B": 0, "S": 1}, {"B": 1, "S": 0}):
            for target in ("logits.final", "selected_token_id"):
                with self.assertRaises(ValueError):
                    v15.make_connected_profile(
                        self.program, target, bindings)

    def test_canonical_instruction_order_required(self):
        genuine = v13.make_connected_profile(
            self.program, "logits.last", {"B": 1, "S": 1})
        swapped = copy.deepcopy(genuine)
        identifiers = swapped["required_instruction_ids"]
        identifiers[0], identifiers[1] = identifiers[1], identifiers[0]
        _rehash(swapped, "profile_sha256")
        with mock.patch.object(
                v15.v13, "make_connected_profile",
                return_value=swapped):
            for target in ("logits.final", "selected_token_id"):
                with self.assertRaises(ValueError):
                    v15.make_connected_profile(
                        self.program, target, {"B": 1, "S": 1})

    def test_float_axis_rejects_selected_but_not_capped(self):
        changed = copy.deepcopy(self.program)
        node = next(item for item in changed["instructions"]
                    if item["opcode"] == "ARGMAX")
        node["attributes"] = {"axis": -1.0}
        _rehash(node, "instruction_sha256")
        _rehash(changed, "program_sha256")
        with self.assertRaises(ValueError):
            v15.make_connected_profile(
                changed, "selected_token_id", {"B": 1, "S": 1})
        profile = v15.make_connected_profile(
            changed, "logits.final", {"B": 1, "S": 1})
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        with mock.patch.object(v15.selection, "argmax_candidate",
                               ) as select:
            report = v15.execute_connected(
                changed, profile, self.tokens, parameters)
        select.assert_not_called()
        self.assertEqual(report["target_snapshot"]["shape"],
                         [1, 1, 16])

    def test_s3_last_row_both_targets(self):
        tokens = [[0, 1, 2], [2, 1, 0]]
        for target in ("logits.final", "selected_token_id"):
            profile = v15.make_connected_profile(
                self.program, target, {"B": 2, "S": 3})
            parameters = {name: self.bank[name]
                          for name in profile["parameter_commitments"]}
            with mock.patch.object(
                    v15.v13, "execute_connected",
                    wraps=v13.execute_connected) as prefix:
                report = v15.execute_connected(
                    self.program, profile, tokens, parameters)
            prefix.assert_called_once()
            capped = report["softcap_output_snapshot"]
            self.assertEqual(capped["shape"], [2, 1, 16])
            raw_rows = [batch[0] for batch in
                        report["prefix_execution"]
                        ["target_snapshot"]["bits"]]
            expected = softcap.softcap_candidate(
                raw_rows, profile["cap_f32_bits"])
            self.assertEqual(capped["bits"],
                             [[row] for row in expected["output_bits"]])
            if target == "selected_token_id":
                selected = selection.argmax_candidate(capped["bits"])
                self.assertEqual(report["selected_token_ids"],
                                 selected["selected_token_ids"])
                self.assertEqual(report["target_snapshot"],
                                 selected["output_snapshot"])

    def test_cap_scalar_domain_rejected(self):
        for cap in (True, 0, -8.0, 1e-50, 1e100, 0.1):
            program, _ = _softcap_fixture(cap=cap)
            for target in ("logits.final", "selected_token_id"):
                with self.assertRaises(ValueError):
                    v15.make_connected_profile(
                        program, target, {"B": 1, "S": 1})
        for cap in (1, 3, 8.0, 30):
            program, _ = _softcap_fixture(cap=cap)
            for target in ("logits.final", "selected_token_id"):
                profile = v15.make_connected_profile(
                    program, target, {"B": 1, "S": 1})
                self.assertIsInstance(profile["cap_f32_bits"], int)
        for cap in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                v15._cap_bits(cap)

    def test_uncapped_program_and_prior_versions_unchanged(self):
        program, _ = _output_fixture()
        for target in ("logits.final", "selected_token_id"):
            with self.assertRaises(ValueError):
                v15.make_connected_profile(
                    program, target, {"B": 1, "S": 1})
        with self.assertRaises(ValueError):
            v14.make_connected_profile(
                self.program, "selected_token_id", {"B": 1, "S": 1})
        profile = v13.make_connected_profile(
            self.program, "logits.last", {"B": 1, "S": 1})
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        report = v13.execute_connected(
            self.program, profile, self.tokens, parameters)
        self.assertTrue(report["raw_last_logits_generated_in_this_run"])

    def test_aggregate_and_candidate_budgets_rejected(self):
        prefix = v13.make_connected_profile(
            self.program, "logits.last", {"B": 1, "S": 1})
        for field, limit in (
                ("MAX_INSTRUCTIONS",
                 len(prefix["required_instruction_ids"])),
                ("MAX_OUTPUT_ELEMENTS",
                 prefix["tensor_output_elements"])):
            with mock.patch.object(v12, field, limit):
                with self.assertRaises(ValueError):
                    self._case()
        with mock.patch.object(softcap, "MAX_ELEMENTS", 1):
            with self.assertRaises(ValueError):
                self._case()

    def test_normalized_domain_failure_after_prefix(self):
        program, bank = _softcap_fixture(cap=2 ** -10, saturated=True)
        profile = v15.make_connected_profile(
            program, "selected_token_id", {"B": 1, "S": 1})
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        with mock.patch.object(
                v15.v13, "execute_connected",
                wraps=v13.execute_connected) as prefix, \
                mock.patch.object(v15.selection, "argmax_candidate",
                                  ) as select:
            with self.assertRaises(ValueError):
                v15.execute_connected(
                    program, profile, self.tokens, parameters)
            prefix.assert_called_once()
            select.assert_not_called()

    def test_saturation_tie_selects_lowest_index_without_bypass(self):
        program, bank = _softcap_fixture(cap=1, saturated=True)
        profile = v15.make_connected_profile(
            program, "selected_token_id", {"B": 1, "S": 1})
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        report = v15.execute_connected(
            program, profile, self.tokens, parameters)
        self.assertEqual(
            report["prefix_execution"]["target_snapshot"]["bits"][0][0][:2],
            [0x4170, 0x4180])
        self.assertEqual(
            report["softcap_output_snapshot"]["bits"][0][0][:2],
            [0x3F80, 0x3F80])
        self.assertEqual(report["selected_token_ids"], [0])
        self.assertEqual(
            report["trace"][-1]["inputs"]["logits.final"]["sha256"],
            report["softcap_output_snapshot"]["sha256"])
        self.assertTrue(v15.verify_connected(
            program, profile, self.tokens, parameters, report)["valid"])

    def test_rehashed_profile_tampering_rejected_before_prefix(self):
        profile, parameters = self._case()
        tampered_cases = []
        for field, value in (("cap_f32_bits", 0x40000000),):
            tampered = copy.deepcopy(profile)
            tampered[field] = value
            _rehash(tampered, "profile_sha256")
            tampered_cases.append(tampered)
        tampered = copy.deepcopy(profile)
        tampered["softcap_profile"]["profile_id"] = "other"
        _rehash(tampered, "profile_sha256")
        tampered_cases.append(tampered)
        tampered = copy.deepcopy(profile)
        tampered["source_sha256"]["x.py"] = "1" * 64
        _rehash(tampered, "profile_sha256")
        tampered_cases.append(tampered)
        tampered = copy.deepcopy(profile)
        tampered["limits"]["max_instructions"] = 1
        _rehash(tampered, "profile_sha256")
        tampered_cases.append(tampered)
        for tampered in tampered_cases:
            with mock.patch.object(
                    v15.v13, "execute_connected") as prefix:
                with self.assertRaises(ValueError):
                    v15.execute_connected(
                        self.program, tampered, self.tokens, parameters)
                prefix.assert_not_called()

    def test_replay_tampering_nonmutation_drift_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy(
            (self.program, profile, self.tokens, parameters))
        report = v15.execute_connected(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(before,
                         (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v15.execute_connected(
            self.program, profile, self.tokens, parameters))
        for field in ("raw_logits_reused_from_same_fresh_prefix",
                      "capped_logits_generated_in_this_run",
                      "token_selection_generated_in_this_run",
                      "full_softcap_qualified",
                      "full_selection_qualified",
                      "global_exactness_activation_allowed"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v15.verify_connected(
                self.program, profile, self.tokens, parameters,
                changed)["valid"])
        changed = copy.deepcopy(report)
        changed["softcap_output_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v15.verify_connected(
            self.program, profile, self.tokens, parameters,
            changed)["valid"])
        changed = copy.deepcopy(report)
        changed["selected_token_ids"] = [0]
        _rehash(changed, "execution_sha256")
        self.assertFalse(v15.verify_connected(
            self.program, profile, self.tokens, parameters,
            changed)["valid"])
        changed = copy.deepcopy(report)
        changed["trace"][-1]["previous_trace_sha256"] = "0" * 64
        _rehash(changed, "execution_sha256")
        self.assertFalse(v15.verify_connected(
            self.program, profile, self.tokens, parameters,
            changed)["valid"])
        for field in ("primitive_semantics_qualified",
                      "full_softcap_qualified", "full_selection_qualified",
                      "full_model_qualified",
                      "deployed_backend_correspondence_established",
                      "global_exactness_activation_allowed",
                      "native_comparison_performed",
                      "framework_arithmetic_fallback_used",
                      "boundary_activation_inputs_used",
                      "stored_intermediate_predictions_used"):
            self.assertIs(report[field], False)
        with mock.patch.object(v15, "_SOURCE_SHA256", "0" * 64), \
                mock.patch.object(
                    v15.v13, "execute_connected") as prefix:
            with self.assertRaises(ValueError):
                v15.execute_connected(
                    self.program, profile, self.tokens, parameters)
            prefix.assert_not_called()
        real = v15._sources()
        altered = dict(real)
        altered["standard_decoder_cone_v15.py"] = "1" * 64
        with mock.patch.object(v15, "_sources",
                               side_effect=[real, altered]), \
                mock.patch.object(
                    v15.selection, "argmax_candidate",
                    wraps=selection.argmax_candidate) as select:
            with self.assertRaises(ValueError):
                v15.execute_connected(
                    self.program, profile, self.tokens, parameters)
            select.assert_called_once()

    def test_without_framework_arithmetic(self):
        code = (
            "import sys,json;sys.modules['torch']=None;"
            "sys.modules['numpy']=None;"
            "from bioprocess_runtime import standard_decoder_cone_v15"
            " as v15;"
            "from tests.test_standard_decoder_cone_v15 import"
            " _softcap_fixture;"
            "p,b=_softcap_fixture();"
            "f=v15.make_connected_profile(p,'selected_token_id',"
            "{'B':1,'S':1});"
            "r=v15.execute_connected(p,f,[[0]],"
            "{n:b[n] for n in f['parameter_commitments']});"
            "print(json.dumps(r['selected_token_ids']))")
        run = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [1])


if __name__ == "__main__":
    unittest.main()
