import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v14 as v14
from bioprocess_runtime import standard_decoder_generation as gen
from bioprocess_runtime import standard_decoder_generation_eos as eos
from bioprocess_runtime import (
    standard_decoder_generation_batch_eos as batch)
from bioprocess_runtime import standard_decoder_layout as layout
from bioprocess_runtime import standard_decoder_primitives as linear
from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from tests.test_standard_decoder_cone_v14 import _selection_fixture
from tests.test_standard_decoder_cone_v15 import _softcap_fixture
from tests.test_standard_decoder_execution import _rehash

HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"

RAW_ACTUAL = {"instruction_executions": 174,
              "matrix_scalar_products": 4416,
              "decoder_output_elements": 1653,
              "token_history_elements": 11,
              "generated_token_elements": 3,
              "total_output_elements": 1667,
              "selection_comparisons": 45,
              "softcap_taylor_term_budget": 0}
RAW_WORST = {"instruction_executions": 348,
             "matrix_scalar_products": 13184,
             "decoder_output_elements": 5054,
             "token_history_elements": 22,
             "generated_token_elements": 6,
             "total_output_elements": 5082,
             "selection_comparisons": 90,
             "softcap_taylor_term_budget": 0}
CAPPED_ACTUAL = {"instruction_executions": 177,
                 "matrix_scalar_products": 4416,
                 "decoder_output_elements": 1701,
                 "token_history_elements": 11,
                 "generated_token_elements": 3,
                 "total_output_elements": 1715,
                 "selection_comparisons": 45,
                 "softcap_taylor_term_budget": 9216}
CAPPED_WORST = {"instruction_executions": 354,
                "matrix_scalar_products": 13184,
                "decoder_output_elements": 5150,
                "token_history_elements": 22,
                "generated_token_elements": 6,
                "total_output_elements": 5178,
                "selection_comparisons": 90,
                "softcap_taylor_term_budget": 18432}


class StandardDecoderGenerationBatchEosTests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0], [1]]

    def _case(self, max_steps=3, eos_ids=(2,), bindings=None,
              program=None):
        program = self.program if program is None else program
        profile = batch.make_generation_profile(
            program, bindings or {"B": 2, "S": 1}, max_steps,
            list(eos_ids))
        return profile, {name: self.bank[name]
                         for name in profile["parameter_commitments"]}

    def test_raw_and_capped_settled_batch(self):
        for fixture, actual, worst in (
                (_selection_fixture(), RAW_ACTUAL, RAW_WORST),
                (_softcap_fixture(), CAPPED_ACTUAL, CAPPED_WORST)):
            program, bank = fixture
            profile = batch.make_generation_profile(
                program, {"B": 2, "S": 1}, 3, [2])
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            self.assertEqual(profile["worst_case_counts"], worst)
            report = batch.execute_generation(
                program, profile, self.tokens, parameters)
            self.assertEqual(report["generated_token_ids"],
                             [[1, 2], [2]])
            self.assertEqual(report["final_token_ids"],
                             [[0, 1, 2], [1, 2]])
            self.assertEqual(report["steps_completed_per_row"], [2, 1])
            self.assertEqual(report["termination_reasons"],
                             ["eos", "eos"])
            self.assertEqual(report["eos_token_ids_per_row"], [2, 2])
            self.assertEqual(report["rows_completed"], 2)
            self.assertEqual(report["total_decoder_steps"], 3)
            self.assertEqual(report["actual_counts"], actual)
            self.assertEqual(
                [snap["shape"] for snap in
                 report["row_generated_token_snapshots"]],
                [[1, 2], [1, 1]])
            self.assertEqual(
                [snap["shape"] for snap in
                 report["row_final_token_snapshots"]],
                [[1, 3], [1, 2]])
            self.assertTrue(batch.verify_generation(
                program, profile, self.tokens, parameters,
                report)["valid"])

    def test_mixed_termination_and_saturated_rows(self):
        profile, parameters = self._case(max_steps=1, eos_ids=(1,))
        report = batch.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(report["generated_token_ids"], [[1], [2]])
        self.assertEqual(report["final_token_ids"], [[0, 1], [1, 2]])
        self.assertEqual(report["termination_reasons"],
                         ["eos", "max_steps"])
        self.assertEqual(report["eos_token_ids_per_row"], [1, None])
        program, bank = _softcap_fixture(cap=1, saturated=True)
        profile = batch.make_generation_profile(
            program, {"B": 2, "S": 1}, 3, [0])
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        report = batch.execute_generation(
            program, profile, [[0], [0]], parameters)
        self.assertEqual(report["generated_token_ids"], [[0], [0]])
        self.assertEqual(report["final_token_ids"], [[0, 0], [0, 0]])
        self.assertEqual(report["steps_completed_per_row"], [1, 1])

    def test_row_reports_match_v17_and_wrap_counts(self):
        profile, parameters = self._case()
        row_profile = eos.make_generation_profile(
            self.program, {"B": 1, "S": 1}, 3, [2])
        with mock.patch.object(
                batch.eos, "execute_generation",
                wraps=eos.execute_generation) as rows, \
                mock.patch.object(
                    eos.v14, "execute_connected",
                    wraps=v14.execute_connected) as children:
            report = batch.execute_generation(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
        self.assertEqual(rows.call_count, 2)
        self.assertEqual(children.call_count, 3)
        for index, call in enumerate(rows.call_args_list):
            self.assertEqual(call.args[2], [self.tokens[index]])
            self.assertIs(call.kwargs["retain_steps"], True)
        for index, row in enumerate(self.tokens):
            manual = eos.execute_generation(
                self.program, row_profile, [row], parameters,
                retain_steps=True)
            self.assertEqual(report["row_reports"][index], manual)
        first = report["trace"][0]
        self.assertEqual(first["previous_batch_trace_sha256"],
                         report["trace_root_sha256"])
        for previous, current in zip(report["trace"],
                                     report["trace"][1:]):
            self.assertEqual(current["previous_batch_trace_sha256"],
                             previous["trace_sha256"])
        for record, child in zip(report["trace"],
                                 report["row_reports"]):
            self.assertEqual(record["row_execution_sha256"],
                             child["execution_sha256"])
            self.assertEqual(record["row_trace_final_sha256"],
                             child["trace_final_sha256"])

    def test_child_receipt_metadata_typeholes_rejected(self):
        profile, parameters = self._case(max_steps=1, eos_ids=(15,))
        real = eos.execute_generation

        def bool_hole(*args, **kwargs):
            child = real(*args, **kwargs)
            child["stopped_on_eos"] = 0
            _rehash(child, "execution_sha256")
            return child

        def float_eos(*args, **kwargs):
            child = real(*args, **kwargs)
            child["eos_token_id"] = 1.0
            child["stopped_on_eos"] = True
            child["termination_reason"] = "eos"
            _rehash(child, "execution_sha256")
            return child

        def bool_count(*args, **kwargs):
            child = real(*args, **kwargs)
            child["actual_counts"]["generated_token_elements"] = True
            _rehash(child, "execution_sha256")
            return child

        def qualified_flag(*args, **kwargs):
            child = real(*args, **kwargs)
            child["primitive_semantics_qualified"] = True
            _rehash(child, "execution_sha256")
            return child

        def broken_seal(*args, **kwargs):
            child = real(*args, **kwargs)
            child["status"] = "tampered"
            return child

        for side_effect in (bool_hole, float_eos, bool_count,
                            qualified_flag, broken_seal):
            with mock.patch.object(batch.eos, "execute_generation",
                                   side_effect=side_effect):
                with self.assertRaises(ValueError, msg=side_effect):
                    batch.execute_generation(
                        self.program, profile, self.tokens,
                        parameters)
        eos_profile, _ = self._case(max_steps=1, eos_ids=(1,))
        for side_effect in (float_eos, bool_count):
            with mock.patch.object(batch.eos, "execute_generation",
                                   side_effect=side_effect):
                with self.assertRaises(ValueError, msg=side_effect):
                    batch.execute_generation(
                        self.program, eos_profile, self.tokens,
                        parameters)

    def test_duplicate_prompts_and_swapped_rows(self):
        profile, parameters = self._case()
        report = batch.execute_generation(
            self.program, profile, [[0], [0]], parameters)
        self.assertEqual(report["generated_token_ids"],
                         [[1, 2], [1, 2]])
        self.assertNotEqual(report["trace"][0]["trace_sha256"],
                            report["trace"][1]["trace_sha256"])
        self.assertEqual(
            report["row_reports"][0]["execution_sha256"],
            report["row_reports"][1]["execution_sha256"])
        swapped = batch.execute_generation(
            self.program, profile, [[1], [0]], parameters)
        self.assertEqual(swapped["generated_token_ids"],
                         [[2], [1, 2]])
        self.assertEqual(swapped["final_token_ids"],
                         [[1, 2], [0, 1, 2]])
        original = batch.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(swapped["actual_counts"],
                         original["actual_counts"])
        self.assertNotEqual(swapped["trace_root_sha256"],
                            report["trace_root_sha256"])

    def test_boundaries_single_row_and_eight_rows(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 1})
        report = batch.execute_generation(
            self.program, profile, [[0]], parameters)
        row_profile = eos.make_generation_profile(
            self.program, {"B": 1, "S": 1}, 3, [2])
        manual = eos.execute_generation(
            self.program, row_profile, [[0]], parameters)
        self.assertEqual(report["row_reports"][0], manual)
        self.assertEqual(report["generated_token_ids"], [[1, 2]])
        wide = batch.make_generation_profile(
            self.program, {"B": 8, "S": 1}, 1, [1])
        with mock.patch.object(
                batch.eos, "execute_generation",
                wraps=eos.execute_generation) as rows:
            report = batch.execute_generation(
                self.program, wide,
                [[0]] * 8,
                {name: self.bank[name]
                 for name in wide["parameter_commitments"]})
        self.assertEqual(rows.call_count, 8)
        self.assertEqual(report["generated_token_ids"], [[1]] * 8)
        self.assertEqual(report["termination_reasons"], ["eos"] * 8)

    def test_domain_rejections(self):
        for bindings in (None, {}, {"B": 2}, {"B": 2, "S": 1, "X": 1},
                         {"B": 9, "S": 1}, {"B": 0, "S": 1},
                         {"B": True, "S": 1}, {"B": 2.0, "S": 1},
                         {"B": 2, "S": 0}):
            with self.assertRaises(ValueError):
                batch.make_generation_profile(
                    self.program, bindings, 3, [2])
        for max_steps in (0, 9, True, 1.5, None):
            with self.assertRaises(ValueError):
                batch.make_generation_profile(
                    self.program, {"B": 2, "S": 1}, max_steps, [2])
        for eos_ids in ([], None, {2}, (2,), [2, 2], [True], [2.0],
                        [-1], [16], [[]], [{}], [None]):
            with self.assertRaises(ValueError):
                batch.make_generation_profile(
                    self.program, {"B": 2, "S": 1}, 3, eos_ids)

    def test_parent_budgets_and_row_preflight(self):
        profile, parameters = self._case()
        for field, limit in (("MAX_TOTAL_INSTRUCTIONS", 174),
                             ("MAX_TOTAL_MATRIX_SCALAR_PRODUCTS",
                              13183),
                             ("MAX_TOTAL_OUTPUT_ELEMENTS", 5081),
                             ("MAX_FINAL_TOKEN_VALUES", 7)):
            with mock.patch.object(batch, field, limit):
                with self.assertRaises(ValueError):
                    self._case()
                with mock.patch.object(
                        batch.eos, "execute_generation") as rows:
                    with self.assertRaises(ValueError):
                        batch.execute_generation(
                            self.program, profile, self.tokens,
                            parameters)
                    rows.assert_not_called()
        genuine = v14.make_connected_profile(
            self.program, "selected_token_id", {"B": 1, "S": 1})
        with mock.patch.object(
                v14, "make_connected_profile",
                side_effect=[genuine,
                             ValueError("later sequence rejected")]
        ) as maker, mock.patch.object(
                batch.eos, "execute_generation") as rows:
            with self.assertRaises(ValueError):
                batch.execute_generation(
                    self.program, profile, self.tokens, parameters)
            self.assertEqual(maker.call_count, 2)
            rows.assert_not_called()

    def test_matrix_and_bank_rejected_before_rows(self):
        profile, parameters = self._case()
        for tokens in (None, [], [[0]], [[0], [1], [2]],
                       [[0], [1, 2]], [[0], [16]], [[0], [True]],
                       [[0], [1.0]], [[0], [-1]]):
            with mock.patch.object(
                    batch.eos, "execute_generation") as rows:
                with self.assertRaises(ValueError):
                    batch.execute_generation(
                        self.program, profile, tokens, parameters)
                rows.assert_not_called()
        cases = []
        for name in (FINAL_WEIGHT, HEAD_WEIGHT):
            original = parameters[name]
            values = (
                [[bits ^ 1 for bits in row] for row in original["bits"]]
                if len(original["shape"]) == 2
                else [bits ^ 1 for bits in original["bits"]])
            wrong = copy.deepcopy(parameters)
            wrong[name] = make_bfloat16_snapshot(values,
                                               original["shape"])
            cases.append(wrong)
            dtype = copy.deepcopy(parameters)
            dtype[name]["dtype"] = "torch.float32"
            cases.append(dtype)
        cases.append({name: value for name, value in parameters.items()
                      if name != FINAL_WEIGHT})
        for cached in ("logits.last", "logits.final",
                       "selected_token_id", "token_history"):
            cases.append({**parameters, cached: {}})
        for case in cases:
            with mock.patch.object(
                    batch.eos, "execute_generation") as rows:
                with self.assertRaises(ValueError):
                    batch.execute_generation(
                        self.program, profile, self.tokens, case)
                rows.assert_not_called()
        program, bank = _softcap_fixture(head_bias=True)
        capped = batch.make_generation_profile(
            program, {"B": 2, "S": 1}, 3, [2])
        capped_parameters = {name: bank[name] for name in
                             capped["parameter_commitments"]}
        bias = capped_parameters["lm_head.bias"]
        for case in (
                {**capped_parameters,
                 "lm_head.bias": dict(bias, dtype="torch.float32")},
                {**capped_parameters,
                 "lm_head.bias": make_bfloat16_snapshot(
                     [value ^ 0x0001 for value in bias["bits"]],
                     bias["shape"])}):
            with mock.patch.object(
                    batch.eos, "execute_generation") as rows:
                with self.assertRaises(ValueError):
                    batch.execute_generation(
                        program, capped, self.tokens, case)
                rows.assert_not_called()

    def test_child_receipt_faults_rejected(self):
        profile, parameters = self._case()
        real = eos.execute_generation

        def wrong_root(*args, **kwargs):
            child = real(*args, **kwargs)
            child["initial_token_descriptor"]["sha256"] = "0" * 64
            return child

        def wrong_profile(*args, **kwargs):
            child = real(*args, **kwargs)
            child["profile"] = dict(child["profile"],
                                    profile_id="forged")
            return child

        def wrong_generated(*args, **kwargs):
            child = real(*args, **kwargs)
            child["generated_token_ids"] = [[0]]
            return child

        def wrong_final(*args, **kwargs):
            child = real(*args, **kwargs)
            child["final_token_ids"] = [[9, 9, 9]]
            return child

        def wrong_counts(*args, **kwargs):
            child = real(*args, **kwargs)
            child["actual_counts"] = dict(child["actual_counts"],
                                          instruction_executions=0)
            return child

        def wrong_reason(*args, **kwargs):
            child = real(*args, **kwargs)
            child["termination_reason"] = "max_steps"
            return child

        def wrong_steps(*args, **kwargs):
            child = real(*args, **kwargs)
            child["steps_completed"] = 9
            return child

        for side_effect in (wrong_root, wrong_profile,
                            wrong_generated, wrong_final, wrong_counts,
                            wrong_reason, wrong_steps):
            with mock.patch.object(batch.eos, "execute_generation",
                                   side_effect=side_effect):
                with self.assertRaises(ValueError, msg=side_effect):
                    batch.execute_generation(
                        self.program, profile, self.tokens,
                        parameters)

    def test_later_row_failure_aborts_without_report(self):
        profile, parameters = self._case()
        real = eos.execute_generation
        calls = []

        def failing(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise linear.UnsupportedCandidateArithmetic(
                    "second row domain failure")
            return real(*args, **kwargs)

        with mock.patch.object(batch.eos, "execute_generation",
                               side_effect=failing):
            with self.assertRaises(ValueError):
                batch.execute_generation(
                    self.program, profile, self.tokens, parameters)
        self.assertEqual(len(calls), 2)

    def test_rehashed_profile_tampering_rejected(self):
        profile, parameters = self._case()

        def mutations():
            yield lambda p: p.__setitem__("max_steps", 2)
            yield lambda p: p.__setitem__("eos_token_ids", [16])
            yield lambda p: p["worst_case_counts"].__setitem__(
                "instruction_executions", 0)
            yield lambda p: p.__setitem__(
                "row_extraction_rule", "arithmetic")
            yield lambda p: p.__setitem__(
                "row_execution_order", "reversed")
            yield lambda p: p["row_profile"].__setitem__(
                "max_steps", 2)
            yield lambda p: p["source_sha256"].__setitem__(
                "tampered.py", "1" * 64)
            yield lambda p: p["limits"].__setitem__(
                "max_batch_rows", 99)

        for mutate in mutations():
            tampered = copy.deepcopy(profile)
            mutate(tampered)
            _rehash(tampered, "profile_sha256")
            with mock.patch.object(
                    batch.eos, "execute_generation") as rows:
                with self.assertRaises(ValueError):
                    batch.execute_generation(
                        self.program, tampered, self.tokens,
                        parameters)
                rows.assert_not_called()

    def test_replay_tampering_nonmutation_drift_and_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy(
            (self.program, profile, self.tokens, parameters))
        report = batch.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(before,
                         (self.program, profile, self.tokens,
                          parameters))
        self.assertEqual(report, batch.execute_generation(
            self.program, profile, self.tokens, parameters))
        quiet = batch.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertFalse(quiet["trace_retained"])
        self.assertTrue(batch.verify_generation(
            self.program, profile, self.tokens, parameters,
            quiet)["valid"])

        def mutations():
            yield lambda r: r["row_reports"].reverse()
            yield lambda r: r.__setitem__(
                "initial_token_descriptor", {})
            yield lambda r: r.__setitem__("generated_token_ids",
                                          [[0], [0]])
            yield lambda r: r.__setitem__("termination_reasons",
                                          ["max_steps", "eos"])
            yield lambda r: r["actual_counts"].__setitem__(
                "instruction_executions", 0)
            yield lambda r: r["trace"][0].__setitem__(
                "row_index", 1)
            yield lambda r: r["trace"][1].__setitem__(
                "previous_batch_trace_sha256", "0" * 64)
            yield lambda r: r.__setitem__("rows_completed", 1)
            yield lambda r: r.__setitem__("independent_row_execution",
                                        False)
            yield lambda r: r.__setitem__("no_padding_used", False)
            yield lambda r: r.__setitem__("full_generation_qualified",
                                        True)

        for mutate in mutations():
            changed = copy.deepcopy(report)
            mutate(changed)
            _rehash(changed, "execution_sha256")
            self.assertFalse(batch.verify_generation(
                self.program, profile, self.tokens, parameters,
                changed)["valid"])
        for field in ("primitive_semantics_qualified",
                      "full_generation_qualified",
                      "full_model_qualified",
                      "deployed_backend_correspondence_established",
                      "global_exactness_activation_allowed",
                      "native_comparison_performed",
                      "framework_arithmetic_fallback_used",
                      "kv_cache_used", "sampling_used",
                      "cached_activation_inputs_used",
                      "boundary_activation_inputs_used",
                      "stored_intermediate_predictions_used"):
            self.assertIs(report[field], False)
        self.assertIs(report["independent_row_execution"], True)
        self.assertIs(report["no_padding_used"], True)
        self.assertIs(report["each_row_executed_once"], True)
        with mock.patch.object(batch, "_SOURCE_SHA256", "0" * 64), \
                mock.patch.object(
                    batch.eos, "execute_generation") as rows:
            with self.assertRaises(ValueError):
                batch.execute_generation(
                    self.program, profile, self.tokens, parameters)
            rows.assert_not_called()
        real = batch._sources()
        altered = dict(real)
        altered[
            "standard_decoder_generation_batch_eos.py"] = "1" * 64
        with mock.patch.object(batch, "_sources",
                               side_effect=[real, altered]):
            with self.assertRaises(ValueError):
                batch.execute_generation(
                    self.program, profile, self.tokens, parameters)

    def test_without_framework_arithmetic(self):
        code = (
            "import sys,json;sys.modules['torch']=None;"
            "sys.modules['numpy']=None;"
            "from bioprocess_runtime import"
            " standard_decoder_generation_batch_eos as batch;"
            "from tests.test_standard_decoder_cone_v14 import"
            " _selection_fixture;"
            "p,b=_selection_fixture();"
            "f=batch.make_generation_profile(p,{'B':2,'S':1},3,[2]);"
            "r=batch.execute_generation(p,f,[[0],[1]],"
            "{n:b[n] for n in f['parameter_commitments']});"
            "print(json.dumps(r['generated_token_ids']))")
        run = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[1, 2], [2]])


if __name__ == "__main__":
    unittest.main()
