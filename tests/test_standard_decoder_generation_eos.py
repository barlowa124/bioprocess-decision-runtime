import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v14 as v14
from bioprocess_runtime import standard_decoder_cone_v15 as v15
from bioprocess_runtime import standard_decoder_generation as gen
from bioprocess_runtime import standard_decoder_generation_eos as eos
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


class StandardDecoderGenerationEosTests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0]]

    def _case(self, max_steps=3, eos_ids=(2,), program=None):
        program = self.program if program is None else program
        profile = eos.make_generation_profile(
            program, {"B": 1, "S": 1}, max_steps, list(eos_ids))
        return profile, {name: self.bank[name]
                         for name in profile["parameter_commitments"]}

    def test_eos_settled_sequences(self):
        cases = (
            ([1], 3, [[1]], [[0, 1]], 1, "eos", 1),
            ([2], 3, [[1, 2]], [[0, 1, 2]], 2, "eos", 2),
            ([2], 2, [[1, 2]], [[0, 1, 2]], 2, "eos", 2),
            ([15], 3, [[1, 2, 1]], [[0, 1, 2, 1]], 3, "max_steps",
             None),
            ([0], 3, [[1, 2, 1]], [[0, 1, 2, 1]], 3, "max_steps",
             None),
        )
        for eos_ids, max_steps, generated, final, steps, reason, \
                eos_id in cases:
            profile, parameters = self._case(max_steps, eos_ids)
            report = eos.execute_generation(
                self.program, profile, self.tokens, parameters)
            self.assertEqual(report["generated_token_ids"], generated)
            self.assertEqual(report["final_token_ids"], final)
            self.assertEqual(report["steps_completed"], steps)
            self.assertEqual(report["termination_reason"], reason)
            self.assertEqual(report["eos_token_id"], eos_id)
            self.assertEqual(report["stopped_on_eos"], reason == "eos")
            self.assertEqual(
                report["generated_token_snapshot"]["shape"],
                [1, steps])
            self.assertEqual(
                report["final_token_snapshot"]["shape"],
                [1, 1 + steps])
            self.assertEqual(report["trace"][-1]["stop_reason"],
                             reason)
            self.assertTrue(eos.verify_generation(
                self.program, profile, self.tokens, parameters,
                report)["valid"])

    def test_unsorted_eos_canonicalized_and_first_match_stops(self):
        profile, parameters = self._case(3, (2, 1))
        self.assertEqual(profile["eos_token_ids"], [1, 2])
        report = eos.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(report["generated_token_ids"], [[1]])
        self.assertEqual(report["steps_completed"], 1)
        self.assertEqual(report["termination_reason"], "eos")
        ordered, _ = self._case(3, (1, 2))
        self.assertEqual(canonical_json(profile),
                         canonical_json(ordered))

    def test_resealed_different_eos_set_is_a_new_policy(self):
        original, parameters = self._case(3, (2,))
        receipt = eos.execute_generation(
            self.program, original, self.tokens, parameters)
        self.assertEqual(receipt["steps_completed"], 2)
        self.assertTrue(eos.verify_generation(
            self.program, original, self.tokens, parameters,
            receipt)["valid"])
        new_policy, _ = self._case(3, (1,))
        report = eos.execute_generation(
            self.program, new_policy, self.tokens, parameters)
        self.assertEqual(report["steps_completed"], 1)
        self.assertFalse(eos.verify_generation(
            self.program, new_policy, self.tokens, parameters,
            receipt)["valid"])

    def test_saturated_capped_eos_not_bypassed(self):
        program, bank = _softcap_fixture(cap=1, saturated=True)
        profile = eos.make_generation_profile(
            program, {"B": 1, "S": 1}, 3, [0])
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        report = eos.execute_generation(
            program, profile, [[0]], parameters)
        self.assertEqual(report["generated_token_ids"], [[0]])
        self.assertEqual(report["final_token_ids"], [[0, 0]])
        self.assertEqual(report["steps_completed"], 1)
        self.assertEqual(report["termination_reason"], "eos")
        self.assertEqual(report["eos_token_id"], 0)

    def test_maximum_bound_and_capped_sequences(self):
        for fixture, backend in ((_selection_fixture(), v14),
                                 (_softcap_fixture(), v15)):
            program, bank = fixture
            profile = eos.make_generation_profile(
                program, {"B": 1, "S": 1}, 8, [15])
            self.assertEqual(profile["backend_profile_id"],
                             backend.PROFILE_ID)
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            report = eos.execute_generation(
                program, profile, self.tokens, parameters)
            self.assertEqual(report["steps_completed"], 8)
            self.assertEqual(report["termination_reason"], "max_steps")
            self.assertEqual(
                report["generated_token_snapshot"]["shape"], [1, 8])
            self.assertEqual(
                report["final_token_snapshot"]["shape"], [1, 9])
            self.assertTrue(eos.verify_generation(
                program, profile, self.tokens, parameters,
                report)["valid"])

    def test_actual_and_worst_case_counts(self):
        raw_counts = (
            {"instruction_executions": 58, "matrix_scalar_products": 1120,
             "decoder_output_elements": 411,
             "token_history_elements": 3, "generated_token_elements": 1,
             "total_output_elements": 415, "selection_comparisons": 15,
             "softcap_taylor_term_budget": 0},
            {"instruction_executions": 116,
             "matrix_scalar_products": 3296,
             "decoder_output_elements": 1242,
             "token_history_elements": 6, "generated_token_elements": 2,
             "total_output_elements": 1250, "selection_comparisons": 30,
             "softcap_taylor_term_budget": 0},
            {"instruction_executions": 174,
             "matrix_scalar_products": 6592,
             "decoder_output_elements": 2527,
             "token_history_elements": 10,
             "generated_token_elements": 3,
             "total_output_elements": 2540, "selection_comparisons": 45,
             "softcap_taylor_term_budget": 0})
        capped_counts = (
            {"instruction_executions": 59, "matrix_scalar_products": 1120,
             "decoder_output_elements": 427,
             "token_history_elements": 3, "generated_token_elements": 1,
             "total_output_elements": 431, "selection_comparisons": 15,
             "softcap_taylor_term_budget": 3072},
            {"instruction_executions": 118,
             "matrix_scalar_products": 3296,
             "decoder_output_elements": 1274,
             "token_history_elements": 6,
             "generated_token_elements": 2,
             "total_output_elements": 1282,
             "selection_comparisons": 30,
             "softcap_taylor_term_budget": 6144},
            {"instruction_executions": 177,
             "matrix_scalar_products": 6592,
             "decoder_output_elements": 2575,
             "token_history_elements": 10,
             "generated_token_elements": 3,
             "total_output_elements": 2588,
             "selection_comparisons": 45,
             "softcap_taylor_term_budget": 9216})
        for fixture, counts in ((_selection_fixture(), raw_counts),
                                (_softcap_fixture(), capped_counts)):
            program, bank = fixture
            for index, eos_id in enumerate((1, 2, 15)):
                profile = eos.make_generation_profile(
                    program, {"B": 1, "S": 1}, 3, [eos_id])
                parameters = {name: bank[name] for name in
                              profile["parameter_commitments"]}
                self.assertEqual(profile["worst_case_counts"],
                                 counts[2])
                report = eos.execute_generation(
                    program, profile, self.tokens, parameters)
                expected = counts[index]
                self.assertEqual(report["actual_counts"], expected)
                self.assertEqual(
                    report["actual_counts_scope"],
                    "derived_declared_work_for_completed_steps_not_"
                    "measured_native_kernel_work")
                for field, value in expected.items():
                    self.assertLessEqual(
                        value, profile["worst_case_counts"][field],
                        field)

    def test_child_reports_match_v16_slice(self):
        profile, parameters = self._case(3, (2,))
        for retained in (False, True):
            report = eos.execute_generation(
                self.program, profile, self.tokens, parameters,
                retain_steps=retained)
            v16_profile = gen.make_generation_profile(
                self.program, {"B": 1, "S": 1}, 3)
            v16_report = gen.execute_generation(
                self.program, v16_profile, self.tokens, parameters,
                retain_steps=retained)
            self.assertEqual(report["step_reports"],
                             v16_report["step_reports"][:2])
            self.assertEqual(v16_report["steps_completed"], 3)
            self.assertEqual(report["steps_completed"], 2)
            self.assertEqual(
                [child["trace_retained"] for child in
                 report["step_reports"]], [retained] * 2)
        first = report["trace"][0]
        self.assertEqual(first["previous_generation_trace_sha256"],
                         report["trace_root_sha256"])
        for previous, current in zip(report["trace"],
                                     report["trace"][1:]):
            self.assertEqual(
                current["previous_generation_trace_sha256"],
                previous["trace_sha256"])
            self.assertEqual(
                current["input_history_descriptor"]["sha256"],
                previous["output_history_descriptor"]["sha256"])
        for record, child in zip(report["trace"],
                                 report["step_reports"]):
            self.assertEqual(
                record["input_history_descriptor"]["sha256"],
                child["root_token_descriptor"]["sha256"])
            self.assertEqual(record["child_execution_sha256"],
                             child["execution_sha256"])
            self.assertEqual(record["selected_token_descriptor"]
                             ["dtype"], "torch.int64")

    def test_eos_prevents_later_child_execution(self):
        profile, parameters = self._case(3, (1,))
        calls = []
        real = v14.execute_connected

        def guarded(*args, **kwargs):
            calls.append(1)
            if len(calls) > 1:
                raise AssertionError("step after EOS must not execute")
            return real(*args, **kwargs)

        with mock.patch.object(eos.v14, "execute_connected",
                               side_effect=guarded):
            report = eos.execute_generation(
                self.program, profile, self.tokens, parameters)
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["steps_completed"], 1)

    def test_eos_list_bindings_and_steps_rejected(self):
        for eos_ids in ([], None, {1}, (1,), [1, 1], [True], [1.0],
                        [-1], [16], ["1"], [[]], [{}], [None]):
            with self.assertRaises(ValueError):
                eos.make_generation_profile(
                    self.program, {"B": 1, "S": 1}, 3, eos_ids)
        with mock.patch.object(
                eos.v14, "execute_connected") as backend:
            with self.assertRaises(ValueError):
                eos.make_generation_profile(
                    self.program, {"B": 2, "S": 1}, 3, [1])
            backend.assert_not_called()
        for bindings in (None, {}, {"B": 1},
                         {"B": 1, "S": 1, "X": 1},
                         {"B": True, "S": 1}, {"B": 1.0, "S": 1},
                         {"B": 0, "S": 1}, {"B": 1, "S": 0}):
            with self.assertRaises(ValueError):
                eos.make_generation_profile(
                    self.program, bindings, 3, [1])
        for max_steps in (0, 9, True, 1.5, None):
            with self.assertRaises(ValueError):
                eos.make_generation_profile(
                    self.program, {"B": 1, "S": 1}, max_steps, [1])

    def test_later_child_profile_failure_before_execution(self):
        genuine = v14.make_connected_profile(
            self.program, "selected_token_id", {"B": 1, "S": 1})
        profile, parameters = self._case(3, (15,))
        with mock.patch.object(
                eos.generation.v14, "make_connected_profile",
                side_effect=[genuine,
                             ValueError("later sequence rejected")]
        ) as maker, mock.patch.object(
                eos.v14, "execute_connected") as backend:
            with self.assertRaises(ValueError):
                eos.execute_generation(
                    self.program, profile, self.tokens, parameters)
            self.assertEqual(maker.call_count, 2)
            backend.assert_not_called()

    def test_bank_and_cached_states_rejected_before_children(self):
        profile, parameters = self._case()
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
                    eos.v14, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    eos.execute_generation(
                        self.program, profile, self.tokens, case)
                backend.assert_not_called()
        program, bank = _softcap_fixture(head_bias=True)
        capped = eos.make_generation_profile(
            program, {"B": 1, "S": 1}, 3, [2])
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
                    eos.v15, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    eos.execute_generation(
                        program, capped, self.tokens, case)
                backend.assert_not_called()

    def test_initial_tokens_rejected_before_children(self):
        profile, parameters = self._case()
        for tokens in (None, [], [[0], [1]], [[0, 1]], [[16]],
                       [[True]], [[1.0]], [[-1]]):
            with mock.patch.object(
                    eos.v14, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    eos.execute_generation(
                        self.program, profile, tokens, parameters)
                backend.assert_not_called()

    def test_rehashed_profile_tampering_rejected(self):
        profile, parameters = self._case(3, (2,))

        def mutations():
            yield lambda p: p.__setitem__("max_steps", 2)
            yield lambda p: p.__setitem__("eos_token_ids", [16])
            yield lambda p: p.__setitem__("backend_profile_id",
                                          v15.PROFILE_ID)
            yield lambda p: p["planned_generation_profile"][
                "child_profiles"][0].__setitem__(
                    "bindings", {"B": 1, "S": 5})
            yield lambda p: p.__setitem__("parameter_commitments",
                                          ["other.weight"])
            yield lambda p: p["limits"].__setitem__(
                "max_generation_steps", 99)
            yield lambda p: p["source_sha256"].__setitem__(
                "tampered.py", "1" * 64)

        for mutate in mutations():
            tampered = copy.deepcopy(profile)
            mutate(tampered)
            _rehash(tampered, "profile_sha256")
            with mock.patch.object(
                    eos.v14, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    eos.execute_generation(
                        self.program, tampered, self.tokens,
                        parameters)
                backend.assert_not_called()

    def test_child_output_faults_rejected_before_append(self):
        profile, parameters = self._case(2, (15,))
        real = v14.execute_connected

        def faulty(*args, **kwargs):
            child = real(*args, **kwargs)
            child["selected_token_ids"] = [
                child["selected_token_ids"][0] ^ 1]
            return child

        def out_of_range(*args, **kwargs):
            child = real(*args, **kwargs)
            child["target_snapshot"] = layout.make_int64_snapshot(
                [16], [1])
            child["selected_token_ids"] = [16]
            return child

        def root_mismatch(*args, **kwargs):
            child = real(*args, **kwargs)
            child["root_token_descriptor"]["sha256"] = "0" * 64
            return child

        def trace_root_mismatch(*args, **kwargs):
            child = real(*args, **kwargs)
            child["trace_root_sha256"] = "0" * 64
            return child

        def malformed_snapshot(*args, **kwargs):
            child = real(*args, **kwargs)
            child["target_snapshot"] = dict(child["target_snapshot"],
                                            dtype="torch.float32")
            return child

        for side_effect in (faulty, out_of_range, root_mismatch,
                            trace_root_mismatch, malformed_snapshot):
            with mock.patch.object(eos.v14, "execute_connected",
                                   side_effect=side_effect):
                with self.assertRaises(ValueError, msg=side_effect):
                    eos.execute_generation(
                        self.program, profile, self.tokens, parameters)

    def test_later_step_failure_aborts_without_report(self):
        profile, parameters = self._case(3, (15,))
        real = v14.execute_connected
        calls = []

        def failing(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise linear.UnsupportedCandidateArithmetic(
                    "second step domain failure")
            return real(*args, **kwargs)

        with mock.patch.object(eos.v14, "execute_connected",
                               side_effect=failing):
            with self.assertRaises(ValueError):
                eos.execute_generation(
                    self.program, profile, self.tokens, parameters)
        self.assertEqual(len(calls), 2)

    def test_replay_tampering_nonmutation_drift_and_false_flags(self):
        profile, parameters = self._case(3, (2,))
        before = copy.deepcopy(
            (self.program, profile, self.tokens, parameters))
        report = eos.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(before,
                         (self.program, profile, self.tokens,
                          parameters))
        self.assertEqual(report, eos.execute_generation(
            self.program, profile, self.tokens, parameters))
        quiet = eos.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertTrue(eos.verify_generation(
            self.program, profile, self.tokens, parameters,
            quiet)["valid"])
        for mutate in (
                lambda r: r.__setitem__("generated_token_ids",
                                        [[0, 0]]),
                lambda r: r.__setitem__("final_token_ids",
                                        [[0, 0, 0]]),
                lambda r: r.__setitem__("termination_reason",
                                        "max_steps"),
                lambda r: r.__setitem__("eos_token_id", 15),
                lambda r: r.__setitem__("stopped_on_eos", False),
                lambda r: r["actual_counts"].__setitem__(
                    "instruction_executions", 0),
                lambda r: r["trace"][0].__setitem__(
                    "eos_matched", True),
                lambda r: r["trace"][1].__setitem__(
                    "previous_generation_trace_sha256", "0" * 64),
                lambda r: r.__setitem__("steps_completed", 1),
                lambda r: r.__setitem__("eos_stopping_used", False),
                lambda r: r.__setitem__("full_generation_qualified",
                                        True)):
            changed = copy.deepcopy(report)
            mutate(changed)
            _rehash(changed, "execution_sha256")
            self.assertFalse(eos.verify_generation(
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
        self.assertIs(report["eos_stopping_used"], True)
        self.assertIs(report["full_recompute_each_step"], True)
        with mock.patch.object(eos, "_SOURCE_SHA256", "0" * 64), \
                mock.patch.object(
                    eos.v14, "execute_connected") as backend:
            with self.assertRaises(ValueError):
                eos.execute_generation(
                    self.program, profile, self.tokens, parameters)
            backend.assert_not_called()
        real = eos._sources()
        altered = dict(real)
        altered["standard_decoder_generation_eos.py"] = "1" * 64
        with mock.patch.object(eos, "_sources",
                               side_effect=[real, altered]):
            with self.assertRaises(ValueError):
                eos.execute_generation(
                    self.program, profile, self.tokens, parameters)

    def test_without_framework_arithmetic(self):
        code = (
            "import sys,json;sys.modules['torch']=None;"
            "sys.modules['numpy']=None;"
            "from bioprocess_runtime import"
            " standard_decoder_generation_eos as eos;"
            "from tests.test_standard_decoder_cone_v14 import"
            " _selection_fixture;"
            "p,b=_selection_fixture();"
            "f=eos.make_generation_profile(p,{'B':1,'S':1},3,[2]);"
            "r=eos.execute_generation(p,f,[[0]],"
            "{n:b[n] for n in f['parameter_commitments']});"
            "print(json.dumps(r['generated_token_ids']))")
        run = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True,
                             timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[1, 2]])


if __name__ == "__main__":
    unittest.main()
