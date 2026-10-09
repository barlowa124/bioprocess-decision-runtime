import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v14 as v14
from bioprocess_runtime import standard_decoder_cone_v15 as v15
from bioprocess_runtime import standard_decoder_generation as gen
from bioprocess_runtime import standard_decoder_layout as layout
from bioprocess_runtime import standard_decoder_primitives as linear
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from tests.test_standard_decoder_cone_v14 import _selection_fixture
from tests.test_standard_decoder_cone_v15 import _softcap_fixture
from tests.test_standard_decoder_execution import _rehash

HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"


class StandardDecoderGenerationTests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0], [1]]

    def _case(self, bindings=None, steps=3, program=None):
        program = self.program if program is None else program
        profile = gen.make_generation_profile(
            program, bindings or {"B": 2, "S": 1}, steps)
        return profile, {name: (self.bank if program is self.program
                                else None)[name]
                         for name in profile["parameter_commitments"]}

    def test_raw_and_capped_settled_generation(self):
        for fixture, backend in ((_selection_fixture(), v14),
                                 (_softcap_fixture(), v15)):
            program, bank = fixture
            profile = gen.make_generation_profile(
                program, {"B": 2, "S": 1}, 3)
            self.assertEqual(profile["backend_profile_id"],
                             backend.PROFILE_ID)
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            report = gen.execute_generation(
                program, profile, self.tokens, parameters)
            self.assertEqual(report["generated_token_ids"],
                             [[1, 2, 1], [2, 1, 2]])
            self.assertEqual(report["final_token_ids"],
                             [[0, 1, 2, 1], [1, 2, 1, 2]])
            self.assertEqual(report["final_token_snapshot"]["shape"],
                             [2, 4])
            self.assertEqual(
                report["generated_token_snapshot"]["shape"], [2, 3])
            self.assertEqual(report["steps_completed"], 3)
            self.assertEqual(report["generated_token_ids"],
                             [list(row) for row in
                              report["generated_token_snapshot"]["bits"]])
            self.assertTrue(gen.verify_generation(
                program, profile, self.tokens, parameters,
                report)["valid"])
            quiet = gen.execute_generation(
                program, profile, self.tokens, parameters)
            self.assertTrue(gen.verify_generation(
                program, profile, self.tokens, parameters,
                quiet)["valid"])

    def test_saturated_capped_steps(self):
        program, bank = _softcap_fixture(cap=1, saturated=True)
        profile = gen.make_generation_profile(
            program, {"B": 1, "S": 1}, 3)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        report = gen.execute_generation(
            program, profile, [[0]], parameters)
        self.assertEqual(report["generated_token_ids"], [[0, 0, 0]])
        self.assertEqual(report["final_token_ids"], [[0, 0, 0, 0]])
        self.assertTrue(report["full_recompute_each_step"])
        self.assertFalse(report["kv_cache_used"])
        self.assertTrue(gen.verify_generation(
            program, profile, [[0]], parameters, report)["valid"])

    def test_child_reports_match_manual_step_loop(self):
        profile, parameters = self._case()
        report = gen.execute_generation(
            self.program, profile, self.tokens, parameters,
            retain_steps=True)
        history = [[0], [1]]
        for index, step_profile in enumerate(
                profile["child_profiles"]):
            manual = v14.execute_connected(
                self.program, step_profile, copy.deepcopy(history),
                parameters, retain_steps=True)
            self.assertEqual(report["step_reports"][index], manual)
            self.assertEqual(step_profile["bindings"],
                             {"B": 2, "S": 1 + index})
            for row, token in zip(history,
                                  manual["selected_token_ids"]):
                row.append(token)
        first = report["trace"][0]
        self.assertEqual(first["previous_generation_trace_sha256"],
                         report["initial_token_descriptor"]["sha256"])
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
            self.assertEqual(child["trace_root_sha256"],
                             record["input_history_descriptor"]
                             ["sha256"])
            self.assertEqual(record["child_execution_sha256"],
                             child["execution_sha256"])
            self.assertEqual(record["selected_token_descriptor"]
                             ["dtype"], "torch.int64")
            self.assertEqual(record["selected_token_descriptor"]
                             ["sha256"],
                             child["target_snapshot"]["sha256"])
        self.assertEqual(report["trace_final_sha256"],
                         report["trace"][-1]["trace_sha256"])

    def test_backend_called_once_per_step_with_growing_history(self):
        profile, parameters = self._case()
        with mock.patch.object(
                gen.v14, "execute_connected",
                wraps=v14.execute_connected) as backend:
            report = gen.execute_generation(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
        self.assertEqual(backend.call_count, 3)
        history = [[0], [1]]
        for index, call in enumerate(backend.call_args_list):
            self.assertEqual(call.args[0], self.program)
            self.assertEqual(call.args[1]["bindings"],
                             {"B": 2, "S": 1 + index})
            self.assertEqual(call.args[2], history)
            history = [row + [token] for row, token in zip(
                history, [ids[index] for ids in
                          report["generated_token_ids"]])]
        self.assertEqual(
            [child["profile"]["profile_sha256"] for child in
             report["step_reports"]],
            [item["profile_sha256"] for item in
             profile["child_profiles"]])
        self.assertEqual(
            [child["trace_retained"] for child in
             report["step_reports"]], [True] * 3)

    def test_single_step_and_recipe_counts(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 1},
                                         steps=1)
        report = gen.execute_generation(
            self.program, profile, [[0]], parameters)
        self.assertEqual(report["generated_token_ids"], [[1]])
        self.assertEqual(report["final_token_ids"], [[0, 1]])
        children = profile["child_profiles"]
        self.assertEqual(
            profile["instruction_executions"],
            sum(len(item["required_instruction_ids"])
                for item in children))
        self.assertEqual(
            profile["matrix_scalar_products"],
            sum(item["matrix_scalar_products"] for item in children))
        self.assertEqual(
            profile["decoder_output_elements"],
            sum(item["tensor_output_elements"] for item in children))
        self.assertEqual(
            profile["total_output_elements"],
            profile["decoder_output_elements"]
            + profile["token_history_elements"]
            + profile["generated_token_elements"])
        self.assertEqual(
            profile["selection_comparisons"],
            sum(item["selection_comparisons"] for item in children))
        self.assertEqual(profile["softcap_taylor_term_budget"], 0)

    def test_maximum_step_boundary(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 1},
                                         steps=8)
        with mock.patch.object(
                gen.v14, "execute_connected",
                wraps=v14.execute_connected) as backend:
            report = gen.execute_generation(
                self.program, profile, [[0]], parameters)
        self.assertEqual(backend.call_count, 8)
        self.assertEqual(report["steps_completed"], 8)
        self.assertEqual(report["generated_token_snapshot"]["shape"],
                         [1, 8])
        self.assertEqual(report["final_token_snapshot"]["shape"],
                         [1, 9])
        self.assertEqual(len(report["trace"]), 8)
        self.assertTrue(gen.verify_generation(
            self.program, profile, [[0]], parameters, report)["valid"])

    def test_aggregate_counts_for_both_backends(self):
        for fixture, expected in (
                (_selection_fixture(),
                 {"instruction_executions": 174,
                  "matrix_scalar_products": 13184,
                  "decoder_output_elements": 5034,
                  "total_output_elements": 5060,
                  "softcap_taylor_term_budget": 0}),
                (_softcap_fixture(),
                 {"instruction_executions": 177,
                  "matrix_scalar_products": 13184,
                  "decoder_output_elements": 5130,
                  "total_output_elements": 5156,
                  "softcap_taylor_term_budget": 18432})):
            program, _ = fixture
            profile = gen.make_generation_profile(
                program, {"B": 2, "S": 1}, 3)
            for field, value in expected.items():
                self.assertEqual(profile[field], value, field)
            self.assertEqual(profile["token_history_elements"], 20)
            self.assertEqual(profile["generated_token_elements"], 6)
            self.assertEqual(profile["selection_comparisons"], 90)
            children = profile["child_profiles"]
            self.assertEqual(
                profile["instruction_executions"],
                sum(len(item["required_instruction_ids"])
                    for item in children))
            self.assertEqual(
                profile["matrix_scalar_products"],
                sum(item["matrix_scalar_products"]
                    for item in children))
            self.assertEqual(
                profile["decoder_output_elements"],
                sum(item["tensor_output_elements"]
                    for item in children))
            self.assertEqual(
                profile["softcap_taylor_term_budget"],
                sum(item.get("softcap_taylor_term_budget", 0)
                    for item in children))
            self.assertEqual(
                profile["total_output_elements"],
                profile["decoder_output_elements"]
                + profile["token_history_elements"]
                + profile["generated_token_elements"])

    def test_biased_capped_bank_rejected_before_first_child(self):
        program, bank = _softcap_fixture(head_bias=True)
        profile = gen.make_generation_profile(
            program, {"B": 1, "S": 1}, 3)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        bias = parameters["lm_head.bias"]
        wrong_dtype = copy.deepcopy(parameters)
        wrong_dtype["lm_head.bias"] = dict(bias,
                                         dtype="torch.float32")
        wrong_bits = copy.deepcopy(parameters)
        wrong_bits["lm_head.bias"] = make_bfloat16_snapshot(
            [value ^ 0x0001 for value in bias["bits"]],
            bias["shape"])
        for case in (wrong_dtype, wrong_bits):
            with mock.patch.object(
                    gen.v15, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    gen.execute_generation(
                        program, profile, [[0]], case)
                backend.assert_not_called()

    def test_steps_and_bindings_rejected(self):
        for steps in (0, 9, True, 1.5, None):
            with self.assertRaises(ValueError):
                gen.make_generation_profile(
                    self.program, {"B": 1, "S": 1}, steps)
        for bindings in (None, {}, {"B": 1},
                         {"B": 1, "S": 1, "X": 1},
                         {"B": True, "S": 1}, {"B": 1.0, "S": 1},
                         {"B": 0, "S": 1}, {"B": 1, "S": 0}):
            with self.assertRaises(ValueError):
                gen.make_generation_profile(self.program, bindings, 1)

    def test_final_history_limit_and_child_admission_rejected(self):
        with self.assertRaises(ValueError):
            gen.make_generation_profile(
                self.program, {"B": 1024, "S": 4}, 8)
        genuine = v14.make_connected_profile(
            self.program, "selected_token_id", {"B": 1, "S": 1})
        with mock.patch.object(
                gen.v14, "make_connected_profile",
                side_effect=[genuine,
                             ValueError("later sequence rejected")]
        ) as maker, mock.patch.object(
                gen.v14, "execute_connected") as backend:
            with self.assertRaises(ValueError):
                gen.make_generation_profile(
                    self.program, {"B": 1, "S": 1}, 3)
            self.assertEqual(maker.call_count, 2)
            backend.assert_not_called()
        profile = gen.make_generation_profile(
            self.program, {"B": 1, "S": 1}, 3)
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        with mock.patch.object(
                gen.v14, "make_connected_profile",
                side_effect=[genuine,
                             ValueError("later sequence rejected")]
        ) as maker, mock.patch.object(
                gen.v14, "execute_connected") as backend:
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)
            self.assertEqual(maker.call_count, 2)
            backend.assert_not_called()

    def test_aggregate_budgets_rejected(self):
        first = v14.make_connected_profile(
            self.program, "selected_token_id", {"B": 2, "S": 1})
        for field, limit in (
                ("MAX_TOTAL_INSTRUCTIONS",
                 len(first["required_instruction_ids"]) * 3 - 1),
                ("MAX_TOTAL_MATRIX_SCALAR_PRODUCTS",
                 first["matrix_scalar_products"] * 3 - 1),
                ("MAX_TOTAL_OUTPUT_ELEMENTS",
                 first["tensor_output_elements"] * 3)):
            with mock.patch.object(gen, field, limit):
                with self.assertRaises(ValueError):
                    self._case()
        with mock.patch.object(gen, "MAX_FINAL_TOKEN_VALUES", 4):
            with self.assertRaises(ValueError):
                self._case()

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
            wrong[name] = make_bfloat16_snapshot(
                values, original["shape"])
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
                    gen.v14, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    gen.execute_generation(
                        self.program, profile, self.tokens, case)
                backend.assert_not_called()

    def test_initial_tokens_rejected_before_children(self):
        profile, parameters = self._case()
        for tokens in (None, [], [[0]], [[0], [1], [2]],
                       [[0], [1, 2]], [[0], [16]], [[0], [True]],
                       [[0], [1.0]], [[0], [-1]]):
            with mock.patch.object(
                    gen.v14, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    gen.execute_generation(
                        self.program, profile, tokens, parameters)
                backend.assert_not_called()

    def test_rehashed_profile_tampering_rejected(self):
        profile, parameters = self._case()

        def mutations():
            yield lambda p: p.__setitem__("steps", 2)
            yield lambda p: p.__setitem__("backend_profile_id",
                                          v15.PROFILE_ID)
            yield lambda p: p.__setitem__("generated_shape", [2, 2])
            yield lambda p: p.__setitem__("final_history_shape", [2, 5])
            yield lambda p: p["child_profiles"][0].__setitem__(
                "bindings", {"B": 2, "S": 5})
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
                    gen.v14, "execute_connected") as backend:
                with self.assertRaises(ValueError):
                    gen.execute_generation(
                        self.program, tampered, self.tokens, parameters)
                backend.assert_not_called()

    def test_child_output_faults_rejected_before_append(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 1},
                                         steps=2)
        real = v14.execute_connected

        def faulty(*args, **kwargs):
            child = real(*args, **kwargs)
            child["selected_token_ids"] = [child["selected_token_ids"]
                                           [0] ^ 1]
            return child

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=faulty):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)

        def out_of_range(*args, **kwargs):
            child = real(*args, **kwargs)
            snapshot = layout.make_int64_snapshot([16], [1])
            child["target_snapshot"] = snapshot
            child["selected_token_ids"] = [16]
            return child

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=out_of_range):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)

        def root_mismatch(*args, **kwargs):
            child = real(*args, **kwargs)
            child["root_token_descriptor"]["sha256"] = "0" * 64
            return child

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=root_mismatch):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)

        def trace_root_mismatch(*args, **kwargs):
            child = real(*args, **kwargs)
            child["trace_root_sha256"] = "0" * 64
            return child

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=trace_root_mismatch):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)

        def malformed_snapshot(*args, **kwargs):
            child = real(*args, **kwargs)
            snapshot = dict(child["target_snapshot"],
                            dtype="torch.float32")
            child["target_snapshot"] = snapshot
            return child

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=malformed_snapshot):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)

        def resealed_bits(*args, **kwargs):
            child = real(*args, **kwargs)
            bits = [child["selected_token_ids"][0] ^ 1]
            child["target_snapshot"] = layout.make_int64_snapshot(
                bits, [1])
            return child

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=resealed_bits):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)

    def test_later_step_failure_aborts_without_report(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 1},
                                         steps=3)
        real = v14.execute_connected
        calls = []

        def failing(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise linear.UnsupportedCandidateArithmetic(
                    "second step domain failure")
            return real(*args, **kwargs)

        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=failing):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, [[0]], parameters)
        self.assertEqual(len(calls), 2)

    def test_replay_tampering_nonmutation_drift_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy(
            (self.program, profile, self.tokens, parameters))
        report = gen.execute_generation(
            self.program, profile, self.tokens, parameters)
        self.assertEqual(before,
                         (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, gen.execute_generation(
            self.program, profile, self.tokens, parameters))
        for mutate in (
                lambda r: r.__setitem__("generated_token_ids",
                                        [[0, 0, 0], [0, 0, 0]]),
                lambda r: r.__setitem__("final_token_ids",
                                        [[0, 0, 0, 0], [0, 0, 0, 0]]),
                lambda r: r["trace"][0].__setitem__(
                    "input_history_descriptor", {}),
                lambda r: r["trace"][1].__setitem__(
                    "previous_generation_trace_sha256", "0" * 64),
                lambda r: r.__setitem__("steps_completed", 2),
                lambda r: r.__setitem__("kv_cache_used", True),
                lambda r: r.__setitem__("full_generation_qualified",
                                        True),
                lambda r: r["step_reports"].__setitem__(
                    0, r["step_reports"][1])):
            changed = copy.deepcopy(report)
            mutate(changed)
            _rehash(changed, "execution_sha256")
            self.assertFalse(gen.verify_generation(
                self.program, profile, self.tokens, parameters,
                changed)["valid"])
        for field in ("primitive_semantics_qualified",
                      "full_generation_qualified", "full_model_qualified",
                      "deployed_backend_correspondence_established",
                      "global_exactness_activation_allowed",
                      "native_comparison_performed",
                      "framework_arithmetic_fallback_used",
                      "kv_cache_used", "sampling_used",
                      "eos_stopping_used",
                      "cached_activation_inputs_used",
                      "boundary_activation_inputs_used",
                      "stored_intermediate_predictions_used"):
            self.assertIs(report[field], False)
        with mock.patch.object(gen, "_SOURCE_SHA256", "0" * 64), \
                mock.patch.object(
                    gen.v14, "execute_connected") as backend:
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, self.tokens, parameters)
            backend.assert_not_called()
        real = gen._sources()
        altered = dict(real)
        altered["standard_decoder_generation.py"] = "1" * 64
        with mock.patch.object(gen, "_sources",
                               side_effect=[real, altered]):
            with self.assertRaises(ValueError):
                gen.execute_generation(
                    self.program, profile, self.tokens, parameters)

    def test_without_framework_arithmetic(self):
        code = (
            "import sys,json;sys.modules['torch']=None;"
            "sys.modules['numpy']=None;"
            "from bioprocess_runtime import standard_decoder_generation"
            " as gen;"
            "from tests.test_standard_decoder_cone_v14 import"
            " _selection_fixture;"
            "p,b=_selection_fixture();"
            "f=gen.make_generation_profile(p,{'B':1,'S':1},2);"
            "r=gen.execute_generation(p,f,[[0]],"
            "{n:b[n] for n in f['parameter_commitments']});"
            "print(json.dumps(r['generated_token_ids']))")
        run = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        profile, parameters = self._case(
            bindings={"B": 1, "S": 1}, steps=2)
        expected = gen.execute_generation(
            self.program, profile, [[0]], parameters)
        self.assertEqual(json.loads(run.stdout),
                         expected["generated_token_ids"])


if __name__ == "__main__":
    unittest.main()
