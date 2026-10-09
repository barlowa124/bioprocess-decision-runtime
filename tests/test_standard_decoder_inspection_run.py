import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_generation as gen
from bioprocess_runtime import standard_decoder_generation_eos as eos
from bioprocess_runtime import (
    standard_decoder_generation_batch_eos as batch)
from bioprocess_runtime import standard_decoder_inspection as inspector
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_inspection import _case
from tests.test_standard_decoder_execution import _rehash

FINAL_WEIGHT = "model.norm.weight"


class StandardDecoderInspectionRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        (self.program, self.profile, self.tokens, self.parameters,
         self.report) = _case()
        self.program_path = self._write("program.json", self.program)
        self.profile_path = self._write("profile.json", self.profile)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.parameters_path = self._write("parameters.json",
                                           self.parameters)
        self.report_path = self._write("report.json", self.report)

    def _write(self, name, value):
        path = self.tmp / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def _assert_diagnostic(self, err):
        diagnostic = json.loads(err)
        self.assertFalse(diagnostic["valid"])
        self.assertEqual(diagnostic["status"], "rejected")
        self.assertFalse(
            diagnostic["global_exactness_activation_allowed"])

    def _inspect_argv(self, output=None, top_k=None, **paths):
        argv = ["generation-inspect", "--program",
                str(paths.get("program_path") or self.program_path),
                "--profile",
                str(paths.get("profile_path") or self.profile_path),
                "--tokens",
                str(paths.get("tokens_path") or self.tokens_path),
                "--parameters",
                str(paths.get("parameters_path")
                    or self.parameters_path),
                "--report",
                str(paths.get("report_path") or self.report_path)]
        if top_k is not None:
            argv += ["--top-k", str(top_k)]
        if output is not None:
            argv += ["--output", str(output)]
        return argv

    def _inspect_verify_argv(self, inspection_path, top_k=None, **paths):
        argv = ["generation-inspect-verify", "--program",
                str(paths.get("program_path") or self.program_path),
                "--profile",
                str(paths.get("profile_path") or self.profile_path),
                "--tokens",
                str(paths.get("tokens_path") or self.tokens_path),
                "--parameters",
                str(paths.get("parameters_path")
                    or self.parameters_path),
                "--report",
                str(paths.get("report_path") or self.report_path),
                "--inspection", str(inspection_path)]
        if top_k is not None:
            argv += ["--top-k", str(top_k)]
        return argv

    def _write_case(self, prefix, case):
        program, profile, tokens, parameters, report = case
        return {
            "program_path": self._write(f"{prefix}_program.json", program),
            "profile_path": self._write(f"{prefix}_profile.json", profile),
            "tokens_path": self._write(f"{prefix}_tokens.json", tokens),
            "parameters_path": self._write(f"{prefix}_parameters.json",
                                           parameters),
            "report_path": self._write(f"{prefix}_report.json", report)}

    def test_raw_v16_inspect_stdout_saved_and_verify(self):
        expected = inspector.inspect_generation(
            self.program, self.profile, self.tokens, self.parameters,
            self.report)
        self.assertEqual(
            [len(row["steps"]) for row in expected["rows"]], [2, 2])
        output = self.tmp / "inspection.json"
        code, out, _ = self._run(self._inspect_argv(output=output))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)
        code, out, _ = self._run(self._inspect_verify_argv(output))
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out),
            {"valid": True,
             "global_exactness_activation_allowed": False})

    def test_top_k_bounds_and_verify_top_k_mismatch(self):
        for top_k in (1, 5, 8):
            code, out, _ = self._run(self._inspect_argv(top_k=top_k))
            self.assertEqual(code, 0, top_k)
            self.assertEqual(json.loads(out)["top_k"], top_k)
        for top_k in (0, 9):
            with mock.patch.object(gen, "execute_generation") as replay:
                code, _, err = self._run(self._inspect_argv(top_k=top_k))
            self.assertEqual(code, 1, top_k)
            replay.assert_not_called()
            self._assert_diagnostic(err)
        inspection = inspector.inspect_generation(
            self.program, self.profile, self.tokens, self.parameters,
            self.report, top_k=3)
        inspection_path = self._write("top3.json", inspection)
        output = self.tmp / "top3_out.json"
        code, out, _ = self._run(
            self._inspect_argv(output=output, top_k=3))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.read_text()), inspection)
        code, out, _ = self._run(
            self._inspect_verify_argv(inspection_path, top_k=3))
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["valid"])
        code, out, _ = self._run(
            self._inspect_verify_argv(inspection_path))
        self.assertEqual(code, 1)
        self.assertEqual(
            json.loads(out),
            {"valid": False,
             "global_exactness_activation_allowed": False})

    def test_eos_and_batch_row_layouts(self):
        for backend, row_count, lengths, tag in (
                (eos, 1, [2], "v17"), (batch, 2, [2, 1], "v18")):
            case = _case(backend=backend, rows=row_count, steps=3)
            paths = self._write_case(tag, case)
            code, out, _ = self._run(self._inspect_argv(**paths))
            self.assertEqual(code, 0, tag)
            inspected = json.loads(out)
            self.assertEqual(
                [len(row["steps"]) for row in inspected["rows"]],
                lengths)
            for row in inspected["rows"]:
                self.assertEqual(
                    [step["child_batch_index"] for step in row["steps"]],
                    [0] * len(row["steps"]))
            if backend is batch:
                self.assertEqual(
                    inspected["rows"][1]["steps"][0]
                    ["batch_row_trace_sha256"],
                    case[-1]["trace"][1]["trace_sha256"])

    def test_capped_and_saturated_values(self):
        case = _case(capped=True, rows=1, steps=1)
        paths = self._write_case("capped", case)
        code, out, _ = self._run(self._inspect_argv(**paths))
        self.assertEqual(code, 0)
        step = json.loads(out)["rows"][0]["steps"][0]
        self.assertEqual(step["selection_input"], "logits.final")
        self.assertEqual(
            step["selection_ranking"]["top"][0]["bfloat16_bits"], 0x3FFB)
        self.assertEqual(
            step["selection_ranking"]["top"][0]["exact_value"],
            {"numerator": 251, "denominator": 128})
        self.assertFalse(step["softcap_changed_winner"])
        case = _case(backend=eos, capped=True, saturated=True,
                     rows=1, steps=3, eos_ids=[0])
        paths = self._write_case("saturated", case)
        code, out, _ = self._run(self._inspect_argv(**paths))
        self.assertEqual(code, 0)
        step = json.loads(out)["rows"][0]["steps"][0]
        self.assertTrue(step["softcap_changed_winner"])
        self.assertEqual(step["selected_token_id"], 0)
        self.assertEqual(step["raw_ranking"]["argmax_token_id"], 1)
        self.assertEqual(
            step["selection_ranking"]["maximum_tie_count"], 2)
        for entry in step["selection_ranking"]["top"]:
            self.assertIs(type(entry["exact_value"]["numerator"]), int)
            self.assertIs(
                type(entry["exact_value"]["denominator"]), int)

    def test_quiet_and_retained_receipts_both_accepted(self):
        retained = gen.execute_generation(
            self.program, self.profile, self.tokens, self.parameters,
            retain_steps=True)
        retained_path = self._write("retained_report.json", retained)
        for index, path in enumerate((self.report_path, retained_path)):
            code, out, _ = self._run(
                self._inspect_argv(report_path=path))
            self.assertEqual(code, 0, index)
            inspected = json.loads(out)
            self.assertEqual(
                inspected["source_generation_execution_sha256"],
                (self.report, retained)[index]["execution_sha256"])
            self.assertEqual(
                inspected["source_generation_trace_final_sha256"],
                (self.report, retained)[index]["trace_final_sha256"])

    def test_false_flags_and_bad_bank_rejected_before_replay(self):
        code, out, _ = self._run(self._inspect_argv())
        self.assertEqual(code, 0)
        inspected = json.loads(out)
        for field in ("primitive_semantics_qualified",
                      "full_model_qualified",
                      "deployed_backend_correspondence_established",
                      "global_exactness_activation_allowed",
                      "native_comparison_performed",
                      "framework_arithmetic_fallback_used",
                      "semantic_interpretation_established",
                      "causal_attribution_established",
                      "tokenizer_decode_performed"):
            self.assertIs(inspected[field], False)
        original = self.parameters[FINAL_WEIGHT]
        cases = (
            {**self.parameters, "logits.last": original},
            {**self.parameters,
             FINAL_WEIGHT: make_bfloat16_snapshot(
                 [value ^ 0x0001 for value in original["bits"]],
                 original["shape"])},
            {name: value for name, value in self.parameters.items()
             if name != FINAL_WEIGHT})
        for index, parameters in enumerate(cases):
            parameters_path = self._write(f"bad_params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(gen.v14, "execute_connected") as cells:
                code, _, err = self._run(
                    self._inspect_argv(parameters_path=parameters_path,
                                       output=output))
            self.assertEqual(code, 1, index)
            cells.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_resealed_original_receipt_rejected_before_ranking(self):
        cases = []
        changed = copy.deepcopy(self.report)
        changed["step_reports"][0]["prefix_execution"]["target_snapshot"][
            "bits"][0][0][0] = 0
        cases.append(changed)
        changed = copy.deepcopy(self.report)
        changed["profile"]["source_sha256"][
            "standard_decoder_generation.py"] = "0" * 64
        cases.append(changed)
        changed = copy.deepcopy(self.report)
        changed["primitive_semantics_qualified"] = True
        cases.append(changed)
        for index, receipt in enumerate(cases):
            _rehash(receipt, "execution_sha256")
            receipt_path = self._write(f"forged_{index}.json", receipt)
            output = self.tmp / f"forged_out_{index}.json"
            with mock.patch.object(inspector, "_rank_logits") as rank:
                code, _, err = self._run(
                    self._inspect_argv(report_path=receipt_path,
                                       output=output))
            self.assertEqual(code, 1, index)
            rank.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_tampered_inspection_rejected_by_verifier(self):
        inspection = inspector.inspect_generation(
            self.program, self.profile, self.tokens, self.parameters,
            self.report, top_k=3)
        mutations = (
            lambda r: r["rows"][0]["steps"][0][
                "selection_ranking"]["top"][0][
                "exact_value"].__setitem__("numerator", 0),
            lambda r: r["rows"][0]["steps"][0][
                "selection_ranking"].__setitem__("maximum_tie_count", 0),
            lambda r: r["rows"][0]["steps"][0].__setitem__(
                "selected_token_id", 0),
            lambda r: r["rows"][0]["steps"][0].__setitem__(
                "softcap_changed_winner", True),
            lambda r: r.__setitem__(
                "semantic_interpretation_established", True),
            lambda r: r.__setitem__(
                "source_generation_execution_sha256", "0" * 64))
        for index, mutate in enumerate(mutations):
            changed = copy.deepcopy(inspection)
            mutate(changed)
            _rehash(changed, "inspection_sha256")
            changed_path = self._write(f"changed_{index}.json", changed)
            code, out, _ = self._run(
                self._inspect_verify_argv(changed_path, top_k=3))
            self.assertEqual(code, 1, index)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_unsupported_profile_and_duplicate_keys_rejected(self):
        forged = copy.deepcopy(self.profile)
        forged["profile_id"] = "standard-decoder-connected-cone-v14"
        _rehash(forged, "profile_sha256")
        forged_path = self._write("forged_profile.json", forged)
        output = self.tmp / "forged_profile_out.json"
        with mock.patch.object(inspector, "_rank_logits") as rank:
            code, _, err = self._run(
                self._inspect_argv(profile_path=forged_path,
                                   output=output))
        self.assertEqual(code, 1)
        rank.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())
        duplicate = self.tmp / "dup_report.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".inspect_generation") as inspect:
            code, _, err = self._run(
                self._inspect_argv(report_path=duplicate))
        self.assertEqual(code, 1)
        inspect.assert_not_called()
        self._assert_diagnostic(err)

    def test_output_guards_before_inspection(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".inspect_generation") as inspect:
            code, _, err = self._run(
                self._inspect_argv(output=output))
        self.assertEqual(code, 1)
        inspect.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        for index, alias in enumerate(
                (self.program_path, self.profile_path, self.tokens_path,
                 self.parameters_path, self.report_path)):
            original = alias.read_bytes()
            with mock.patch(
                    "bioprocess_runtime.standard_decoder_run"
                    ".inspect_generation") as inspect:
                code, _, err = self._run(
                    self._inspect_argv(output=alias))
            self.assertEqual(code, 1, index)
            inspect.assert_not_called()
            self._assert_diagnostic(err)
            self.assertEqual(alias.read_bytes(), original)
        malformed = self.tmp / "malformed_report.json"
        malformed.write_text("[1, 2, 3]", encoding="utf-8")
        blocked = self.tmp / "blocked_out.json"
        code, _, err = self._run(
            self._inspect_argv(report_path=malformed, output=blocked))
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(blocked.exists())


if __name__ == "__main__":
    unittest.main()
