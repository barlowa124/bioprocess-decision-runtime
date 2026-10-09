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
from bioprocess_runtime import standard_decoder_primitives as linear
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v14 import _selection_fixture
from tests.test_standard_decoder_cone_v15 import _softcap_fixture
from tests.test_standard_decoder_execution import _rehash

FINAL_WEIGHT = "model.norm.weight"


class StandardDecoderGenerationBatchEosRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0], [1]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile = batch.make_generation_profile(
            self.program, {"B": 2, "S": 1}, 3, [2])
        self.profile_path = self._write("profile.json", self.profile)
        self.parameters = {
            name: self.bank[name]
            for name in self.profile["parameter_commitments"]}
        self.parameters_path = self._write("parameters.json",
                                           self.parameters)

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

    def _execute_argv(self, profile_path=None, parameters_path=None,
                      program_path=None, tokens_path=None):
        return ["generation-eos-batch-execute", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path or self.profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_path)]

    def _verify_argv(self, report_path):
        return ["generation-eos-batch-verify", "--program",
                str(self.program_path), "--profile",
                str(self.profile_path), "--tokens",
                str(self.tokens_path), "--parameters",
                str(self.parameters_path), "--report",
                str(report_path)]

    def test_raw_ragged_profile_execute_verify_roundtrip(self):
        profile_out = self.tmp / "profile_out.json"
        code, out, _ = self._run([
            "generation-eos-batch-profile", "--program",
            str(self.program_path), "--batch-size", "2",
            "--sequence-length", "1", "--max-steps", "3",
            "--eos-token-ids", "2", "--output", str(profile_out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(profile_out.read_text()),
                         self.profile)
        self.assertEqual(json.loads(out), self.profile)

        expected = batch.execute_generation(
            self.program, self.profile, self.tokens, self.parameters,
            retain_steps=True)
        self.assertEqual(expected["generated_token_ids"],
                         [[1, 2], [2]])
        self.assertEqual(expected["final_token_ids"],
                         [[0, 1, 2], [1, 2]])
        self.assertEqual(expected["termination_reasons"],
                         ["eos", "eos"])
        output = self.tmp / "exec.json"
        code, out, _ = self._run(
            self._execute_argv() + ["--output", str(output),
                                    "--retain-steps"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)

        quiet = batch.execute_generation(
            self.program, self.profile, self.tokens, self.parameters)
        self.assertFalse(quiet["trace_retained"])
        quiet_path = self._write("quiet.json", quiet)
        code, out, _ = self._run(self._execute_argv())
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), quiet)

        report_path = self._write("report.json", expected)
        for path in (report_path, quiet_path):
            code, out, _ = self._run(self._verify_argv(path))
            self.assertEqual(code, 0, path)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_capped_and_boundary_roundtrips(self):
        program, bank = _softcap_fixture()
        program_path = self._write("cap_prog.json", program)
        profile = batch.make_generation_profile(
            program, {"B": 2, "S": 1}, 3, [2])
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        profile_path = self._write("cap_prof.json", profile)
        parameters_path = self._write("cap_params.json", parameters)
        expected = batch.execute_generation(
            program, profile, self.tokens, parameters,
            retain_steps=True)
        self.assertEqual(expected["generated_token_ids"],
                         [[1, 2], [2]])
        output = self.tmp / "cap_out.json"
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               program_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        report_path = self._write("cap_rep.json", expected)
        code, out, _ = self._run([
            "generation-eos-batch-verify", "--program",
            str(program_path), "--profile", str(profile_path),
            "--tokens", str(self.tokens_path), "--parameters",
            str(parameters_path), "--report", str(report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})
        single = [[0]]
        single_path = self._write("single_tokens.json", single)
        for index, batch_size in enumerate((1, 8)):
            tokens = single if batch_size == 1 else [[0]] * 8
            tokens_path = (single_path if batch_size == 1
                           else self._write("wide_tokens.json",
                                            tokens))
            profile = batch.make_generation_profile(
                self.program, {"B": batch_size, "S": 1}, 1, [1])
            parameters = {
                name: self.bank[name]
                for name in profile["parameter_commitments"]}
            profile_path = self._write(f"bound_prof_{index}.json",
                                       profile)
            parameters_path = self._write(f"bound_params_{index}.json",
                                          parameters)
            expected = batch.execute_generation(
                self.program, profile, tokens, parameters)
            self.assertEqual(expected["generated_token_ids"],
                             [[1]] * batch_size)
            output = self.tmp / f"bound_out_{index}.json"
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   tokens_path=tokens_path)
                + ["--output", str(output)])
            self.assertEqual(code, 0, batch_size)
            self.assertEqual(json.loads(out), expected)

    def test_profile_rejections_and_duplicate_keys(self):
        output = self.tmp / "blocked.json"
        cases = (
            ["--batch-size", "9", "--sequence-length", "1",
             "--max-steps", "3", "--eos-token-ids", "2"],
            ["--batch-size", "0", "--sequence-length", "1",
             "--max-steps", "3", "--eos-token-ids", "2"],
            ["--batch-size", "2", "--sequence-length", "1",
             "--max-steps", "0", "--eos-token-ids", "2"],
            ["--batch-size", "2", "--sequence-length", "1",
             "--max-steps", "9", "--eos-token-ids", "2"],
            ["--batch-size", "2", "--sequence-length", "1",
             "--max-steps", "3", "--eos-token-ids", "16"],
            ["--batch-size", "2", "--sequence-length", "1",
             "--max-steps", "3", "--eos-token-ids", "2", "2"],
        )
        for index, tail in enumerate(cases):
            code, _, err = self._run(
                ["generation-eos-batch-profile", "--program",
                 str(self.program_path)] + tail
                + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run(
            self._execute_argv(tokens_path=duplicate)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_bad_bank_and_forged_v17_rejected(self):
        original = self.parameters[FINAL_WEIGHT]
        cases = (
            {**self.parameters,
             FINAL_WEIGHT: dict(original, dtype="torch.float32")},
            {**self.parameters,
             FINAL_WEIGHT: make_bfloat16_snapshot(
                 [value ^ 0x0001 for value in original["bits"]],
                 original["shape"])},
            {name: value for name, value in self.parameters.items()
             if name != FINAL_WEIGHT},
            {**self.parameters, "logits.last": original})
        for index, parameters in enumerate(cases):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    batch.eos, "execute_generation") as rows:
                code, _, err = self._run(
                    self._execute_argv(
                        parameters_path=parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            rows.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        forged = copy.deepcopy(
            eos.make_generation_profile(
                self.program, {"B": 1, "S": 1}, 3, [2]))
        forged["profile_id"] = batch.PROFILE_ID
        _rehash(forged, "profile_sha256")
        forged_path = self._write("forged.json", forged)
        output = self.tmp / "forged_out.json"
        with mock.patch.object(
                batch.eos, "execute_generation") as rows:
            code, _, err = self._run(
                self._execute_argv(profile_path=forged_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        rows.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_tampered_report_and_later_row_failure(self):
        report = batch.execute_generation(
            self.program, self.profile, self.tokens, self.parameters)
        for field, value in (
                ("termination_reasons", ["max_steps", "eos"]),
                ("generated_token_ids", [[0], [0]]),
                ("steps_completed_per_row", [3, 3]),
                ("no_padding_used", False),
                ("full_generation_qualified", True)):
            changed = copy.deepcopy(report)
            changed[field] = value
            _rehash(changed, "execution_sha256")
            changed_path = self._write(f"changed_{field}.json",
                                       changed)
            code, out, _ = self._run(self._verify_argv(changed_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})
        calls = []
        real = eos.execute_generation

        def failing(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise linear.UnsupportedCandidateArithmetic(
                    "second row domain failure")
            return real(*args, **kwargs)

        partial = self.tmp / "partial_out.json"
        with mock.patch.object(batch.eos, "execute_generation",
                               side_effect=failing):
            code, _, err = self._run(
                self._execute_argv() + ["--output", str(partial)])
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)
        self._assert_diagnostic(err)
        self.assertFalse(partial.exists())

    def test_output_guards_before_batch_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_generation_eos_batch") as core:
            code, _, err = self._run(
                self._execute_argv() + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        tokens_bytes = self.tokens_path.read_bytes()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_generation_eos_batch") as core:
            code, _, err = self._run(
                self._execute_argv()
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(self.tokens_path.read_bytes(), tokens_bytes)
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".make_generation_profile_eos_batch") as maker:
            code, _, err = self._run([
                "generation-eos-batch-profile", "--program",
                str(self.program_path), "--batch-size", "2",
                "--sequence-length", "1", "--max-steps", "3",
                "--eos-token-ids", "2", "--output", str(output)])
        self.assertEqual(code, 1)
        maker.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)

    def test_existing_generation_commands_unchanged(self):
        eos_profile = eos.make_generation_profile(
            self.program, {"B": 1, "S": 1}, 3, [2])
        eos_path = self._write("v17_profile.json", eos_profile)
        parameters = {name: self.bank[name]
                      for name in eos_profile["parameter_commitments"]}
        parameters_path = self._write("v17_params.json", parameters)
        output = self.tmp / "v17_out.json"
        code, _, err = self._run([
            "generation-eos-execute", "--program",
            str(self.program_path), "--profile", str(eos_path),
            "--tokens", str(self.tokens_path), "--parameters",
            str(parameters_path), "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

        v16_profile = gen.make_generation_profile(
            self.program, {"B": 2, "S": 1}, 3)
        v16_path = self._write("v16_profile.json", v16_profile)
        output = self.tmp / "v16_out.json"
        code, out, _ = self._run([
            "generation-execute", "--program", str(self.program_path),
            "--profile", str(v16_path), "--tokens",
            str(self.tokens_path), "--parameters",
            str(self.parameters_path), "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["steps_completed"], 3)


if __name__ == "__main__":
    unittest.main()
