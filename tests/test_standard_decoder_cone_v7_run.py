import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v6 as cone_v6
from bioprocess_runtime import standard_decoder_cone_v7 as cone_v7
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone import ONE
from tests.test_standard_decoder_cone_v7 import _biased_output_fixture
from tests.test_standard_decoder_execution import _nested, _rehash

TARGET = "layer.0.attention.projected"
O_PROJ = "model.layers.0.self_attn.o_proj.weight"
O_BIAS = "model.layers.0.self_attn.o_proj.bias"


class StandardDecoderConeV7RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v7 = cone_v7.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 3})
        self.profile_v7_path = self._write("profile_v7.json",
                                           self.profile_v7)
        self.parameters_v7 = {
            name: self.bank[name]
            for name in self.profile_v7["parameter_commitments"]}
        self.parameters_v7_path = self._write("parameters_v7.json",
                                              self.parameters_v7)
        self.report_v7 = cone_v7.execute_connected(
            self.program, self.profile_v7, self.tokens,
            self.parameters_v7, retain_steps=True)
        self.report_v7_path = self._write("report_v7.json",
                                          self.report_v7)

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

    def _execute_argv(self, profile_path, parameters_path=None):
        return ["cone-execute", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_v7_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path):
        return ["cone-verify", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_cone_profile_v7_unbiased_roundtrip(self):
        output = self.tmp / "cone_v7_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v7",
            "--output", str(output)])
        self.assertEqual(code, 0)
        profile = json.loads(out)
        self.assertEqual(profile, self.profile_v7)
        self.assertEqual(json.loads(output.read_text()),
                         self.profile_v7)
        self.assertEqual(profile["profile_id"], cone_v7.PROFILE_ID)
        self.assertNotEqual(
            profile["required_instruction_ids"],
            profile["canonical_required_instruction_ids"])
        self.assertIn(O_PROJ, profile["parameter_commitments"])
        self.assertNotIn(O_BIAS, profile["parameter_commitments"])

    def test_cone_execute_verify_autodispatch_v7(self):
        output = self.tmp / "connected_v7.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v7_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v7)
        self.assertEqual(json.loads(output.read_text()), self.report_v7)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(
            report["attention_output_projection_generated_in_this_run"])
        self.assertTrue(report["probabilities_generated_in_this_run"])
        self.assertTrue(report["rotary_tables_generated_in_this_run"])
        self.assertFalse(report["full_attention_qualified"])
        self.assertFalse(report["global_exactness_activation_allowed"])

        quiet_report = cone_v7.execute_connected(
            self.program, self.profile_v7, self.tokens,
            self.parameters_v7)
        quiet_path = self._write("report_quiet.json", quiet_report)
        for path in (self.report_v7_path, quiet_path):
            code, out, _ = self._run(
                self._verify_argv(self.profile_v7_path,
                                  self.parameters_v7_path, path))
            self.assertEqual(code, 0, path)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_biased_output_projection_path(self):
        program, bank = _biased_output_fixture()
        program_path = self._write("biased_program.json", program)
        profile = cone_v7.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        self.assertIn(O_BIAS, profile["parameter_commitments"])
        profile_path = self._write("biased_profile.json", profile)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("biased_params.json", parameters)
        expected = cone_v7.execute_connected(
            program, profile, self.tokens, parameters,
            retain_steps=True)

        output = self.tmp / "biased_out.json"
        code, out, _ = self._run([
            "cone-execute", "--program", str(program_path),
            "--profile", str(profile_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(parameters_path),
            "--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)

        report_path = self._write("biased_report.json", expected)
        code, out, _ = self._run([
            "cone-verify", "--program", str(program_path),
            "--profile", str(profile_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(parameters_path),
            "--report", str(report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_bad_projection_parameters_rejected_before_prefix(self):
        cases = [(self.program, self.parameters_v7, O_PROJ, "dtype")]
        program, bank = _biased_output_fixture()
        profile = cone_v7.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        biased_parameters = {name: bank[name]
                             for name in profile["parameter_commitments"]}
        cases.append((program, biased_parameters, O_BIAS, "dtype"))
        for index, (program, parameters, name, field) in enumerate(
                cases):
            program_path = self._write(f"prog_{index}.json", program)
            profile_path = self._write(f"prof_{index}.json", profile
                                       if index else self.profile_v7)
            altered = copy.deepcopy(parameters)
            altered[name] = dict(altered[name], dtype="torch.float32")
            parameters_path = self._write(f"params_{index}.json",
                                          altered)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    cone_v7.v6, "execute_connected") as prefix:
                code, _, err = self._run([
                    "cone-execute", "--program", str(program_path),
                    "--profile", str(profile_path),
                    "--tokens", str(self.tokens_path),
                    "--parameters", str(parameters_path),
                    "--output", str(output)])
            self.assertEqual(code, 1, name)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_external_projected_bank_and_targets_rejected(self):
        altered = copy.deepcopy(self.parameters_v7)
        altered[TARGET] = make_bfloat16_snapshot(
            _nested([1, 3, 8], ONE), [1, 3, 8])
        parameters_path = self._write("extra_bank.json", altered)
        output = self.tmp / "extra_out.json"
        code, _, err = self._run(
            self._execute_argv(self.profile_v7_path, parameters_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

        for target in ("hidden.1", "hidden.final",
                       "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v7", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_older_versions_and_forgery_unchanged(self):
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.attention.concatenated",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v6"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v6.PROFILE_ID)

        profile_v6 = cone_v6.make_connected_profile(
            self.program, "layer.0.attention.concatenated",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v6)
        forged["profile_id"] = cone_v7.PROFILE_ID
        _rehash(forged, "profile_sha256")
        forged_path = self._write("forged_profile.json", forged)
        parameters = {name: self.bank[name]
                      for name in forged["parameter_commitments"]}
        parameters_path = self._write("forged_params.json", parameters)
        output = self.tmp / "forged_out.json"
        code, _, err = self._run(
            self._execute_argv(forged_path, parameters_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_output_guards_run_before_v7_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v7") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v7_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v7") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v7_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
