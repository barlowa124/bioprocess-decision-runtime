import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v4 as cone_v4
from bioprocess_runtime import standard_decoder_cone_v5 as cone_v5
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone import ONE
from tests.test_standard_decoder_execution import _nested, _rehash

TARGET = "layer.0.attention.probability"


class StandardDecoderConeV5RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v5 = cone_v5.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 3})
        self.profile_v5_path = self._write("profile_v5.json",
                                           self.profile_v5)
        self.parameters_v5 = {
            name: self.bank[name]
            for name in self.profile_v5["parameter_commitments"]}
        self.parameters_v5_path = self._write("parameters_v5.json",
                                              self.parameters_v5)
        self.report_v5 = cone_v5.execute_connected(
            self.program, self.profile_v5, self.tokens,
            self.parameters_v5, retain_steps=True)
        self.report_v5_path = self._write("report_v5.json",
                                          self.report_v5)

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

    def _execute_argv(self, profile_path, parameters_path=None,
                      tokens_path=None):
        return ["cone-execute", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_v5_path)]

    def test_cone_profile_v5_roundtrips_api_profile(self):
        output = self.tmp / "cone_v5_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v5",
            "--output", str(output)])
        self.assertEqual(code, 0)
        profile = json.loads(out)
        self.assertEqual(profile, self.profile_v5)
        self.assertEqual(json.loads(output.read_text()),
                         self.profile_v5)
        self.assertEqual(profile["profile_id"], cone_v5.PROFILE_ID)
        self.assertNotEqual(
            profile["required_instruction_ids"],
            profile["canonical_required_instruction_ids"])

    def test_cone_execute_verify_autodispatch_v5(self):
        output = self.tmp / "connected_v5.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v5_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v5)
        self.assertEqual(json.loads(output.read_text()), self.report_v5)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(report["probabilities_generated_in_this_run"])
        self.assertTrue(report["causal_mask_generated_in_this_run"])
        self.assertTrue(
            report["mask_branch_evaluated_after_score_prefix"])
        self.assertFalse(report["global_exactness_activation_allowed"])

        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_v5_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_v5_path),
            "--report", str(self.report_v5_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

        quiet_report = cone_v5.execute_connected(
            self.program, self.profile_v5, self.tokens,
            self.parameters_v5)
        quiet_path = self._write("report_quiet.json", quiet_report)
        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_v5_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_v5_path),
            "--report", str(quiet_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_multibatch_mask_stays_singleton(self):
        profile = cone_v5.make_connected_profile(
            self.program, TARGET, {"B": 2, "S": 3})
        profile_path = self._write("multi_profile.json", profile)
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("multi_params.json", parameters)
        tokens_path = self._write("multi_tokens.json",
                                  [[0, 1, 2], [0, 1, 2]])
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               tokens_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["target_snapshot"]["shape"],
                         [2, 2, 3, 3])

    def test_external_probability_bank_rejected(self):
        altered = copy.deepcopy(self.parameters_v5)
        altered[TARGET] = make_bfloat16_snapshot(
            _nested([1, 2, 3, 3], ONE), [1, 2, 3, 3])
        parameters_path = self._write("extra_bank.json", altered)
        output = self.tmp / "extra_out.json"
        code, _, err = self._run(
            self._execute_argv(self.profile_v5_path, parameters_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_rehashed_tampered_report_rejected(self):
        tampered = copy.deepcopy(self.report_v5)
        tampered["probabilities_generated_in_this_run"] = False
        _rehash(tampered, "execution_sha256")
        tampered_path = self._write("tampered.json", tampered)
        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_v5_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_v5_path),
            "--report", str(tampered_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_unsupported_targets_and_older_versions(self):
        output = self.tmp / "blocked.json"
        for target in ("selected_token_id",
                       "layer.0.attention.head_output"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v5", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.attention.unscaled_scores",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v4"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v4.PROFILE_ID)

    def test_forged_v4_profile_relabeled_v5_rejected(self):
        profile_v4 = cone_v4.make_connected_profile(
            self.program, "layer.0.attention.unscaled_scores",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v4)
        forged["profile_id"] = cone_v5.PROFILE_ID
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

    def test_output_guards_run_before_v5_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v5") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v5_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v5") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v5_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
