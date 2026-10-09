import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v8 as cone_v8
from bioprocess_runtime import standard_decoder_cone_v9 as cone_v9
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone_v7 import _biased_output_fixture
from tests.test_standard_decoder_execution import _rehash

TARGET = "layer.0.mlp.normalized"
NORM_WEIGHT = "model.layers.0.post_attention_layernorm.weight"


class StandardDecoderConeV9RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v9 = cone_v9.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 3})
        self.profile_v9_path = self._write("profile_v9.json",
                                           self.profile_v9)
        self.parameters_v9 = {
            name: self.bank[name]
            for name in self.profile_v9["parameter_commitments"]}
        self.parameters_v9_path = self._write("parameters_v9.json",
                                              self.parameters_v9)
        self.report_v9 = cone_v9.execute_connected(
            self.program, self.profile_v9, self.tokens,
            self.parameters_v9, retain_steps=True)
        self.report_v9_path = self._write("report_v9.json",
                                          self.report_v9)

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
                str(parameters_path or self.parameters_v9_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path):
        return ["cone-verify", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_cone_profile_v9_roundtrip(self):
        output = self.tmp / "cone_v9_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v9",
            "--output", str(output)])
        self.assertEqual(code, 0)
        profile = json.loads(out)
        self.assertEqual(profile, self.profile_v9)
        self.assertEqual(json.loads(output.read_text()),
                         self.profile_v9)
        self.assertEqual(profile["profile_id"], cone_v9.PROFILE_ID)
        self.assertIn(NORM_WEIGHT, profile["parameter_commitments"])

    def test_cone_execute_verify_autodispatch_v9(self):
        output = self.tmp / "connected_v9.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v9_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v9)
        self.assertEqual(json.loads(output.read_text()), self.report_v9)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(
            report["residual_reused_from_same_fresh_prefix"])
        self.assertTrue(
            report["each_reached_instruction_executed_once"])
        self.assertFalse(report["full_attention_qualified"])
        self.assertFalse(report["global_exactness_activation_allowed"])

        quiet_report = cone_v9.execute_connected(
            self.program, self.profile_v9, self.tokens,
            self.parameters_v9)
        quiet_path = self._write("report_quiet.json", quiet_report)
        for path in (self.report_v9_path, quiet_path):
            code, out, _ = self._run(
                self._verify_argv(self.profile_v9_path,
                                  self.parameters_v9_path, path))
            self.assertEqual(code, 0, path)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_biased_prefix_path_accepted(self):
        program, bank = _biased_output_fixture()
        program_path = self._write("biased_program.json", program)
        profile = cone_v9.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        profile_path = self._write("biased_profile.json", profile)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("biased_params.json", parameters)
        expected = cone_v9.execute_connected(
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

    def test_bad_bank_rejected_before_prefix(self):
        wrong_dtype = copy.deepcopy(self.parameters_v9)
        wrong_dtype[NORM_WEIGHT] = dict(
            wrong_dtype[NORM_WEIGHT], dtype="torch.float32")
        wrong_bytes = copy.deepcopy(self.parameters_v9)
        original = self.parameters_v9[NORM_WEIGHT]
        wrong_bytes[NORM_WEIGHT] = make_bfloat16_snapshot(
            [bits ^ 0x0001 for bits in original["bits"]],
            original["shape"])
        missing = {name: value for name, value in
                   self.parameters_v9.items() if name != NORM_WEIGHT}
        extra_residual = dict(
            self.parameters_v9,
            **{"layer.0.post_attention_residual":
               self.parameters_v9[NORM_WEIGHT]})
        extra_normalized = dict(
            self.parameters_v9,
            **{TARGET: self.parameters_v9[NORM_WEIGHT]})
        for index, parameters in enumerate((
                wrong_dtype, wrong_bytes, missing,
                extra_residual, extra_normalized)):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    cone_v9.v8, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v9_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v9)
        tampered["target_snapshot"]["bits"][0][0][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v9_path,
                              self.parameters_v9_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        tampered = copy.deepcopy(self.report_v9)
        tampered["residual_reused_from_same_fresh_prefix"] = False
        _rehash(tampered, "execution_sha256")
        flag_path = self._write("tampered_flag.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v9_path,
                              self.parameters_v9_path, flag_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_out.json"
        for target in ("layer.0.mlp.gate", "layer.0.mlp.up",
                       "layer.0.mlp.product", "hidden.1",
                       "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v9", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v9_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v9_path),
            "--output", str(output)])
        self.assertEqual(code, 1)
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
            "--target", "layer.0.post_attention_residual",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v8"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v8.PROFILE_ID)

        profile_v8 = cone_v8.make_connected_profile(
            self.program, "layer.0.post_attention_residual",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v8)
        forged["profile_id"] = cone_v9.PROFILE_ID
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

    def test_output_guards_run_before_v9_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v9") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v9_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v9") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v9_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
