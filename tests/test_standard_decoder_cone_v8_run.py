import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v7 as cone_v7
from bioprocess_runtime import standard_decoder_cone_v8 as cone_v8
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone_v7 import _biased_output_fixture
from tests.test_standard_decoder_execution import _nested, _rehash
from tests.test_standard_decoder_cone import ONE

TARGET = "layer.0.post_attention_residual"
O_PROJ = "model.layers.0.self_attn.o_proj.weight"


class StandardDecoderConeV8RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v8 = cone_v8.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 3})
        self.profile_v8_path = self._write("profile_v8.json",
                                           self.profile_v8)
        self.parameters_v8 = {
            name: self.bank[name]
            for name in self.profile_v8["parameter_commitments"]}
        self.parameters_v8_path = self._write("parameters_v8.json",
                                              self.parameters_v8)
        self.report_v8 = cone_v8.execute_connected(
            self.program, self.profile_v8, self.tokens,
            self.parameters_v8, retain_steps=True)
        self.report_v8_path = self._write("report_v8.json",
                                          self.report_v8)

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
                str(parameters_path or self.parameters_v8_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path):
        return ["cone-verify", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_cone_profile_v8_roundtrip(self):
        output = self.tmp / "cone_v8_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v8",
            "--output", str(output)])
        self.assertEqual(code, 0)
        profile = json.loads(out)
        self.assertEqual(profile, self.profile_v8)
        self.assertEqual(json.loads(output.read_text()),
                         self.profile_v8)
        self.assertEqual(profile["profile_id"], cone_v8.PROFILE_ID)
        self.assertIn(O_PROJ, profile["parameter_commitments"])

    def test_cone_execute_verify_autodispatch_v8(self):
        output = self.tmp / "connected_v8.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v8_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v8)
        self.assertEqual(json.loads(output.read_text()), self.report_v8)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(
            report["attention_residual_generated_in_this_run"])
        self.assertTrue(
            report["embedding_reused_from_same_fresh_execution"])
        self.assertTrue(
            report["each_reached_instruction_executed_once"])
        self.assertFalse(report["full_attention_qualified"])
        self.assertFalse(report["global_exactness_activation_allowed"])

        quiet_report = cone_v8.execute_connected(
            self.program, self.profile_v8, self.tokens,
            self.parameters_v8)
        quiet_path = self._write("report_quiet.json", quiet_report)
        for path in (self.report_v8_path, quiet_path):
            code, out, _ = self._run(
                self._verify_argv(self.profile_v8_path,
                                  self.parameters_v8_path, path))
            self.assertEqual(code, 0, path)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_biased_output_projection_prefix_path(self):
        program, bank = _biased_output_fixture()
        program_path = self._write("biased_program.json", program)
        profile = cone_v8.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        profile_path = self._write("biased_profile.json", profile)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("biased_params.json", parameters)
        expected = cone_v8.execute_connected(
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

    def test_bad_parameters_and_extra_keys_before_execution(self):
        altered = copy.deepcopy(self.parameters_v8)
        altered[O_PROJ] = dict(altered[O_PROJ], dtype="torch.float32")
        for index, parameters in enumerate((
                altered,
                dict(self.parameters_v8,
                     **{"hidden.0": self.bank[O_PROJ]}),
                dict(self.parameters_v8,
                     **{"layer.0.attention.projected":
                        self.bank[O_PROJ]}))):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    cone_v8, "_execute_node") as node_exec:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v8_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            node_exec.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v8)
        tampered["target_snapshot"]["bits"][0][0][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v8_path,
                              self.parameters_v8_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        tampered = copy.deepcopy(self.report_v8)
        tampered["each_reached_instruction_executed_once"] = False
        _rehash(tampered, "execution_sha256")
        flag_path = self._write("tampered_flag.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v8_path,
                              self.parameters_v8_path, flag_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_out.json"
        for target in ("layer.0.mlp.normalized", "hidden.1",
                       "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v8", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v8_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v8_path),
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
            "--target", "layer.0.attention.projected",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v7"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v7.PROFILE_ID)

        profile_v7 = cone_v7.make_connected_profile(
            self.program, "layer.0.attention.projected",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v7)
        forged["profile_id"] = cone_v8.PROFILE_ID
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

    def test_output_guards_run_before_v8_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v8") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v8_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v8") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v8_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
