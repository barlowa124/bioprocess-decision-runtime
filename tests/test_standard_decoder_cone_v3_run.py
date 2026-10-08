import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v2 as cone_v2
from bioprocess_runtime import standard_decoder_cone_v3 as cone_v3
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_execution import _nested, _rehash
from tests.test_standard_decoder_cone import ONE


class StandardDecoderConeV3RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v3 = cone_v3.make_connected_profile(
            self.program, "layer.0.query.rotary", {"B": 1, "S": 3})
        self.profile_v3_path = self._write("profile_v3.json",
                                           self.profile_v3)
        self.parameters_v3 = {
            name: self.bank[name]
            for name in self.profile_v3["parameter_commitments"]}
        self.parameters_v3_path = self._write("parameters_v3.json",
                                              self.parameters_v3)
        self.report_v3 = cone_v3.execute_connected(
            self.program, self.profile_v3, self.tokens,
            self.parameters_v3, retain_steps=True)
        self.report_v3_path = self._write("report_v3.json",
                                          self.report_v3)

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
                str(parameters_path or self.parameters_v3_path)]

    def test_cone_profile_v3_roundtrips_api_profile(self):
        output = self.tmp / "cone_v3_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.rotary",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v3",
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.profile_v3)
        self.assertEqual(json.loads(output.read_text()), self.profile_v3)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v3.PROFILE_ID)

    def test_cone_execute_verify_autodispatch_v3(self):
        output = self.tmp / "connected_v3.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v3_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v3)
        self.assertEqual(json.loads(output.read_text()), self.report_v3)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(report["rotary_tables_generated_in_this_run"])
        self.assertFalse(report["global_exactness_activation_allowed"])

        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_v3_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_v3_path),
            "--report", str(self.report_v3_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_v3_repeated_key_target_reachable(self):
        profile = cone_v3.make_connected_profile(
            self.program, "layer.0.key.repeated", {"B": 1, "S": 3})
        profile_path = self._write("key_repeated_profile.json", profile)
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("key_repeated_params.json",
                                      parameters)
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["target_snapshot"],
                         cone_v3.execute_connected(
                             self.program, profile, self.tokens,
                             parameters)["target_snapshot"])

    def test_bad_f32_frequency_payload_rejected(self):
        for tag in ("dtype", "format"):
            altered = copy.deepcopy(self.parameters_v3)
            name = "model.rotary_emb.inv_freq"
            altered[name] = dict(
                altered[name],
                **{tag: ("torch.bfloat16" if tag == "dtype"
                         else "bfloat16_tensor_bits_le_v1")})
            parameters_path = self._write(f"bad_{tag}.json", altered)
            output = self.tmp / f"bad_{tag}_out.json"
            code, _, err = self._run(
                self._execute_argv(self.profile_v3_path, parameters_path)
                + ["--output", str(output)])
            self.assertEqual(code, 1, tag)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_angle_domain_rejected_before_table_candidate(self):
        profile = cone_v3.make_connected_profile(
            self.program, "layer.0.query.rotary", {"B": 1, "S": 34})
        profile_path = self._write("wide_profile.json", profile)
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("wide_params.json", parameters)
        tokens_path = self._write("wide_tokens.json", [[0] * 34])
        output = self.tmp / "wide_out.json"
        with mock.patch.object(
                cone_v3.rotary, "rotary_table_candidate") as table:
            code, _, err = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   tokens_path) + ["--output",
                                                   str(output)])
        self.assertEqual(code, 1)
        table.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_supplied_cosine_table_rejected(self):
        altered = copy.deepcopy(self.parameters_v3)
        altered["rotary.global.cosine"] = {
            "format": "bfloat16_tensor_bits_le_v1",
            "dtype": "torch.bfloat16", "shape": [1, 3, 4],
            "bits": _nested([1, 3, 4], ONE),
            "sha256": "0" * 64, "numel": 12}
        parameters_path = self._write("extra_params.json", altered)
        output = self.tmp / "extra_out.json"
        code, _, err = self._run(
            self._execute_argv(self.profile_v3_path, parameters_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_unsupported_target_and_older_versions_unchanged(self):
        output = self.tmp / "blocked.json"
        code, _, err = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "selected_token_id",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v3", "--output", str(output)])
        self.assertEqual(code, 1)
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
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v2"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v2.PROFILE_ID)

    def test_forged_v2_profile_relabeled_v3_rejected(self):
        profile_v2 = cone_v2.make_connected_profile(
            self.program, "layer.0.query.flat", {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v2)
        forged["profile_id"] = cone_v3.PROFILE_ID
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

    def test_output_guards_run_before_v3_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v3") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v3_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v3") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v3_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
