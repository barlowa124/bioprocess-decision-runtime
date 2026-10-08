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
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone import _connected_fixture
from tests.test_standard_decoder_execution import _rehash


class StandardDecoderConeV2RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _connected_fixture()
        self.tokens = [[0, 1, 2, 0]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v2 = cone_v2.make_connected_profile(
            self.program, "layer.0.query.heads", {"B": 1, "S": 4})
        self.profile_v2_path = self._write("profile_v2.json",
                                           self.profile_v2)
        self.parameters_v2 = {
            name: self.bank[name]
            for name in self.profile_v2["parameter_commitments"]}
        self.parameters_v2_path = self._write("parameters_v2.json",
                                              self.parameters_v2)
        self.report_v2 = cone_v2.execute_connected(
            self.program, self.profile_v2, self.tokens, self.parameters_v2)
        self.report_v2_path = self._write("report_v2.json", self.report_v2)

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

    def test_cone_profile_v2_returns_api_profile(self):
        output = self.tmp / "cone_v2_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.heads",
            "--batch-size", "1", "--sequence-length", "4",
            "--profile-version", "v2",
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.profile_v2)
        self.assertEqual(json.loads(output.read_text()), self.profile_v2)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v2.PROFILE_ID)

    def test_default_cone_profile_remains_v1(self):
        expected = cone_v1.make_connected_profile(
            self.program, "layer.0.query.flat", {"B": 1, "S": 4})
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "4"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)

    def test_cone_execute_and_verify_autodispatch_v2(self):
        output = self.tmp / "connected_v2.json"
        code, out, _ = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v2_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_v2_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.report_v2)
        self.assertEqual(json.loads(output.read_text()), self.report_v2)

        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_v2_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_v2_path),
            "--report", str(self.report_v2_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_head_target_rejected_under_default_v1(self):
        output = self.tmp / "cone_profile.json"
        code, _, err = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.heads",
            "--batch-size", "1", "--sequence-length", "4",
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_positions_profile_runs_with_empty_bank(self):
        profile = cone_v2.make_connected_profile(
            self.program, "position_ids", {"B": 2, "S": 3})
        self.assertEqual(profile["parameter_commitments"], {})
        profile_path = self._write("positions_profile.json", profile)
        tokens_path = self._write("positions_tokens.json",
                                  [[0, 1, 2], [2, 1, 0]])
        parameters_path = self._write("positions_parameters.json", {})
        code, out, _ = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(profile_path),
            "--tokens", str(tokens_path),
            "--parameters", str(parameters_path)])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["target_snapshot"]["shape"], [1, 3])
        self.assertEqual(report, cone_v2.execute_connected(
            self.program, profile, [[0, 1, 2], [2, 1, 0]], {}))

    def test_unknown_and_missing_profile_id_rejected_before_execute(self):
        for forged in ("bogus", None):
            profile = copy.deepcopy(self.profile_v2)
            if forged is None:
                del profile["profile_id"]
            else:
                profile["profile_id"] = forged
            _rehash(profile, "profile_sha256")
            profile_path = self._write(f"forged_{forged}.json", profile)
            output = self.tmp / f"out_{forged}.json"
            code, _, err = self._run([
                "cone-execute", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(self.parameters_v2_path),
                "--output", str(output)])
            self.assertEqual(code, 1, forged)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_cross_version_forged_profile_id_rejected_by_core(self):
        profile_v1 = cone_v1.make_connected_profile(
            self.program, "layer.0.query.flat", {"B": 1, "S": 4})
        parameters_v1 = {name: self.bank[name]
                         for name in profile_v1["parameter_commitments"]}
        cases = []
        forged = copy.deepcopy(profile_v1)
        forged["profile_id"] = cone_v2.PROFILE_ID
        _rehash(forged, "profile_sha256")
        cases.append((forged, parameters_v1))
        forged = copy.deepcopy(self.profile_v2)
        forged["profile_id"] = cone_v1.PROFILE_ID
        _rehash(forged, "profile_sha256")
        cases.append((forged, self.parameters_v2))
        for index, (profile, parameters) in enumerate(cases):
            profile_path = self._write(f"cross_{index}.json", profile)
            parameters_path = self._write(f"cross_params_{index}.json",
                                          parameters)
            output = self.tmp / f"cross_out_{index}.json"
            code, _, err = self._run([
                "cone-execute", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path),
                "--output", str(output)])
            self.assertEqual(code, 1, index)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_output_guards_run_before_v2_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        argv = ["cone-execute", "--program", str(self.program_path),
                "--profile", str(self.profile_v2_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(self.parameters_v2_path),
                "--output", str(output)]
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v2") as core:
            code, _, err = self._run(argv)
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        code, _, err = self._run(argv[:-1] + [str(self.tokens_path)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)

    def test_v1_profile_still_dispatches_v1_backend(self):
        profile_v1 = cone_v1.make_connected_profile(
            self.program, "layer.0.query.flat", {"B": 1, "S": 4})
        profile_path = self._write("profile_v1.json", profile_v1)
        parameters = {name: self.bank[name]
                      for name in profile_v1["parameter_commitments"]}
        parameters_path = self._write("parameters_v1.json", parameters)
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v2") as v2_core:
            code, out, _ = self._run([
                "cone-execute", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path)])
        v2_core.assert_not_called()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), cone_v1.execute_connected(
            self.program, profile_v1, self.tokens, parameters))


if __name__ == "__main__":
    unittest.main()
