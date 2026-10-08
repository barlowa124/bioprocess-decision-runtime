import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime.standard_decoder_cone import (
    execute_connected,
    make_connected_profile,
)
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone import _connected_fixture
from tests.test_standard_decoder_execution import _nested, _rehash

ROOT = Path(__file__).resolve().parent.parent
ONE = 0x3F80


class StandardDecoderConeRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _connected_fixture()
        self.tokens = [[0, 1, 2, 0]]
        self.program_path = self._write("program.json", self.program)
        self.profile = make_connected_profile(
            self.program, "layer.0.query.flat", {"B": 1, "S": 4})
        self.profile_path = self._write("profile.json", self.profile)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.parameters = {name: self.bank[name]
                           for name in self.profile["parameter_commitments"]}
        self.parameters_path = self._write("parameters.json",
                                           self.parameters)
        self.report = execute_connected(
            self.program, self.profile, self.tokens, self.parameters)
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

    def _cone_execute_argv(self, output=None):
        argv = ["cone-execute", "--program", str(self.program_path),
                "--profile", str(self.profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(self.parameters_path)]
        if output is not None:
            argv += ["--output", str(output)]
        return argv

    def test_cone_profile_command_writes_expected_profile(self):
        output = self.tmp / "cone_profile.json"
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "4",
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.profile)
        self.assertEqual(json.loads(output.read_text()), self.profile)

    def test_cone_execute_roundtrips_api_result(self):
        output = self.tmp / "connected.json"
        code, out, _ = self._run(
            self._cone_execute_argv(output))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.report)
        report = json.loads(output.read_text())
        self.assertEqual(report, self.report)
        self.assertTrue(report["token_rooted_candidate_execution"])
        self.assertTrue(report["all_target_dependencies_executed"])
        self.assertFalse(report["global_exactness_activation_allowed"])

    def test_cone_execute_retain_steps_propagates(self):
        code, out, _ = self._run(
            self._cone_execute_argv() + ["--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(all(report["operation_reports"][node_id]
                            ["candidate_result"]["steps"]
                            for node_id in report["operation_reports"]))

    def test_cone_verify_accepts_fresh_report(self):
        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_path),
            "--report", str(self.report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_cone_verify_rejects_tampered_and_token_mismatch(self):
        tampered = copy.deepcopy(self.report)
        tampered["trace"][0]["previous_trace_sha256"] = "0" * 64
        _rehash(tampered["trace"][0], "trace_sha256")
        _rehash(tampered, "execution_sha256")
        path = self._write("tampered.json", tampered)
        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(self.parameters_path),
            "--report", str(path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        other_tokens = self._write("other_tokens.json", [[1, 0, 2, 0]])
        code, out, _ = self._run([
            "cone-verify", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--tokens", str(other_tokens),
            "--parameters", str(self.parameters_path),
            "--report", str(self.report_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_unsupported_target_diagnostic_without_output(self):
        output = self.tmp / "cone_profile.json"
        code, _, err = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "selected_token_id",
            "--batch-size", "1", "--sequence-length", "4",
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_existing_output_and_same_path_reject_before_core(self):
        for target, command in (
                ("make_connected_profile",
                 ["cone-profile", "--program", str(self.program_path),
                  "--target", "hidden.0",
                  "--batch-size", "1", "--sequence-length", "4"]),
                ("execute_connected", self._cone_execute_argv())):
            output = self.tmp / "existing.json"
            output.write_text("KEEP", encoding="utf-8")
            with mock.patch(
                    f"bioprocess_runtime.standard_decoder_run.{target}"
                    ) as core:
                code, _, err = self._run(
                    command + ["--output", str(output)])
            self.assertEqual(code, 1)
            core.assert_not_called()
            self.assertEqual(output.read_text(), "KEEP")
            self._assert_diagnostic(err)
            output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected") as core:
            code, _, err = self._run(
                self._cone_execute_argv(self.tokens_path))
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)

    def test_boundary_activation_in_bank_rejected(self):
        altered = copy.deepcopy(self.parameters)
        altered["hidden.0"] = make_bfloat16_snapshot(
            _nested([1, 4, 8], ONE), [1, 4, 8])
        altered_path = self._write("altered_parameters.json", altered)
        output = self.tmp / "connected.json"
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--tokens", str(self.tokens_path),
            "--parameters", str(altered_path),
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_malformed_tokens_missing_and_duplicate_json(self):
        for payload in ("{", "[1, 2, 3]", '[[0, 1, 2], [0]]',
                        '{"a": 1, "a": 2}'):
            path = self.tmp / "bad_tokens.json"
            path.write_text(payload, encoding="utf-8")
            output = self.tmp / "connected.json"
            code, _, err = self._run([
                "cone-execute", "--program", str(self.program_path),
                "--profile", str(self.profile_path),
                "--tokens", str(path),
                "--parameters", str(self.parameters_path),
                "--output", str(output)])
            self.assertEqual(code, 1, payload)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--tokens", str(self.tmp / "absent.json"),
            "--parameters", str(self.parameters_path)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

    def test_module_help_lists_all_commands_without_framework(self):
        script = (
            "import sys, runpy;"
            "sys.modules['torch'] = None;"
            "sys.modules['numpy'] = None;"
            "sys.argv = ['standard_decoder_run', '--help'];"
            "runpy.run_module('bioprocess_runtime.standard_decoder_run',"
            " run_name='__main__')")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for command in ("profile", "execute", "verify", "cone-profile",
                        "cone-execute", "cone-verify"):
            self.assertIn(command, completed.stdout)


if __name__ == "__main__":
    unittest.main()
