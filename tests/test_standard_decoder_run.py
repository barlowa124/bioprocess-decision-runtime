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

from bioprocess_runtime.standard_decoder_execution import (
    execute_candidate_instruction,
    make_bfloat16_snapshot,
    make_instruction_profile,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_execution import _fixture, _nested, _rehash

ROOT = Path(__file__).resolve().parent.parent
ONE = 0x3F80


class StandardDecoderRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.snapshots = _fixture()
        self.node = next(node for node in self.program["instructions"]
                         if node["opcode"] == "LINEAR_BIAS")
        self.program_path = self._write("program.json", self.program)
        self.profile = make_instruction_profile(
            self.program, self.node["id"], {"B": 1, "S": 2})
        self.profile_path = self._write("profile.json", self.profile)
        name, shape = next(iter(self.profile["input_shapes"].items()))
        self.inputs = {name: make_bfloat16_snapshot(
            _nested(shape, ONE), shape)}
        self.parameters = {name: copy.deepcopy(self.snapshots[name])
                           for name in self.node["parameter_refs"]}
        self.inputs_path = self._write("inputs.json", self.inputs)
        self.parameters_path = self._write("parameters.json",
                                           self.parameters)
        self.report = execute_candidate_instruction(
            self.program, self.profile, self.inputs, self.parameters)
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

    def test_profile_command_writes_expected_profile(self):
        output = self.tmp / "profile_out.json"
        code, out, _ = self._run([
            "profile", "--program", str(self.program_path),
            "--instruction", self.node["id"],
            "--batch-size", "1", "--sequence-length", "2",
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.profile)
        self.assertEqual(json.loads(output.read_text()), self.profile)

    def test_execute_command_roundtrips_api_result(self):
        output = self.tmp / "execution.json"
        code, out, _ = self._run([
            "execute", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.inputs_path),
            "--parameters", str(self.parameters_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.report)
        self.assertEqual(json.loads(output.read_text()), self.report)
        report = json.loads(output.read_text())
        self.assertFalse(report["trace_retained"])
        self.assertFalse(report["global_exactness_activation_allowed"])

    def test_execute_retain_steps_propagates(self):
        code, out, _ = self._run([
            "execute", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.inputs_path),
            "--parameters", str(self.parameters_path),
            "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(report["candidate_result"]["steps"])

    def test_verify_command_accepts_fresh_report(self):
        code, out, _ = self._run([
            "verify", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.inputs_path),
            "--parameters", str(self.parameters_path),
            "--report", str(self.report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_verify_rejects_rehashed_tampered_report(self):
        tampered = copy.deepcopy(self.report)
        tampered["upstream_execution_established"] = True
        _rehash(tampered, "execution_sha256")
        path = self._write("tampered.json", tampered)
        code, out, _ = self._run([
            "verify", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.inputs_path),
            "--parameters", str(self.parameters_path),
            "--report", str(path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_verify_nondict_report_keeps_flag_false(self):
        path = self.tmp / "nondict.json"
        path.write_text("[]", encoding="utf-8")
        code, out, _ = self._run([
            "verify", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.inputs_path),
            "--parameters", str(self.parameters_path),
            "--report", str(path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_existing_output_never_overwritten(self):
        for target, command in (
                ("make_instruction_profile",
                 ["profile", "--program", str(self.program_path),
                  "--instruction", self.node["id"],
                  "--batch-size", "1", "--sequence-length", "2"]),
                ("execute_candidate_instruction",
                 ["execute", "--program", str(self.program_path),
                  "--profile", str(self.profile_path),
                  "--inputs", str(self.inputs_path),
                  "--parameters", str(self.parameters_path)])):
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

    def test_output_equal_to_input_rejected(self):
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_candidate_instruction") as core:
            code, _, err = self._run([
                "execute", "--program", str(self.program_path),
                "--profile", str(self.profile_path),
                "--inputs", str(self.inputs_path),
                "--parameters", str(self.parameters_path),
                "--output", str(self.inputs_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.inputs_path.read_text()),
                         self.inputs)

    def test_malformed_and_duplicate_json_rejected(self):
        malformed = self.tmp / "malformed.json"
        malformed.write_text("{", encoding="utf-8")
        output = self.tmp / "should_not_exist.json"
        code, _, err = self._run([
            "profile", "--program", str(malformed),
            "--instruction", self.node["id"],
            "--batch-size", "1", "--sequence-length", "2",
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

        duplicate = self.tmp / "duplicate.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "profile", "--program", str(duplicate),
            "--instruction", self.node["id"],
            "--batch-size", "1", "--sequence-length", "2",
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_unsupported_instruction_and_bad_bindings(self):
        embedding = next(node for node in self.program["instructions"]
                         if node["opcode"] == "EMBEDDING")
        for instruction_id in (embedding["id"], "i9999"):
            code, _, err = self._run([
                "profile", "--program", str(self.program_path),
                "--instruction", instruction_id,
                "--batch-size", "1", "--sequence-length", "2"])
            self.assertEqual(code, 1)
            self._assert_diagnostic(err)
        code, _, err = self._run([
            "profile", "--program", str(self.program_path),
            "--instruction", self.node["id"],
            "--batch-size", "0", "--sequence-length", "2"])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

    def test_parameter_byte_commitment_mismatch_rejected(self):
        name = next(iter(self.parameters))
        shape = self.parameters[name]["shape"]
        altered = copy.deepcopy(self.parameters)
        altered[name] = make_bfloat16_snapshot(
            _nested(shape, 0), shape)
        altered_path = self._write("altered_parameters.json", altered)
        output = self.tmp / "execution.json"
        code, _, err = self._run([
            "execute", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.inputs_path),
            "--parameters", str(altered_path),
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_missing_input_file_diagnostic(self):
        code, _, err = self._run([
            "execute", "--program", str(self.program_path),
            "--profile", str(self.profile_path),
            "--inputs", str(self.tmp / "absent.json"),
            "--parameters", str(self.parameters_path)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

    def test_module_help_without_framework(self):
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
        self.assertIn("profile", completed.stdout)
        self.assertIn("execute", completed.stdout)
        self.assertIn("verify", completed.stdout)


if __name__ == "__main__":
    unittest.main()
