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

from bioprocess_runtime.standard_decoder_rotary import (
    rotary_apply_pair_candidate,
    rotary_table_candidate,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_execution import _rehash

ROOT = Path(__file__).resolve().parent.parent
F32_ONE = 0x3F800000
ONE = 0x3F80
TWO = 0x4000


class StandardDecoderRotaryRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.table_request = {
            "position_ids": [[0, 1]],
            "inverse_frequency_f32_bits": [F32_ONE],
            "retain_steps": True,
        }
        self.table_request_path = self._write("table_request.json",
                                              self.table_request)
        self.table_report = rotary_table_candidate(**self.table_request)
        self.table_report_path = self._write("table_report.json",
                                             self.table_report)
        self.apply_request = {
            "query_bits": [[[[ONE, TWO]]]],
            "key_bits": [[[[ONE, TWO]]]],
            "cosine_bits": [[[ONE, ONE]]],
            "sine_bits": [[[0, 0]]],
        }
        self.apply_request_path = self._write("apply_request.json",
                                              self.apply_request)
        self.apply_report = rotary_apply_pair_candidate(
            **self.apply_request)
        self.apply_report_path = self._write("apply_report.json",
                                             self.apply_report)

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

    def test_rotary_table_roundtrip_and_verify(self):
        output = self.tmp / "table_out.json"
        code, out, _ = self._run([
            "rotary-table", "--request", str(self.table_request_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.table_report)
        self.assertEqual(json.loads(output.read_text()),
                         self.table_report)
        self.assertTrue(json.loads(out)["trace_retained"])

        code, out, _ = self._run([
            "rotary-verify", "--operation", "table",
            "--request", str(self.table_request_path),
            "--report", str(self.table_report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_rotary_apply_roundtrip_and_verify(self):
        output = self.tmp / "apply_out.json"
        code, out, _ = self._run([
            "rotary-apply", "--request", str(self.apply_request_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.apply_report)
        self.assertEqual(json.loads(output.read_text()),
                         self.apply_report)

        code, out, _ = self._run([
            "rotary-verify", "--operation", "apply",
            "--request", str(self.apply_request_path),
            "--report", str(self.apply_report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_rehashed_tampered_reports_rejected(self):
        for operation, report, request_path in (
                ("table", self.table_report, self.table_request_path),
                ("apply", self.apply_report, self.apply_request_path)):
            for field in ("cosine_bits", "query_output_bits",
                          "primitive_semantics_qualified"):
                if field not in report:
                    continue
                tampered = copy.deepcopy(report)
                if isinstance(tampered[field], bool):
                    tampered[field] = True
                else:
                    node = tampered[field]
                    while isinstance(node[0], list):
                        node = node[0]
                    node[0] ^= 0x0001
                _rehash(tampered, "result_sha256")
                tampered_path = self._write(
                    f"tampered_{operation}_{field}.json", tampered)
                code, out, _ = self._run([
                    "rotary-verify", "--operation", operation,
                    "--request", str(request_path),
                    "--report", str(tampered_path)])
                self.assertEqual(code, 1, field)
                self.assertEqual(
                    json.loads(out),
                    {"valid": False,
                     "global_exactness_activation_allowed": False})

    def test_request_trace_option_owns_verification(self):
        quiet_request = dict(self.table_request, retain_steps=False)
        quiet_path = self._write("quiet_request.json", quiet_request)
        code, out, _ = self._run([
            "rotary-verify", "--operation", "table",
            "--request", str(quiet_path),
            "--report", str(self.table_report_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_bad_requests_rejected_without_output(self):
        cases = [
            ("missing.json", {"position_ids": [[0, 1]]}),
            ("unknown.json",
             dict(self.table_request, extra_key=1)),
            ("nondict.json", [[0, 1]]),
            ("malformed.json", "{"),
            ("duplicate.json",
             '{"position_ids": [[0]], "position_ids": [[1]],'
             ' "inverse_frequency_f32_bits": [1065353216]}'),
        ]
        for name, payload in cases:
            path = self.tmp / name
            if isinstance(payload, str):
                path.write_text(payload, encoding="utf-8")
            else:
                path.write_text(json.dumps(payload), encoding="utf-8")
            output = self.tmp / f"out_{name}"
            code, _, err = self._run([
                "rotary-table", "--request", str(path),
                "--output", str(output)])
            self.assertEqual(code, 1, name)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        code, _, err = self._run([
            "rotary-table", "--request", str(self.tmp / "absent.json")])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

        unsupported = self._write("unsupported.json", {
            "position_ids": [[33]],
            "inverse_frequency_f32_bits": [F32_ONE]})
        output = self.tmp / "unsupported_out.json"
        code, _, err = self._run([
            "rotary-table", "--request", str(unsupported),
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_output_guards_run_before_rotary_core(self):
        for command, function in (
                ("rotary-table", "rotary_table_candidate"),
                ("rotary-apply", "rotary_apply_pair_candidate")):
            request_path = (self.table_request_path
                            if command == "rotary-table"
                            else self.apply_request_path)
            output = self.tmp / "existing.json"
            output.write_text("KEEP", encoding="utf-8")
            with mock.patch(
                    f"bioprocess_runtime.standard_decoder_run.{function}"
                    ) as core:
                code, _, err = self._run([
                    command, "--request", str(request_path),
                    "--output", str(output)])
            self.assertEqual(code, 1)
            core.assert_not_called()
            self.assertEqual(output.read_text(), "KEEP")
            self._assert_diagnostic(err)
            output.unlink()
            with mock.patch(
                    f"bioprocess_runtime.standard_decoder_run.{function}"
                    ) as core:
                code, _, err = self._run([
                    command, "--request", str(request_path),
                    "--output", str(request_path)])
            self.assertEqual(code, 1)
            core.assert_not_called()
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
                        "cone-execute", "cone-verify", "rotary-table",
                        "rotary-apply", "rotary-verify"):
            self.assertIn(command, completed.stdout)


if __name__ == "__main__":
    unittest.main()
