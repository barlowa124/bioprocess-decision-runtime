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

from bioprocess_runtime.standard_decoder_attention import (
    attention_matmul_candidate,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_execution import _rehash

ROOT = Path(__file__).resolve().parent.parent
ONE = 0x3F80
TWO = 0x4000
HALF = 0x3F00
NAN = 0x7FC0


class StandardDecoderAttentionRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.qk_request = {
            "opcode": "MATMUL_QK",
            "left_bits": [[[[ONE, TWO]]]],
            "right_bits": [[[[ONE, TWO]]]],
            "retain_steps": True,
        }
        self.qk_request_path = self._write("qk_request.json",
                                           self.qk_request)
        self.qk_report = attention_matmul_candidate(**self.qk_request)
        self.qk_report_path = self._write("qk_report.json",
                                          self.qk_report)
        self.av_request = {
            "opcode": "MATMUL_AV",
            "left_bits": [[[[HALF, HALF]]]],
            "right_bits": [[[[ONE], [TWO]]]],
        }
        self.av_request_path = self._write("av_request.json",
                                           self.av_request)
        self.av_report = attention_matmul_candidate(**self.av_request)
        self.av_report_path = self._write("av_report.json",
                                          self.av_report)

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

    def test_attention_matmul_roundtrips_and_verify(self):
        output = self.tmp / "qk_out.json"
        code, out, _ = self._run([
            "attention-matmul", "--request", str(self.qk_request_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.qk_report)
        self.assertEqual(json.loads(output.read_text()),
                         self.qk_report)
        self.assertTrue(json.loads(out)["trace_retained"])

        code, out, _ = self._run([
            "attention-verify", "--request", str(self.qk_request_path),
            "--report", str(self.qk_report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_attention_av_roundtrips_with_default_trace(self):
        code, out, _ = self._run([
            "attention-matmul", "--request", str(self.av_request_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.av_report)
        self.assertFalse(json.loads(out)["trace_retained"])

        code, out, _ = self._run([
            "attention-verify", "--request", str(self.av_request_path),
            "--report", str(self.av_report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_request_trace_option_owns_verification(self):
        quiet_request = dict(self.qk_request, retain_steps=False)
        quiet_path = self._write("quiet_qk.json", quiet_request)
        code, out, _ = self._run([
            "attention-verify", "--request", str(quiet_path),
            "--report", str(self.qk_report_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.qk_report)
        tampered["full_attention_qualified"] = True
        _rehash(tampered, "result_sha256")
        flag_path = self._write("tampered_flag.json", tampered)
        code, out, _ = self._run([
            "attention-verify", "--request", str(self.qk_request_path),
            "--report", str(flag_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        tampered = copy.deepcopy(self.qk_report)
        tampered["output_bits"][0][0][0][0] ^= 0x0001
        _rehash(tampered, "result_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run([
            "attention-verify", "--request", str(self.qk_request_path),
            "--report", str(bits_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_bad_requests_rejected_without_output(self):
        cases = [
            ("missing.json", {"opcode": "MATMUL_QK"}),
            ("unknown.json", dict(self.av_request, extra_key=1)),
            ("nondict.json", [[[[ONE]]]]),
            ("malformed.json", "{"),
            ("duplicate.json",
             '{"opcode": "MATMUL_QK", "opcode": "MATMUL_AV",'
             ' "left_bits": [[[[16128]]]],'
             ' "right_bits": [[[[16128]]]]}'),
            ("ragged.json",
             {"opcode": "MATMUL_QK",
              "left_bits": [[[[ONE], [TWO]]]],
              "right_bits": [[[[ONE, TWO]]]]}),
            ("broadcast.json",
             {"opcode": "MATMUL_QK",
              "left_bits": [[[[ONE]], [[ONE]]]],
              "right_bits": [[[[ONE]]]]}),
            ("nonfinite.json",
             {"opcode": "MATMUL_QK",
              "left_bits": [[[[NAN]]]],
              "right_bits": [[[[NAN]]]]}),
            ("bad_opcode.json",
             {"opcode": "MATMUL_SCALE",
              "left_bits": [[[[ONE]]]],
              "right_bits": [[[[ONE]]]]}),
        ]
        for name, payload in cases:
            path = self.tmp / name
            if isinstance(payload, str):
                path.write_text(payload, encoding="utf-8")
            else:
                path.write_text(json.dumps(payload), encoding="utf-8")
            output = self.tmp / f"out_{name}"
            code, _, err = self._run([
                "attention-matmul", "--request", str(path),
                "--output", str(output)])
            self.assertEqual(code, 1, name)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        code, _, err = self._run([
            "attention-matmul", "--request",
            str(self.tmp / "absent.json")])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

    def test_output_guards_run_before_attention_core(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".attention_matmul_candidate") as core:
            code, _, err = self._run([
                "attention-matmul", "--request",
                str(self.qk_request_path), "--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".attention_matmul_candidate") as core:
            code, _, err = self._run([
                "attention-matmul", "--request",
                str(self.qk_request_path), "--output",
                str(self.qk_request_path)])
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
                        "rotary-apply", "rotary-verify",
                        "attention-matmul", "attention-verify"):
            self.assertIn(command, completed.stdout)


if __name__ == "__main__":
    unittest.main()
