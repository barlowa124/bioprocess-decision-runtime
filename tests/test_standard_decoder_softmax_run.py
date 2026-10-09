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

from bioprocess_runtime.standard_decoder_softmax import (
    softmax_candidate,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_execution import _rehash

ROOT = Path(__file__).resolve().parent.parent
ONE = 0x3F80
NAN = 0x7FC0


class StandardDecoderSoftmaxRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.request = {
            "score_bits": [[[[0, 0, 0]]]],
            "retain_steps": True,
        }
        self.request_path = self._write("request.json", self.request)
        self.report = softmax_candidate(**self.request)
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

    def test_softmax_roundtrips_and_verify(self):
        output = self.tmp / "softmax_out.json"
        code, out, _ = self._run([
            "softmax", "--request", str(self.request_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.report)
        self.assertEqual(json.loads(output.read_text()), self.report)
        self.assertTrue(json.loads(out)["trace_retained"])

        code, out, _ = self._run([
            "softmax-verify", "--request", str(self.request_path),
            "--report", str(self.report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_request_options_own_verification(self):
        quiet_request = dict(self.request, retain_steps=False)
        quiet_path = self._write("quiet_request.json", quiet_request)
        code, out, _ = self._run([
            "softmax-verify", "--request", str(quiet_path),
            "--report", str(self.report_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report)
        tampered["full_attention_qualified"] = True
        _rehash(tampered, "result_sha256")
        flag_path = self._write("tampered_flag.json", tampered)
        code, out, _ = self._run([
            "softmax-verify", "--request", str(self.request_path),
            "--report", str(flag_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        tampered = copy.deepcopy(self.report)
        tampered["output_bits"][0][0][0][0] ^= 0x0001
        _rehash(tampered, "result_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run([
            "softmax-verify", "--request", str(self.request_path),
            "--report", str(bits_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_bad_requests_rejected_without_output(self):
        cases = [
            ("missing.json", {"retain_steps": True}),
            ("unknown.json", dict(self.request, extra_key=1)),
            ("nondict.json", [[[[0]]]]),
            ("malformed.json", "{"),
            ("duplicate.json",
             '{"score_bits": [[[[0]]]], "score_bits": [[[[1]]]]}'),
            ("ragged.json",
             {"score_bits": [[[[0, 0], [ONE]]]]}),
            ("nonfinite.json",
             {"score_bits": [[[[NAN]]]]}),
            ("unresolved_terms.json",
             {"score_bits": [[[[0, ONE]]]], "max_exp_terms": 1}),
        ]
        for name, payload in cases:
            path = self.tmp / name
            if isinstance(payload, str):
                path.write_text(payload, encoding="utf-8")
            else:
                path.write_text(json.dumps(payload), encoding="utf-8")
            output = self.tmp / f"out_{name}"
            code, _, err = self._run([
                "softmax", "--request", str(path),
                "--output", str(output)])
            self.assertEqual(code, 1, name)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        code, _, err = self._run([
            "softmax", "--request", str(self.tmp / "absent.json")])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

    def test_output_guards_run_before_softmax_core(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".softmax_candidate") as core:
            code, _, err = self._run([
                "softmax", "--request", str(self.request_path),
                "--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".softmax_candidate") as core:
            code, _, err = self._run([
                "softmax", "--request", str(self.request_path),
                "--output", str(self.request_path)])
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
                        "attention-matmul", "attention-verify",
                        "softmax", "softmax-verify"):
            self.assertIn(command, completed.stdout)


if __name__ == "__main__":
    unittest.main()
