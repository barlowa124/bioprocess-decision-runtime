from __future__ import annotations

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_run import main
from bioprocess_runtime.standard_decoder_softcap import (
    softcap_candidate,
)


def _request() -> dict:
    return {"input_bits": [[0x3F80]], "cap_f32_bits": 0x40400000,
            "retain_steps": True, "max_elements": 1,
            "max_terms": 100}


class StandardDecoderSoftcapRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.request_path = self.root / "request.json"
        self.request_path.write_text(
            json.dumps(_request()), encoding="utf-8")
        self.report = softcap_candidate(**_request())

    def _write(self, name, value):
        path = self.root / name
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

    def test_softcap_roundtrips_and_verify(self):
        self.assertEqual(self.report["output_bits"], [[0x3F78]])
        output = self.root / "softcap_out.json"
        code, out, _ = self._run([
            "softcap", "--request", str(self.request_path),
            "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), self.report)
        self.assertEqual(json.loads(output.read_text()), self.report)
        self.assertTrue(json.loads(out)["trace_retained"])

        report_path = self._write("report.json", self.report)
        code, out, _ = self._run([
            "softcap-verify", "--request", str(self.request_path),
            "--report", str(report_path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

        quiet_request = {"input_bits": [[0x3F80]],
                         "cap_f32_bits": 0x40400000}
        quiet_path = self._write("quiet_request.json", quiet_request)
        quiet = softcap_candidate(**quiet_request)
        quiet_out = self.root / "quiet_out.json"
        code, out, _ = self._run([
            "softcap", "--request", str(quiet_path),
            "--output", str(quiet_out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), quiet)
        self.assertFalse(json.loads(out)["trace_retained"])
        quiet_report = self._write("quiet_report.json", quiet)
        code, out, _ = self._run([
            "softcap-verify", "--request", str(quiet_path),
            "--report", str(quiet_report)])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["valid"])

    def test_rehashed_tampered_reports_rejected(self):
        for field, value in (
                ("output_bits", [[0x3F80]]),
                ("source_sha256", {"x.py": "1" * 64}),
                ("profile", {"profile_id": "other"}),
                ("primitive_semantics_qualified", True)):
            tampered = copy.deepcopy(self.report)
            tampered[field] = value
            tampered.pop("result_sha256")
            tampered["result_sha256"] = hashlib.sha256(
                canonical_json(tampered).encode()).hexdigest()
            path = self._write(f"tampered_{field}.json", tampered)
            code, out, _ = self._run([
                "softcap-verify", "--request", str(self.request_path),
                "--report", str(path)])
            self.assertEqual(code, 1)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_verify_rejects_request_changes(self):
        report_path = self._write("report.json", self.report)
        for key, value in (("cap_f32_bits", 0x40800000),
                           ("max_elements", 2),
                           ("max_terms", 101),
                           ("retain_steps", False)):
            changed = self._write(
                f"changed_{key}.json", dict(_request(), **{key: value}))
            code, out, _ = self._run([
                "softcap-verify", "--request", str(changed),
                "--report", str(report_path)])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(out)["valid"])

    def test_malformed_requests_rejected(self):
        shape_cases = {
            "nonobject": [1],
            "missing": {"input_bits": [[0x3F80]]},
            "unknown": {**_request(), "extra": 1},
        }
        for name, request in shape_cases.items():
            path = self._write(f"bad_{name}.json", request)
            out = self.root / f"bad_{name}_out.json"
            with mock.patch(
                    "bioprocess_runtime.standard_decoder_run."
                    "softcap_candidate") as candidate:
                code, _, err = self._run([
                    "softcap", "--request", str(path),
                    "--output", str(out)])
                self.assertEqual(code, 1)
                self._assert_diagnostic(err)
                candidate.assert_not_called()
            self.assertFalse(out.exists())

        domain_cases = {
            "nonfinite_input": {**_request(),
                                "input_bits": [[0x7F80]]},
            "nonfinite_cap": {**_request(),
                              "cap_f32_bits": 0x7F800000},
            "bool_cap": {**_request(), "cap_f32_bits": True},
            "negative_cap": {**_request(), "cap_f32_bits": 0xBF800000},
            "malformed_geometry": {**_request(),
                                   "input_bits": [[0x3F80], []]},
            "empty_geometry": {**_request(), "input_bits": [[]]},
            "zero_elements": {**_request(), "max_elements": 0},
            "oversized_elements": {**_request(),
                                   "max_elements": 4097},
            "unresolved_terms": {**_request(), "max_terms": 1},
        }
        for name, request in domain_cases.items():
            path = self._write(f"bad_{name}.json", request)
            out = self.root / f"bad_{name}_out.json"
            code, _, err = self._run([
                "softcap", "--request", str(path),
                "--output", str(out)])
            self.assertEqual(code, 1)
            self._assert_diagnostic(err)
            self.assertFalse(out.exists())

    def test_duplicate_json_keys_rejected(self):
        path = self.root / "duplicate.json"
        path.write_text(
            '{"input_bits": [[16256]], "cap_f32_bits": 1077936128,'
            ' "cap_f32_bits": 1073741824}',
            encoding="utf-8")
        out = self.root / "out.json"
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run."
                "softcap_candidate") as candidate:
            code, _, err = self._run([
                "softcap", "--request", str(path),
                "--output", str(out)])
            self.assertEqual(code, 1)
            self._assert_diagnostic(err)
            candidate.assert_not_called()
        self.assertFalse(out.exists())

    def test_output_guards_before_candidate(self):
        request_bytes = self.request_path.read_bytes()
        for name, out in (("existing", self.root / "existing.json"),
                          ("alias", self.request_path)):
            if name == "existing":
                out.write_text("kept", encoding="utf-8")
            with mock.patch(
                    "bioprocess_runtime.standard_decoder_run."
                    "softcap_candidate") as candidate:
                code, _, err = self._run([
                    "softcap", "--request", str(self.request_path),
                    "--output", str(out)])
                self.assertEqual(code, 1)
                self._assert_diagnostic(err)
                candidate.assert_not_called()
            if name == "existing":
                self.assertEqual(out.read_text(), "kept")
            else:
                self.assertEqual(out.read_bytes(), request_bytes)


if __name__ == "__main__":
    unittest.main()
