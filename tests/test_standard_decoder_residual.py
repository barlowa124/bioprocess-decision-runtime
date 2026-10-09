import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_residual as residual
from tests.test_standard_decoder_execution import _rehash


class StandardDecoderResidualTests(unittest.TestCase):
    def test_fixed_bits_rounding_cancellation_and_subnormals(self):
        left = [[[0x3F80, 0x3F81, 0x3F80, 0x0001, 0x007F, 0x8001]]]
        right = [[[0x3B80, 0x3B80, 0xBF80, 0x0001, 0x0001, 0x8001]]]
        before = copy.deepcopy((left, right))
        result = residual.residual_add_candidate(left, right, retain_steps=True)
        self.assertEqual(result["output_bits"], [[[0x3F80, 0x3F82, 0, 0x0002, 0x0080, 0x8002]]])
        self.assertEqual(len(result["steps"]), 6)
        self.assertEqual((left, right), before)
        self.assertTrue(residual.verify_residual_add_candidate(left, right, result)["valid"])

    def test_zero_sign_and_no_broadcast(self):
        result = residual.residual_add_candidate([[[0x8000, 0x8000, 0]]], [[[0x8000, 0, 0x8000]]])
        self.assertEqual(result["output_bits"], [[[0x8000, 0, 0]]])
        with self.assertRaises(ValueError):
            residual.residual_add_candidate([[[0], [0]]], [[[0]]])

    def test_reject_invalid_values_shapes_options_and_overflow(self):
        for operand in ([], [[0]], [[[[0]]]], [[[True]]], [[[1.0]]], [[[0x7F80]]], [[[0x7FC0]]], [[[0], []]]):
            with self.subTest(operand=operand):
                with self.assertRaises(ValueError):
                    residual.residual_add_candidate(operand, [[[0]]])
        for option in (1, None, "true"):
            with self.assertRaises(ValueError):
                residual.residual_add_candidate([[[0]]], [[[0]]], retain_steps=option)
        with self.assertRaises(ValueError):
            residual.residual_add_candidate([[[0x7F7F]]], [[[0x7F7F]]])
        with mock.patch.object(residual, "MAX_ELEMENTS", 1):
            with self.assertRaises(ValueError):
                residual.residual_add_candidate([[[0, 0]]], [[[0, 0]]])

    def test_replay_tampering_and_false_flags(self):
        left, right = [[[0x3F80]]], [[[0x3F80]]]
        report = residual.residual_add_candidate(left, right)
        self.assertEqual(report, residual.residual_add_candidate(left, right))
        for field in ("primitive_semantics_qualified", "full_model_qualified", "native_comparison_performed", "framework_arithmetic_fallback_used", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[field], False)
            changed = copy.deepcopy(report)
            changed[field] = True
            _rehash(changed, "result_sha256")
            self.assertFalse(residual.verify_residual_add_candidate(left, right, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["output_bits"][0][0][0] = 0
        _rehash(changed, "result_sha256")
        self.assertFalse(residual.verify_residual_add_candidate(left, right, changed)["valid"])

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime.standard_decoder_residual import residual_add_candidate;print(json.dumps(residual_add_candidate([[[0x3f80]]],[[[0x3f80]]])['output_bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[0x4000]]])


if __name__ == "__main__":
    unittest.main()
