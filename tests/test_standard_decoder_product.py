import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_product as product
from tests.test_standard_decoder_execution import _rehash


class StandardDecoderProductTests(unittest.TestCase):
    def test_fixed_products_and_rounding(self):
        left = [[[0x3F81, 0x0001, 0x0003, 0x8003, 0x3F3B, 0xBE8A]]]
        right = [[[0x3F81, 0x3F00, 0x3F00, 0x3F00, 0x4000, 0xC000]]]
        before = copy.deepcopy((left, right))
        report = product.multiply_candidate(left, right, retain_steps=True)
        self.assertEqual(report["output_bits"], [[[0x3F82, 0, 2, 0x8002, 0x3FBB, 0x3F0A]]])
        self.assertEqual(len(report["steps"]), 6)
        self.assertEqual((left, right), before)
        self.assertTrue(product.verify_multiply_candidate(left, right, report)["valid"])

    def test_signed_zero_and_no_broadcast(self):
        report = product.multiply_candidate([[[0x8000, 0x8000, 0, 0xBF80]]], [[[0x3F80, 0xBF80, 0xBF80, 0]]])
        self.assertEqual(report["output_bits"], [[[0x8000, 0, 0x8000, 0x8000]]])
        with self.assertRaises(ValueError):
            product.multiply_candidate([[[0], [0]]], [[[0]]])

    def test_nonfinite_overflow_shape_limit_and_trace_rejection(self):
        for values in ([], [[0]], [[[[0]]]], [[[True]]], [[[0x7F80]]], [[[0x7FC0]]], [[[0], []]]):
            with self.assertRaises(ValueError):
                product.multiply_candidate(values, [[[0]]])
        with self.assertRaises(ValueError):
            product.multiply_candidate([[[0x7F7F]]], [[[0x4000]]])
        with self.assertRaises(ValueError):
            product.multiply_candidate([[[0]]], [[[0]]], retain_steps=1)
        with mock.patch.object(product.residual, "MAX_ELEMENTS", 1):
            with self.assertRaises(ValueError):
                product.multiply_candidate([[[0, 0]]], [[[0, 0]]])

    def test_false_flags_source_drift_and_rehashed_tampering(self):
        left, right = [[[0x3F80]]], [[[0x4000]]]
        report = product.multiply_candidate(left, right)
        self.assertEqual(report, product.multiply_candidate(left, right))
        for flag in ("primitive_semantics_qualified", "full_model_qualified", "native_comparison_performed", "framework_arithmetic_fallback_used", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[flag], False)
        altered = copy.deepcopy(report)
        altered["output_bits"][0][0][0] = 0
        _rehash(altered, "result_sha256")
        self.assertFalse(product.verify_multiply_candidate(left, right, altered)["valid"])
        with mock.patch.object(product, "_SOURCE_SHA256", "0" * 64):
            with self.assertRaises(ValueError):
                product.multiply_candidate(left, right)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime.standard_decoder_product import multiply_candidate;print(json.dumps(multiply_candidate([[[0x3f80]]],[[[0x4000]]])['output_bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[0x4000]]])


if __name__ == "__main__":
    unittest.main()
