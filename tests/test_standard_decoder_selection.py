import copy
import hashlib
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_selection as selection
from tests.test_standard_decoder_execution import _rehash


class StandardDecoderSelectionTests(unittest.TestCase):
    def test_numeric_order_ties_and_signed_zeros(self):
        logits = [[[0xC000, 0xBF80, 0xBF80]], [[0x8000, 0, 0xBF80]], [[0, 1, 1]]]
        before = copy.deepcopy(logits)
        report = selection.argmax_candidate(logits, retain_steps=True)
        self.assertEqual(report["selected_token_ids"], [1, 0, 1])
        self.assertEqual(report["output_snapshot"]["bits"], [1, 0, 1])
        self.assertEqual(report["output_snapshot"]["dtype"], "torch.int64")
        self.assertEqual(report["comparison_count"], 6)
        self.assertEqual(len(report["steps"]), 6)
        self.assertEqual(report["winners"][1]["selected_logit_bfloat16_bits"], 0x8000)
        self.assertEqual(logits, before)
        self.assertTrue(selection.verify_argmax_candidate(logits, report)["valid"])

    def test_fixed_vector_containing_all_finite_bf16_bit_patterns(self):
        finite = list(range(0x7F80)) + list(range(0x8000, 0xFF80))
        report = selection.argmax_candidate([[finite]])
        self.assertEqual(report["selected_token_ids"], [0x7F7F])
        self.assertEqual(report["winners"][0]["selected_logit_bfloat16_bits"], 0x7F7F)
        self.assertEqual(report["comparison_count"], len(finite) - 1)

    def test_single_value_and_int64_byte_commitment(self):
        report = selection.argmax_candidate([[[0xFF7F]]])
        self.assertEqual(report["selected_token_ids"], [0])
        self.assertEqual(report["comparison_count"], 0)
        expected = hashlib.sha256(b"(1,)|torch.int64|torch.strided" + bytes.fromhex("0000000000000000")).hexdigest()
        self.assertEqual(report["output_snapshot"]["sha256"], expected)

    def test_nonfinite_inputs_reject_entire_batch_before_comparison(self):
        for value in (0x7F80, 0xFF80, 0x7FC0, 0xFFC0):
            with mock.patch.object(selection.bf16.Fraction, "__gt__") as compare:
                with self.assertRaises(ValueError):
                    selection.argmax_candidate([[[0x3F80]], [[value]]])
                compare.assert_not_called()

    def test_invalid_shapes_bits_options_and_limits(self):
        for logits in ([], [[[]]], [[0x3F80]], [[[0], [0]]], [[[0]], [[0, 0]]], [[[True]]], [[[1.0]]], [[[-1]]], [[[0x10000]]]):
            with self.assertRaises(ValueError):
                selection.argmax_candidate(logits)
        for option in (None, 1, "true"):
            with self.assertRaises(ValueError):
                selection.argmax_candidate([[[0]]], retain_steps=option)
        with mock.patch.object(selection, "MAX_LOGIT_VALUES", 1):
            with self.assertRaises(ValueError):
                selection.argmax_candidate([[[0, 0]]])

    def test_replay_tampering_source_drift_and_false_flags(self):
        logits = [[[0x3F80, 0x4000]]]
        report = selection.argmax_candidate(logits)
        self.assertEqual(report, selection.argmax_candidate(logits))
        for field in ("primitive_semantics_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)
        altered = copy.deepcopy(report)
        altered["selected_token_ids"][0] = 0
        _rehash(altered, "result_sha256")
        self.assertFalse(selection.verify_argmax_candidate(logits, altered)["valid"])
        altered = copy.deepcopy(report)
        altered["winners"][0]["selected_logit_bfloat16_bits"] = 0
        _rehash(altered, "result_sha256")
        self.assertFalse(selection.verify_argmax_candidate(logits, altered)["valid"])
        with mock.patch.object(selection, "_SOURCE_SHA256", "0" * 64):
            with self.assertRaises(ValueError):
                selection.argmax_candidate(logits)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime.standard_decoder_selection import argmax_candidate;print(json.dumps(argmax_candidate([[[0xc000,0xbf80,0x8000,0]]])['selected_token_ids']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [2])


if __name__ == "__main__":
    unittest.main()
