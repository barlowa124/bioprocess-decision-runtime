import copy
import hashlib
import json
import subprocess
import sys
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from unittest import mock

from bioprocess_runtime import standard_decoder_softcap as softcap
from bioprocess_runtime import gemma_float_semantics as bf16
from bioprocess_runtime import gemma_reduction_semantics as f32
from tests.test_standard_decoder_execution import _rehash


def _decimal_tanh(value):
    with localcontext() as context:
        context.prec = 180
        x = Decimal(value.numerator) / Decimal(value.denominator)
        exponential = (2 * x).exp()
        return Fraction((exponential - 1) / (exponential + 1))


def _reference(bits, cap_bits):
    value, negative_zero = bf16.decode_finite_bfloat16(bits)
    cap, _ = f32.decode_finite_float32(cap_bits)
    ratio_f32 = f32.encode_float32_rne(value / cap, negative_zero=negative_zero)
    ratio = bf16.encode_bfloat16_rne(*f32.decode_finite_float32(ratio_f32))
    normalized, zero_sign = bf16.decode_finite_bfloat16(ratio)
    tangent_f32 = f32.encode_float32_rne(_decimal_tanh(normalized), negative_zero=zero_sign)
    tangent = bf16.encode_bfloat16_rne(*f32.decode_finite_float32(tangent_f32))
    value, negative_zero = bf16.decode_finite_bfloat16(tangent)
    product = f32.encode_float32_rne(value * cap, negative_zero=negative_zero)
    return bf16.encode_bfloat16_rne(*f32.decode_finite_float32(product))


class StandardDecoderSoftcapTests(unittest.TestCase):
    def test_fixed_values_and_signed_zero(self):
        inputs = [[0, 0x8000, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x4180, 0xC180]]
        before = copy.deepcopy(inputs)
        report = softcap.softcap_candidate(inputs, 0x3F800000, retain_steps=True)
        self.assertEqual(report["output_bits"], [[0, 0x8000, 0x3F43, 0xBF43, 0x3F77, 0xBF77, 0x3F80, 0xBF80]])
        self.assertEqual(inputs, before)
        self.assertEqual(len(report["steps"]), 8)
        self.assertTrue(softcap.verify_softcap_candidate(inputs, 0x3F800000, report)["valid"])

    def test_bfloat16_intermediate_cast_changes_output(self):
        report = softcap.softcap_candidate([[0x3F80]], 0x40400000, retain_steps=True)
        self.assertEqual(report["steps"][0]["division_bfloat16_bits"], 0x3EAB)
        self.assertEqual(report["output_bits"], [[0x3F78]])
        fused = bf16.encode_bfloat16_rne(_decimal_tanh(Fraction(1, 3)) * 3)
        self.assertEqual(fused, 0x3F77)
        self.assertNotEqual(report["output_bits"][0][0], fused)

    def test_softcap_rounding_can_change_lowest_index_selection(self):
        from bioprocess_runtime.standard_decoder_selection import argmax_candidate
        inputs = [[0x4170, 0x4180]]
        report = softcap.softcap_candidate(inputs, 0x3F800000)
        self.assertEqual(report["output_bits"], [[0x3F80, 0x3F80]])
        self.assertEqual(argmax_candidate([inputs])["selected_token_ids"], [1])
        self.assertEqual(argmax_candidate([report["output_bits"]])["selected_token_ids"], [0])

    def test_gradual_underflow_and_signed_zero(self):
        report = softcap.softcap_candidate([[1, 0x8001, 3, 0x8003]], 0x40000000)
        self.assertEqual(report["output_bits"], [[0, 0x8000, 4, 0x8004]])
        report = softcap.softcap_candidate([[1, 0x8001]], 0x3F000000)
        self.assertEqual(report["output_bits"], [[1, 0x8001]])

    def test_decimal_reference_and_rational_interval_evidence(self):
        inputs = [[0x3C00, 0x3E00, 0x3F00, 0x3F80, 0x4000, 0x4080, 0x4100, 0x4180]]
        inputs.append([bits | 0x8000 for bits in inputs[0]])
        for cap in (0x3F800000, 0x40000000, 0x40400000):
            report = softcap.softcap_candidate(inputs, cap, retain_steps=True)
            self.assertEqual(report["output_bits"], [[_reference(bits, cap) for bits in row] for row in inputs])
            for step in report["steps"]:
                evidence = step["tanh_rounding"]
                lower = Fraction(**evidence["lower"])
                upper = Fraction(**evidence["upper"])
                exact = _decimal_tanh(bf16.decode_finite_bfloat16(step["division_bfloat16_bits"])[0])
                self.assertLessEqual(lower, exact)
                self.assertLessEqual(exact, upper)
                self.assertEqual(f32.encode_float32_rne(lower), evidence["tanh_f32_bits"])
                self.assertEqual(f32.encode_float32_rne(upper), evidence["tanh_f32_bits"])

    def test_preflight_domain_and_nonfinite_rejection(self):
        for inputs in ([[0x3F80, 0x4181]], [[0x3F80], [0x7F80]], [[0x7FC0]], [[0xFF80]], [[0xFFC0]]):
            with mock.patch.object(softcap, "tanh_f32_candidate") as tangent:
                with self.assertRaises(ValueError):
                    softcap.softcap_candidate(inputs, 0x3F800000)
                tangent.assert_not_called()
        for cap in (0, 0x80000000, 0xBF800000, 0x7F800000, 0x7FC00000, True, 1.0, -1, 0x100000000):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate([[0]], cap)
        with self.assertRaises(ValueError):
            softcap.softcap_candidate([[0x7F7F]], 1)

    def test_invalid_shapes_options_and_work_limits(self):
        for inputs in ([], [[]], [0], [[0], [0, 1]], [[[0]]], [[True]], [[1.0]], [[-1]], [[0x10000]]):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate(inputs, 0x3F800000)
        for limit in (0, -1, True, 1.0, softcap.MAX_ELEMENTS + 1):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate([[0]], 0x3F800000, max_elements=limit)
        with self.assertRaises(ValueError):
            softcap.softcap_candidate([[0, 0]], 0x3F800000, max_elements=1)
        for terms in (0, -1, True, 1.0, softcap.MAX_TAYLOR_TERMS + 1):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate([[0]], 0x3F800000, max_terms=terms)
        for trace in (0, None, "true"):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate([[0]], 0x3F800000, retain_steps=trace)
        with self.assertRaises(softcap.linear.UnsupportedCandidateArithmetic):
            softcap.softcap_candidate([[0x3F80]], 0x3F800000, max_terms=1)

    def test_sealed_replay_and_original_request_limits(self):
        inputs, cap = [[0x3F80]], 0x40000000
        report = softcap.softcap_candidate(inputs, cap, retain_steps=True, max_elements=1, max_terms=100)
        body = {key: value for key, value in report.items() if key != "result_sha256"}
        self.assertEqual(report["result_sha256"], hashlib.sha256(softcap.canonical_json(body).encode()).hexdigest())
        self.assertTrue(softcap.verify_softcap_candidate(inputs, cap, report, max_elements=1, max_terms=100)["valid"])
        self.assertFalse(softcap.verify_softcap_candidate(inputs, cap, report)["valid"])
        for field in ("primitive_semantics_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "framework_arithmetic_fallback_used", "native_comparison_performed"):
            self.assertIs(report[field], False)
        for field in ("output_bits", "source_sha256", "profile", "execution_limits", "steps"):
            tampered = copy.deepcopy(report)
            tampered[field] = {}
            _rehash(tampered, "result_sha256")
            self.assertFalse(softcap.verify_softcap_candidate(inputs, cap, tampered, max_elements=1, max_terms=100)["valid"])
        self.assertFalse(softcap.verify_softcap_candidate(inputs, 0x40400000, report, max_elements=1, max_terms=100)["valid"])

    def test_source_drift_before_and_during_execution(self):
        sources = softcap._sources()
        with mock.patch.object(softcap, "_PINNED_SOURCES", {}):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate([[0]], 0x3F800000)
        with mock.patch.object(softcap, "_sources", side_effect=[sources, {}]):
            with self.assertRaises(ValueError):
                softcap.softcap_candidate([[0]], 0x3F800000)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime.standard_decoder_softcap import softcap_candidate;print(json.dumps(softcap_candidate([[0x3f80]],0x40400000)['output_bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[0x3F78]])


if __name__ == "__main__":
    unittest.main()
