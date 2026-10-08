import copy
import hashlib
import json
import struct
import subprocess
import sys
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic
from bioprocess_runtime.standard_decoder_silu import (
    PROFILE_ID,
    sigmoid_f32_candidate,
    silu_candidate,
    verify_silu_candidate,
)


ONE = 0x3F80


def _f32_value(bits):
    return struct.unpack("!f", struct.pack("!I", bits))[0]


def _f32_bits(value):
    return struct.unpack("!I", struct.pack("!f", value))[0]


def _decimal_sigmoid(bits):
    with localcontext() as context:
        context.prec = 200
        value = Decimal.from_float(_f32_value(bits << 16))
        return Decimal(1) / (1 + (-value).exp())


def _independent_output(bits):
    sigmoid_bits = _f32_bits(float(_decimal_sigmoid(bits)))
    product_bits = _f32_bits(_f32_value(bits << 16) * _f32_value(sigmoid_bits))
    return (product_bits + 0x7FFF + ((product_bits >> 16) & 1)) >> 16


class StandardDecoderSiluTests(unittest.TestCase):
    def test_known_values_and_shapes(self):
        inputs = [[0, 0x8000, ONE], [0xBF80, 0x0001, 0x8001]]
        before = copy.deepcopy(inputs)
        result = silu_candidate(inputs, retain_steps=True)
        self.assertEqual(result["output_bits"], [[0, 0x8000, 0x3F3B], [0xBE8A, 0, 0x8000]])
        self.assertEqual(result["profile"]["profile_id"], PROFILE_ID)
        self.assertEqual(result["geometry"], {"rows": 2, "input_width": 3})
        self.assertEqual(len(result["steps"]), 6)
        self.assertEqual(inputs, before)
        self.assertTrue(verify_silu_candidate(inputs, result)["valid"])

    def test_sigmoid_interval_contains_independent_decimal_values(self):
        positive = (1, 3, 0x007F, 0x0080, 0x3380, 0x3D00, 0x3E80, ONE,
                    0x4000, 0x4080, 0x4180)
        for bits in positive + tuple(bits | 0x8000 for bits in positive):
            with self.subTest(bits=bits):
                result = sigmoid_f32_candidate(bits)
                lower = Fraction(**result["lower"])
                upper = Fraction(**result["upper"])
                reference = Fraction(_decimal_sigmoid(bits))
                self.assertLessEqual(lower, reference)
                self.assertLessEqual(reference, upper)
                expected = _f32_bits(float(reference))
                self.assertEqual(result["sigmoid_f32_bits"], expected)
                self.assertEqual(_f32_bits(float(lower)), expected)
                self.assertEqual(_f32_bits(float(upper)), expected)

    def test_independent_staged_output_cases(self):
        cases = [0, 0x8000, 1, 3, 0x007F, 0x0080, 0x3380, 0x3C80,
                 0x3E80, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040,
                 0x4080, 0x4100, 0x4180]
        cases += [bits | 0x8000 for bits in cases if bits != 0x8000]
        result = silu_candidate([cases])
        self.assertEqual(result["output_bits"], [[_independent_output(bits) for bits in cases]])

    def test_trace_has_rounded_sigmoid_and_product(self):
        result = silu_candidate([[ONE]], retain_steps=True)
        trace = result["steps"][0]
        self.assertEqual(trace["sigmoid_rounding"]["sigmoid_f32_bits"], 0x3F3B26A8)
        self.assertEqual(trace["product_f32_bits"], 0x3F3B26A8)
        self.assertEqual(trace["output_bfloat16_bits"], 0x3F3B)
        self.assertGreater(trace["sigmoid_rounding"]["terms"], 0)

    def test_zero_exact_interval_and_signed_zero(self):
        for bits in (0, 0x8000):
            sigmoid = sigmoid_f32_candidate(bits, max_terms=1)
            self.assertEqual(sigmoid["sigmoid_f32_bits"], 0x3F000000)
            self.assertEqual(sigmoid["lower"], {"numerator": 1, "denominator": 2})
            self.assertEqual(sigmoid["lower"], sigmoid["upper"])
            self.assertEqual(sigmoid["terms"], 0)
            self.assertEqual(silu_candidate([[bits]], max_terms=1)["output_bits"], [[bits]])

    def test_subnormal_output_rounding(self):
        result = silu_candidate([[1, 3, 0x8001, 0x8003]])
        self.assertEqual(result["output_bits"], [[0, 2, 0x8000, 0x8002]])

    def test_domain_boundaries_and_outside_rejection(self):
        silu_candidate([[0x4180, 0xC180]])
        for bits in (0x4181, 0xC181, 0x7F7F, 0xFF7F):
            with self.assertRaises(UnsupportedCandidateArithmetic):
                silu_candidate([[bits]])
            with self.assertRaises(UnsupportedCandidateArithmetic):
                sigmoid_f32_candidate(bits)

    def test_rounding_uncertainty_abstains(self):
        with self.assertRaises(UnsupportedCandidateArithmetic):
            sigmoid_f32_candidate(ONE, max_terms=1)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            silu_candidate([[ONE]], max_terms=1)
        result = silu_candidate([[ONE]], max_terms=64)
        self.assertTrue(verify_silu_candidate([[ONE]], result, max_terms=64)["valid"])
        self.assertFalse(verify_silu_candidate([[ONE]], result)["valid"])

    def test_invalid_inputs_and_limits(self):
        for inputs in ([], [[]], [[ONE], []], [[True]], [[-1]], [[0x10000]],
                       [[0x7F80]], [[0x7FC0]], [[1.0]]):
            with self.assertRaises(ValueError):
                silu_candidate(inputs)
        for terms in (True, 0, -1, 193, 1.0):
            with self.assertRaises(ValueError):
                sigmoid_f32_candidate(ONE, max_terms=terms)
            with self.assertRaises(ValueError):
                silu_candidate([[ONE]], max_terms=terms)
        for limit in (True, 0, -1, 2.0):
            with self.assertRaises(ValueError):
                silu_candidate([[ONE]], max_elements=limit)
        with self.assertRaises(ValueError):
            silu_candidate([[ONE, ONE]], max_elements=1)
        with self.assertRaises(ValueError):
            silu_candidate([[ONE]], retain_steps=1)

    def test_determinism_optional_trace_and_false_flags(self):
        result = silu_candidate([[ONE]])
        self.assertEqual(result, silu_candidate([[ONE]]))
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["output_bits"], silu_candidate([[ONE]], retain_steps=True)["output_bits"])
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed",
                     "primitive_semantics_qualified", "full_model_qualified",
                     "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(result[flag], False)

    def test_rehashed_tampering_and_changed_input_rejected(self):
        result = silu_candidate([[ONE]], retain_steps=True)
        result["steps"][0]["sigmoid_rounding"]["lower"]["numerator"] += 1
        result.pop("result_sha256")
        result["result_sha256"] = hashlib.sha256(canonical_json(result).encode()).hexdigest()
        self.assertFalse(verify_silu_candidate([[ONE]], result)["valid"])
        self.assertFalse(verify_silu_candidate([[0xBF80]], silu_candidate([[ONE]]))["valid"])
        self.assertFalse(verify_silu_candidate([[ONE]], None)["valid"])

    def test_without_torch(self):
        code = (
            "import sys,json; sys.modules['torch']=None; "
            "from bioprocess_runtime.standard_decoder_silu import silu_candidate; "
            "print(json.dumps(silu_candidate([[0x3f80]])['output_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [[0x3F3B]])


if __name__ == "__main__":
    unittest.main()
