import copy
import hashlib
import json
import struct
import subprocess
import sys
import unittest
from fractions import Fraction

from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_norm import (
    PROFILE_ID,
    _round_reciprocal_sqrt,
    reciprocal_sqrt_f32_bits,
    rms_norm_plain_candidate,
    verify_rms_norm_plain_candidate,
)
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic


ONE = 0x3F80
EPSILON_ONE = 0x3F800000


def _independent_f32_value(bits):
    return Fraction.from_float(struct.unpack("!f", struct.pack("!I", bits))[0])


class StandardDecoderNormTests(unittest.TestCase):
    def test_exact_reciprocal_square_roots(self):
        for bits, expected in ((0x3F800000, 0x3F800000), (0x40800000, 0x3F000000),
                               (0x3E800000, 0x40000000), (0x41800000, 0x3E800000),
                               (0x00800000, 0x5F000000)):
            self.assertEqual(reciprocal_sqrt_f32_bits(bits), expected)

    def test_reciprocal_square_root_rounding_cells(self):
        for bits in (1, 2, 0x007FFFFF, 0x00800001, 0x3F000000,
                     0x3F800001, 0x40000000, 0x40400000, 0x7F7FFFFF):
            with self.subTest(bits=bits):
                result = reciprocal_sqrt_f32_bits(bits)
                source = _independent_f32_value(bits)
                value = _independent_f32_value(result)
                lower = (value + _independent_f32_value(result - 1)) / 2
                upper = (value + _independent_f32_value(result + 1)) / 2
                self.assertLessEqual(source * lower * lower, 1)
                self.assertGreaterEqual(source * upper * upper, 1)
                if source * lower * lower == 1 or source * upper * upper == 1:
                    self.assertEqual(result & 1, 0)
        self.assertEqual(reciprocal_sqrt_f32_bits(0x40000000), 0x3F3504F3)
        self.assertEqual(reciprocal_sqrt_f32_bits(0x40400000), 0x3F13CD3A)

    def test_reciprocal_square_root_ties_to_even(self):
        for lower_bits in (0x3F800000, 0x3F800001, 0x3F7FFFFF):
            midpoint = (_independent_f32_value(lower_bits) +
                        _independent_f32_value(lower_bits + 1)) / 2
            source = 1 / (midpoint * midpoint)
            self.assertEqual(_round_reciprocal_sqrt(source), lower_bits + (lower_bits & 1))

    def test_invalid_reciprocal_square_root_inputs(self):
        for bits in (0, 0x80000000, 0xBF800000, 0x7F800000, 0x7FC00000,
                     True, -1, 0x100000000, 1.0):
            with self.assertRaises(ValueError):
                reciprocal_sqrt_f32_bits(bits)

    def test_exact_matrix_trace(self):
        inputs, weights = [[0x4040, 0x4080], [0xC040, 0xC080]], [0x4000, 0xBF80]
        before = copy.deepcopy((inputs, weights))
        result = rms_norm_plain_candidate(inputs, weights, 0x40600000, retain_steps=True)
        self.assertEqual(result["output_bits"], [[0x3FC0, 0xBF80], [0xBFC0, ONE]])
        self.assertEqual(result["profile"]["profile_id"], PROFILE_ID)
        self.assertEqual(result["geometry"], {"rows": 2, "input_width": 2})
        row = result["steps"][0]
        self.assertEqual(row["square_f32_bits"], [0x41100000, 0x41800000])
        self.assertEqual(row["accumulator_f32_bits"], [0x41100000, 0x41C80000])
        self.assertEqual(row["mean_f32_bits"], 0x41480000)
        self.assertEqual(row["denominator_f32_bits"], 0x41800000)
        self.assertEqual(row["reciprocal_sqrt_f32_bits"], 0x3E800000)
        self.assertEqual(row["normalized_bfloat16_bits"], [0x3F40, ONE])
        self.assertEqual((inputs, weights), before)
        self.assertTrue(verify_rms_norm_plain_candidate(inputs, weights, 0x40600000, result)["valid"])

    def test_cast_before_weight_multiply(self):
        result = rms_norm_plain_candidate([[ONE]], [0x3F84], 0x40000000, retain_steps=True)
        self.assertEqual(result["steps"][0]["normalized_f32_bits"], [0x3F13CD3A])
        self.assertEqual(result["steps"][0]["normalized_bfloat16_bits"], [0x3F14])
        self.assertEqual(result["output_bits"], [[0x3F19]])
        self.assertNotEqual(result["output_bits"], [[0x3F18]])

    def test_zero_signs_and_gradual_underflow(self):
        result = rms_norm_plain_candidate([[0, 0x8000]], [ONE, ONE], EPSILON_ONE)
        self.assertEqual(result["output_bits"], [[0, 0x8000]])
        tiny = rms_norm_plain_candidate([[1, 0x8001]], [0x3F00, 0x3F00], EPSILON_ONE, retain_steps=True)
        self.assertEqual(tiny["steps"][0]["square_f32_bits"], [0, 0])
        self.assertEqual(tiny["steps"][0]["normalized_bfloat16_bits"], [1, 0x8001])
        self.assertEqual(tiny["output_bits"], [[0, 0x8000]])

    def test_overflow_abstains(self):
        with self.assertRaises(UnsupportedCandidateArithmetic):
            rms_norm_plain_candidate([[0x7F7F]], [ONE], EPSILON_ONE)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            rms_norm_plain_candidate([[ONE, 0]], [0x7F7F, ONE], 1)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            rms_norm_plain_candidate([[0x5F00]], [ONE], 0x7F7FFFFF)

    def test_invalid_shapes_bits_epsilon_and_limits(self):
        for inputs, weights in (([], [ONE]), ([[ONE]], []), ([[ONE], []], [ONE]),
                                ([[ONE, ONE]], [ONE]), ([[True]], [ONE]),
                                ([[ONE]], [0x7F80]), ([[0x7FC0]], [ONE])):
            with self.assertRaises(ValueError):
                rms_norm_plain_candidate(inputs, weights, EPSILON_ONE)
        for epsilon in (0, 0x80000000, 0xBF800000, 0x7F800000, 0x7FC00000, True, 1.0):
            with self.assertRaises(ValueError):
                rms_norm_plain_candidate([[ONE]], [ONE], epsilon)
        for limit in (True, 0, -1, 2.0):
            with self.assertRaises(ValueError):
                rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE, max_elements=limit)
        with self.assertRaises(ValueError):
            rms_norm_plain_candidate([[ONE, ONE]], [ONE, ONE], EPSILON_ONE, max_elements=1)
        with self.assertRaises(ValueError):
            rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE, retain_steps=1)

    def test_optional_trace_determinism_and_false_flags(self):
        result = rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE)
        self.assertEqual(result, rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE))
        traced = rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE, retain_steps=True)
        self.assertEqual(result["output_bits"], traced["output_bits"])
        self.assertEqual(result["steps"], [])
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed",
                     "primitive_semantics_qualified", "full_model_qualified",
                     "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(result[flag], False)

    def test_rehashed_tampering_and_changed_input_rejected(self):
        result = rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE)
        result["primitive_semantics_qualified"] = True
        result.pop("result_sha256")
        result["result_sha256"] = hashlib.sha256(canonical_json(result).encode()).hexdigest()
        self.assertFalse(verify_rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE, result)["valid"])
        fresh = rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE)
        self.assertFalse(verify_rms_norm_plain_candidate([[ONE]], [ONE], 0x40000000, fresh)["valid"])
        self.assertFalse(verify_rms_norm_plain_candidate([[ONE]], [ONE], EPSILON_ONE, None)["valid"])

    def test_without_torch(self):
        code = (
            "import sys,json; sys.modules['torch']=None; "
            "from bioprocess_runtime.standard_decoder_norm import rms_norm_plain_candidate; "
            "print(json.dumps(rms_norm_plain_candidate([[0x3f80]],[0x3f80],0x3f800000)['output_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [[0x3F35]])


if __name__ == "__main__":
    unittest.main()
