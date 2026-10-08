import copy
import hashlib
import math
import struct
import subprocess
import sys
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic
from bioprocess_runtime.standard_decoder_rotary import (
    sincos_f32_candidate,
    rotary_table_candidate,
    rotary_apply_pair_candidate,
    verify_rotary_table_candidate,
    verify_rotary_apply_pair_candidate,
)


ONE = 0x3F80
F32_ONE = 0x3F800000
REFERENCE_PRECISION = 400
REFERENCE_TERMS = 200


def _float32(bits):
    return struct.unpack("!f", struct.pack("!I", bits))[0]


def _f32_bits(value):
    return struct.unpack("!I", struct.pack("!f", value))[0]


def _decimal_trig(bits):
    with localcontext() as context:
        context.prec = REFERENCE_PRECISION
        value = Decimal.from_float(_float32(bits))
        sine = sum((Decimal(-1) ** degree * value ** (2 * degree + 1) /
                    Decimal(math.factorial(2 * degree + 1)) for degree in range(REFERENCE_TERMS)), Decimal(0))
        cosine = sum((Decimal(-1) ** degree * value ** (2 * degree) /
                      Decimal(math.factorial(2 * degree)) for degree in range(REFERENCE_TERMS)), Decimal(0))
        return sine, cosine


def _rehash(report):
    body = {key: value for key, value in report.items() if key != "result_sha256"}
    report["result_sha256"] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    return report


class StandardDecoderRotaryTests(unittest.TestCase):
    def test_trig_signed_zero_is_exact(self):
        for bits in (0, 0x80000000):
            result = sincos_f32_candidate(bits)
            self.assertEqual(result["sine_f32_bits"], bits)
            self.assertEqual(result["cosine_f32_bits"], F32_ONE)
            self.assertEqual(result["rounding_intervals"]["sine"]["terms"], 0)

    def test_trig_intervals_and_bits_match_independent_decimal_cases(self):
        positive = (1, 0x00800000, 0x3D000000, 0x3F000000, F32_ONE,
                    0x40000000, 0x40490FDB, 0x41000000, 0x42000000)
        for bits in positive + tuple(bits | 0x80000000 for bits in positive):
            with self.subTest(bits=bits):
                sine, cosine = _decimal_trig(bits)
                result = sincos_f32_candidate(bits)
                for name, reference in (("sine", sine), ("cosine", cosine)):
                    evidence = result["rounding_intervals"][name]
                    lower, upper = Fraction(**evidence["lower"]), Fraction(**evidence["upper"])
                    self.assertLessEqual(lower, Fraction(reference))
                    self.assertLessEqual(Fraction(reference), upper)
                    self.assertEqual(result[f"{name}_f32_bits"], _f32_bits(float(reference)))
                    self.assertEqual(_f32_bits(float(lower)), _f32_bits(float(upper)))
        result = sincos_f32_candidate(F32_ONE)
        self.assertEqual(result["sine_f32_bits"], 0x3F576AA4)
        self.assertEqual(result["cosine_f32_bits"], 0x3F0A5140)

    def test_trig_domain_and_budget_abstain(self):
        for bits in (0x42000001, 0xC2000001):
            with self.assertRaises(UnsupportedCandidateArithmetic):
                sincos_f32_candidate(bits)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            sincos_f32_candidate(F32_ONE, max_terms=1)
        for bits in (True, 0x7F800000, 0x7FC00000, -1, 1.0):
            with self.assertRaises(ValueError):
                sincos_f32_candidate(bits)
        for terms in (0, True, 193, 1.0):
            with self.assertRaises(ValueError):
                sincos_f32_candidate(F32_ONE, max_terms=terms)

    def test_table_duplicates_halves_and_broadcasts_position_batch(self):
        positions, frequencies = [[0, 1, 2]], [F32_ONE, 0x3F000000]
        before = copy.deepcopy((positions, frequencies))
        result = rotary_table_candidate(positions, frequencies, batch_size=2, retain_steps=True)
        expected_cos = [[ONE] * 4, [0x3F0A, 0x3F61, 0x3F0A, 0x3F61],
                        [0xBED5, 0x3F0A, 0xBED5, 0x3F0A]]
        expected_sin = [[0] * 4, [0x3F57, 0x3EF5, 0x3F57, 0x3EF5],
                        [0x3F69, 0x3F57, 0x3F69, 0x3F57]]
        self.assertEqual(result["cosine_bits"], [expected_cos, expected_cos])
        self.assertEqual(result["sine_bits"], [expected_sin, expected_sin])
        self.assertEqual(result["geometry"], {"batch": 2, "sequence": 3, "head_dimension": 4})
        self.assertEqual(len(result["steps"]), 12)
        self.assertEqual((positions, frequencies), before)
        self.assertTrue(verify_rotary_table_candidate(positions, frequencies, result, batch_size=2)["valid"])

    def test_table_linear_scaling_and_matching_batch_positions(self):
        result = rotary_table_candidate([[0, 1]], [F32_ONE], position_scale_f32_bits=0x40000000, retain_steps=True)
        self.assertEqual(result["steps"][1]["scaled_position_f32_bits"], 0x3F000000)
        self.assertEqual(result["steps"][1]["angle_f32_bits"], 0x3F000000)
        self.assertEqual(result["cosine_bits"][0][1], [0x3F61, 0x3F61])
        batches = rotary_table_candidate([[0, 1], [2, 0]], [F32_ONE], batch_size=2)
        self.assertEqual(batches["cosine_bits"][1][0], [0xBED5, 0xBED5])
        self.assertEqual(batches["cosine_bits"][1][1], [ONE, ONE])
        zero = rotary_table_candidate([[0, 2]], [0x80000000])
        self.assertEqual(zero["sine_bits"], [[[0x8000, 0x8000], [0x8000, 0x8000]]])

    def test_table_rejects_unsupported_data_and_scaling(self):
        for positions in ([], [[]], [[True]], [[-1]], [[65536]], [[0], [0, 1]]):
            with self.assertRaises(ValueError):
                rotary_table_candidate(positions, [F32_ONE])
        for frequencies in ([], [0xBF800000], [0x7F800000], [True]):
            with self.assertRaises(ValueError):
                rotary_table_candidate([[0]], frequencies)
        for scale in (0, 0xBF800000, 0x7F800000, True):
            with self.assertRaises(ValueError):
                rotary_table_candidate([[0]], [F32_ONE], position_scale_f32_bits=scale)
        with self.assertRaises(ValueError):
            rotary_table_candidate([[0]], [F32_ONE], attention_scale_f32_bits=0x40000000)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            rotary_table_candidate([[33]], [F32_ONE])
        with self.assertRaises(ValueError):
            rotary_table_candidate([[0]], [F32_ONE] * 32769)

    def test_application_rotate_half_and_different_head_counts(self):
        query = [[[[ONE, 0x4000, 0x4040, 0x4080]], [[0x4080, 0x4040, 0x4000, ONE]]]]
        key = [[[[0x4080, 0x4040, 0x4000, ONE]]]]
        cosine, sine = [[[0] * 4]], [[[ONE] * 4]]
        result = rotary_apply_pair_candidate(query, key, cosine, sine, retain_steps=True)
        self.assertEqual(result["query_output_bits"], [[[[0xC040, 0xC080, ONE, 0x4000]],
                                                       [[0xC000, 0xBF80, 0x4080, 0x4040]]]])
        self.assertEqual(result["key_output_bits"], [[[[0xC000, 0xBF80, 0x4080, 0x4040]]]])
        self.assertFalse(result["table_values_generation_verified"])
        self.assertTrue(verify_rotary_apply_pair_candidate(query, key, cosine, sine, result)["valid"])
        self.assertEqual(len(result["steps"]), 12)

    def test_application_rounds_products_before_sum(self):
        query = key = [[[[0x3F81, 0xBF81]]]]
        cosine, sine = [[[0x3F01, 0x3F01]]], [[[0x3F02, 0x3F02]]]
        result = rotary_apply_pair_candidate(query, key, cosine, sine, retain_steps=True)
        first = result["steps"][0]
        self.assertEqual(first["direct_product_bits"], 0x3F02)
        self.assertEqual(first["cross_product_bits"], 0x3F03)
        self.assertEqual(first["output_bits"], 0x3F82)
        self.assertNotEqual(first["output_bits"], 0x3F83)

    def test_application_singleton_table_batches_and_signed_zero(self):
        query = key = [[[[ONE, 0x4000]]], [[[0x4040, 0x4080]]]]
        result = rotary_apply_pair_candidate(query, key, [[[ONE, ONE]]], [[[0, 0]]])
        self.assertEqual(result["query_output_bits"], query)
        zeros = [[[[0x8000, 0x8000]]]]
        zero_result = rotary_apply_pair_candidate(zeros, zeros, [[[ONE, ONE]]], [[[0, 0]]])
        self.assertEqual(zero_result["query_output_bits"], [[[[0, 0x8000]]]])

    def test_application_shapes_finiteness_and_overflow_rejected(self):
        query = key = [[[[ONE, ONE]]]]
        for cosine, sine in (([], [[[0, 0]]]), ([[[ONE]]], [[[0]]]),
                             ([[[ONE, ONE], [ONE, ONE]]], [[[0, 0], [0, 0]]]),
                             ([[[0x7F80, ONE]]], [[[0, 0]]])):
            with self.assertRaises(ValueError):
                rotary_apply_pair_candidate(query, key, cosine, sine)
        with self.assertRaises(ValueError):
            rotary_apply_pair_candidate([[[[ONE] * 3]]], [[[[ONE] * 3]]], [[[ONE] * 3]], [[[0] * 3]])
        maximum = [[[[0x7F7F, 0xFF7F]]]]
        with self.assertRaises(UnsupportedCandidateArithmetic):
            rotary_apply_pair_candidate(maximum, maximum, [[[ONE, ONE]]], [[[ONE, ONE]]])

    def test_determinism_false_flags_and_rehashed_tampering(self):
        result = rotary_table_candidate([[0, 1]], [F32_ONE], retain_steps=True)
        self.assertEqual(result, rotary_table_candidate([[0, 1]], [F32_ONE], retain_steps=True))
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed",
                     "primitive_semantics_qualified", "full_model_qualified",
                     "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(result[flag], False)
        altered = copy.deepcopy(result)
        altered["cosine_bits"][0][1][0] = 0
        self.assertFalse(verify_rotary_table_candidate([[0, 1]], [F32_ONE], _rehash(altered))["valid"])
        query = key = [[[[ONE, ONE]]]]
        cosine, sine = [[[ONE, ONE]]], [[[0, 0]]]
        applied = rotary_apply_pair_candidate(query, key, cosine, sine)
        applied["table_values_generation_verified"] = True
        self.assertFalse(verify_rotary_apply_pair_candidate(query, key, cosine, sine, _rehash(applied))["valid"])

    def test_standalone_candidate_without_framework(self):
        code = (
            "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;"
            "from bioprocess_runtime.standard_decoder_rotary import rotary_table_candidate;"
            "print(json.dumps(rotary_table_candidate([[0]],[0x3f800000])['cosine_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "[[[16256, 16256]]]")


if __name__ == "__main__":
    unittest.main()
