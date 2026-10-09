import copy
import hashlib
import json
import struct
import subprocess
import sys
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from bioprocess_runtime.standard_decoder_softmax import (
    exp_nonpositive_f32_candidate, scale_score_candidate, causal_mask_candidate,
    add_score_mask_candidate, softmax_candidate, float32_scalar_bits,
)
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic
from bioprocess_runtime.serialization import canonical_json


ONE = 0x3F80
MINIMUM = 0xFF7F


def _value(bits):
    return struct.unpack("!f", struct.pack("!I", bits))[0]


def _bits(value):
    return struct.unpack("!I", struct.pack("!f", value))[0]


class StandardDecoderSoftmaxTests(unittest.TestCase):
    def test_exponential_bits_and_intervals_against_decimal_cases(self):
        for value in (0, -0.03125, -1, -32, -87.25, -100, -103, -104, -127):
            source = _bits(value)
            result = exp_nonpositive_f32_candidate(source)
            with localcontext() as context:
                context.prec = 400
                reference = Decimal.from_float(_value(source)).exp()
            self.assertEqual(result["f32_bits"], _bits(float(reference)))
            if "lower" in result:
                self.assertLessEqual(Fraction(**result["lower"]), Fraction(reference))
                self.assertLessEqual(Fraction(reference), Fraction(**result["upper"]))
        self.assertEqual(exp_nonpositive_f32_candidate(_bits(-100))["f32_bits"], 27)
        self.assertEqual(exp_nonpositive_f32_candidate(_bits(-104))["f32_bits"], 0)

    def test_proven_underflow_and_term_limit_abstention(self):
        self.assertGreater(Fraction(5, 2) ** 128, 2 ** 150)
        for bits in (_bits(-128), _bits(-1000), 0xFF7F0000):
            result = exp_nonpositive_f32_candidate(bits, max_terms=1)
            self.assertEqual(result["f32_bits"], 0)
            self.assertEqual(result["rounding_basis"], "exact_underflow_bound")
        with self.assertRaises(UnsupportedCandidateArithmetic):
            exp_nonpositive_f32_candidate(_bits(-1), max_terms=1)
        for bits in (_bits(1), 0x7F800000, True):
            with self.assertRaises(ValueError):
                exp_nonpositive_f32_candidate(bits)

    def test_scale_and_signed_zero(self):
        result = scale_score_candidate([[[[0x4331, 0xC2B0, 0x8000]]]], _bits(0.5), retain_steps=True)
        self.assertEqual(result["output_bits"], [[[[0x42B1, 0xC230, 0x8000]]]])
        self.assertEqual(len(result["steps"]), 3)
        self.assertEqual(float32_scalar_bits(0.1), 0x3DCCCCCD)
        for scalar in (True, 0, -1, float("inf"), 10 ** 1000):
            with self.assertRaises(ValueError):
                float32_scalar_bits(scalar)

    def test_causal_and_sliding_masks_are_singleton_batch_and_head(self):
        full = causal_mask_candidate(3)["output_bits"]
        self.assertEqual(full, [[[[0, MINIMUM, MINIMUM], [0, 0, MINIMUM], [0, 0, 0]]]])
        window = causal_mask_candidate(3, sliding_window=2)["output_bits"]
        self.assertEqual(window[0][0][2], [MINIMUM, 0, 0])
        diagonal = causal_mask_candidate(3, sliding_window=1)["output_bits"]
        self.assertEqual(diagonal[0][0], [[0, MINIMUM, MINIMUM], [MINIMUM, 0, MINIMUM], [MINIMUM, MINIMUM, 0]])

    def test_mask_add_broadcasts_only_singleton_batch_and_head(self):
        score = [[[[0x4000, ONE], [ONE, 0x4000]]], [[[0x4000, ONE], [ONE, 0x4000]]]]
        mask = causal_mask_candidate(2)["output_bits"]
        result = add_score_mask_candidate(score, mask)
        self.assertEqual(result["output_bits"], [[[[0x4000, MINIMUM], [ONE, 0x4000]]], [[[0x4000, MINIMUM], [ONE, 0x4000]]]])
        with self.assertRaises(ValueError):
            add_score_mask_candidate(score, mask * 2)
        with self.assertRaises(ValueError):
            add_score_mask_candidate(score, [[[[ONE, 0], [0, ONE]]]])

    def test_uniform_softmax_casts_without_bf16_renormalization(self):
        scores = [[[[0, 0, 0], [0xBF80, 0xBF80, 0xBF80]]]]
        result = softmax_candidate(scores, retain_steps=True)
        self.assertEqual(result["output_bits"], [[[[0x3EAB] * 3, [0x3EAB] * 3]]])
        self.assertEqual(result["steps"][0]["denominator_f32_bits"], _bits(3))
        self.assertEqual(result["steps"][0]["probability_f32_bits"], [0x3EAAAAAB] * 3)
        self.assertNotEqual(sum(_value(bits << 16) for bits in result["output_bits"][0][0][0]), 1)

    def test_masked_softmax_zeroes_future_keys_by_underflow(self):
        scores = [[[[0x4000, ONE, 0], [ONE, 0x4000, 0], [0, ONE, 0x4000]]]]
        masked = add_score_mask_candidate(scores, causal_mask_candidate(3)["output_bits"])
        result = softmax_candidate(masked["output_bits"], retain_steps=True)
        self.assertEqual(result["output_bits"][0][0][0], [ONE, 0, 0])
        self.assertEqual(result["output_bits"][0][0][1][2], 0)
        self.assertEqual(result["steps"][0]["exponential_rounding"][1]["rounding_basis"], "exact_underflow_bound")

    def test_nonfinite_overflow_shapes_and_limits_rejected(self):
        for scores in ([], [[[]]], [[[[True]]]], [[[[0x7F80]]]], [[[[1.0]]]]):
            with self.assertRaises(ValueError):
                softmax_candidate(scores)
        with self.assertRaises(UnsupportedCandidateArithmetic):
            scale_score_candidate([[[[0x7F7F]]]], _bits(2))
        with self.assertRaises(UnsupportedCandidateArithmetic):
            softmax_candidate([[[[0x7F7F, MINIMUM]]]])
        with self.assertRaises(UnsupportedCandidateArithmetic):
            add_score_mask_candidate([[[[MINIMUM]]]], [[[[MINIMUM]]]])
        for terms in (True, 0, 513, 1.0):
            with self.assertRaises(ValueError):
                softmax_candidate([[[[0]]]], max_exp_terms=terms)
        for window in (True, 0, -1):
            with self.assertRaises(ValueError):
                causal_mask_candidate(3, sliding_window=window)

    def test_determinism_immutability_and_false_flags(self):
        scores = [[[[0, ONE]]]]
        before = copy.deepcopy(scores)
        result = softmax_candidate(scores)
        self.assertEqual(result, softmax_candidate(scores))
        self.assertEqual(scores, before)
        self.assertEqual(result["steps"], [])
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed", "primitive_semantics_qualified",
                     "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(result[flag], False)
        body = {key: value for key, value in result.items() if key != "result_sha256"}
        self.assertEqual(result["result_sha256"], hashlib.sha256(canonical_json(body).encode()).hexdigest())

    def test_without_framework_dependencies(self):
        code = (
            "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;"
            "from bioprocess_runtime.standard_decoder_softmax import softmax_candidate;"
            "print(json.dumps(softmax_candidate([[[[0,0]]]])['output_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [[[[0x3F00, 0x3F00]]]])


if __name__ == "__main__":
    unittest.main()
