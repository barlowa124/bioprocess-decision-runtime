import copy
import hashlib
import json
import subprocess
import sys
import unittest

from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_primitives import (
    PROFILE_ID,
    UnsupportedCandidateArithmetic,
    linear_bias_candidate,
    verify_linear_bias_candidate,
)


ONE = 0x3F80
ZERO = 0x0000


class StandardDecoderPrimitiveTests(unittest.TestCase):
    def test_small_matrix_with_bias(self):
        inputs = [[ONE, 0x4000], [0xBF80, ONE]]
        weights = [[0x4040, 0x4080], [0xBF80, 0x3F00]]
        biases = [0x3F00, 0xC000]
        before = copy.deepcopy((inputs, weights, biases))
        result = linear_bias_candidate(inputs, weights, biases, retain_steps=True)
        self.assertEqual(result["output_bits"], [[0x4138, 0xC000], [0x3FC0, 0xBF00]])
        self.assertEqual(result["geometry"], {"rows": 2, "outputs": 2, "input_width": 2})
        self.assertEqual(len(result["steps"]), 4)
        self.assertEqual(result["profile"]["profile_id"], PROFILE_ID)
        self.assertEqual((inputs, weights, biases), before)
        self.assertTrue(verify_linear_bias_candidate(inputs, weights, biases, result)["valid"])

    def test_bias_added_before_output_rounding(self):
        result = linear_bias_candidate([[ONE, 0x3B80]], [[ONE, ONE]], [0x3B80], retain_steps=True)
        self.assertEqual(result["output_bits"], [[0x3F81]])
        self.assertEqual(result["steps"][0]["accumulator_f32_bits"], [0x3F800000, 0x3F808000])
        self.assertEqual(result["steps"][0]["biased_f32_bits"], 0x3F810000)

    def test_sequential_cancellation_order(self):
        result = linear_bias_candidate([[0x4B80, ONE, 0xCB80]], [[ONE, ONE, ONE]], [ONE], retain_steps=True)
        self.assertEqual(result["steps"][0]["accumulator_f32_bits"], [0x4B800000, 0x4B800000, ZERO])
        self.assertEqual(result["output_bits"], [[ONE]])
        reordered = linear_bias_candidate([[0x4B80, 0xCB80, ONE]], [[ONE, ONE, ONE]], [ONE])
        self.assertEqual(reordered["output_bits"], [[0x4000]])

    def test_gradual_underflow_and_ties(self):
        half_minimum = linear_bias_candidate([[0x0001]], [[0x3700]], [ZERO], retain_steps=True)
        self.assertEqual(half_minimum["steps"][0]["product_f32_bits"], [0])
        minimum = linear_bias_candidate([[0x0001]], [[0x3780]], [ZERO], retain_steps=True)
        self.assertEqual(minimum["steps"][0]["product_f32_bits"], [1])
        self.assertEqual(minimum["output_bits"], [[ZERO]])
        negative = linear_bias_candidate([[0x8001]], [[0x3F00]], [ZERO])
        self.assertEqual(negative["output_bits"], [[0x8000]])

    def test_signed_zero_product_and_positive_initial_accumulator(self):
        result = linear_bias_candidate([[0x8000]], [[ONE]], [0x8000], retain_steps=True)
        self.assertEqual(result["steps"][0]["product_f32_bits"], [0x80000000])
        self.assertEqual(result["steps"][0]["accumulator_f32_bits"], [ZERO])
        self.assertEqual(result["output_bits"], [[ZERO]])

    def test_overflow_abstains(self):
        with self.assertRaises(UnsupportedCandidateArithmetic):
            linear_bias_candidate([[0x7F7F]], [[0x4000]], [ZERO])
        with self.assertRaises(UnsupportedCandidateArithmetic):
            linear_bias_candidate([[0x7F7F, 0x7F7F]], [[ONE, ONE]], [ZERO])
        with self.assertRaises(UnsupportedCandidateArithmetic):
            linear_bias_candidate([[0x7F7F]], [[ONE]], [0x7B00])

    def test_nonfinite_and_invalid_bits_rejected(self):
        for bits in (0x7F80, 0xFF80, 0x7FC0, True, -1, 0x10000, 1.0):
            with self.subTest(bits=bits):
                for operands in (([[bits]], [[ONE]], [ZERO]),
                                 ([[ONE]], [[bits]], [ZERO]),
                                 ([[ONE]], [[ONE]], [bits])):
                    with self.assertRaises(ValueError):
                        linear_bias_candidate(*operands)

    def test_shape_and_work_limit_validation(self):
        cases = (([], [[ONE]], [ZERO]), ([[ONE]], [], [ZERO]),
                 ([[ONE]], [[ONE]], []), ([[ONE], []], [[ONE]], [ZERO]),
                 ([[ONE, ONE]], [[ONE]], [ZERO]),
                 ([[ONE]], [[ONE], [ONE]], [ZERO]))
        for operands in cases:
            with self.assertRaises(ValueError):
                linear_bias_candidate(*operands)
        with self.assertRaises(ValueError):
            linear_bias_candidate([[ONE, ONE]], [[ONE, ONE]], [ZERO], max_scalar_products=1)
        for limit in (True, 0, -1, 2.0):
            with self.assertRaises(ValueError):
                linear_bias_candidate([[ONE]], [[ONE]], [ZERO], max_scalar_products=limit)
        with self.assertRaises(ValueError):
            linear_bias_candidate([[ONE]], [[ONE]], [ZERO], retain_steps=1)

    def test_trace_optional_and_flags_false(self):
        plain = linear_bias_candidate([[ONE]], [[ONE]], [ZERO])
        traced = linear_bias_candidate([[ONE]], [[ONE]], [ZERO], retain_steps=True)
        self.assertEqual(plain["output_bits"], traced["output_bits"])
        self.assertEqual(plain["steps"], [])
        self.assertFalse(plain["trace_retained"])
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed",
                     "primitive_semantics_qualified", "full_model_qualified",
                     "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(plain[flag], False)
        self.assertEqual(plain["status"], "candidate_executed_uncompared")

    def test_tampered_result_cannot_verify(self):
        result = linear_bias_candidate([[ONE]], [[ONE]], [ZERO])
        result["primitive_semantics_qualified"] = True
        result.pop("result_sha256")
        result["result_sha256"] = hashlib.sha256(canonical_json(result).encode()).hexdigest()
        self.assertFalse(verify_linear_bias_candidate([[ONE]], [[ONE]], [ZERO], result)["valid"])
        self.assertFalse(verify_linear_bias_candidate([[ONE]], [[ONE]], [ZERO], None)["valid"])
        fresh = linear_bias_candidate([[ONE]], [[ONE]], [ZERO])
        self.assertFalse(verify_linear_bias_candidate([[0x4000]], [[ONE]], [ZERO], fresh)["valid"])

    def test_operates_without_torch_available(self):
        code = (
            "import sys,json; sys.modules['torch']=None; "
            "from bioprocess_runtime.standard_decoder_primitives import linear_bias_candidate; "
            "print(json.dumps(linear_bias_candidate([[0x3f80]],[[0x3f80]],[0])['output_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [[ONE]])


if __name__ == "__main__":
    unittest.main()
