import copy
import hashlib
import json
import subprocess
import sys
import unittest

from bioprocess_runtime.serialization import canonical_json
from bioprocess_runtime.standard_decoder_attention import attention_matmul_candidate, verify_attention_matmul_candidate
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic


ONE = 0x3F80


class StandardDecoderAttentionTests(unittest.TestCase):
    def test_qk_rectangular_transpose_contract(self):
        query = [[[[ONE, 0x4000], [0xBF80, ONE]]]]
        key = [[[[0x4040, 0x4080], [0xBF80, 0x3F00], [0, 0x4000]]]]
        before = copy.deepcopy((query, key))
        result = attention_matmul_candidate("MATMUL_QK", query, key, retain_steps=True)
        self.assertEqual(result["output_bits"], [[[[0x4130, 0, 0x4080], [ONE, 0x3FC0, 0x4000]]]])
        self.assertEqual(result["geometry"]["output_shape"], [1, 1, 2, 3])
        self.assertEqual(len(result["steps"]), 6)
        self.assertEqual((query, key), before)
        self.assertTrue(verify_attention_matmul_candidate("MATMUL_QK", query, key, result)["valid"])

    def test_av_rectangular_value_contract(self):
        probability = [[[[0x3F00, 0x3F00, 0], [0, 0x3F00, 0x3F00]]]]
        value = [[[[0x4000, 0x4080], [0x4080, 0], [0, 0x4100]]]]
        result = attention_matmul_candidate("MATMUL_AV", probability, value)
        self.assertEqual(result["output_bits"], [[[[0x4040, 0x4000], [0x4000, 0x4080]]]])
        self.assertEqual(result["geometry"]["output_shape"], [1, 1, 2, 2])
        self.assertEqual(result["geometry"]["contraction_width"], 3)
        self.assertFalse(result["attention_probability_generation_verified"])
        self.assertTrue(verify_attention_matmul_candidate("MATMUL_AV", probability, value, result)["valid"])

    def test_batches_and_heads_are_independent(self):
        query = [[[[ONE]], [[0x4000]]], [[[0x4040]], [[0x4080]]]]
        key = [[[[0x4000]], [[0x4040]]], [[[0x4080]], [[0x40A0]]]]
        result = attention_matmul_candidate("MATMUL_QK", query, key)
        self.assertEqual(result["output_bits"], [[[[0x4000]], [[0x40C0]]], [[[0x4140]], [[0x41A0]]]])

    def test_sequential_fp32_cancellation_order(self):
        left = [[[[0x4B80, ONE, 0xCB80]]]]
        right = [[[[ONE, ONE, ONE]]]]
        result = attention_matmul_candidate("MATMUL_QK", left, right, retain_steps=True)
        self.assertEqual(result["output_bits"], [[[[0]]]])
        self.assertEqual(result["steps"][0]["accumulator_f32_bits"], [0x4B800000, 0x4B800000, 0])
        reordered = attention_matmul_candidate("MATMUL_QK", [[[[0x4B80, 0xCB80, ONE]]]], right)
        self.assertEqual(reordered["output_bits"], [[[[ONE]]]])
        av = attention_matmul_candidate("MATMUL_AV", left, [[[[ONE], [ONE], [ONE]]]])
        self.assertEqual(av["output_bits"], [[[[0]]]])

    def test_signed_zero_and_gradual_underflow(self):
        zero = attention_matmul_candidate("MATMUL_QK", [[[[0x8000]]]], [[[[ONE]]]], retain_steps=True)
        self.assertEqual(zero["steps"][0]["product_f32_bits"], [0x80000000])
        self.assertEqual(zero["output_bits"], [[[[0]]]])
        tiny = attention_matmul_candidate("MATMUL_QK", [[[[0x8001]]]], [[[[0x3F00]]]])
        self.assertEqual(tiny["output_bits"], [[[[0x8000]]]])
        ties = attention_matmul_candidate("MATMUL_QK", [[[[0x0003]]]], [[[[0x3F00]]]])
        self.assertEqual(ties["output_bits"], [[[[2]]]])

    def test_overflow_abstains(self):
        cases = (([[[[0x7F7F]]]], [[[[0x4000]]]]),
                 ([[[[0x7F7F, 0x7F7F]]]], [[[[ONE, ONE]]]]),
                 ([[[[0x7F7F, 0x7B00]]]], [[[[ONE, ONE]]]]))
        for left, right in cases:
            with self.assertRaises(UnsupportedCandidateArithmetic):
                attention_matmul_candidate("MATMUL_QK", left, right)

    def test_no_implicit_broadcast_and_contraction_mismatch(self):
        unit = [[[[ONE]]]]
        for right in ([[[[ONE]]], [[[ONE]]]], [[[[ONE]], [[ONE]]]], [[[[ONE, ONE]]]]):
            with self.assertRaises(ValueError):
                attention_matmul_candidate("MATMUL_QK", unit, right)
        with self.assertRaises(ValueError):
            attention_matmul_candidate("MATMUL_AV", [[[[ONE, ONE]]]], unit)

    def test_bad_geometry_values_opcode_and_limits(self):
        unit = [[[[ONE]]]]
        for left in (None, [], [[[]]], [[[[True]]]], [[[[0x7F80]]]], [[[[0x7FC0]]]],
                     [[[[1.0]]]], [[[[ONE], []]]]):
            with self.assertRaises(ValueError):
                attention_matmul_candidate("MATMUL_QK", left, unit)
        for opcode in ("LINEAR", None, []):
            with self.assertRaises(ValueError):
                attention_matmul_candidate(opcode, unit, unit)
        for limit in (0, True, -1, 1.0):
            with self.assertRaises(ValueError):
                attention_matmul_candidate("MATMUL_QK", unit, unit, max_scalar_products=limit)
        with self.assertRaises(ValueError):
            attention_matmul_candidate("MATMUL_QK", [[[[ONE, ONE]]]], [[[[ONE, ONE]]]], max_scalar_products=1)
        with self.assertRaises(ValueError):
            attention_matmul_candidate("MATMUL_QK", unit, unit, retain_steps=1)

    def test_determinism_limits_and_false_flags(self):
        unit = [[[[ONE]]]]
        result = attention_matmul_candidate("MATMUL_QK", unit, unit)
        self.assertEqual(result, attention_matmul_candidate("MATMUL_QK", unit, unit))
        self.assertEqual(result["steps"], [])
        for flag in ("attention_probability_generation_verified", "framework_arithmetic_fallback_used",
                     "native_comparison_performed", "primitive_semantics_qualified", "full_attention_qualified",
                     "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(result[flag], False)
        custom = attention_matmul_candidate("MATMUL_QK", unit, unit, max_scalar_products=1)
        self.assertTrue(verify_attention_matmul_candidate("MATMUL_QK", unit, unit, custom, max_scalar_products=1)["valid"])
        self.assertFalse(verify_attention_matmul_candidate("MATMUL_QK", unit, unit, custom)["valid"])

    def test_rehashed_tampering_and_changed_operands_rejected(self):
        unit = [[[[ONE]]]]
        result = attention_matmul_candidate("MATMUL_QK", unit, unit)
        result["full_attention_qualified"] = True
        result.pop("result_sha256")
        result["result_sha256"] = hashlib.sha256(canonical_json(result).encode()).hexdigest()
        self.assertFalse(verify_attention_matmul_candidate("MATMUL_QK", unit, unit, result)["valid"])
        fresh = attention_matmul_candidate("MATMUL_QK", unit, unit)
        self.assertFalse(verify_attention_matmul_candidate("MATMUL_QK", [[[[0]]]], unit, fresh)["valid"])
        self.assertFalse(verify_attention_matmul_candidate("MATMUL_QK", unit, unit, None)["valid"])

    def test_without_framework_dependencies(self):
        code = (
            "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;"
            "from bioprocess_runtime.standard_decoder_attention import attention_matmul_candidate;"
            "print(json.dumps(attention_matmul_candidate('MATMUL_QK',[[[[0x3f80]]]],[[[[0x3f80]]]])['output_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [[[[ONE]]]])


if __name__ == "__main__":
    unittest.main()
