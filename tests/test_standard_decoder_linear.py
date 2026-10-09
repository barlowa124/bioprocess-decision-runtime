import copy
import hashlib
import json
import subprocess
import sys
import unittest

from bioprocess_runtime.standard_decoder_linear import (
    linear_candidate, verify_linear_candidate, make_linear_profile, execute_linear_instruction,
)
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from bioprocess_runtime.standard_decoder_primitives import UnsupportedCandidateArithmetic
from bioprocess_runtime.serialization import canonical_json
from tests.test_standard_decoder_cone_v3 import _rotary_fixture


ONE = 0x3F80


class StandardDecoderLinearTests(unittest.TestCase):
    def test_unbiased_rectangular_projection(self):
        inputs = [[ONE, 0x4000], [0xBF80, ONE]]
        weights = [[0x4040, 0x4080], [0xBF80, 0x3F00]]
        before = copy.deepcopy((inputs, weights))
        result = linear_candidate(inputs, weights, retain_steps=True)
        self.assertEqual(result["output_bits"], [[0x4130, 0], [ONE, 0x3FC0]])
        self.assertEqual(result["geometry"], {"rows": 2, "outputs": 2, "input_width": 2})
        self.assertEqual(len(result["steps"]), 4)
        self.assertEqual((inputs, weights), before)
        self.assertTrue(verify_linear_candidate(inputs, weights, result)["valid"])

    def test_reduction_order_and_no_extra_bias_add(self):
        result = linear_candidate([[0x4B80, ONE, 0xCB80]], [[ONE] * 3], retain_steps=True)
        self.assertEqual(result["output_bits"], [[0]])
        self.assertEqual(result["steps"][0]["accumulator_f32_bits"], [0x4B800000, 0x4B800000, 0])
        self.assertNotIn("biased_f32_bits", result["steps"][0])
        self.assertEqual(linear_candidate([[0x4B80, 0xCB80, ONE]], [[ONE] * 3])["output_bits"], [[ONE]])
        tie = linear_candidate([[ONE, 0x3B80]], [[ONE, ONE]])
        self.assertEqual(tie["output_bits"], [[ONE]])

    def test_signed_zero_subnormal_and_overflow(self):
        result = linear_candidate([[0x8000]], [[ONE]], retain_steps=True)
        self.assertEqual(result["steps"][0]["product_f32_bits"], [0x80000000])
        self.assertEqual(result["output_bits"], [[0]])
        self.assertEqual(linear_candidate([[0x8001]], [[0x3F00]])["output_bits"], [[0x8000]])
        with self.assertRaises(UnsupportedCandidateArithmetic):
            linear_candidate([[0x7F7F]], [[0x4000]])

    def test_bad_operands_shapes_and_limits(self):
        for inputs, weights in (([], [[ONE]]), ([[ONE]], []), ([[ONE], []], [[ONE]]),
                                ([[ONE]], [[ONE, ONE]]), ([[True]], [[ONE]]),
                                ([[0x7F80]], [[ONE]])):
            with self.assertRaises(ValueError):
                linear_candidate(inputs, weights)
        with self.assertRaises(ValueError):
            linear_candidate([[ONE, ONE]], [[ONE, ONE]], max_scalar_products=1)
        for limit in (0, True, 1.0):
            with self.assertRaises(ValueError):
                linear_candidate([[ONE]], [[ONE]], max_scalar_products=limit)

    def test_instruction_binding_reshapes_leading_dimensions(self):
        program, bank = _rotary_fixture()
        node = next(node for node in program["instructions"] if node["outputs"] == ["layer.0.attention.projected"])
        profile = make_linear_profile(program, node["id"], {"B": 2, "S": 3})
        input_name = node["inputs"][0]
        inputs = {input_name: make_bfloat16_snapshot([[[ONE] * 8] * 3] * 2, [2, 3, 8])}
        parameters = {name: bank[name] for name in node["parameter_refs"]}
        result = execute_linear_instruction(program, profile, inputs, parameters)
        self.assertEqual(result["output_snapshots"][node["outputs"][0]]["bits"], [[[0x4100] * 8] * 3] * 2)
        altered = {name: make_bfloat16_snapshot([[0] * 8] * 8, [8, 8]) for name in parameters}
        with self.assertRaises(ValueError):
            execute_linear_instruction(program, profile, inputs, altered)

    def test_determinism_false_flags_and_rehashed_tampering(self):
        result = linear_candidate([[ONE]], [[ONE]])
        self.assertEqual(result, linear_candidate([[ONE]], [[ONE]]))
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed", "primitive_semantics_qualified",
                     "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(result[flag], False)
        altered = copy.deepcopy(result)
        altered["output_bits"][0][0] = 0
        body = {key: value for key, value in altered.items() if key != "result_sha256"}
        altered["result_sha256"] = hashlib.sha256(canonical_json(body).encode()).hexdigest()
        self.assertFalse(verify_linear_candidate([[ONE]], [[ONE]], altered)["valid"])

    def test_without_framework_dependencies(self):
        code = (
            "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;"
            "from bioprocess_runtime.standard_decoder_linear import linear_candidate;"
            "print(json.dumps(linear_candidate([[0x3f80]],[[0x3f80]])['output_bits']))"
        )
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), [[ONE]])


if __name__ == "__main__":
    unittest.main()
