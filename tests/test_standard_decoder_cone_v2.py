import copy
import unittest

from bioprocess_runtime import standard_decoder_cone as v1
from bioprocess_runtime import standard_decoder_cone_v2 as v2
from tests.test_standard_decoder_cone import _connected_fixture
from tests.test_standard_decoder_execution import _rehash


class StandardDecoderConeV2Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _connected_fixture()
        self.tokens = [[0, 1, 2, 0]]
        self.bindings = {"B": 1, "S": 4}

    def _case(self, target, bindings=None):
        profile = v2.make_connected_profile(self.program, target, bindings or self.bindings)
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_qkv_head_states_are_computed_from_tokens(self):
        for projection, heads in (("query", 2), ("key", 1), ("value", 1)):
            profile, parameters = self._case(f"layer.0.{projection}.heads")
            report = v2.execute_connected(self.program, profile, self.tokens, parameters)
            expected_head = [[0x40D5] * 4, [0xC095] * 4, [0x3F80] * 4, [0x40D5] * 4]
            self.assertEqual(report["target_snapshot"]["shape"], [1, heads, 4, 4])
            self.assertEqual(report["target_snapshot"]["bits"], [[expected_head for _ in range(heads)]])
            self.assertEqual([record["opcode"] for record in report["trace"]],
                             ["EMBEDDING", "RMS_NORM_PLAIN", "LINEAR_BIAS", "RESHAPE_TRANSPOSE_HEADS"])
            self.assertTrue(v2.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_value_kv_repetition_executes_without_rotary_substitution(self):
        profile, parameters = self._case("layer.0.value.repeated")
        report = v2.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [1, 2, 4, 4])
        self.assertEqual(report["target_snapshot"]["bits"][0][0], report["target_snapshot"]["bits"][0][1])
        self.assertEqual(report["trace"][-1]["opcode"], "REPEAT_KV")
        for target in ("layer.0.query.rotary", "layer.0.key.repeated", "selected_token_id"):
            with self.assertRaisesRegex(ValueError, "Unsupported connected v2 opcodes"):
                self._case(target)

    def test_positions_are_generated_fresh_for_multiple_batches(self):
        profile, parameters = self._case("position_ids", {"B": 2, "S": 3})
        self.assertEqual(parameters, {})
        report = v2.execute_connected(self.program, profile, [[0, 1, 2], [1, 2, 0]], parameters)
        self.assertEqual(report["target_snapshot"]["bits"], [[0, 1, 2]])
        self.assertEqual(report["target_snapshot"]["shape"], [1, 3])
        self.assertEqual(report["trace"][0]["opcode"], "ARANGE")
        self.assertFalse(report["boundary_activation_inputs_used"])
        self.assertFalse(report["framework_arithmetic_fallback_used"])

    def test_v1_reports_and_default_contract_are_preserved(self):
        profile = v1.make_connected_profile(self.program, "layer.0.query.flat", self.bindings)
        parameters = {name: self.bank[name] for name in profile["parameter_commitments"]}
        report = v1.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(profile["profile_id"], "standard-decoder-token-rooted-cone-v1")
        self.assertTrue(v1.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
        with self.assertRaisesRegex(ValueError, "RESHAPE_TRANSPOSE_HEADS"):
            v1.make_connected_profile(self.program, "layer.0.query.heads", self.bindings)
        self.assertFalse(v2.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
        new_profile, new_parameters = self._case("layer.0.query.flat")
        new_report = v2.execute_connected(self.program, new_profile, self.tokens, new_parameters)
        self.assertEqual(new_report["target_snapshot"], report["target_snapshot"])
        self.assertNotEqual(new_report["execution_sha256"], report["execution_sha256"])

    def test_layout_trace_links_fresh_input_and_output_commitments(self):
        profile, parameters = self._case("layer.0.value.repeated")
        report = v2.execute_connected(self.program, profile, self.tokens, parameters)
        previous = report["trace_root_sha256"]
        descriptors = {"input_ids": report["root_token_descriptor"]}
        for record in report["trace"]:
            self.assertEqual(record["previous_trace_sha256"], previous)
            for name, descriptor in record["inputs"].items():
                self.assertEqual(descriptor, descriptors[name])
            descriptors.update(record["outputs"])
            previous = record["trace_sha256"]
        self.assertEqual(previous, report["trace_final_sha256"])
        self.assertEqual(descriptors[profile["target"]]["sha256"], report["target_snapshot"]["sha256"])
        for flag in ("primitive_semantics_qualified", "full_model_qualified",
                     "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[flag], False)

    def test_rehashed_layout_profile_and_report_tampering_rejected(self):
        profile, parameters = self._case("layer.0.query.heads")
        altered = copy.deepcopy(profile)
        altered["instruction_profiles"][altered["required_instruction_ids"][-1]]["attributes"]["heads"] = 3
        _rehash(altered, "profile_sha256")
        with self.assertRaises(ValueError):
            v2.execute_connected(self.program, altered, self.tokens, parameters)
        report = v2.execute_connected(self.program, profile, self.tokens, parameters)
        altered = copy.deepcopy(report)
        altered["target_snapshot"]["bits"][0][0][0][0] = 0
        _rehash(altered, "execution_sha256")
        self.assertFalse(v2.verify_connected(self.program, profile, self.tokens, parameters, altered)["valid"])


if __name__ == "__main__":
    unittest.main()
