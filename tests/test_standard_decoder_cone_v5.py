import copy
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v4 as v4
from bioprocess_runtime import standard_decoder_cone_v5 as v5
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "layer.0.attention.probability"


class StandardDecoderConeV5Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.bindings = {"B": 1, "S": 3}

    def _case(self, target=TARGET, bindings=None):
        profile = v5.make_connected_profile(self.program, target, bindings or self.bindings)
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fresh_probabilities_match_independent_fixed_bit_cases(self):
        profile, parameters = self._case()
        report = v5.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        expected = [[0x3F80, 0, 0], [0x008C, 0x3F80, 0], [0x3E6F, 0x391B, 0x3F44]]
        self.assertEqual(report["target_snapshot"]["bits"], [[expected, expected]])
        self.assertEqual(report["target_snapshot"]["shape"], [1, 2, 3, 3])
        self.assertTrue(report["probabilities_generated_in_this_run"])
        self.assertTrue(report["causal_mask_generated_in_this_run"])
        self.assertFalse(report["boundary_activation_inputs_used"])
        self.assertTrue(v5.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_prefix_runs_once_and_delayed_mask_order_is_disclosed(self):
        profile, parameters = self._case()
        with mock.patch.object(v5.v4, "execute_connected", wraps=v4.execute_connected) as prefix:
            report = v5.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_called_once()
        self.assertEqual([record["opcode"] for record in report["trace"][-4:]], ["SCALE", "CAUSAL_MASK", "ADD", "SOFTMAX"])
        self.assertEqual([record["instruction_id"] for record in report["trace"]], profile["required_instruction_ids"])
        self.assertEqual(set(profile["required_instruction_ids"]), set(profile["canonical_required_instruction_ids"]))
        self.assertNotEqual(profile["required_instruction_ids"], profile["canonical_required_instruction_ids"])
        self.assertTrue(report["mask_branch_evaluated_after_score_prefix"])
        self.assertEqual(report["trace"][-4]["previous_trace_sha256"], report["prefix_execution"]["trace_final_sha256"])

    def test_multibatch_mask_remains_singleton_and_probabilities_match(self):
        profile, parameters = self._case(bindings={"B": 2, "S": 3})
        report = v5.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 2, 3, 3])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        mask = next(record for record in report["trace"] if record["opcode"] == "CAUSAL_MASK")
        self.assertEqual(next(iter(mask["outputs"].values()))["shape"], [1, 1, 3, 3])

    def test_sliding_mask_contract_uses_frozen_window(self):
        altered = copy.deepcopy(self.program)
        mask = next(node for node in altered["instructions"] if node["opcode"] == "CAUSAL_MASK")
        mask["outputs"] = ["mask.sliding"]
        mask["attributes"]["sliding_window"] = 1
        _rehash(mask, "instruction_sha256")
        altered["tensors"]["mask.sliding"] = altered["tensors"].pop("mask.full")
        add = next(node for node in altered["instructions"] if node["outputs"] == ["layer.0.attention.masked_scores"])
        add["inputs"][1] = "mask.sliding"
        _rehash(add, "instruction_sha256")
        _rehash(altered, "program_sha256")
        profile = v5.make_connected_profile(altered, TARGET, self.bindings)
        parameters = {name: self.bank[name] for name in profile["parameter_commitments"]}
        report = v5.execute_connected(altered, profile, self.tokens, parameters)
        expected = [[0x3F80, 0, 0], [0, 0x3F80, 0], [0, 0, 0x3F80]]
        self.assertEqual(report["target_snapshot"]["bits"], [[expected, expected]])

    def test_rehashed_wrong_contracts_are_rejected(self):
        for opcode, attributes in (("SOFTMAX", {"axis": 0, "accumulation_dtype": "torch.float32", "output_dtype": "torch.bfloat16"}),
                                   ("SCALE", {"scalar": True}),
                                   ("CAUSAL_MASK", {"sequence_length": "S", "sliding_window": 0})):
            altered = copy.deepcopy(self.program)
            node = next(node for node in altered["instructions"] if node["opcode"] == opcode)
            node["attributes"] = attributes
            _rehash(node, "instruction_sha256")
            _rehash(altered, "program_sha256")
            with self.assertRaises(ValueError):
                v5.make_connected_profile(altered, TARGET, self.bindings)
        for target in ("selected_token_id", "layer.0.attention.head_output"):
            with self.assertRaises(ValueError):
                self._case(target)

    def test_trace_mask_carrier_and_probabilities_are_linked(self):
        profile, parameters = self._case()
        report = v5.execute_connected(self.program, profile, self.tokens, parameters)
        descriptors = {"input_ids": report["root_token_descriptor"]}
        previous = report["trace_root_sha256"]
        for record in report["trace"]:
            self.assertEqual(record["previous_trace_sha256"], previous)
            for name, descriptor in record["inputs"].items():
                self.assertEqual(descriptor, descriptors[name])
            descriptors.update(record["outputs"])
            previous = record["trace_sha256"]
        self.assertEqual(previous, report["trace_final_sha256"])
        self.assertEqual(descriptors[TARGET]["sha256"], report["target_snapshot"]["sha256"])

    def test_external_probabilities_rehashed_tampering_and_limits_rejected(self):
        profile, parameters = self._case()
        with self.assertRaises(ValueError):
            v5.execute_connected(self.program, profile, self.tokens, {**parameters, TARGET: {}})
        report = v5.execute_connected(self.program, profile, self.tokens, parameters)
        for key in ("full_attention_qualified", "causal_mask_generated_in_this_run"):
            changed = copy.deepcopy(report)
            changed[key] = not changed[key]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v5.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v5.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        with self.assertRaises(ValueError):
            self._case(bindings={"B": 1, "S": 100})

    def test_older_profile_preserved_and_replay_is_deterministic(self):
        old = v4.make_connected_profile(self.program, "layer.0.attention.unscaled_scores", self.bindings)
        parameters = {name: self.bank[name] for name in old["parameter_commitments"]}
        old_report = v4.execute_connected(self.program, old, self.tokens, parameters)
        self.assertTrue(v4.verify_connected(self.program, old, self.tokens, parameters, old_report)["valid"])
        with self.assertRaises(ValueError):
            v4.make_connected_profile(self.program, TARGET, self.bindings)
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v5.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report, v5.execute_connected(self.program, profile, self.tokens, parameters))
        self.assertEqual((self.program, profile, self.tokens, parameters), before)
        for flag in ("native_comparison_performed", "framework_arithmetic_fallback_used", "primitive_semantics_qualified",
                     "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[flag], False)


if __name__ == "__main__":
    unittest.main()
