import copy
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v3 as v3
from bioprocess_runtime import standard_decoder_cone_v4 as v4
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "layer.0.attention.unscaled_scores"


class StandardDecoderConeV4Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.bindings = {"B": 1, "S": 3}

    def _case(self, target=TARGET, bindings=None):
        profile = v4.make_connected_profile(self.program, target, bindings or self.bindings)
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fresh_token_to_unscaled_scores_matches_fixed_bit_cases(self):
        profile, parameters = self._case()
        report = v4.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
        expected = [[0x4331, 0xC2B0, 0x3FCD], [0xC2B0, 0x42AD, 0xC152], [0x3FCD, 0xC152, 0x407F]]
        self.assertEqual(report["target_snapshot"]["bits"], [[expected, expected]])
        self.assertEqual(report["target_snapshot"]["shape"], [1, 2, 3, 3])
        self.assertEqual(len(report["candidate_result"]["steps"]), 18)
        self.assertEqual([record["instruction_id"] for record in report["trace"]], profile["required_instruction_ids"])
        self.assertTrue(v4.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])
        self.assertEqual(report["execution_strategy"], "one_fresh_v3_prefix_then_terminal_qk")
        self.assertTrue(report["rotary_tables_generated_in_this_run"])
        self.assertFalse(report["boundary_activation_inputs_used"])

    def test_prefix_executes_once_and_query_is_fresh_sibling_output(self):
        profile, parameters = self._case()
        with mock.patch.object(v4.v3, "execute_connected", wraps=v3.execute_connected) as prefix:
            report = v4.execute_connected(self.program, profile, self.tokens, parameters)
            prefix.assert_called_once()
        upstream = report["prefix_execution"]
        record = report["trace"][-1]
        self.assertEqual(record["prefix_execution_sha256"], upstream["execution_sha256"])
        self.assertEqual(record["previous_trace_sha256"], upstream["trace_final_sha256"])
        query = upstream["operation_reports"][profile["query_producer_id"]]["output_snapshots"][profile["query_name"]]
        self.assertEqual(record["inputs"][profile["query_name"]]["sha256"], query["sha256"])
        self.assertEqual(record["inputs"][profile["key_name"]]["sha256"], upstream["target_snapshot"]["sha256"])
        self.assertTrue(report["prefix_trace_original_profile_binding_preserved"])

    def test_multibatch_scores_preserve_explicit_batch_and_head_axes(self):
        profile, parameters = self._case(bindings={"B": 2, "S": 3})
        report = v4.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 2, 3, 3])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])

    def test_other_attention_stages_and_malformed_contract_rejected(self):
        for target in ("layer.0.attention.scaled_scores", "layer.0.attention.probability", "selected_token_id"):
            with self.assertRaisesRegex(ValueError, "terminal MATMUL_QK"):
                self._case(target)
        profile, _ = self._case()
        changed = copy.deepcopy(self.program)
        node = next(node for node in changed["instructions"] if node["id"] == profile["terminal_instruction_id"])
        node["attributes"] = {"fused": True}
        _rehash(node, "instruction_sha256")
        _rehash(changed, "program_sha256")
        with self.assertRaisesRegex(ValueError, "contract"):
            v4.make_connected_profile(changed, TARGET, self.bindings)

    def test_score_geometry_limit_is_checked_before_prefix_execution(self):
        with mock.patch.object(v4.v3, "execute_connected") as prefix:
            with self.assertRaisesRegex(ValueError, "scalar-product limit"):
                self._case(bindings={"B": 1, "S": 100})
            prefix.assert_not_called()

    def test_angle_domain_and_extra_boundary_bank_fail_closed(self):
        profile, parameters = self._case(bindings={"B": 1, "S": 34})
        with self.assertRaises(ValueError):
            v4.execute_connected(self.program, profile, [[0] * 34], parameters)
        profile, parameters = self._case()
        with self.assertRaises(ValueError):
            v4.execute_connected(self.program, profile, self.tokens, {**parameters, profile["query_name"]: {}})

    def test_rehashed_profiles_and_reports_cannot_substitute_scores(self):
        profile, parameters = self._case()
        changed = copy.deepcopy(profile)
        changed["limits"]["max_scalar_products"] *= 2
        _rehash(changed, "profile_sha256")
        with self.assertRaises(ValueError):
            v4.execute_connected(self.program, changed, self.tokens, parameters)
        report = v4.execute_connected(self.program, profile, self.tokens, parameters)
        for target in ("scores", "qualification", "prefix"):
            changed = copy.deepcopy(report)
            if target == "scores":
                changed["target_snapshot"]["bits"][0][0][0][0] = 0
            elif target == "qualification":
                changed["full_attention_qualified"] = True
            else:
                changed["prefix_execution"]["rotary_tables_generated_in_this_run"] = False
            _rehash(changed, "execution_sha256")
            self.assertFalse(v4.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])

    def test_v3_remains_separate_and_deterministic_replay_is_immutable(self):
        old = v3.make_connected_profile(self.program, "layer.0.query.rotary", self.bindings)
        old_parameters = {name: self.bank[name] for name in old["parameter_commitments"]}
        old_report = v3.execute_connected(self.program, old, self.tokens, old_parameters)
        self.assertTrue(v3.verify_connected(self.program, old, self.tokens, old_parameters, old_report)["valid"])
        with self.assertRaises(ValueError):
            v3.make_connected_profile(self.program, TARGET, self.bindings)
        self.assertFalse(v4.verify_connected(self.program, old, self.tokens, old_parameters, old_report)["valid"])
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v4.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report, v4.execute_connected(self.program, profile, self.tokens, parameters))
        self.assertEqual((self.program, profile, self.tokens, parameters), before)
        for flag in ("framework_arithmetic_fallback_used", "native_comparison_performed", "primitive_semantics_qualified",
                     "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed"):
            self.assertIs(report[flag], False)


if __name__ == "__main__":
    unittest.main()
