import copy
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v7 as v7
from bioprocess_runtime import standard_decoder_cone_v8 as v8
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone_v7 import _biased_output_fixture
from tests.test_standard_decoder_execution import _rehash


TARGET = "layer.0.post_attention_residual"


class StandardDecoderConeV8Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]

    def _case(self, bindings=None):
        profile = v8.make_connected_profile(self.program, TARGET, bindings or {"B": 1, "S": 3})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_fixed_bit_residual_and_biased_projection(self):
        for biased, expected in ((False, (0x4259, 0xC219, 0x4194)), (True, (0x425D, 0xC215, 0x419C))):
            if biased:
                self.program, self.bank = _biased_output_fixture()
            profile, parameters = self._case()
            report = v8.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            self.assertEqual(report["target_snapshot"]["bits"], [[[bits] * 8 for bits in expected]])
            self.assertEqual(report["trace"][-1]["opcode"], "ADD")
            self.assertTrue(v8.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_each_instruction_once_and_embedding_state_reused(self):
        profile, parameters = self._case()
        with mock.patch.object(v8, "_execute_node", wraps=v8._execute_node) as execute:
            report = v8.execute_connected(self.program, profile, self.tokens, parameters)
        ids = [call.args[2]["id"] for call in execute.call_args_list]
        self.assertEqual(ids, profile["required_instruction_ids"])
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([row["instruction_id"] for row in report["trace"]], ids)
        embedding = report["operation_reports"][profile["embedding_instruction_id"]]["output_snapshots"]["hidden.0"]
        self.assertEqual(report["trace"][-1]["inputs"]["hidden.0"]["sha256"], embedding["sha256"])
        for previous, current in zip(report["trace"], report["trace"][1:]):
            self.assertEqual(current["previous_trace_sha256"], previous["trace_sha256"])
        self.assertEqual(report["trace"][0]["previous_trace_sha256"], report["root_token_descriptor"]["sha256"])
        self.assertEqual(report["trace_final_sha256"], report["trace"][-1]["trace_sha256"])

    def test_intermediate_snapshots_equal_separate_v7_candidate(self):
        profile, parameters = self._case()
        report = v8.execute_connected(self.program, profile, self.tokens, parameters)
        projection_profile = profile["projection_admission_profile"]
        older = v7.execute_connected(self.program, projection_profile, self.tokens, parameters)

        def outputs(value):
            found = {}
            if isinstance(value, dict):
                found.update(value.get("output_snapshots", {}))
                for child in value.values():
                    found.update(outputs(child))
            elif isinstance(value, list):
                for child in value:
                    found.update(outputs(child))
            return found

        expected, actual = outputs(older), outputs(report)
        self.assertIn("rotary.global.cosine", expected)
        self.assertIn("layer.0.attention.normalized", expected)
        self.assertIn("layer.0.attention.projected", expected)
        for name, snapshot in expected.items():
            self.assertEqual(actual[name], snapshot, name)

    def test_scaled_rotary_and_sliding_mask_keep_v7_projection_semantics(self):
        for sliding in (False, True):
            self.program, self.bank = _rotary_fixture(scale=2.0)
            if sliding:
                mask = next(node for node in self.program["instructions"] if node["opcode"] == "CAUSAL_MASK")
                mask["outputs"] = ["mask.sliding"]
                mask["attributes"]["sliding_window"] = 1
                _rehash(mask, "instruction_sha256")
                self.program["tensors"]["mask.sliding"] = self.program["tensors"].pop("mask.full")
                add = next(node for node in self.program["instructions"] if node["outputs"] == ["layer.0.attention.masked_scores"])
                add["inputs"][1] = "mask.sliding"
                _rehash(add, "instruction_sha256")
                _rehash(self.program, "program_sha256")
            profile, parameters = self._case()
            report = v8.execute_connected(self.program, profile, self.tokens, parameters)
            projection = profile["projection_admission_profile"]
            older = v7.execute_connected(self.program, projection, self.tokens, parameters)
            identifier = projection["projection_instruction"]["id"]
            self.assertEqual(report["operation_reports"][identifier]["output_snapshots"][projection["target"]], older["target_snapshot"])

    def test_bad_parameters_tokens_and_cached_states_before_arithmetic(self):
        profile, parameters = self._case()
        changed = copy.deepcopy(parameters)
        name = "model.layers.0.self_attn.o_proj.weight"
        changed[name] = make_bfloat16_snapshot([[0] * 8] * 8, [8, 8])
        wrong_frequency = copy.deepcopy(parameters)
        wrong_frequency["model.rotary_emb.inv_freq"]["dtype"] = "torch.bfloat16"
        cases = [(self.tokens, changed), (self.tokens, wrong_frequency), ([[True, 1, 2]], parameters)]
        for cached in ("hidden.0", "layer.0.attention.projected", TARGET):
            cases.append((self.tokens, {**parameters, cached: {}}))
        for tokens, bank in cases:
            with mock.patch.object(v8, "_execute_node") as execute:
                with self.assertRaises(ValueError):
                    v8.execute_connected(self.program, profile, tokens, bank)
                execute.assert_not_called()

    def test_rehashed_wrong_ir_roles_and_later_targets_rejected(self):
        for target in ("layer.0.attention.projected", "layer.0.mlp.normalized", "hidden.1", "selected_token_id", "layer.1.post_attention_residual"):
            with self.assertRaises(ValueError):
                v8.make_connected_profile(self.program, target, {"B": 1, "S": 3})
        changed = copy.deepcopy(self.program)
        node = next(item for item in changed["instructions"] if item["outputs"] == [TARGET])
        node["inputs"] = ["layer.0.attention.normalized", "layer.0.attention.projected"]
        _rehash(node, "instruction_sha256")
        _rehash(changed, "program_sha256")
        with self.assertRaises(ValueError):
            v8.make_connected_profile(changed, TARGET, {"B": 1, "S": 3})

    def test_multibatch_and_older_boundaries_preserved(self):
        profile, parameters = self._case({"B": 2, "S": 3})
        report = v8.execute_connected(self.program, profile, [self.tokens[0], self.tokens[0]], parameters)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 8])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        with self.assertRaises(ValueError):
            v7.make_connected_profile(self.program, TARGET, {"B": 1, "S": 3})

    def test_profile_report_rehash_tampering_and_nonmutation(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v8.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v8.execute_connected(self.program, profile, self.tokens, parameters))
        altered_profile = copy.deepcopy(profile)
        altered_profile["required_instruction_ids"] = altered_profile["required_instruction_ids"][::-1]
        _rehash(altered_profile, "profile_sha256")
        with self.assertRaises(ValueError):
            v8.execute_connected(self.program, altered_profile, self.tokens, parameters)
        for field in ("embedding_reused_from_same_fresh_execution", "each_reached_instruction_executed_once", "global_exactness_activation_allowed", "full_model_qualified", "native_comparison_performed"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v8.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v8.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_attention_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)


if __name__ == "__main__":
    unittest.main()
