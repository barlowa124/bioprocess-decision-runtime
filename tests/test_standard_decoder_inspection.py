import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_generation as generation
from bioprocess_runtime import standard_decoder_generation_eos as eos
from bioprocess_runtime import standard_decoder_generation_batch_eos as batch
from bioprocess_runtime import standard_decoder_inspection as inspection
from tests.test_standard_decoder_cone_v14 import _selection_fixture
from tests.test_standard_decoder_cone_v15 import _softcap_fixture
from tests.test_standard_decoder_execution import _rehash


def _case(backend=generation, capped=False, saturated=False, all_equal=False, rows=2, steps=2, eos_ids=None):
    program, bank = (_softcap_fixture(cap=1 if saturated else 8, saturated=saturated)
                     if capped else _selection_fixture(all_equal=all_equal))
    bindings = {"B": rows, "S": 1}
    profile = (backend.make_generation_profile(program, bindings, steps)
               if backend is generation else backend.make_generation_profile(program, bindings, steps, eos_ids or [2]))
    tokens = [[index % 2] for index in range(rows)]
    parameters = {name: bank[name] for name in profile["parameter_commitments"]}
    report = backend.execute_generation(program, profile, tokens, parameters)
    return program, profile, tokens, parameters, report


class StandardDecoderInspectionTests(unittest.TestCase):
    def test_exact_ranking_signed_zero_negative_values_and_subnormals(self):
        ranked = inspection._rank_logits([0xC000, 0xBF80, 0x8000, 0, 1, 1], 8)
        self.assertEqual([item["token_id"] for item in ranked["top"]], [4, 5, 2, 3, 1, 0])
        self.assertEqual(ranked["argmax_token_id"], 4)
        self.assertEqual(ranked["maximum_tie_count"], 2)
        self.assertEqual(ranked["top"][0]["exact_value"], {"numerator": 1, "denominator": 1 << 133})
        self.assertTrue(ranked["top"][2]["negative_zero"])
        self.assertFalse(ranked["top"][3]["negative_zero"])
        self.assertEqual(ranked["top"][-1]["exact_value"], {"numerator": -2, "denominator": 1})
        for bits in ([], [True], [1.0], [-1], [0x10000], [0x7F80], [0xFF80], [0x7FC0]):
            with self.assertRaises(ValueError):
                inspection._rank_logits(bits, 5)

    def test_top_k_bounds_and_full_tie_count(self):
        ranked = inspection._rank_logits([0x3F80] * 16, 1)
        self.assertEqual(len(ranked["top"]), 1)
        self.assertEqual(ranked["argmax_token_id"], 0)
        self.assertEqual(ranked["maximum_tie_count"], 16)
        for limit in (0, 9, True, 1.0, None):
            with self.assertRaises(ValueError):
                inspection._rank_logits([0], limit)
        args = _case(rows=1, steps=1)
        for limit in (0, 9, True, 1.0, None):
            with mock.patch.object(generation, "execute_generation") as replay:
                with self.assertRaises(ValueError):
                    inspection.inspect_generation(*args, top_k=limit)
                replay.assert_not_called()

    def test_v16_batched_step_coordinates_and_rankings(self):
        args = _case()
        result = inspection.inspect_generation(*args)
        self.assertEqual([row["generated_token_ids"] for row in result["rows"]], [[1, 2], [2, 1]])
        self.assertEqual([len(row["steps"]) for row in result["rows"]], [2, 2])
        first, second = result["rows"][0]["steps"]
        self.assertEqual([item["token_id"] for item in first["raw_ranking"]["top"]], [1, 5, 9, 13, 0])
        self.assertEqual([item["token_id"] for item in second["raw_ranking"]["top"]], [2, 6, 10, 14, 3])
        self.assertEqual(first["raw_ranking"]["top"][0]["exact_value"], {"numerator": 2, "denominator": 1})
        self.assertEqual(first["selection_ranking"]["maximum_tie_count"], 4)
        self.assertEqual([step["append_position"] for step in result["rows"][0]["steps"]], [1, 2])
        self.assertEqual([step["input_sequence_length"] for step in result["rows"][0]["steps"]], [1, 2])
        self.assertEqual(result["rows"][1]["steps"][0]["child_batch_index"], 1)
        self.assertEqual(first["child_batch_index"], 0)
        self.assertEqual(first["child_execution_sha256"], args[-1]["step_reports"][0]["execution_sha256"])
        self.assertEqual(first["raw_logits_descriptor"]["sha256"], args[-1]["step_reports"][0]["prefix_execution"]["target_snapshot"]["sha256"])
        self.assertEqual(result["rows"][0]["termination_reason"], "fixed_steps")
        self.assertIsNone(first["batch_row_trace_sha256"])

    def test_v17_and_v18_eos_rows_are_not_padded(self):
        for backend, row_count, expected_lengths in ((eos, 1, [2]), (batch, 2, [2, 1])):
            args = _case(backend=backend, rows=row_count, steps=3)
            result = inspection.inspect_generation(*args)
            self.assertEqual([len(row["steps"]) for row in result["rows"]], expected_lengths)
            self.assertEqual([row["termination_reason"] for row in result["rows"]], ["eos"] * row_count)
            self.assertEqual(result["rows"][0]["generated_token_ids"], [1, 2])
            for row in result["rows"]:
                self.assertEqual(row["steps"][-1]["selected_token_id"], 2)
                self.assertEqual(row["eos_token_id"], 2)
                self.assertEqual([step["child_batch_index"] for step in row["steps"]], [0] * len(row["steps"]))
            if backend is batch:
                self.assertEqual(result["rows"][1]["steps"][0]["selected_token_id"], 2)
                self.assertEqual(result["rows"][1]["steps"][0]["batch_row_trace_sha256"], args[-1]["trace"][1]["trace_sha256"])

    def test_capped_value_and_softcap_changed_winner(self):
        args = _case(capped=True, rows=1, steps=1)
        result = inspection.inspect_generation(*args)
        step = result["rows"][0]["steps"][0]
        self.assertEqual(step["selection_input"], "logits.final")
        self.assertEqual(step["selection_ranking"]["top"][0]["bfloat16_bits"], 0x3FFB)
        self.assertEqual(step["selection_ranking"]["top"][0]["exact_value"], {"numerator": 251, "denominator": 128})
        self.assertFalse(step["softcap_changed_winner"])
        args = _case(backend=eos, capped=True, saturated=True, rows=1, steps=3, eos_ids=[0])
        step = inspection.inspect_generation(*args)["rows"][0]["steps"][0]
        self.assertEqual(step["raw_ranking"]["argmax_token_id"], 1)
        self.assertEqual(step["selected_token_id"], 0)
        self.assertTrue(step["softcap_changed_winner"])
        self.assertEqual(step["raw_ranking"]["top"][0]["exact_value"], {"numerator": 16, "denominator": 1})
        self.assertEqual(step["selection_ranking"]["maximum_tie_count"], 2)
        self.assertEqual([item["token_id"] for item in step["selection_ranking"]["top"][:2]], [0, 1])

    def test_all_equal_logits_choose_lowest_index(self):
        args = _case(all_equal=True, rows=1, steps=1)
        result = inspection.inspect_generation(*args, top_k=3)
        step = result["rows"][0]["steps"][0]
        self.assertEqual(step["selected_token_id"], 0)
        self.assertEqual(step["selection_ranking"]["maximum_tie_count"], 16)
        self.assertEqual([item["token_id"] for item in step["selection_ranking"]["top"]], [0, 1, 2])

    def test_replay_once_before_ranking_and_reject_resealed_generation(self):
        args = _case(rows=1, steps=1)
        with mock.patch.object(generation, "execute_generation", wraps=generation.execute_generation) as replay:
            inspection.inspect_generation(*args)
            replay.assert_called_once()
        changed = list(copy.deepcopy(args))
        changed[-1]["step_reports"][0]["prefix_execution"]["target_snapshot"]["bits"][0][0][0] = 0
        _rehash(changed[-1], "execution_sha256")
        with mock.patch.object(inspection, "_rank_logits") as rank:
            with self.assertRaises(ValueError):
                inspection.inspect_generation(*changed)
            rank.assert_not_called()
        changed = list(copy.deepcopy(args))
        changed[-1]["primitive_semantics_qualified"] = True
        _rehash(changed[-1], "execution_sha256")
        with self.assertRaises(ValueError):
            inspection.inspect_generation(*changed)
        bad_profile = copy.deepcopy(args[1])
        bad_profile["profile_id"] = "unsupported"
        with self.assertRaises(ValueError):
            inspection.inspect_generation(args[0], bad_profile, *args[2:])
        bad_parameters = {**args[3], "logits.last": {}}
        with self.assertRaises(ValueError):
            inspection.inspect_generation(*args[:3], bad_parameters, args[4])

    def test_inspection_seal_replay_options_and_tampering(self):
        args = _case(rows=1, steps=1)
        result = inspection.inspect_generation(*args, top_k=3)
        self.assertTrue(inspection.verify_inspection(*args, result, top_k=3)["valid"])
        self.assertFalse(inspection.verify_inspection(*args, result)["valid"])
        for mutate in (lambda r: r["rows"][0]["steps"][0].__setitem__("selected_token_id", 0),
                       lambda r: r["rows"][0]["steps"][0]["raw_ranking"].__setitem__("maximum_tie_count", 0),
                       lambda r: r["rows"][0]["steps"][0]["raw_ranking"]["top"][0]["exact_value"].__setitem__("numerator", 0),
                       lambda r: r.__setitem__("semantic_interpretation_established", True),
                       lambda r: r.__setitem__("source_generation_execution_sha256", "0" * 64)):
            changed = copy.deepcopy(result)
            mutate(changed)
            _rehash(changed, "inspection_sha256")
            self.assertFalse(inspection.verify_inspection(*args, changed, top_k=3)["valid"])

    def test_nonmutation_source_drift_and_false_flags(self):
        args = _case(rows=1, steps=1)
        before = copy.deepcopy(args)
        result = inspection.inspect_generation(*args)
        self.assertEqual(before, args)
        self.assertEqual(result, inspection.inspect_generation(*args))
        self.assertTrue(result["candidate_replay_verified"])
        for field in ("primitive_semantics_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used", "semantic_interpretation_established", "causal_attribution_established", "tokenizer_decode_performed"):
            self.assertIs(result[field], False)
        with mock.patch.object(inspection, "_SOURCE_SHA256", "0" * 64), mock.patch.object(generation, "execute_generation") as replay:
            with self.assertRaises(ValueError):
                inspection.inspect_generation(*args)
            replay.assert_not_called()
        real = inspection._sources()
        altered = dict(real, inspection="changed")
        with mock.patch.object(inspection, "_sources", side_effect=[real, altered]):
            with self.assertRaises(ValueError):
                inspection.inspect_generation(*args)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from tests.test_standard_decoder_inspection import _case;from bioprocess_runtime.standard_decoder_inspection import inspect_generation;r=inspect_generation(*_case(rows=1,steps=1));print(json.dumps(r['rows'][0]['steps'][0]['selected_token_id']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), 1)


if __name__ == "__main__":
    unittest.main()
