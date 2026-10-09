import copy
import hashlib
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import gemma_qualification as workflow
from bioprocess_runtime import gemma_qualification_acquire as acquire


def _fixture(plan, stage, mode="synthetic_fixture"):
    cases = []
    for case in (item for item in plan["cases"] if item["stage"] == stage):
        records = []
        points = {}
        for variant in case["variants"]:
            which = 0 if variant["name"].startswith("a") else 1
            digit = case["decision_digits"][which]
            token = 100 + int(digit)
            descriptor = {"kind": "tensor", "dtype": "torch.bfloat16", "device": "cuda:0", "layout": "torch.strided",
                          "shape": [1, 1, 262144], "numel": 262144,
                          "sha256": hashlib.sha256(f"{case['case_id']}:{digit}".encode()).hexdigest()}
            expected = variant["expected"]
            text = (str(expected) if variant["answer_kind"] == "digit" else workflow.canonical_json(expected)
                    if variant["answer_kind"] == "json" else " ".join(f"{name} has {expected[name]} units." for name in sorted(expected)))
            records.append({"name": variant["name"], "prompt_sha256": variant["prompt_sha256"],
                            "prompt_token_ids": [1, 40], "output_text": text, "output_token_ids": [token],
                            "comparisons": [{"context_token_ids": [1, 40], "native_logits": copy.deepcopy(descriptor),
                                             "ir_logits": copy.deepcopy(descriptor), "mismatch_count": 0}]})
            if variant["name"] in ("a", "b"):
                points[variant["name"]] = {"selected_token_id": token, "selected_piece": digit, "logits": descriptor}
        directions = []
        for recipient, donor in (("b", "a"), ("a", "b")):
            conditions = {name: copy.deepcopy(points[recipient]) for name in plan["hypothesis"]["conditions"]}
            conditions["donor_patch"] = copy.deepcopy(points[donor])
            directions.append({"recipient": recipient, "donor": donor, "conditions": conditions})
        cases.append({"case_id": case["case_id"], "variants": records,
                      "causal": {"eligible": True, "decision_step": 0, "directions": directions}})
    return workflow.seal({"schema_version": 1, "protocol_id": workflow.PROTOCOL_ID,
                          "plan_sha256": plan["plan_sha256"], "stage": stage,
                          "source_sha256": copy.deepcopy(plan["source_sha256"]), "model_assets": copy.deepcopy(plan["model_assets"]),
                          "runtime": copy.deepcopy(plan["runtime_contract"]), "acquisition_mode": mode,
                          "backend_comparison_scope": "native_Gemma_eager_vs_typed_IR_shared_PyTorch_primitives_on_recorded_contexts",
                          "cases": cases, "independent_primitive_semantics_qualified": False,
                          "global_exactness_activation_allowed": False}, "acquisition_sha256")


def _reseal(value, field="acquisition_sha256"):
    return workflow.seal({key: item for key, item in value.items() if key != field}, field)


class GemmaQualificationTests(unittest.TestCase):
    def setUp(self):
        self.plan = workflow.prepare_plan()

    def test_frozen_all_tracks_cases_and_source_bindings(self):
        self.assertEqual(self.plan, workflow.prepare_plan())
        self.assertEqual(set(self.plan["tracks"]), set(workflow.TRACKS))
        self.assertEqual(len(self.plan["cases"]), 36)
        for stage, count in (("development", 4), ("heldout", 8)):
            for track in workflow.TRACKS:
                self.assertEqual(sum(case["stage"] == stage and case["track"] == track for case in self.plan["cases"]), count)
        names = [case["case_id"] for case in self.plan["cases"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(self.plan["model_inference_performed"])
        self.assertFalse(self.plan["global_exactness_activation_allowed"])
        self.assertEqual(self.plan["model_assets"]["model.safetensors"], "700b710a9a99c295ed546647aa81cacf9f81f4c573ea2be613a0e2517a44afab")
        for case in self.plan["cases"]:
            for variant in case["variants"]:
                self.assertEqual(variant["prompt_sha256"], hashlib.sha256(variant["prompt"].encode()).hexdigest())

    def test_mechanical_grading_rejects_missing_invented_and_rebound_facts(self):
        digit = {"answer_kind": "digit", "expected": 7}
        self.assertTrue(workflow.answer_matches(digit, " 7\n"))
        for text in ("7.", "The answer is 7", "8", "", None):
            self.assertFalse(workflow.answer_matches(digit, text))
        record = {"answer_kind": "json", "expected": {"Alda": 2, "Bero": 7}}
        self.assertTrue(workflow.answer_matches(record, '{"Bero":7,"Alda":2}'))
        for text in ('{"Alda":7,"Bero":2}', '{"Alda":2}', '{"Alda":2,"Bero":7,"Ciri":8}', '{"Alda":2.0,"Bero":7}', '{"Alda":2,"Alda":2,"Bero":7}'):
            self.assertFalse(workflow.answer_matches(record, text))
        prose = {"answer_kind": "prose", "expected": record["expected"]}
        self.assertTrue(workflow.answer_matches(prose, "Alda has 2 units. Bero has 7 units."))
        self.assertFalse(workflow.answer_matches(prose, "Alda has 7 units. Bero has 2 units."))

    def test_synthetic_fixture_cannot_close_real_qualification(self):
        receipt = _fixture(self.plan, "development")
        assessment = workflow.assess_acquisition(self.plan, receipt, "development")
        self.assertTrue(assessment["all_declared_checks_pass"])
        self.assertFalse(assessment["recorded_native_evidence_passes"])
        for key in ("global_exactness_activation_allowed", "independent_primitive_semantics_qualified", "unrestricted_backend_equivalence_established", "general_semantic_reasoning_established"):
            self.assertFalse(assessment[key])
        with self.assertRaises(ValueError):
            workflow.freeze_hypothesis(self.plan, receipt)

    def test_declared_checks_recount_failures_without_relabelling_success(self):
        original = _fixture(self.plan, "development")
        mutations = (
            lambda r: r["cases"][0]["variants"][0].__setitem__("output_text", "9"),
            lambda r: r["cases"][0]["causal"].__setitem__("eligible", False),
            lambda r: r["cases"][0]["causal"]["directions"][0]["conditions"].__setitem__("donor_patch", copy.deepcopy(r["cases"][0]["causal"]["directions"][0]["conditions"]["baseline"]))
        )
        for mutate in mutations:
            changed = copy.deepcopy(original)
            mutate(changed)
            assessment = workflow.assess_acquisition(self.plan, _reseal(changed), "development")
            self.assertFalse(assessment["all_declared_checks_pass"])
        changed = copy.deepcopy(original)
        comparison = changed["cases"][0]["variants"][0]["comparisons"][0]
        comparison["ir_logits"]["sha256"] = "1" * 64
        comparison["mismatch_count"] = 1
        self.assertFalse(workflow.assess_acquisition(self.plan, _reseal(changed), "development")["all_declared_checks_pass"])

    def test_controls_coverage_provenance_and_strict_types_rejected(self):
        original = _fixture(self.plan, "development")
        mutations = (
            lambda r: r["cases"].pop(),
            lambda r: r["cases"][0]["variants"].pop(),
            lambda r: r["runtime"].__setitem__("use_cache", 0),
            lambda r: r.__setitem__("global_exactness_activation_allowed", True),
            lambda r: r["cases"][0]["causal"]["directions"][0]["conditions"].pop("sham"),
            lambda r: r["cases"][0]["variants"][0]["comparisons"][0].__setitem__("mismatch_count", True),
            lambda r: r["cases"][0]["variants"][0]["comparisons"][0].__setitem__("context_token_ids", [1, 41]),
            lambda r: r["cases"][0]["causal"]["directions"][0]["conditions"]["baseline"]["logits"].__setitem__("sha256", "2" * 64),
            lambda r: r["source_sha256"].__setitem__("gemma_qualification.py", "0" * 64)
        )
        for mutate in mutations:
            changed = copy.deepcopy(original)
            mutate(changed)
            with self.assertRaises(ValueError):
                workflow.assess_acquisition(self.plan, _reseal(changed), "development")
        changed = copy.deepcopy(self.plan)
        changed["hypothesis"]["target_sites"] = [[0, 0]]
        with self.assertRaises(ValueError):
            workflow.validate_plan(_reseal(changed, "plan_sha256"))

    def test_identical_logit_commitments_cannot_select_different_tokens(self):
        receipt = _fixture(self.plan, "development")
        conditions = receipt["cases"][0]["causal"]["directions"][0]["conditions"]
        conditions["donor_patch"]["logits"]["sha256"] = conditions["baseline"]["logits"]["sha256"]
        with self.assertRaises(ValueError):
            workflow.assess_acquisition(self.plan, _reseal(receipt), "development")
        receipt = _fixture(self.plan, "development")
        receipt["cases"][0]["variants"][0]["comparisons"][0]["context_token_ids"] = [True, 40]
        with self.assertRaises(ValueError):
            workflow.assess_acquisition(self.plan, _reseal(receipt), "development")

    def test_freeze_and_heldout_binding_are_required(self):
        development = _fixture(self.plan, "development", mode="native_recorded")
        frozen = workflow.freeze_hypothesis(self.plan, development)
        heldout = _fixture(self.plan, "heldout", mode="native_recorded")
        with self.assertRaises(ValueError):
            workflow.qualification_report(self.plan, development, frozen, heldout)
        heldout["freeze_sha256"] = frozen["freeze_sha256"]
        report = workflow.qualification_report(self.plan, development, frozen, _reseal(heldout))
        self.assertTrue(report["declared_case_evidence_supports_hypothesis"])
        self.assertFalse(report["global_exactness_activation_allowed"])
        self.assertFalse(report["existing_execution_contracts_changed"])
        changed = copy.deepcopy(frozen)
        changed["development_acquisition_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            workflow.qualification_report(self.plan, development, _reseal(changed, "freeze_sha256"), _reseal(heldout))

    def test_acquisition_guard_prevents_mac_model_loading(self):
        with mock.patch.object(acquire.sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "disabled on the Mac"):
                acquire.acquire(self.plan, "/unused/model/path", "development")
        code = "import sys;sys.modules['torch']=None;sys.modules['transformers']=None;from bioprocess_runtime.gemma_qualification import prepare_plan;from bioprocess_runtime.gemma_qualification_acquire import _platform_guard;p=prepare_plan();assert not p['model_inference_performed'];print(len(p['cases']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), "36")


if __name__ == "__main__":
    unittest.main()
