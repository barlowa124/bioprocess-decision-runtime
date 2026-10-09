from __future__ import annotations

import copy
import hashlib
import json
import re
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

from .gemma_execution_profile import MODEL_FILE_SHA256
from .serialization import canonical_json


PROTOCOL_ID = "gemma3-270m-three-track-mechanism-workflow-v1"
TRACKS = ("entity_value_retrieval", "arithmetic_reasoning", "factual_report_writing")
STAGES = ("development", "heldout")
TARGET_SITES = [[5, 1], [5, 2]]
CONTROL_SITES = [[0, 1], [0, 2]]
MAX_CONTEXT_TOKENS = 512
MAX_NEW_TOKENS = {"entity_value_retrieval": 8, "arithmetic_reasoning": 8, "factual_report_writing": 128}
RUNTIME_CONTRACT = {"torch": "2.7.1+cu128", "transformers": "4.53.3", "device_type": "cuda",
                    "gpu": "NVIDIA GeForce RTX 4090", "dtype": "torch.bfloat16", "attention": "eager",
                    "use_cache": False, "sampling": False, "tf32": False, "deterministic_algorithms": True}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def seal(body: dict[str, Any], field: str) -> dict[str, Any]:
    return {**body, field: hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def checked(value: Any, field: str) -> None:
    if not isinstance(value, dict) or canonical_json(value) != canonical_json(seal({key: item for key, item in value.items() if key != field}, field)):
        raise ValueError(f"Invalid {field} commitment")


def source_bindings() -> dict[str, str]:
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != _SOURCE_SHA256:
        raise ValueError("Qualification workflow source changed after import")
    files = ("gemma_qualification.py", "gemma_qualification_acquire.py", "gemma_ir.py",
             "gemma_ir_interpreter.py", "operational_semantics.py", "serialization.py")
    bindings = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    model_source = distribution("transformers").locate_file("transformers/models/gemma3/modeling_gemma3.py")
    bindings["transformers/models/gemma3/modeling_gemma3.py"] = hashlib.sha256(model_source.read_bytes()).hexdigest()
    return bindings


def _variant(name: str, prompt: str, kind: str, expected: Any) -> dict[str, Any]:
    return {"name": name, "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "answer_kind": kind, "expected": expected}


def _facts(names, values, reverse=False):
    pairs = list(zip(names, values))
    return list(reversed(pairs)) if reverse else pairs


def _retrieval(names, values, asked, style, reverse=False):
    facts = _facts(names, values, reverse)
    text = canonical_json(dict(facts)) if style == "json" else "\n".join(f"{name}: {value}" for name, value in facts)
    return f"Fictitious code records:\n{text}\nWhat is the code for {asked}? Reply with one digit only."


def _writing(names, values, style, reverse=False):
    facts = "; ".join(f"{name}: {value}" for name, value in _facts(names, values, reverse))
    if style == "json":
        rule = "Write only a JSON object mapping every name to its integer unit count. Sort the names alphabetically."
    else:
        rule = "Write one sentence for each name, sorted alphabetically, using the exact form 'NAME has N units.' No other text."
    return f"Fictitious inventory facts: {facts}.\n{rule} Use only the supplied facts."


def _cases() -> list[dict[str, Any]]:
    cases = []
    groups = (("development", ("Alda", "Bero", "Ciri", "Davo"), ((2, 7), (4, 8)), ((5, 2), (6, 1))),
              ("heldout", ("Evin", "Faro", "Gala", "Hiro"), ((3, 6), (5, 9), (2, 8), (4, 7)), ((4, 2), (5, 3), (7, 1), (6, 2))))
    for stage, names, record_pairs, operands in groups:
        for index, (a, b) in enumerate(record_pairs):
            rest = [value for value in range(2, 10) if value not in (a, b)][:2]
            values_a = [a, b, *rest]
            values_b = [b, b, *rest]
            for style in ("list", "json"):
                variants = [_variant("a", _retrieval(names, values_a, names[0], style), "digit", a),
                            _variant("b", _retrieval(names, values_a, names[1], style), "digit", b),
                            _variant("a_reordered", _retrieval(names, values_a, names[0], style, True), "digit", a),
                            _variant("b_reordered", _retrieval(names, values_a, names[1], style, True), "digit", b)]
                cases.append({"case_id": f"{stage}_retrieval_{index}_{style}", "stage": stage,
                              "track": TRACKS[0], "contrast": "requested_entity_changed_values_fixed",
                              "decision_digits": [str(a), str(b)], "variants": variants})
            for style in ("json", "prose"):
                expected_a, expected_b = dict(zip(names, values_a)), dict(zip(names, values_b))
                variants = [_variant("a", _writing(names, values_a, style), style, expected_a),
                            _variant("b", _writing(names, values_b, style), style, expected_b),
                            _variant("a_reordered", _writing(names, values_a, style, True), style, expected_a),
                            _variant("b_reordered", _writing(names, values_b, style, True), style, expected_b)]
                cases.append({"case_id": f"{stage}_writing_{index}_{style}", "stage": stage,
                              "track": TRACKS[2], "contrast": "one_supplied_count_changed_names_fixed",
                              "decision_digits": [str(a), str(b)], "variants": variants})
        for index, (a, b) in enumerate(operands):
            for style in ("symbol", "words"):
                prompts = (f"Calculate {a} + {b}. Reply with one digit only.", f"Calculate {a} - {b}. Reply with one digit only.") if style == "symbol" else (
                    f"Add {a} and {b}. Reply with one digit only.", f"Subtract {b} from {a}. Reply with one digit only.")
                cases.append({"case_id": f"{stage}_arithmetic_{index}_{style}", "stage": stage,
                              "track": TRACKS[1], "contrast": "operation_changed_operands_fixed",
                              "decision_digits": [str(a + b), str(a - b)],
                              "variants": [_variant("a", prompts[0], "digit", a + b), _variant("b", prompts[1], "digit", a - b)]})
    return cases


def prepare_plan() -> dict[str, Any]:
    body = {"schema_version": 1, "protocol_id": PROTOCOL_ID,
            "model": "google/gemma-3-270m-it", "model_assets": copy.deepcopy(MODEL_FILE_SHA256),
            "runtime_contract": copy.deepcopy(RUNTIME_CONTRACT), "source_sha256": source_bindings(),
            "tracks": list(TRACKS), "cases": _cases(), "max_context_tokens": MAX_CONTEXT_TOKENS,
            "max_new_tokens": copy.deepcopy(MAX_NEW_TOKENS),
            "hypothesis": {"target_sites": copy.deepcopy(TARGET_SITES), "control_sites": copy.deepcopy(CONTROL_SITES),
                           "status": "fixed_candidate_from_prior_copy_drift_not_validated_on_new_tracks",
                           "intervention": "last_query_head_output_swap_before_attention_output_projection",
                           "norm_control": "recipient_vector_float32_scaled_by_donor_l2_over_recipient_l2_then_BF16_cast_zero_recipient_norm_is_ineligible",
                           "rescue": "donor_replacement_then_recipient_restoration_before_output_projection_in_the_same_forward",
                           "conditions": ["baseline", "sham", "donor_patch", "norm_control", "site_control", "rescue"]},
            "acceptance": {"behavior": "every_variant_in_every_declared_case_must_match_its_mechanical_gold",
                           "causal": "every_pair_eligible_and_both_directions_transfer_with_sham_rescue_and_negative_controls",
                           "backend": "all_native_eager_and_typed_IR_logit_descriptors_match_on_all_recorded_baseline_steps",
                           "heldout": "development_must_pass_and_freeze_receipt_before_heldout_acquisition",
                           "scope": "finite_declared_cases_and_observed_runtime_only_not_general_understanding_or_independent_primitive_proof"},
            "model_inference_performed": False, "global_exactness_activation_allowed": False}
    return seal(body, "plan_sha256")


def validate_plan(plan: Any) -> None:
    checked(plan, "plan_sha256")
    if canonical_json(plan) != canonical_json(prepare_plan()):
        raise ValueError("Qualification plan differs from the frozen protocol, cases, model or source bindings")


def answer_matches(variant: dict[str, Any], text: Any) -> bool:
    if not isinstance(text, str):
        return False
    expected = variant["expected"]
    if variant["answer_kind"] == "digit":
        return re.fullmatch(r"\s*[0-9]\s*", text) is not None and text.strip() == str(expected)
    if variant["answer_kind"] == "prose":
        return text.strip() == " ".join(f"{name} has {expected[name]} units." for name in sorted(expected))
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError("Duplicate answer key")
                result[key] = value
            return result
        return canonical_json(json.loads(text, object_pairs_hook=pairs)) == canonical_json(expected)
    except (ValueError, TypeError):
        return False


def _descriptor(value: Any) -> bool:
    return (isinstance(value, dict) and value.get("dtype") == "torch.bfloat16"
            and value.get("kind") == "tensor" and value.get("layout") == "torch.strided" and value.get("device") == "cuda:0"
            and canonical_json(value.get("shape")) == canonical_json([1, 1, 262144])
            and type(value.get("numel")) is int and value["numel"] == 262144
            and isinstance(value.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is not None)


def _point(value: Any) -> None:
    if not isinstance(value, dict) or type(value.get("selected_token_id")) is not int or not 0 <= value["selected_token_id"] < 262144 or not isinstance(value.get("selected_piece"), str) or not _descriptor(value.get("logits")):
        raise ValueError("Malformed native decision observation")


def assess_acquisition(plan: Any, acquisition: Any, stage: str) -> dict[str, Any]:
    validate_plan(plan)
    checked(acquisition, "acquisition_sha256")
    if type(acquisition.get("schema_version")) is not int or acquisition["schema_version"] != 1 or acquisition.get("protocol_id") != PROTOCOL_ID or acquisition.get("global_exactness_activation_allowed") is not False or acquisition.get("independent_primitive_semantics_qualified") is not False or acquisition.get("backend_comparison_scope") != "native_Gemma_eager_vs_typed_IR_shared_PyTorch_primitives_on_recorded_contexts":
        raise ValueError("Acquisition schema or qualification scope is invalid")
    expected_cases = [case for case in plan["cases"] if case["stage"] == stage]
    if stage not in STAGES or acquisition.get("plan_sha256") != plan["plan_sha256"] or acquisition.get("stage") != stage or acquisition.get("source_sha256") != plan["source_sha256"] or acquisition.get("model_assets") != plan["model_assets"]:
        raise ValueError("Acquisition does not bind the declared stage, sources and model assets")
    runtime = acquisition.get("runtime", {})
    if any(type(runtime.get(key)) is not type(value) or runtime.get(key) != value for key, value in plan["runtime_contract"].items()):
        raise ValueError("Acquisition runtime differs from the pinned CUDA eager contract")
    mode = acquisition.get("acquisition_mode")
    if mode not in ("native_recorded", "synthetic_fixture") or not isinstance(acquisition.get("cases"), list) or [item.get("case_id") for item in acquisition["cases"]] != [case["case_id"] for case in expected_cases]:
        raise ValueError("Missing, extra or reordered acquisition cases")
    logit_ids, token_pieces = {}, {}

    def register(descriptor, identifier, piece=None):
        digest = descriptor["sha256"]
        if digest in logit_ids and logit_ids[digest] != identifier:
            raise ValueError("Identical finite logit commitments cannot have different greedy selections")
        logit_ids[digest] = identifier
        if piece is not None:
            if identifier in token_pieces and token_pieces[identifier] != piece:
                raise ValueError("Same token ID carries contradictory decoded pieces")
            token_pieces[identifier] = piece

    results = []
    for case, observed in zip(expected_cases, acquisition["cases"]):
        if not isinstance(observed.get("variants"), list) or [item.get("name") for item in observed["variants"]] != [variant["name"] for variant in case["variants"]]:
            raise ValueError("Variant coverage is incomplete")
        behavior, backend = True, True
        variants = {}
        for variant, record in zip(case["variants"], observed["variants"]):
            if record.get("prompt_sha256") != variant["prompt_sha256"] or not isinstance(record.get("output_token_ids"), list) or not record["output_token_ids"] or len(record["output_token_ids"]) > plan["max_new_tokens"][case["track"]] or any(type(value) is not int or not 0 <= value < 262144 for value in record["output_token_ids"]):
                raise ValueError("Malformed or unbound generation observation")
            prompt_ids = record.get("prompt_token_ids")
            if not isinstance(prompt_ids, list) or not prompt_ids or any(type(value) is not int or not 0 <= value < 262144 for value in prompt_ids):
                raise ValueError("Missing or malformed tokenized prompt")
            comparisons = record.get("comparisons")
            if not isinstance(comparisons, list) or len(comparisons) != len(record["output_token_ids"]):
                raise ValueError("Every recorded generation step requires a backend comparison")
            for index, comparison in enumerate(comparisons):
                expected_context = prompt_ids + record["output_token_ids"][:index]
                if canonical_json(comparison.get("context_token_ids")) != canonical_json(expected_context) or len(expected_context) > plan["max_context_tokens"]:
                    raise ValueError("Backend comparison is not bound to the untruncated recorded decode history")
                if not _descriptor(comparison.get("native_logits")) or not _descriptor(comparison.get("ir_logits")) or type(comparison.get("mismatch_count")) is not int or not 0 <= comparison["mismatch_count"] <= 262144:
                    raise ValueError("Malformed backend comparison")
                register(comparison["native_logits"], record["output_token_ids"][index])
                equal = comparison["native_logits"]["sha256"] == comparison["ir_logits"]["sha256"]
                if equal != (comparison["mismatch_count"] == 0):
                    raise ValueError("Backend hashes and mismatch count contradict each other")
                backend = backend and equal
            behavior = behavior and answer_matches(variant, record.get("output_text"))
            variants[variant["name"]] = record
        causal = observed.get("causal")
        if not isinstance(causal, dict) or type(causal.get("eligible")) is not bool:
            raise ValueError("Missing causal eligibility record")
        causal_pass = False
        if causal["eligible"]:
            decision = causal.get("decision_step")
            if type(decision) is not int or decision < 0 or decision >= min(len(variants["a"]["output_token_ids"]), len(variants["b"]["output_token_ids"])) or variants["a"]["output_token_ids"][:decision] != variants["b"]["output_token_ids"][:decision]:
                raise ValueError("Causal decision must bind a shared teacher-forced output prefix")
            directions = causal.get("directions")
            if not isinstance(directions, list) or [(item.get("recipient"), item.get("donor")) for item in directions] != [("b", "a"), ("a", "b")]:
                raise ValueError("Both reciprocal causal directions are required")
            causal_pass = True
            for direction in directions:
                conditions = direction.get("conditions", {})
                if set(conditions) != set(plan["hypothesis"]["conditions"]):
                    raise ValueError("Causal controls are missing or extra")
                for point in conditions.values():
                    _point(point)
                    register(point["logits"], point["selected_token_id"], point["selected_piece"])
                baseline = conditions["baseline"]
                recipient_id = variants[direction["recipient"]]["output_token_ids"][decision]
                donor_id = variants[direction["donor"]]["output_token_ids"][decision]
                comparison = variants[direction["recipient"]]["comparisons"][decision]
                if baseline["selected_token_id"] != recipient_id or baseline["logits"]["sha256"] != comparison["native_logits"]["sha256"]:
                    raise ValueError("Causal baseline differs from its recorded generation decision")
                for point in conditions.values():
                    if point["selected_token_id"] == recipient_id and point["selected_piece"] != baseline["selected_piece"]:
                        raise ValueError("Same token ID carries contradictory decoded pieces")
                digit_index = 0 if direction["recipient"] == "a" else 1
                causal_pass = causal_pass and baseline["selected_piece"] == case["decision_digits"][digit_index]
                causal_pass = causal_pass and conditions["donor_patch"]["selected_token_id"] == donor_id and donor_id != recipient_id
                for name in ("sham", "rescue"):
                    causal_pass = causal_pass and conditions[name]["selected_token_id"] == recipient_id and conditions[name]["logits"]["sha256"] == baseline["logits"]["sha256"]
                for name in ("norm_control", "site_control"):
                    causal_pass = causal_pass and conditions[name]["selected_token_id"] == recipient_id
        results.append({"case_id": case["case_id"], "track": case["track"], "behavior_passes": behavior,
                        "backend_graph_passes": backend, "causal_transfer_passes": causal_pass})
    tracks = {track: {key: all(result[key] for result in results if result["track"] == track)
                      for key in ("behavior_passes", "backend_graph_passes", "causal_transfer_passes")} for track in TRACKS}
    passes = all(all(values.values()) for values in tracks.values())
    return {"valid": True, "stage": stage, "acquisition_mode": mode, "case_results": results, "tracks": tracks,
            "all_declared_checks_pass": passes, "recorded_native_evidence_passes": mode == "native_recorded" and passes,
            "verification_mode": "artifact_integrity_and_mechanical_recount_not_fresh_model_reacquisition",
            "global_exactness_activation_allowed": False, "independent_primitive_semantics_qualified": False,
            "unrestricted_backend_equivalence_established": False, "general_semantic_reasoning_established": False}


def freeze_hypothesis(plan: Any, development: Any) -> dict[str, Any]:
    assessment = assess_acquisition(plan, development, "development")
    if not assessment["recorded_native_evidence_passes"]:
        raise ValueError("Development capability, backend and causal checks must pass on recorded native evidence before heldout acquisition")
    return seal({"protocol_id": PROTOCOL_ID, "plan_sha256": plan["plan_sha256"],
                 "development_acquisition_sha256": development["acquisition_sha256"],
                 "hypothesis": copy.deepcopy(plan["hypothesis"]), "source_sha256": copy.deepcopy(plan["source_sha256"]),
                 "stage": "frozen_before_heldout", "global_exactness_activation_allowed": False}, "freeze_sha256")


def qualification_report(plan: Any, development: Any, frozen: Any, heldout: Any) -> dict[str, Any]:
    expected_freeze = freeze_hypothesis(plan, development)
    if canonical_json(frozen) != canonical_json(expected_freeze) or heldout.get("freeze_sha256") != frozen["freeze_sha256"]:
        raise ValueError("Heldout acquisition does not bind the frozen development hypothesis")
    assessment = assess_acquisition(plan, heldout, "heldout")
    return seal({"protocol_id": PROTOCOL_ID, "plan_sha256": plan["plan_sha256"], "freeze_sha256": frozen["freeze_sha256"],
                 "development_acquisition_sha256": development["acquisition_sha256"],
                 "heldout_acquisition_sha256": heldout["acquisition_sha256"], "assessment": assessment,
                 "scope": "Recorded finite Gemma cases, pinned checkpoint and CUDA eager runtime, fixed head-output intervention. Not general understanding, unrestricted CUDA semantics or independently qualified primitives.",
                 "declared_case_evidence_supports_hypothesis": assessment["recorded_native_evidence_passes"],
                 "existing_execution_contracts_changed": False, "global_exactness_activation_allowed": False}, "qualification_sha256")
