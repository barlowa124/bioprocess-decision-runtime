from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import standard_decoder_cone as v1
from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v14 as v14
from . import standard_decoder_cone_v15 as v15
from . import standard_decoder_execution as instruction
from . import standard_decoder_generation as generation
from . import standard_decoder_layout as layout
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-full-recompute-eos-generation-v17"
MAX_GENERATION_STEPS = generation.MAX_GENERATION_STEPS
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("EOS generation source changed after import")
    return {**generation._sources(), Path(__file__).name: digest}


def _counts(planned: dict[str, Any], k: int) -> dict[str, int]:
    children = planned["child_profiles"][:k]
    batch, seq = planned["bindings"]["B"], planned["bindings"]["S"]
    decoder = sum(item["tensor_output_elements"] for item in children)
    history = (batch * seq
               + sum(batch * (seq + i + 1) for i in range(k)))
    generated = batch * k
    return {
        "instruction_executions": sum(
            len(item["required_instruction_ids"]) for item in children),
        "matrix_scalar_products": sum(
            item["matrix_scalar_products"] for item in children),
        "decoder_output_elements": decoder,
        "token_history_elements": history,
        "generated_token_elements": generated,
        "total_output_elements": decoder + history + generated,
        "selection_comparisons": sum(
            item["selection_comparisons"] for item in children),
        "softcap_taylor_term_budget": sum(
            item.get("softcap_taylor_term_budget", 0)
            for item in children)}


def make_generation_profile(program: Any, bindings: dict[str, int],
                            max_steps: int,
                            eos_token_ids: Any) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("EOS generation requires an intact verified IR")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("EOS generation bindings must be exactly the positive integers B and S")
    if bindings["B"] != 1:
        raise ValueError("EOS generation admits exactly one batch row")
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_GENERATION_STEPS:
        raise ValueError("EOS generation requires an integer step bound between 1 and 8")
    vocabulary = program["configuration"]["vocabulary_size"]
    if not isinstance(eos_token_ids, list) or not eos_token_ids or any(type(value) is not int or not 0 <= value < vocabulary for value in eos_token_ids) or len(set(eos_token_ids)) != len(eos_token_ids):
        raise ValueError("EOS token IDs must be a nonempty list of unique in-vocabulary integers")
    eos_ids = sorted(eos_token_ids)
    planned = generation.make_generation_profile(
        program, copy.deepcopy(bindings), max_steps)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Single-row autoregressive generation with caller-supplied EOS IDs where every step executes one complete fresh token-rooted decoder pass with full recompute. Generation stops after appending the first newly selected EOS token, or after max_steps. No KV cache, sampling, tokenizer decode, prompt-EOS inspection or numerical/backend qualification.",
            "program_sha256": program["program_sha256"],
            "bindings": copy.deepcopy(bindings), "max_steps": max_steps,
            "eos_token_ids": eos_ids,
            "backend_profile_id": planned["backend_profile_id"],
            "planned_generation_profile": planned,
            "child_profile_sha256": [item["profile_sha256"] for item in
                                     planned["child_profiles"]],
            "parameter_commitments": copy.deepcopy(
                planned["parameter_commitments"]),
            "initial_history_shape": [1, bindings["S"]],
            "max_final_history_shape": planned["final_history_shape"],
            "max_generated_shape": planned["generated_shape"],
            "worst_case_counts": _counts(planned, max_steps),
            "limits": copy.deepcopy(planned["limits"]),
            "policies": ["single_row",
                         "stop_on_first_newly_selected_eos",
                         "append_eos_before_stopping",
                         "eos_precedes_max_steps", "prompt_eos_ignored",
                         "full_recompute", "no_cache",
                         "caller_supplied_eos_ids"],
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_generation_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_generation(program: Any, profile: Any, token_ids: Any,
                       parameter_snapshots: Any, *,
                       retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid EOS generation profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_generation_profile(
        program, profile.get("bindings"), profile.get("max_steps"),
        profile.get("eos_token_ids"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("EOS generation profile failed source/program/binding sealing")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Generation bank must exactly cover reached parameters; cached logits, histories or token IDs are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    seq, max_steps = profile["bindings"]["S"], profile["max_steps"]
    eos_ids = set(profile["eos_token_ids"])
    vocab = program["configuration"]["vocabulary_size"]
    token_descriptor = v1._tokens(token_ids, {"bindings": {"B": 1, "S": seq}, "vocabulary_size": vocab})
    history_rows = copy.deepcopy(token_ids)
    history = layout.make_int64_snapshot(history_rows, token_descriptor["shape"])
    backend = v14 if profile["backend_profile_id"] == v14.PROFILE_ID else v15
    records, step_reports = [], []
    generated_rows = [[]]
    previous = history["sha256"]
    stopped_on_eos = False
    for index, step_profile in enumerate(profile["planned_generation_profile"]["child_profiles"]):
        input_history = history
        child = backend.execute_connected(program, step_profile, copy.deepcopy(history_rows), snapshots, retain_steps=retain_steps)
        for key in ("dtype", "shape", "numel", "sha256"):
            if child["root_token_descriptor"][key] != input_history[key]:
                raise ValueError("Child execution root does not match the current token history")
        if child["trace_root_sha256"] != input_history["sha256"]:
            raise ValueError("Child trace root does not match the current token history")
        selected_snapshot = child["target_snapshot"]
        if canonical_json(selected_snapshot) != canonical_json(layout.make_int64_snapshot(selected_snapshot["bits"], [1])):
            raise ValueError("Child selection output failed canonical int64 snapshot sealing")
        selected_ids = child["selected_token_ids"]
        if selected_ids != selected_snapshot["bits"] or len(selected_ids) != 1 or type(selected_ids[0]) is not int or not 0 <= selected_ids[0] < vocab:
            raise ValueError("Selected token IDs must match the sealed int64 snapshot and frozen vocabulary")
        selected = selected_ids[0]
        history_rows[0].append(selected)
        generated_rows[0].append(selected)
        history = layout.make_int64_snapshot(history_rows, [1, seq + index + 1])
        eos_matched = selected in eos_ids
        is_last = index + 1 == len(profile["planned_generation_profile"]["child_profiles"])
        records.append(instruction._seal({"step_index": index,
                                         "generation_profile_sha256": profile["profile_sha256"],
                                         "child_profile_sha256": step_profile["profile_sha256"],
                                         "child_execution_sha256": child["execution_sha256"],
                                         "child_trace_final_sha256": child["trace_final_sha256"],
                                         "previous_generation_trace_sha256": previous,
                                         "input_history_descriptor": {key: value for key, value in input_history.items() if key != "bits"},
                                         "selected_token_descriptor": {key: value for key, value in selected_snapshot.items() if key != "bits"},
                                         "output_history_descriptor": {key: value for key, value in history.items() if key != "bits"},
                                         "eos_matched": eos_matched,
                                         "stop_after_step": eos_matched or is_last,
                                         "stop_reason": "eos" if eos_matched else ("max_steps" if is_last else None)}, "trace_sha256"))
        step_reports.append(child)
        previous = records[-1]["trace_sha256"]
        if eos_matched:
            stopped_on_eos = True
            break
    if profile["source_sha256"] != _sources():
        raise ValueError("EOS generation source changed during execution")
    completed = len(step_reports)
    body = {"schema_version": 1, "status": "token_rooted_candidate_full_recompute_eos_generation_executed_uncompared",
            "profile": profile, "initial_token_descriptor": token_descriptor,
            "parameter_descriptors": parameter_descriptors,
            "generated_token_snapshot": layout.make_int64_snapshot(generated_rows, [1, completed]),
            "final_token_snapshot": history, "generated_token_ids": generated_rows,
            "final_token_ids": history_rows, "step_reports": step_reports,
            "trace": records, "trace_root_sha256": token_descriptor["sha256"],
            "trace_final_sha256": records[-1]["trace_sha256"],
            "steps_completed": completed, "max_steps": max_steps,
            "termination_reason": "eos" if stopped_on_eos else "max_steps",
            "eos_token_id": generated_rows[0][-1] if stopped_on_eos else None,
            "stopped_on_eos": stopped_on_eos,
            "actual_counts": _counts(profile["planned_generation_profile"], completed),
            "actual_counts_scope": "derived_declared_work_for_completed_steps_not_measured_native_kernel_work",
            "trace_retained": retain_steps, "full_recompute_each_step": True,
            "eos_stopping_used": True,
            "each_reached_instruction_executed_once_per_step": True,
            "kv_cache_used": False, "cached_activation_inputs_used": False,
            "sampling_used": False,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_generation_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_generation(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_generation(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return {"valid": False, "global_exactness_activation_allowed": False}
