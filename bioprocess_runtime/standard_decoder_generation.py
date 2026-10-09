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
from . import standard_decoder_layout as layout
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-full-recompute-generation-v16"
MAX_GENERATION_STEPS = 8
MAX_FINAL_TOKEN_VALUES = 4096
MAX_TOTAL_INSTRUCTIONS = 4096
MAX_TOTAL_MATRIX_SCALAR_PRODUCTS = 1 << 20
MAX_TOTAL_OUTPUT_ELEMENTS = 1 << 20
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Generation source changed after import")
    return {**v14._sources(), **v15._sources(), **layout._sources(),
            Path(__file__).name: digest}


def make_generation_profile(program: Any, bindings: dict[str, int], steps: int) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Generation requires an intact verified IR")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Generation bindings must be exactly the positive integers B and S")
    if type(steps) is not int or not 1 <= steps <= MAX_GENERATION_STEPS:
        raise ValueError("Generation requires an integer step count between 1 and 8")
    batch, seq = bindings["B"], bindings["S"]
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    node = producers.get("selected_token_id")
    if node is None or node["opcode"] != "ARGMAX" or node["outputs"] != ["selected_token_id"] or node["parameter_refs"] or node["layer"] is not None or node["attributes"] != {"axis": -1} or type(node["attributes"].get("axis")) is not int:
        raise ValueError("Generation requires the declared lowest-index ARGMAX token selection")
    declaration = program["tensors"]["selected_token_id"]
    if declaration["shape"] != ["B"] or declaration["dtype"] != "torch.int64":
        raise ValueError("Selected token IDs must have the declared int64 batch-vector shape")
    if node["inputs"] == ["logits.last"]:
        backend = v14
    elif node["inputs"] == ["logits.final"]:
        backend = v15
    else:
        raise ValueError("Generation supports only the raw or final-softcap ARGMAX backends")
    if batch * (seq + steps) > MAX_FINAL_TOKEN_VALUES:
        raise ValueError("Final token history exceeds the generation element limit")
    step_profiles = [backend.make_connected_profile(program, "selected_token_id", {"B": batch, "S": seq + index}) for index in range(steps)]
    commitments = step_profiles[0]["parameter_commitments"]
    if any(item["parameter_commitments"] != commitments or item["profile_id"] != backend.PROFILE_ID for item in step_profiles):
        raise ValueError("Generation requires identical parameter commitments and backend across every step")
    instruction_executions = sum(len(item["required_instruction_ids"]) for item in step_profiles)
    matrix_scalar_products = sum(item["matrix_scalar_products"] for item in step_profiles)
    decoder_output_elements = sum(item["tensor_output_elements"] for item in step_profiles)
    token_history_elements = batch * seq + sum(batch * (seq + index + 1) for index in range(steps))
    generated_token_elements = batch * steps
    total_output_elements = decoder_output_elements + token_history_elements + generated_token_elements
    selection_comparisons = sum(item["selection_comparisons"] for item in step_profiles)
    softcap_taylor_term_budget = sum(item.get("softcap_taylor_term_budget", 0) for item in step_profiles)
    if instruction_executions > MAX_TOTAL_INSTRUCTIONS or matrix_scalar_products > MAX_TOTAL_MATRIX_SCALAR_PRODUCTS or total_output_elements > MAX_TOTAL_OUTPUT_ELEMENTS:
        raise ValueError("Generation request exceeds the aggregate execution budgets")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Fixed-step autoregressive generation where every step executes one complete fresh token-rooted decoder pass with full recompute. No KV cache, EOS stopping, sampling, tokenizer decode or numerical/backend qualification.",
            "program_sha256": program["program_sha256"], "bindings": copy.deepcopy(bindings), "steps": steps,
            "backend_profile_id": backend.PROFILE_ID, "child_profiles": step_profiles,
            "parameter_commitments": copy.deepcopy(commitments),
            "initial_history_shape": [batch, seq], "final_history_shape": [batch, seq + steps],
            "generated_shape": [batch, steps],
            "instruction_executions": instruction_executions, "matrix_scalar_products": matrix_scalar_products,
            "decoder_output_elements": decoder_output_elements, "token_history_elements": token_history_elements,
            "generated_token_elements": generated_token_elements, "total_output_elements": total_output_elements,
            "selection_comparisons": selection_comparisons, "softcap_taylor_term_budget": softcap_taylor_term_budget,
            "limits": {"max_generation_steps": MAX_GENERATION_STEPS, "max_final_token_values": MAX_FINAL_TOKEN_VALUES,
                       "max_total_instructions": MAX_TOTAL_INSTRUCTIONS,
                       "max_total_matrix_scalar_products": MAX_TOTAL_MATRIX_SCALAR_PRODUCTS,
                       "max_total_output_elements": MAX_TOTAL_OUTPUT_ELEMENTS},
            "policies": ["fixed_steps", "full_recompute", "no_cache",
                         "lowest_index_deterministic_selection"],
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_generation_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_generation(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid generation profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_generation_profile(program, profile.get("bindings"), profile.get("steps"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Generation profile failed source/program/binding sealing")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Generation bank must exactly cover reached parameters; cached logits, histories or token IDs are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    batch, seq, steps = profile["bindings"]["B"], profile["bindings"]["S"], profile["steps"]
    vocab = program["configuration"]["vocabulary_size"]
    token_descriptor = v1._tokens(token_ids, {"bindings": {"B": batch, "S": seq}, "vocabulary_size": vocab})
    history_rows = copy.deepcopy(token_ids)
    history = layout.make_int64_snapshot(history_rows, token_descriptor["shape"])
    backend = v14 if profile["backend_profile_id"] == v14.PROFILE_ID else v15
    records, step_reports = [], []
    generated_rows = [[] for _ in range(batch)]
    previous = history["sha256"]
    for index, step_profile in enumerate(profile["child_profiles"]):
        input_history = history
        child = backend.execute_connected(program, step_profile, copy.deepcopy(history_rows), snapshots, retain_steps=retain_steps)
        for key in ("dtype", "shape", "numel", "sha256"):
            if child["root_token_descriptor"][key] != input_history[key]:
                raise ValueError("Child execution root does not match the current token history")
        if child["trace_root_sha256"] != input_history["sha256"]:
            raise ValueError("Child trace root does not match the current token history")
        selected_snapshot = child["target_snapshot"]
        if canonical_json(selected_snapshot) != canonical_json(layout.make_int64_snapshot(selected_snapshot["bits"], [batch])):
            raise ValueError("Child selection output failed canonical int64 snapshot sealing")
        selected_ids = child["selected_token_ids"]
        if selected_ids != selected_snapshot["bits"] or len(selected_ids) != batch or any(type(value) is not int or not 0 <= value < vocab for value in selected_ids):
            raise ValueError("Selected token IDs must match the sealed int64 snapshot and frozen vocabulary")
        for row, token in zip(history_rows, selected_ids):
            row.append(token)
        for row, token in zip(generated_rows, selected_ids):
            row.append(token)
        history = layout.make_int64_snapshot(history_rows, [batch, seq + index + 1])
        records.append(instruction._seal({"step_index": index,
                                         "generation_profile_sha256": profile["profile_sha256"],
                                         "child_profile_sha256": step_profile["profile_sha256"],
                                         "child_execution_sha256": child["execution_sha256"],
                                         "child_trace_final_sha256": child["trace_final_sha256"],
                                         "previous_generation_trace_sha256": previous,
                                         "input_history_descriptor": {key: value for key, value in input_history.items() if key != "bits"},
                                         "selected_token_descriptor": {key: value for key, value in selected_snapshot.items() if key != "bits"},
                                         "output_history_descriptor": {key: value for key, value in history.items() if key != "bits"}}, "trace_sha256"))
        step_reports.append(child)
        previous = records[-1]["trace_sha256"]
    if profile["source_sha256"] != _sources():
        raise ValueError("Generation source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_full_recompute_generation_executed_uncompared",
            "profile": profile, "initial_token_descriptor": token_descriptor,
            "parameter_descriptors": parameter_descriptors,
            "generated_token_snapshot": layout.make_int64_snapshot(generated_rows, [batch, steps]),
            "final_token_snapshot": history, "generated_token_ids": generated_rows,
            "final_token_ids": history_rows, "step_reports": step_reports,
            "trace": records, "trace_root_sha256": token_descriptor["sha256"],
            "trace_final_sha256": records[-1]["trace_sha256"], "steps_completed": steps,
            "trace_retained": retain_steps, "full_recompute_each_step": True,
            "kv_cache_used": False, "cached_activation_inputs_used": False,
            "sampling_used": False, "eos_stopping_used": False,
            "each_reached_instruction_executed_once_per_step": True,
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
