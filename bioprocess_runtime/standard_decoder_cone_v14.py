from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v13 as v13
from . import standard_decoder_execution as instruction
from . import standard_decoder_selection as selection
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-token-selection-v14"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v14 source changed after import")
    return {**v13._sources(), **selection._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or target != "selected_token_id" or target not in program["tensors"]:
        raise ValueError("V14 requires intact IR and its declared selected_token_id target")
    node = next(item for item in program["instructions"] if item["outputs"] == [target])
    if node["opcode"] != "ARGMAX" or node["inputs"] != ["logits.last"] or node["outputs"] != [target] or node["parameter_refs"] or node["attributes"] != {"axis": -1} or node["layer"] is not None:
        raise ValueError("V14 requires direct ARGMAX of raw last logits; final softcap dependencies are unsupported")
    prefix = v13.make_connected_profile(program, node["inputs"][0], bindings)
    declaration = program["tensors"][target]
    if declaration["shape"] != ["B"] or declaration["dtype"] != "torch.int64":
        raise ValueError("Selected token IDs must have the declared int64 batch-vector shape")
    batch = bindings["B"]
    expected_logits = [batch, 1, program["configuration"]["vocabulary_size"]]
    if prefix["output_shape"] != expected_logits or math.prod(expected_logits) > selection.MAX_LOGIT_VALUES:
        raise ValueError("Selection logit geometry exceeds the finite candidate domain")
    identifiers = prefix["required_instruction_ids"] + [node["id"]]
    needed, canonical_ids = {target}, []
    for item in reversed(program["instructions"]):
        if needed.intersection(item["outputs"]):
            canonical_ids.append(item["id"])
            needed.difference_update(item["outputs"])
            needed.update(item["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(identifiers)) != len(identifiers) or set(canonical_ids) != set(identifiers):
        raise ValueError("Selection cone must contain exactly its fresh logit prefix and terminal ARGMAX")
    output_elements = prefix["tensor_output_elements"] + batch
    limits = copy.deepcopy(prefix["limits"])
    if len(identifiers) > limits["max_instructions"] or output_elements > limits["max_output_elements"]:
        raise ValueError("Selection cone exceeds the inherited instruction/output budgets")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh complete raw-logit prefix followed by finite BF16 lowest-index ARGMAX. No final softcap, sampling, multi-step generation or numerical/backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "required_instruction_ids": identifiers, "canonical_required_instruction_ids": canonical_ids,
            "evaluation_order": "one_fresh_v13_raw_logit_prefix_then_exact_numeric_argmax",
            "prefix_profile": prefix, "selection_instruction": copy.deepcopy(node), "candidate_profile": copy.deepcopy(selection.PROFILE),
            "parameter_commitments": copy.deepcopy(prefix["parameter_commitments"]), "input_shape": expected_logits,
            "output_shape": [batch], "limits": limits, "selection_comparisons": batch * (expected_logits[-1] - 1),
            "matrix_scalar_products": prefix["matrix_scalar_products"], "tensor_output_elements": output_elements,
            "source_sha256": _sources(), "primitive_semantics_qualified": False, "full_selection_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v14 selection profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v14 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V14 bank must exactly cover reached parameters; logits/selected-token snapshots are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix = v13.execute_connected(program, profile["prefix_profile"], token_ids, snapshots, retain_steps=retain_steps)
    result = selection.argmax_candidate(prefix["target_snapshot"]["bits"], retain_steps=retain_steps)
    output = result["output_snapshot"]
    node = profile["selection_instruction"]
    record = instruction._seal({"instruction_id": node["id"], "opcode": "ARGMAX", "instruction_sha256": node["instruction_sha256"],
                               "connected_profile_sha256": profile["profile_sha256"], "prefix_execution_sha256": prefix["execution_sha256"],
                               "previous_trace_sha256": prefix["trace_final_sha256"],
                               "inputs": {node["inputs"][0]: {key: value for key, value in prefix["target_snapshot"].items() if key != "bits"}},
                               "parameters": {}, "outputs": {profile["target"]: {key: value for key, value in output.items() if key != "bits"}},
                               "candidate_result_sha256": result["result_sha256"]}, "trace_sha256")
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v14 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_token_selection_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "candidate_result": result,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": prefix["trace"] + [record], "trace_root_sha256": prefix["trace_root_sha256"],
            "trace_final_sha256": record["trace_sha256"], "target_snapshot": output, "selected_token_ids": result["selected_token_ids"],
            "trace_retained": retain_steps, "raw_logits_reused_from_same_fresh_prefix": True,
            "token_selection_generated_in_this_run": True, "all_model_layers_executed": True,
            "each_reached_instruction_executed_once": True, "prefix_trace_original_profile_binding_preserved": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_selection_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return {"valid": False, "global_exactness_activation_allowed": False}
