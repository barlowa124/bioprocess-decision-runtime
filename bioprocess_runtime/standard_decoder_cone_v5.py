from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v4 as v4
from . import standard_decoder_execution as instruction
from . import standard_decoder_softmax as score_ops
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-probabilities-v5"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v5 source changed after import")
    return {**v4._sources(), **score_ops._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in program["tensors"] or target == "input_ids":
        raise ValueError("Connected v5 requires a produced tensor in intact verified IR")
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    softmax = producers[target]
    if softmax["opcode"] != "SOFTMAX" or len(softmax["inputs"]) != 1 or softmax["outputs"] != [target] or softmax["parameter_refs"] or softmax["attributes"] != {"axis": -1, "accumulation_dtype": "torch.float32", "output_dtype": "torch.bfloat16"}:
        raise ValueError("The v5 profile requires the declared terminal BF16 softmax contract")
    add = producers[softmax["inputs"][0]]
    if add["opcode"] != "ADD" or len(add["inputs"]) != 2 or len(add["outputs"]) != 1 or add["parameter_refs"] or add["attributes"] != {"output_dtype": "torch.bfloat16"}:
        raise ValueError("Softmax must consume the declared score-plus-mask ADD")
    scale, mask = [producers[name] for name in add["inputs"]]
    if scale["opcode"] != "SCALE" or len(scale["inputs"]) != 1 or len(scale["outputs"]) != 1 or scale["parameter_refs"] or not isinstance(scale["attributes"], dict) or set(scale["attributes"]) != {"scalar"}:
        raise ValueError("The v5 profile requires direct scalar score scaling without softcapping")
    if mask["opcode"] != "CAUSAL_MASK" or mask["inputs"] != ["input_ids", "hidden.0"] or len(mask["outputs"]) != 1 or mask["parameter_refs"] or not isinstance(mask["attributes"], dict) or set(mask["attributes"]) != {"sequence_length", "sliding_window"} or mask["attributes"]["sequence_length"] != "S":
        raise ValueError("Unsupported causal-mask instruction contract")
    window = mask["attributes"]["sliding_window"]
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("Invalid sliding-window mask domain")
    if mask["outputs"] != ["mask.full" if window is None else "mask.sliding"]:
        raise ValueError("Mask namespace must match the declared full/sliding window")
    prefix = v4.make_connected_profile(program, scale["inputs"][0], bindings)
    needed, canonical_ids = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            canonical_ids.append(node["id"])
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    canonical_ids.reverse()
    suffix = [scale, mask, add, softmax]
    execution_ids = prefix["required_instruction_ids"] + [node["id"] for node in suffix]
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("Probability cone must consist of one complete score prefix and its mask/scaling/softmax suffix")
    descriptors = {name: declaration for name, declaration in program["tensors"].items()}
    if descriptors["hidden.0"]["producer"] not in prefix["required_instruction_ids"]:
        raise ValueError("Mask shape carrier must be produced in the same fresh prefix")
    shape = prefix["output_shape"]
    for node in (scale, add, softmax):
        if instruction._resolved(program, node["outputs"][0], bindings) != shape:
            raise ValueError("Score/probability tensor dimensions must match the unscaled score geometry")
    mask_shape = instruction._resolved(program, mask["outputs"][0], bindings)
    if mask_shape != [1, 1, bindings["S"], bindings["S"]] or math.prod(shape) > score_ops.MAX_ELEMENTS:
        raise ValueError("Singleton mask broadcasting or probability geometry is unsupported")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh candidate score prefix with FP32 scaling, generated causal mask, BF16 mask addition, and candidate softmax. No attention output or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "canonical_required_instruction_ids": canonical_ids, "required_instruction_ids": execution_ids,
            "evaluation_order": "score_prefix_then_scale_then_delayed_independent_mask_then_add_then_softmax",
            "prefix_profile": prefix, "parameter_commitments": copy.deepcopy(prefix["parameter_commitments"]),
            "suffix_instructions": copy.deepcopy(suffix), "output_shape": shape, "mask_shape": mask_shape,
            "scalar_f32_bits": score_ops.float32_scalar_bits(scale["attributes"]["scalar"]),
            "sliding_window": window, "candidate_profile": copy.deepcopy(score_ops.PROFILE),
            "source_sha256": _sources(), "primitive_semantics_qualified": False, "full_attention_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v5 probability profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v5 profile failed source/program/target binding")
    prefix = v4.execute_connected(program, profile["prefix_profile"], token_ids, parameter_snapshots, retain_steps=retain_steps)
    descriptors = {"input_ids": prefix["root_token_descriptor"]}
    descriptors.update({name: descriptor for record in prefix["trace"] for name, descriptor in record["outputs"].items()})
    states = {profile["prefix_profile"]["target"]: prefix["target_snapshot"]}
    traces, operations, previous = list(prefix["trace"]), {}, prefix["trace_final_sha256"]
    for node in profile["suffix_instructions"]:
        if node["opcode"] == "SCALE":
            result = score_ops.scale_score_candidate(states[node["inputs"][0]]["bits"], profile["scalar_f32_bits"], retain_steps=retain_steps)
            shape = profile["output_shape"]
        elif node["opcode"] == "CAUSAL_MASK":
            result = score_ops.causal_mask_candidate(profile["bindings"]["S"], sliding_window=profile["sliding_window"])
            shape = profile["mask_shape"]
        elif node["opcode"] == "ADD":
            result = score_ops.add_score_mask_candidate(*(states[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
            shape = profile["output_shape"]
        else:
            result = score_ops.softmax_candidate(states[node["inputs"][0]]["bits"], retain_steps=retain_steps)
            shape = profile["output_shape"]
        output = instruction.make_bfloat16_snapshot(result["output_bits"], shape)
        name = node["outputs"][0]
        descriptor = {key: value for key, value in output.items() if key != "bits"}
        record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"],
                                   "instruction_sha256": node["instruction_sha256"],
                                   "connected_profile_sha256": profile["profile_sha256"],
                                   "prefix_execution_sha256": prefix["execution_sha256"],
                                   "previous_trace_sha256": previous,
                                   "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {}, "outputs": {name: descriptor},
                                   "candidate_result_sha256": result["result_sha256"]}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        states[name], descriptors[name], operations[node["id"]] = output, descriptor, result
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v5 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_probabilities_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "operation_reports": operations,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": prefix["parameter_descriptors"],
            "trace": traces, "trace_root_sha256": prefix["trace_root_sha256"], "trace_final_sha256": previous,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "probabilities_generated_in_this_run": True, "causal_mask_generated_in_this_run": True,
            "mask_branch_evaluated_after_score_prefix": True, "prefix_trace_original_profile_binding_preserved": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "rotary_tables_generated_in_this_run": prefix["rotary_tables_generated_in_this_run"],
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_attention_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
