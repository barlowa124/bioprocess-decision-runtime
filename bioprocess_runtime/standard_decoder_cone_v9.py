from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v8 as v8
from . import standard_decoder_execution as instruction
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-post-attention-norm-v9"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v9 source changed after import")
    return {**v8._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or target != "layer.0.mlp.normalized" or target not in program["tensors"]:
        raise ValueError("Connected v9 requires intact IR and first-layer post-attention normalization")
    node = next(item for item in program["instructions"] if item["outputs"] == [target])
    if node["opcode"] != "RMS_NORM_PLAIN" or node["inputs"] != ["layer.0.post_attention_residual"] or node["parameter_refs"] != ["model.layers.0.post_attention_layernorm.weight"] or type(node["layer"]) is not int or node["layer"] != 0:
        raise ValueError("V9 requires its own first-layer post-attention normalization weight and residual input")
    normalization = instruction.make_instruction_profile(program, node["id"], bindings)
    prefix = v8.make_connected_profile(program, node["inputs"][0], bindings)
    output_shape = instruction._resolved(program, target, bindings)
    if output_shape != prefix["output_shape"]:
        raise ValueError("Post-attention normalization must preserve residual B/S/H geometry")
    execution_ids = prefix["required_instruction_ids"] + [node["id"]]
    needed, canonical_ids = {target}, []
    for item in reversed(program["instructions"]):
        if needed.intersection(item["outputs"]):
            canonical_ids.append(item["id"])
            needed.difference_update(item["outputs"])
            needed.update(item["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("Normalization cone must contain exactly its residual prefix and terminal norm")
    commitments = copy.deepcopy(prefix["parameter_commitments"])
    for name, commitment in normalization["parameter_commitments"].items():
        if name in commitments and commitments[name] != commitment:
            raise ValueError("Conflicting post-attention normalization parameter commitment")
        commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh first-layer attention residual prefix followed by plain RMS normalization at MLP entry. No MLP projections/activation, full decoder or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "canonical_required_instruction_ids": canonical_ids, "required_instruction_ids": execution_ids,
            "evaluation_order": "one_fresh_v8_residual_prefix_then_post_attention_normalization",
            "prefix_profile": prefix, "normalization_profile": normalization, "normalization_instruction": copy.deepcopy(node),
            "parameter_commitments": commitments, "output_shape": output_shape, "source_sha256": _sources(),
            "primitive_semantics_qualified": False, "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v9 normalization profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v9 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V9 snapshot bank must exactly cover reached parameters; residual/normalized activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix_parameters = {name: snapshots[name] for name in profile["prefix_profile"]["parameter_commitments"]}
    prefix = v8.execute_connected(program, profile["prefix_profile"], token_ids, prefix_parameters, retain_steps=retain_steps)
    node = profile["normalization_instruction"]
    normalization = instruction.execute_candidate_instruction(program, profile["normalization_profile"],
        {node["inputs"][0]: prefix["target_snapshot"]}, {name: snapshots[name] for name in node["parameter_refs"]}, retain_steps=retain_steps)
    output = normalization["output_snapshots"][profile["target"]]
    record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"], "instruction_sha256": node["instruction_sha256"],
                               "connected_profile_sha256": profile["profile_sha256"], "prefix_execution_sha256": prefix["execution_sha256"],
                               "previous_trace_sha256": prefix["trace_final_sha256"],
                               "inputs": {node["inputs"][0]: {key: value for key, value in prefix["target_snapshot"].items() if key != "bits"}},
                               "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                               "outputs": {profile["target"]: {key: value for key, value in output.items() if key != "bits"}},
                               "normalization_execution_sha256": normalization["execution_sha256"]}, "trace_sha256")
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v9 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_post_attention_normalization_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "normalization_execution": normalization,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": prefix["trace"] + [record], "trace_root_sha256": prefix["trace_root_sha256"],
            "trace_final_sha256": record["trace_sha256"], "target_snapshot": output, "trace_retained": retain_steps,
            "post_attention_normalization_generated_in_this_run": True, "attention_residual_generated_in_this_run": True,
            "residual_reused_from_same_fresh_prefix": True, "each_reached_instruction_executed_once": True,
            "prefix_trace_original_profile_binding_preserved": True, "token_rooted_candidate_execution": True,
            "all_target_dependencies_executed": True, "rotary_tables_generated_in_this_run": prefix["rotary_tables_generated_in_this_run"],
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_attention_qualified": False, "full_model_qualified": False,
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
