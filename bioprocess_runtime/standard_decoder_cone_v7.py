from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v6 as v6
from . import standard_decoder_execution as instruction
from . import standard_decoder_linear as linear
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-attention-projection-v7"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v7 source changed after import")
    return {**v6._sources(), **linear._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in program["tensors"] or target == "input_ids":
        raise ValueError("Connected v7 requires a produced tensor in intact verified IR")
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    node = producers[target]
    if node["opcode"] not in {"LINEAR", "LINEAR_BIAS"} or len(node["inputs"]) != 1 or node["outputs"] != [target] or type(node["layer"]) is not int or node["layer"] < 0:
        raise ValueError("The v7 profile requires an attention output projection target")
    expected_refs = [f"model.layers.{node['layer']}.self_attn.o_proj.weight"]
    if node["opcode"] == "LINEAR_BIAS":
        expected_refs.append(f"model.layers.{node['layer']}.self_attn.o_proj.bias")
    if node["parameter_refs"] != expected_refs:
        raise ValueError("Attention output projection must bind its own layer's o_proj parameters")
    input_name = node["inputs"][0]
    prefix = v6.make_connected_profile(program, input_name, bindings)
    if producers[input_name]["opcode"] != "TRANSPOSE_RESHAPE_HEADS" or producers[input_name]["layer"] != node["layer"]:
        raise ValueError("Output projection must consume freshly concatenated attention heads from the same layer")
    projection = (linear.make_linear_profile(program, node["id"], bindings) if node["opcode"] == "LINEAR"
                  else instruction.make_instruction_profile(program, node["id"], bindings))
    input_shape = instruction._resolved(program, input_name, bindings)
    output_shape = instruction._resolved(program, target, bindings)
    hidden, heads, dimension = (program["configuration"][name] for name in ("hidden_size", "attention_heads", "head_dimension"))
    if input_shape != [bindings["B"], bindings["S"], heads * dimension] or output_shape != [bindings["B"], bindings["S"], hidden]:
        raise ValueError("Attention output-projection geometry disagreement")
    needed, canonical_ids = {target}, []
    for item in reversed(program["instructions"]):
        if needed.intersection(item["outputs"]):
            canonical_ids.append(item["id"])
            needed.difference_update(item["outputs"])
            needed.update(item["inputs"])
    canonical_ids.reverse()
    execution_ids = prefix["required_instruction_ids"] + [node["id"]]
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("Projection cone must consist of one complete aggregation prefix and its output projection")
    commitments = copy.deepcopy(prefix["parameter_commitments"])
    for name, commitment in projection["parameter_commitments"].items():
        if name in commitments and commitments[name] != commitment:
            raise ValueError("Conflicting output-projection parameter commitment")
        commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh value-aggregation prefix followed by biased or unbiased attention output projection. No residual/MLP, complete decoder or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "canonical_required_instruction_ids": canonical_ids, "required_instruction_ids": execution_ids,
            "evaluation_order": "one_fresh_v6_aggregation_prefix_then_output_projection",
            "prefix_profile": prefix, "projection_profile": projection,
            "projection_instruction": copy.deepcopy(node), "parameter_commitments": commitments,
            "output_shape": output_shape, "source_sha256": _sources(),
            "primitive_semantics_qualified": False, "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v7 projection profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v7 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V7 snapshot bank must exactly cover reached parameters; projected activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix_parameters = {name: snapshots[name] for name in profile["prefix_profile"]["parameter_commitments"]}
    prefix = v6.execute_connected(program, profile["prefix_profile"], token_ids, prefix_parameters, retain_steps=retain_steps)
    node = profile["projection_instruction"]
    inputs = {node["inputs"][0]: prefix["target_snapshot"]}
    parameters = {name: snapshots[name] for name in node["parameter_refs"]}
    if node["opcode"] == "LINEAR":
        projection = linear.execute_linear_instruction(program, profile["projection_profile"], inputs, parameters, retain_steps=retain_steps)
    else:
        projection = instruction.execute_candidate_instruction(program, profile["projection_profile"], inputs, parameters, retain_steps=retain_steps)
    output = projection["output_snapshots"][profile["target"]]
    input_descriptor = {key: value for key, value in prefix["target_snapshot"].items() if key != "bits"}
    record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"],
                               "instruction_sha256": node["instruction_sha256"], "connected_profile_sha256": profile["profile_sha256"],
                               "prefix_execution_sha256": prefix["execution_sha256"], "previous_trace_sha256": prefix["trace_final_sha256"],
                               "inputs": {node["inputs"][0]: input_descriptor},
                               "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                               "outputs": {profile["target"]: {key: value for key, value in output.items() if key != "bits"}},
                               "projection_execution_sha256": projection["execution_sha256"]}, "trace_sha256")
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v7 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_attention_projection_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "projection_execution": projection,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": prefix["trace"] + [record], "trace_root_sha256": prefix["trace_root_sha256"],
            "trace_final_sha256": record["trace_sha256"], "target_snapshot": output, "trace_retained": retain_steps,
            "probabilities_generated_in_this_run": True, "values_generated_in_this_run": True,
            "attention_output_projection_generated_in_this_run": True, "prefix_trace_original_profile_binding_preserved": True,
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
