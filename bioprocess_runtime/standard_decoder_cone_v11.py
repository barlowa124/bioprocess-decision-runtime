from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v10 as v10
from . import standard_decoder_execution as instruction
from . import standard_decoder_linear as linear
from . import standard_decoder_residual as residual
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-first-layer-output-v11"
TARGETS = {"layer.0.mlp.down", "hidden.1"}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v11 source changed after import")
    return {**v10._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in TARGETS or target not in program["tensors"]:
        raise ValueError("Connected v11 requires intact IR and first-layer down projection or output")
    prefix = v10.make_connected_profile(program, "layer.0.mlp.product", bindings)
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    down = producers["layer.0.mlp.down"]
    if down["opcode"] not in {"LINEAR", "LINEAR_BIAS"} or down["inputs"] != [prefix["target"]] or down["outputs"] != ["layer.0.mlp.down"] or type(down["layer"]) is not int or down["layer"] != 0:
        raise ValueError("Down projection must consume the fresh first-layer gated product")
    refs = ["model.layers.0.mlp.down_proj.weight"]
    if down["opcode"] == "LINEAR_BIAS":
        refs.append("model.layers.0.mlp.down_proj.bias")
    if down["parameter_refs"] != refs:
        raise ValueError("Down projection must bind its own first-layer down_proj parameters")
    projection = (linear.make_linear_profile(program, down["id"], bindings) if down["opcode"] == "LINEAR"
                  else instruction.make_instruction_profile(program, down["id"], bindings))
    shape = [bindings["B"], bindings["S"], program["configuration"]["hidden_size"]]
    if instruction._resolved(program, down["outputs"][0], bindings) != shape:
        raise ValueError("Down projection output must restore B/S/hidden dimensions")
    suffix = [down]
    residual_profile = prefix["prefix_profile"]["prefix_profile"]
    residual_node = producers["layer.0.post_attention_residual"]
    if residual_profile["target"] != "layer.0.post_attention_residual" or residual_profile["residual_instruction"]["id"] != residual_node["id"] or residual_node["id"] not in prefix["required_instruction_ids"]:
        raise ValueError("Final merge must reuse the attention residual reached in the same MLP prefix")
    if target == "hidden.1":
        merge = producers[target]
        if merge["opcode"] != "ADD" or merge["inputs"] != ["layer.0.post_attention_residual", "layer.0.mlp.down"] or merge["outputs"] != [target] or merge["parameter_refs"] or merge["attributes"] != {"output_dtype": "torch.bfloat16"} or type(merge["layer"]) is not int or merge["layer"] != 0:
            raise ValueError("Final first-layer residual must add its original attention residual and fresh down output")
        if any(instruction._resolved(program, name, bindings) != shape for name in merge["inputs"] + merge["outputs"]) or math.prod(shape) > residual.MAX_ELEMENTS:
            raise ValueError("Final residual operands/output require equal bounded B/S/hidden dimensions")
        suffix.append(merge)
    execution_ids = prefix["required_instruction_ids"] + [node["id"] for node in suffix]
    needed, canonical_ids = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            canonical_ids.append(node["id"])
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("First-layer output cone must contain exactly its product prefix and selected suffix")
    commitments = copy.deepcopy(prefix["parameter_commitments"])
    for name, commitment in projection["parameter_commitments"].items():
        if name in commitments and commitments[name] != commitment:
            raise ValueError("Conflicting down-projection parameter commitment")
        commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh first-layer gated-product prefix with down projection and optional final BF16 residual merge. No later layers, final model normalization/logits or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "canonical_required_instruction_ids": canonical_ids, "required_instruction_ids": execution_ids,
            "evaluation_order": "one_fresh_v10_product_prefix_then_down_then_optional_merge_using_retained_attention_residual",
            "prefix_profile": prefix, "projection_profile": projection, "suffix_instructions": copy.deepcopy(suffix),
            "residual_producer_id": residual_node["id"], "residual_prefix_profile_sha256": residual_profile["profile_sha256"],
            "parameter_commitments": commitments, "output_shape": shape, "residual_profile": copy.deepcopy(residual.PROFILE),
            "source_sha256": _sources(), "primitive_semantics_qualified": False, "full_first_layer_qualified": False,
            "full_mlp_qualified": False, "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v11 layer-output profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v11 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V11 snapshot bank must exactly cover reached parameters; product/down/residual activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix_parameters = {name: snapshots[name] for name in profile["prefix_profile"]["parameter_commitments"]}
    prefix = v10.execute_connected(program, profile["prefix_profile"], token_ids, prefix_parameters, retain_steps=retain_steps)
    residual_prefix = prefix["prefix_execution"]["prefix_execution"]
    if residual_prefix["profile"]["profile_sha256"] != profile["residual_prefix_profile_sha256"]:
        raise ValueError("Retained attention residual prefix binding disagreement")
    states = {profile["prefix_profile"]["target"]: prefix["target_snapshot"],
              "layer.0.post_attention_residual": residual_prefix["target_snapshot"]}
    descriptors = {name: descriptor for record in prefix["trace"] for name, descriptor in record["outputs"].items()}
    traces, operations, previous = list(prefix["trace"]), {}, prefix["trace_final_sha256"]
    for node in profile["suffix_instructions"]:
        inputs = {name: states[name] for name in node["inputs"]}
        parameters = {name: snapshots[name] for name in node["parameter_refs"]}
        if node["opcode"] == "LINEAR":
            report = linear.execute_linear_instruction(program, profile["projection_profile"], inputs, parameters, retain_steps=retain_steps)
        elif node["opcode"] == "LINEAR_BIAS":
            report = instruction.execute_candidate_instruction(program, profile["projection_profile"], inputs, parameters, retain_steps=retain_steps)
        else:
            result = residual.residual_add_candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
            output = instruction.make_bfloat16_snapshot(result["output_bits"], profile["output_shape"])
            report = instruction._seal({"candidate_result": result, "output_snapshots": {node["outputs"][0]: output}}, "execution_sha256")
        generated = report["output_snapshots"]
        output_descriptors = {name: {key: value for key, value in snapshot.items() if key != "bits"} for name, snapshot in generated.items()}
        record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"], "instruction_sha256": node["instruction_sha256"],
                                   "connected_profile_sha256": profile["profile_sha256"], "prefix_execution_sha256": prefix["execution_sha256"],
                                   "retained_residual_execution_sha256": residual_prefix["execution_sha256"], "previous_trace_sha256": previous,
                                   "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                                   "outputs": output_descriptors, "operation_report_sha256": report["execution_sha256"]}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        states.update(generated)
        descriptors.update(output_descriptors)
        operations[node["id"]] = report
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v11 source changed during execution")
    merged = profile["target"] == "hidden.1"
    body = {"schema_version": 1, "status": "token_rooted_candidate_first_layer_suffix_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "operation_reports": operations,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": traces, "trace_root_sha256": prefix["trace_root_sha256"], "trace_final_sha256": previous,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "down_projection_generated_in_this_run": True, "final_residual_merge_generated_in_this_run": merged,
            "first_layer_output_generated_in_this_run": merged, "residual_reused_from_same_fresh_prefix": merged,
            "each_reached_instruction_executed_once": True, "prefix_trace_original_profile_binding_preserved": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "rotary_tables_generated_in_this_run": prefix["rotary_tables_generated_in_this_run"],
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_first_layer_qualified": False, "full_mlp_qualified": False,
            "full_attention_qualified": False, "full_model_qualified": False,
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
