from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v12 as v12
from . import standard_decoder_execution as instruction
from . import standard_decoder_linear as linear
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-last-logits-v13"
TARGETS = {"hidden.final", "hidden.last", "logits.last"}
SLICE_PROFILE = {"operation": "SLICE_LAST_TOKEN", "input_dtype": "torch.bfloat16",
                 "output_dtype": "torch.bfloat16", "input_shape": "[B,S,H]", "output_shape": "[B,1,H]",
                 "selection_rule": "copy_input_b_S_minus_one_h_bits_without_arithmetic",
                 "domain": "finite_bfloat16_positive_explicit_B_S_H",
                 "max_input_elements": instruction.norm.DEFAULT_MAX_ELEMENTS}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v13 source changed after import")
    return {**v12._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in TARGETS or target not in program["tensors"]:
        raise ValueError("V13 requires intact IR and final normalization, last hidden row or raw last logits")
    config = program["configuration"]
    prefix_target = f"hidden.{config['layers']}"
    prefix = v12.make_connected_profile(program, prefix_target, bindings)
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    normalized_shape = [bindings["B"], bindings["S"], config["hidden_size"]]
    last_shape = [bindings["B"], 1, config["hidden_size"]]
    logits_shape = [bindings["B"], 1, config["vocabulary_size"]]
    norm = producers["hidden.final"]
    if norm["opcode"] != "RMS_NORM_PLAIN" or norm["inputs"] != [prefix_target] or norm["outputs"] != ["hidden.final"] or norm["parameter_refs"] != ["model.norm.weight"] or norm["layer"] is not None or norm["attributes"] != {"epsilon": config["rms_norm_epsilon"]} or instruction._resolved(program, "hidden.final", bindings) != normalized_shape:
        raise ValueError("Final normalization must bind model.norm.weight and the final fresh layer output")
    profiles = {norm["id"]: instruction.make_instruction_profile(program, norm["id"], bindings)}
    suffix = [norm]
    head_weight = None
    if target != "hidden.final":
        node = producers["hidden.last"]
        if node["opcode"] != "SLICE_LAST_TOKEN" or node["inputs"] != ["hidden.final"] or node["outputs"] != ["hidden.last"] or node["parameter_refs"] or node["attributes"] != {} or node["layer"] is not None or instruction._resolved(program, "hidden.last", bindings) != last_shape:
            raise ValueError("Last hidden state must be the exact last-token slice of fresh final normalization")
        suffix.append(node)
    if target == "logits.last":
        head_weight = "lm_head.weight" if "lm_head.weight" in program["parameter_commitments"] else "model.embed_tokens.weight"
        bias = head_weight.removesuffix(".weight") + ".bias"
        refs = [head_weight] + ([bias] if bias in program["parameter_commitments"] else [])
        node = producers[target]
        if node["opcode"] != ("LINEAR_BIAS" if len(refs) == 2 else "LINEAR") or node["inputs"] != ["hidden.last"] or node["outputs"] != [target] or node["parameter_refs"] != refs or node["layer"] is not None or instruction._resolved(program, target, bindings) != logits_shape:
            raise ValueError("Raw last logits must use their declared vocabulary head and freshly sliced hidden row")
        profiles[node["id"]] = (linear.make_linear_profile(program, node["id"], bindings) if node["opcode"] == "LINEAR"
                                 else instruction.make_instruction_profile(program, node["id"], bindings))
        suffix.append(node)
    identifiers = prefix["required_instruction_ids"] + [node["id"] for node in suffix]
    needed, canonical_ids = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            canonical_ids.append(node["id"])
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(identifiers)) != len(identifiers) or set(identifiers) != set(canonical_ids):
        raise ValueError("Output cone must contain exactly its complete decoder prefix and selected final suffix")
    commitments = copy.deepcopy(prefix["parameter_commitments"])
    matrix_work, output_elements = prefix["matrix_scalar_products"], prefix["tensor_output_elements"]
    for node in suffix:
        output_elements += math.prod(instruction._resolved(program, node["outputs"][0], bindings))
        if node["opcode"] in {"LINEAR", "LINEAR_BIAS"}:
            matrix_work += math.prod(last_shape) * config["vocabulary_size"]
        for name, commitment in profiles.get(node["id"], {}).get("parameter_commitments", {}).items():
            if name in commitments and commitments[name] != commitment:
                raise ValueError("Conflicting final-suffix parameter commitment")
            commitments[name] = copy.deepcopy(commitment)
    limits = copy.deepcopy(prefix["limits"])
    if len(identifiers) > limits["max_instructions"] or matrix_work > limits["max_matrix_scalar_products"] or output_elements > limits["max_output_elements"]:
        raise ValueError("Complete output cone exceeds the inherited aggregate budgets")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh complete plain-RMS/SILU decoder prefix with final normalization, optional exact last-token slicing and raw LM-head logits. No final-logit softcap, token selection or numerical/backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "required_instruction_ids": identifiers, "canonical_required_instruction_ids": canonical_ids,
            "evaluation_order": "one_fresh_v12_full_layer_prefix_then_selected_final_norm_slice_head_suffix",
            "prefix_profile": prefix, "suffix_instructions": copy.deepcopy(suffix), "instruction_profiles": profiles,
            "slice_profile": copy.deepcopy(SLICE_PROFILE), "parameter_commitments": commitments,
            "head_weight_name": head_weight, "head_uses_embedding_commitment": head_weight == "model.embed_tokens.weight",
            "output_shape": instruction._resolved(program, target, bindings), "limits": limits,
            "matrix_scalar_products": matrix_work, "tensor_output_elements": output_elements, "source_sha256": _sources(),
            "primitive_semantics_qualified": False, "full_layer_prefix_qualified": False, "full_logits_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def _slice_last_snapshot(snapshot, input_shape):
    input_shape = instruction._shape(input_shape)
    if len(input_shape) != 3 or math.prod(input_shape) > SLICE_PROFILE["max_input_elements"]:
        raise ValueError("Last-token slicing requires bounded rank-three B/S/H input")
    instruction._snapshot(snapshot, input_shape)
    bits = [[copy.deepcopy(batch[-1])] for batch in snapshot["bits"]]
    return instruction.make_bfloat16_snapshot(bits, [input_shape[0], 1, input_shape[2]])


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v13 output profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v13 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V13 bank must exactly cover reached parameters; final hidden/logit activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix_parameters = {name: snapshots[name] for name in profile["prefix_profile"]["parameter_commitments"]}
    prefix = v12.execute_connected(program, profile["prefix_profile"], token_ids, prefix_parameters, retain_steps=retain_steps)
    states = {profile["prefix_profile"]["target"]: prefix["target_snapshot"]}
    descriptors = {name: descriptor for record in prefix["trace"] for name, descriptor in record["outputs"].items()}
    traces, operations, previous = list(prefix["trace"]), {}, prefix["trace_final_sha256"]
    for node in profile["suffix_instructions"]:
        inputs = {name: states[name] for name in node["inputs"]}
        parameters = {name: snapshots[name] for name in node["parameter_refs"]}
        if node["opcode"] == "SLICE_LAST_TOKEN":
            shape = instruction._resolved(program, node["inputs"][0], profile["bindings"])
            output = _slice_last_snapshot(inputs[node["inputs"][0]], shape)
            report = instruction._seal({"slice_profile": profile["slice_profile"], "output_snapshots": {node["outputs"][0]: output}}, "execution_sha256")
        elif node["opcode"] == "LINEAR":
            report = linear.execute_linear_instruction(program, profile["instruction_profiles"][node["id"]], inputs, parameters, retain_steps=retain_steps)
        else:
            report = instruction.execute_candidate_instruction(program, profile["instruction_profiles"][node["id"]], inputs, parameters, retain_steps=retain_steps)
        generated = report["output_snapshots"]
        output_descriptors = {name: {key: value for key, value in snapshot.items() if key != "bits"} for name, snapshot in generated.items()}
        record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"], "instruction_sha256": node["instruction_sha256"],
                                   "connected_profile_sha256": profile["profile_sha256"], "prefix_execution_sha256": prefix["execution_sha256"],
                                   "previous_trace_sha256": previous, "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                                   "outputs": output_descriptors, "operation_report_sha256": report["execution_sha256"]}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        states.update(generated)
        descriptors.update(output_descriptors)
        operations[node["id"]] = report
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v13 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_model_output_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "operation_reports": operations,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": traces, "trace_root_sha256": prefix["trace_root_sha256"], "trace_final_sha256": previous,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "all_model_layers_executed": True, "final_normalization_generated_in_this_run": True,
            "last_hidden_row_generated_in_this_run": "hidden.last" in states,
            "raw_last_logits_generated_in_this_run": "logits.last" in states,
            "head_uses_embedding_commitment": profile["head_uses_embedding_commitment"],
            "each_reached_instruction_executed_once": True, "prefix_trace_original_profile_binding_preserved": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_layer_prefix_qualified": False, "full_logits_qualified": False,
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
