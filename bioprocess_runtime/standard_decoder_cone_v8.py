from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import standard_decoder_attention as attention
from . import standard_decoder_cone as v1
from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v7 as v7
from . import standard_decoder_execution as instruction
from . import standard_decoder_layout as layout
from . import standard_decoder_linear as linear
from . import standard_decoder_residual as residual
from . import standard_decoder_rotary as rotary
from . import standard_decoder_softmax as score_ops
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-attention-residual-v8"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v8 source changed after import")
    return {**v7._sources(), **residual._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or target != "layer.0.post_attention_residual" or target not in program["tensors"]:
        raise ValueError("Connected v8 requires intact IR and the first-layer attention residual target")
    node = next(item for item in program["instructions"] if item["outputs"] == [target])
    if node["opcode"] != "ADD" or node["inputs"] != ["hidden.0", "layer.0.attention.projected"] or node["parameter_refs"] or node["attributes"] != {"output_dtype": "torch.bfloat16"} or type(node["layer"]) is not int or node["layer"] != 0:
        raise ValueError("V8 requires the direct first-layer embedding-plus-projection residual ADD")
    projection = v7.make_connected_profile(program, node["inputs"][1], bindings)
    aggregation = projection["prefix_profile"]
    probability = aggregation["prefix_profile"]
    scores = probability["prefix_profile"]
    rotary_prefix = scores["prefix_profile"]
    shape = instruction._resolved(program, target, bindings)
    if shape != [bindings["B"], bindings["S"], program["configuration"]["hidden_size"]] or any(instruction._resolved(program, name, bindings) != shape for name in node["inputs"]) or math.prod(shape) > residual.MAX_ELEMENTS:
        raise ValueError("Residual operands/output require equal bounded B/S/H dimensions")
    embedding_id = program["tensors"]["hidden.0"]["producer"]
    embedding = next(item for item in program["instructions"] if item["id"] == embedding_id)
    if embedding["opcode"] != "EMBEDDING" or embedding["outputs"] != ["hidden.0"] or embedding_id not in rotary_prefix["required_instruction_ids"]:
        raise ValueError("Residual must reuse the embedding reached in the same attention execution")
    execution_ids = projection["required_instruction_ids"] + [node["id"]]
    needed, canonical_ids = {target}, []
    for item in reversed(program["instructions"]):
        if needed.intersection(item["outputs"]):
            canonical_ids.append(item["id"])
            needed.difference_update(item["outputs"])
            needed.update(item["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("Residual cone must contain exactly its projection cone and terminal ADD")
    profiles = {**rotary_prefix["instruction_profiles"], **aggregation["instruction_profiles"],
                projection["projection_instruction"]["id"]: projection["projection_profile"]}
    available = {"input_ids"}
    nodes = {item["id"]: item for item in program["instructions"]}
    for identifier in execution_ids:
        item = nodes[identifier]
        if any(name not in available for name in item["inputs"]) or available.intersection(item["outputs"]):
            raise ValueError("V8 execution schedule has a missing dependency or duplicate write")
        available.update(item["outputs"])
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One state-retaining first-layer attention execution followed by BF16 residual ADD. No post-attention normalization, MLP, full decoder or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "projection_admission_profile": projection, "rotary_admission_profile": rotary_prefix,
            "required_instruction_ids": execution_ids, "canonical_required_instruction_ids": canonical_ids,
            "evaluation_order": "v7_instruction_schedule_once_then_residual_using_retained_embedding",
            "instruction_profiles": profiles, "residual_instruction": copy.deepcopy(node),
            "embedding_instruction_id": embedding_id, "output_shape": shape,
            "scalar_f32_bits": probability["scalar_f32_bits"], "sliding_window": probability["sliding_window"],
            "parameter_commitments": copy.deepcopy(projection["parameter_commitments"]),
            "candidate_profile": copy.deepcopy(residual.PROFILE), "source_sha256": _sources(),
            "primitive_semantics_qualified": False, "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def _execute_node(program, profile, node, states, snapshots, retain_steps):
    opcode, identifier = node["opcode"], node["id"]
    bindings = profile["bindings"]
    inputs = {name: states[name] for name in node["inputs"]}
    parameters = {name: snapshots[name] for name in node["parameter_refs"]}
    if opcode == "EMBEDDING":
        table = parameters[node["parameter_refs"][0]]["bits"]
        bits = [[copy.deepcopy(table[token]) for token in row] for row in inputs["input_ids"]["bits"]]
        output = instruction.make_bfloat16_snapshot(bits, profile["instruction_profiles"][identifier]["output_shape"])
        return instruction._seal({"output_snapshots": {node["outputs"][0]: output}}, "execution_sha256")
    if opcode in layout.SUPPORTED:
        return layout.execute_layout(program, profile["instruction_profiles"][identifier], inputs)
    if opcode in instruction.CANDIDATES:
        return instruction.execute_candidate_instruction(program, profile["instruction_profiles"][identifier], inputs, parameters, retain_steps=retain_steps)
    if opcode == "LINEAR":
        return linear.execute_linear_instruction(program, profile["instruction_profiles"][identifier], inputs, parameters, retain_steps=retain_steps)
    if opcode == "ROTARY_TABLE":
        node_profile = profile["instruction_profiles"][identifier]
        result = rotary.rotary_table_candidate(inputs[node["inputs"][1]]["bits"], parameters[node["parameter_refs"][0]]["bits"], retain_steps=retain_steps, **node_profile["options"])
        generated = {name: instruction.make_bfloat16_snapshot(result[key], node_profile["output_shapes"][name]) for name, key in zip(node["outputs"], ("cosine_bits", "sine_bits"))}
    elif opcode == "ROTARY_APPLY_PAIR":
        result = rotary.rotary_apply_pair_candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        generated = {name: instruction.make_bfloat16_snapshot(result[key], profile["instruction_profiles"][identifier]["output_shapes"][name]) for name, key in zip(node["outputs"], ("query_output_bits", "key_output_bits"))}
    else:
        if opcode in {"MATMUL_QK", "MATMUL_AV"}:
            result = attention.attention_matmul_candidate(opcode, *(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        elif opcode == "SCALE":
            result = score_ops.scale_score_candidate(inputs[node["inputs"][0]]["bits"], profile["scalar_f32_bits"], retain_steps=retain_steps)
        elif opcode == "CAUSAL_MASK":
            result = score_ops.causal_mask_candidate(bindings["S"], sliding_window=profile["sliding_window"])
        elif opcode == "ADD":
            candidate = residual.residual_add_candidate if identifier == profile["residual_instruction"]["id"] else score_ops.add_score_mask_candidate
            result = candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        elif opcode == "SOFTMAX":
            result = score_ops.softmax_candidate(inputs[node["inputs"][0]]["bits"], retain_steps=retain_steps)
        else:
            raise ValueError("Unsupported v8 instruction")
        name = node["outputs"][0]
        generated = {name: instruction.make_bfloat16_snapshot(result["output_bits"], instruction._resolved(program, name, bindings))}
    return instruction._seal({"candidate_result": result, "output_snapshots": generated}, "execution_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v8 residual profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v8 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V8 snapshot bank must exactly cover reached parameters; residual activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    rotary_profile = profile["rotary_admission_profile"]
    token_descriptor = v1._tokens(token_ids, rotary_profile)
    v3._preflight_frequencies(rotary_profile, snapshots)
    states = {"input_ids": layout.make_int64_snapshot(token_ids, token_descriptor["shape"])}
    descriptors, traces, operations = {"input_ids": token_descriptor}, [], {}
    previous = token_descriptor["sha256"]
    nodes = {node["id"]: node for node in program["instructions"]}
    for identifier in profile["required_instruction_ids"]:
        node = nodes[identifier]
        report = _execute_node(program, profile, node, states, snapshots, retain_steps)
        generated = report["output_snapshots"]
        output_descriptors = {name: {key: value for key, value in snapshot.items() if key != "bits"} for name, snapshot in generated.items()}
        record = instruction._seal({"instruction_id": identifier, "opcode": node["opcode"], "instruction_sha256": node["instruction_sha256"],
                                   "connected_profile_sha256": profile["profile_sha256"], "previous_trace_sha256": previous,
                                   "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                                   "outputs": output_descriptors, "operation_report_sha256": report["execution_sha256"]}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        states.update(generated)
        descriptors.update(output_descriptors)
        operations[identifier] = report
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v8 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_attention_residual_executed_uncompared",
            "profile": profile, "root_token_descriptor": token_descriptor, "parameter_descriptors": parameter_descriptors,
            "trace": traces, "trace_root_sha256": token_descriptor["sha256"], "trace_final_sha256": previous,
            "operation_reports": operations, "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "embedding_reused_from_same_fresh_execution": True, "each_reached_instruction_executed_once": True,
            "attention_residual_generated_in_this_run": True, "attention_output_projection_generated_in_this_run": True,
            "probabilities_generated_in_this_run": True, "values_generated_in_this_run": True, "rotary_tables_generated_in_this_run": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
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
