from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import standard_decoder_attention as attention
from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v5 as v5
from . import standard_decoder_execution as instruction
from . import standard_decoder_layout as layout
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-value-aggregation-v6"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v6 source changed after import")
    return {**v5._sources(), **layout._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in program["tensors"] or target == "input_ids":
        raise ValueError("Connected v6 requires a produced tensor in intact verified IR")
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    terminal = producers[target]
    concatenate = terminal if terminal["opcode"] == "TRANSPOSE_RESHAPE_HEADS" else None
    if concatenate is not None:
        if len(concatenate["inputs"]) != 1 or concatenate["outputs"] != [target]:
            raise ValueError("Unsupported terminal head concatenation contract")
        matmul = producers[concatenate["inputs"][0]]
    else:
        matmul = terminal
    if matmul["opcode"] != "MATMUL_AV" or len(matmul["inputs"]) != 2 or len(matmul["outputs"]) != 1 or matmul["parameter_refs"] or matmul["attributes"] != {}:
        raise ValueError("The v6 profile requires attention head output or concatenation after MATMUL_AV")
    probability_name, value_name = matmul["inputs"]
    prefix = v5.make_connected_profile(program, probability_name, bindings)
    repeat = producers[value_name]
    if repeat["opcode"] != "REPEAT_KV" or len(repeat["inputs"]) != 1:
        raise ValueError("Attention values require the explicit KV repetition branch")
    split = producers[repeat["inputs"][0]]
    if split["opcode"] != "RESHAPE_TRANSPOSE_HEADS" or len(split["inputs"]) != 1:
        raise ValueError("Attention values require explicit head splitting")
    projection = producers[split["inputs"][0]]
    if projection["opcode"] != "LINEAR_BIAS" or len(projection["inputs"]) != 1:
        raise ValueError("The v6 value branch currently requires a biased projection")
    normalized_name = projection["inputs"][0]
    normalized_producer = producers[normalized_name]
    if normalized_producer["opcode"] != "RMS_NORM_PLAIN" or normalized_producer["id"] not in prefix["required_instruction_ids"]:
        raise ValueError("Value projection must consume normalization freshly produced in the same probability prefix")
    suffix = [projection, split, repeat, matmul] + ([concatenate] if concatenate is not None else [])
    execution_ids = prefix["required_instruction_ids"] + [node["id"] for node in suffix]
    needed, canonical_ids = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            canonical_ids.append(node["id"])
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("Value aggregation must consist of one complete probability prefix and its fresh value branch")
    profiles = {projection["id"]: instruction.make_instruction_profile(program, projection["id"], bindings),
                split["id"]: layout.make_layout_profile(program, split["id"], bindings),
                repeat["id"]: layout.make_layout_profile(program, repeat["id"], bindings)}
    if concatenate is not None:
        profiles[concatenate["id"]] = layout.make_layout_profile(program, concatenate["id"], bindings)
    batch, sequence = bindings["B"], bindings["S"]
    hidden, heads, kv_heads, dimension = (program["configuration"][name] for name in
                                        ("hidden_size", "attention_heads", "key_value_heads", "head_dimension"))
    expected_shapes = {normalized_name: [batch, sequence, hidden],
                       projection["outputs"][0]: [batch, sequence, kv_heads * dimension],
                       split["outputs"][0]: [batch, kv_heads, sequence, dimension],
                       value_name: [batch, heads, sequence, dimension],
                       probability_name: [batch, heads, sequence, sequence],
                       matmul["outputs"][0]: [batch, heads, sequence, dimension]}
    if concatenate is not None:
        expected_shapes[target] = [batch, sequence, heads * dimension]
    if any(instruction._resolved(program, name, bindings) != shape for name, shape in expected_shapes.items()):
        raise ValueError("Value projection/probability/attention-output geometry disagreement")
    if batch * heads * sequence * sequence * dimension > attention.DEFAULT_MAX_SCALAR_PRODUCTS:
        raise ValueError("Attention value aggregation exceeds the scalar-product limit")
    commitments = copy.deepcopy(prefix["parameter_commitments"])
    for name, commitment in profiles[projection["id"]]["parameter_commitments"].items():
        if name in commitments and commitments[name] != commitment:
            raise ValueError("Conflicting value-branch parameter commitment")
        commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh probability prefix, delayed value projection from its normalization, probability-times-value aggregation and optional head concatenation. No output projection, residual, full decoder or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "canonical_required_instruction_ids": canonical_ids, "required_instruction_ids": execution_ids,
            "evaluation_order": "probability_prefix_then_delayed_value_projection_split_repeat_then_av_then_optional_concat",
            "prefix_profile": prefix, "parameter_commitments": commitments,
            "normalized_name": normalized_name, "normalized_producer_id": normalized_producer["id"],
            "suffix_instructions": copy.deepcopy(suffix), "instruction_profiles": profiles,
            "output_shapes": {node["outputs"][0]: expected_shapes[node["outputs"][0]] for node in suffix},
            "attention_profile": copy.deepcopy(attention.PROFILE),
            "limits": {"max_scalar_products": attention.DEFAULT_MAX_SCALAR_PRODUCTS},
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v6 aggregation profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v6 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V6 snapshot bank must exactly cover reached parameters; probability/value inputs are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment)
                             for name, commitment in profile["parameter_commitments"].items()}
    prefix_parameters = {name: snapshots[name] for name in profile["prefix_profile"]["parameter_commitments"]}
    prefix = v5.execute_connected(program, profile["prefix_profile"], token_ids, prefix_parameters, retain_steps=retain_steps)
    rotary_prefix = prefix["prefix_execution"]["prefix_execution"]
    normalized = rotary_prefix["operation_reports"][profile["normalized_producer_id"]]["output_snapshots"][profile["normalized_name"]]
    states = {profile["prefix_profile"]["target"]: prefix["target_snapshot"], profile["normalized_name"]: normalized}
    descriptors = {"input_ids": prefix["root_token_descriptor"]}
    descriptors.update({name: descriptor for record in prefix["trace"] for name, descriptor in record["outputs"].items()})
    traces, operations, previous = list(prefix["trace"]), {}, prefix["trace_final_sha256"]
    for node in profile["suffix_instructions"]:
        inputs = {name: states[name] for name in node["inputs"]}
        if node["opcode"] == "LINEAR_BIAS":
            report = instruction.execute_candidate_instruction(program, profile["instruction_profiles"][node["id"]], inputs,
                {name: snapshots[name] for name in node["parameter_refs"]}, retain_steps=retain_steps)
        elif node["opcode"] in layout.SUPPORTED:
            report = layout.execute_layout(program, profile["instruction_profiles"][node["id"]], inputs)
        else:
            result = attention.attention_matmul_candidate("MATMUL_AV", *(inputs[name]["bits"] for name in node["inputs"]),
                                                          retain_steps=retain_steps, **profile["limits"])
            output = instruction.make_bfloat16_snapshot(result["output_bits"], profile["output_shapes"][node["outputs"][0]])
            report = instruction._seal({"candidate_result": result, "output_snapshots": {node["outputs"][0]: output}}, "execution_sha256")
        generated = report["output_snapshots"]
        output_descriptors = {name: {key: value for key, value in snapshot.items() if key != "bits"}
                              for name, snapshot in generated.items()}
        record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"],
                                   "instruction_sha256": node["instruction_sha256"], "connected_profile_sha256": profile["profile_sha256"],
                                   "prefix_execution_sha256": prefix["execution_sha256"], "previous_trace_sha256": previous,
                                   "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                                   "outputs": output_descriptors, "operation_report_sha256": report["execution_sha256"]}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        states.update(generated)
        descriptors.update(output_descriptors)
        operations[node["id"]] = report
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v6 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_value_aggregation_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "operation_reports": operations,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": traces, "trace_root_sha256": prefix["trace_root_sha256"], "trace_final_sha256": previous,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "probabilities_generated_in_this_run": True, "values_generated_in_this_run": True,
            "attention_head_output_generated_in_this_run": True, "value_branch_evaluated_after_probability_prefix": True,
            "normalization_reused_from_same_fresh_prefix": True, "prefix_trace_original_profile_binding_preserved": True,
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
