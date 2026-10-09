from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import standard_decoder_attention as attention
from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_execution as instruction
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-qk-scores-v4"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v4 source changed after import")
    return {**v3._sources(), **attention._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (TypeError, ValueError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Connected v4 execution requires intact verified IR")
    if not isinstance(target, str) or target not in program["tensors"] or target == "input_ids":
        raise ValueError("Target must name a produced IR state")
    nodes = [node for node in program["instructions"] if target in node["outputs"]]
    if len(nodes) != 1 or nodes[0]["opcode"] != "MATMUL_QK":
        raise ValueError("The v4 score profile requires a terminal MATMUL_QK target")
    node = nodes[0]
    if node["outputs"] != [target] or len(node["inputs"]) != 2 or node["parameter_refs"] or node["attributes"] != {}:
        raise ValueError("Unsupported QK score instruction contract")
    query_name, key_name = node["inputs"]
    prefix = v3.make_connected_profile(program, key_name, bindings)
    producers = {output: item for item in program["instructions"] for output in item["outputs"]}
    query_producer, key_producer = producers[query_name], producers[key_name]
    if query_producer["opcode"] != "ROTARY_APPLY_PAIR" or key_producer["opcode"] != "REPEAT_KV" or len(key_producer["inputs"]) != 1 or producers[key_producer["inputs"][0]]["id"] != query_producer["id"] or query_producer["outputs"][0] != query_name or query_producer["outputs"][1] != key_producer["inputs"][0]:
        raise ValueError("QK score inputs must be paired fresh rotated query and repeated key states")
    needed, required = {target}, []
    for item in reversed(program["instructions"]):
        if needed.intersection(item["outputs"]):
            required.append(item["id"])
            needed.difference_update(item["outputs"])
            needed.update(item["inputs"])
    required.reverse()
    if needed != {"input_ids"} or required != prefix["required_instruction_ids"] + [node["id"]] or query_producer["id"] not in prefix["required_instruction_ids"]:
        raise ValueError("Score cone must consist of one complete v3 prefix plus the terminal QK instruction")
    query_shape = instruction._resolved(program, query_name, bindings)
    key_shape = instruction._resolved(program, key_name, bindings)
    output_shape = instruction._resolved(program, target, bindings)
    batch, sequence = bindings["B"], bindings["S"]
    heads, dimension = program["configuration"]["attention_heads"], program["configuration"]["head_dimension"]
    if query_shape != [batch, heads, sequence, dimension] or key_shape != query_shape or output_shape != [batch, heads, sequence, sequence]:
        raise ValueError("QK query/key/output shapes disagree with the connected score geometry")
    if batch * heads * sequence * sequence * dimension > attention.DEFAULT_MAX_SCALAR_PRODUCTS:
        raise ValueError("QK score geometry exceeds the scalar-product limit")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh v3 rotary prefix followed by unscaled candidate QK scores. No scaling, mask, softmax, attention output, or deployed backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "required_instruction_ids": required, "prefix_profile": prefix,
            "parameter_commitments": copy.deepcopy(prefix["parameter_commitments"]),
            "terminal_instruction_id": node["id"], "terminal_instruction_sha256": node["instruction_sha256"],
            "query_producer_id": query_producer["id"], "query_name": query_name, "key_name": key_name,
            "input_shapes": {query_name: query_shape, key_name: key_shape}, "output_shape": output_shape,
            "candidate_profile": copy.deepcopy(attention.PROFILE),
            "limits": {"max_scalar_products": attention.DEFAULT_MAX_SCALAR_PRODUCTS},
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any,
                      parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v4 score profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v4 profile failed source/program/target binding")
    prefix = v3.execute_connected(program, profile["prefix_profile"], token_ids,
                                  parameter_snapshots, retain_steps=retain_steps)
    query = prefix["operation_reports"][profile["query_producer_id"]]["output_snapshots"][profile["query_name"]]
    key = prefix["target_snapshot"]
    result = attention.attention_matmul_candidate("MATMUL_QK", query["bits"], key["bits"],
                                                  retain_steps=retain_steps, **profile["limits"])
    output = instruction.make_bfloat16_snapshot(result["output_bits"], profile["output_shape"])
    descriptors = {name: descriptor for record in prefix["trace"] for name, descriptor in record["outputs"].items()}
    record = instruction._seal({"instruction_id": profile["terminal_instruction_id"], "opcode": "MATMUL_QK",
                               "instruction_sha256": profile["terminal_instruction_sha256"],
                               "connected_profile_sha256": profile["profile_sha256"],
                               "prefix_execution_sha256": prefix["execution_sha256"],
                               "previous_trace_sha256": prefix["trace_final_sha256"],
                               "inputs": {name: descriptors[name] for name in (profile["query_name"], profile["key_name"])},
                               "parameters": {}, "outputs": {profile["target"]: {key: value for key, value in output.items() if key != "bits"}},
                               "candidate_result_sha256": result["result_sha256"]}, "trace_sha256")
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v4 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_qk_scores_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "candidate_result": result,
            "root_token_descriptor": prefix["root_token_descriptor"],
            "parameter_descriptors": prefix["parameter_descriptors"],
            "trace": prefix["trace"] + [record], "trace_root_sha256": prefix["trace_root_sha256"],
            "trace_final_sha256": record["trace_sha256"], "target_snapshot": output,
            "trace_retained": retain_steps, "execution_strategy": "one_fresh_v3_prefix_then_terminal_qk",
            "prefix_trace_original_profile_binding_preserved": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "rotary_tables_generated_in_this_run": prefix["rotary_tables_generated_in_this_run"],
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_attention_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any,
                     parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots,
                                     retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
