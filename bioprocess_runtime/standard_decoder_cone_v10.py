from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v9 as v9
from . import standard_decoder_execution as instruction
from . import standard_decoder_linear as linear
from . import standard_decoder_product as product
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-mlp-gated-product-v10"
TARGETS = {"layer.0.mlp.gate", "layer.0.mlp.up", "layer.0.mlp.activated_gate", "layer.0.mlp.product"}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v10 source changed after import")
    return {**v9._sources(), **product._sources(), Path(__file__).name: digest}


def _projection(program, producers, branch, bindings, shape):
    name = f"layer.0.mlp.{branch}"
    node = producers[name]
    if node["opcode"] not in {"LINEAR", "LINEAR_BIAS"} or node["inputs"] != ["layer.0.mlp.normalized"] or node["outputs"] != [name] or type(node["layer"]) is not int or node["layer"] != 0:
        raise ValueError("MLP projection must consume first-layer fresh normalization")
    refs = [f"model.layers.0.mlp.{branch}_proj.weight"]
    if node["opcode"] == "LINEAR_BIAS":
        refs.append(f"model.layers.0.mlp.{branch}_proj.bias")
    if node["parameter_refs"] != refs or instruction._resolved(program, name, bindings) != shape:
        raise ValueError("MLP projection role or B/S/intermediate geometry mismatch")
    profile = (linear.make_linear_profile(program, node["id"], bindings) if node["opcode"] == "LINEAR"
               else instruction.make_instruction_profile(program, node["id"], bindings))
    return node, profile


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in TARGETS or target not in program["tensors"]:
        raise ValueError("Connected v10 requires intact IR and a supported first-layer MLP target")
    prefix = v9.make_connected_profile(program, "layer.0.mlp.normalized", bindings)
    shape = [bindings["B"], bindings["S"], program["configuration"]["intermediate_size"]]
    if math.prod(instruction._shape(shape)) > product.MAX_ELEMENTS:
        raise ValueError("MLP output geometry exceeds the element limit")
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    suffix, profiles = [], {}
    branches = ("up",) if target == "layer.0.mlp.up" else (("gate", "up") if target == "layer.0.mlp.product" else ("gate",))
    for branch in branches:
        node, profile = _projection(program, producers, branch, bindings, shape)
        suffix.append(node)
        profiles[node["id"]] = profile
    if target in {"layer.0.mlp.activated_gate", "layer.0.mlp.product"}:
        node = producers["layer.0.mlp.activated_gate"]
        if node["opcode"] != "SILU" or node["inputs"] != ["layer.0.mlp.gate"] or node["outputs"] != ["layer.0.mlp.activated_gate"] or type(node["layer"]) is not int or node["layer"] != 0 or instruction._resolved(program, node["outputs"][0], bindings) != shape:
            raise ValueError("MLP activation must be SILU of its freshly projected gate")
        profiles[node["id"]] = instruction.make_instruction_profile(program, node["id"], bindings)
        suffix.append(node)
    if target == "layer.0.mlp.product":
        node = producers[target]
        if node["opcode"] != "MUL" or node["inputs"] != ["layer.0.mlp.activated_gate", "layer.0.mlp.up"] or node["outputs"] != [target] or node["parameter_refs"] or node["attributes"] != {"output_dtype": "torch.bfloat16"} or type(node["layer"]) is not int or node["layer"] != 0 or instruction._resolved(program, target, bindings) != shape:
            raise ValueError("MLP product must multiply the fresh activated gate and up projection")
        suffix.append(node)
    execution_ids = prefix["required_instruction_ids"] + [node["id"] for node in suffix]
    needed, canonical_ids = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            canonical_ids.append(node["id"])
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(execution_ids)) != len(execution_ids) or set(canonical_ids) != set(execution_ids):
        raise ValueError("MLP cone must contain exactly one normalization prefix and its selected suffix")
    available = {name for node in program["instructions"] if node["id"] in prefix["required_instruction_ids"] for name in node["outputs"]}
    for node in suffix:
        if any(name not in available for name in node["inputs"]) or available.intersection(node["outputs"]):
            raise ValueError("MLP execution order has missing dependencies or duplicate writes")
        available.update(node["outputs"])
    commitments = copy.deepcopy(prefix["parameter_commitments"])
    for profile in profiles.values():
        for name, commitment in profile["parameter_commitments"].items():
            if name in commitments and commitments[name] != commitment:
                raise ValueError("Conflicting MLP parameter commitment")
            commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh first-layer normalization prefix with selected gate/up projections, bounded SILU and optional BF16 gated product. No down projection, full MLP/decoder or deployed-backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "canonical_required_instruction_ids": canonical_ids, "required_instruction_ids": execution_ids,
            "evaluation_order": "one_fresh_v9_prefix_then_selected_gate_up_silu_product_suffix",
            "prefix_profile": prefix, "suffix_instructions": copy.deepcopy(suffix), "instruction_profiles": profiles,
            "parameter_commitments": commitments, "output_shape": shape, "product_profile": copy.deepcopy(product.PROFILE),
            "source_sha256": _sources(), "primitive_semantics_qualified": False, "full_mlp_qualified": False,
            "full_attention_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v10 MLP profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v10 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V10 snapshot bank must exactly cover reached parameters; cached MLP activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix_parameters = {name: snapshots[name] for name in profile["prefix_profile"]["parameter_commitments"]}
    prefix = v9.execute_connected(program, profile["prefix_profile"], token_ids, prefix_parameters, retain_steps=retain_steps)
    states = {profile["prefix_profile"]["target"]: prefix["target_snapshot"]}
    descriptors = {name: descriptor for record in prefix["trace"] for name, descriptor in record["outputs"].items()}
    traces, operations, previous = list(prefix["trace"]), {}, prefix["trace_final_sha256"]
    for node in profile["suffix_instructions"]:
        inputs = {name: states[name] for name in node["inputs"]}
        parameters = {name: snapshots[name] for name in node["parameter_refs"]}
        if node["opcode"] == "LINEAR":
            report = linear.execute_linear_instruction(program, profile["instruction_profiles"][node["id"]], inputs, parameters, retain_steps=retain_steps)
        elif node["opcode"] in {"LINEAR_BIAS", "SILU"}:
            report = instruction.execute_candidate_instruction(program, profile["instruction_profiles"][node["id"]], inputs, parameters, retain_steps=retain_steps)
        else:
            result = product.multiply_candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
            output = instruction.make_bfloat16_snapshot(result["output_bits"], profile["output_shape"])
            report = instruction._seal({"candidate_result": result, "output_snapshots": {node["outputs"][0]: output}}, "execution_sha256")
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
        raise ValueError("Connected v10 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_mlp_suffix_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "operation_reports": operations,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": traces, "trace_root_sha256": prefix["trace_root_sha256"], "trace_final_sha256": previous,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "gate_projection_generated_in_this_run": "layer.0.mlp.gate" in states,
            "up_projection_generated_in_this_run": "layer.0.mlp.up" in states,
            "gate_activation_generated_in_this_run": "layer.0.mlp.activated_gate" in states,
            "gated_product_generated_in_this_run": "layer.0.mlp.product" in states,
            "normalization_reused_from_same_fresh_prefix": True, "each_reached_instruction_executed_once": True,
            "prefix_trace_original_profile_binding_preserved": True, "token_rooted_candidate_execution": True,
            "all_target_dependencies_executed": True, "rotary_tables_generated_in_this_run": prefix["rotary_tables_generated_in_this_run"],
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_mlp_qualified": False, "full_attention_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return {"valid": False, "global_exactness_activation_allowed": False}
