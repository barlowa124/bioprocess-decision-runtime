from __future__ import annotations

import copy
import hashlib
import math
import re
from pathlib import Path
from typing import Any

from . import standard_decoder_attention as attention
from . import standard_decoder_execution as instruction
from . import standard_decoder_primitives as biased
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-linear-sequential-f32-v1"
CANDIDATE_OPCODES = {"LINEAR"}
DEFAULT_MAX_SCALAR_PRODUCTS = attention.DEFAULT_MAX_SCALAR_PRODUCTS
PROFILE = {
    "profile_id": PROFILE_ID, "opcode": "LINEAR", "input_dtype": "bfloat16", "weight_dtype": "bfloat16",
    "output_dtype": "bfloat16", "shape_rule": "input[M,K]_weight[N,K]_output[M,N]",
    "reduction_profile_id": attention.PROFILE_ID,
    "product_rounding": "float32_round_to_nearest_ties_to_even",
    "accumulator_initial_bits": 0, "reduction_order": "left_to_right_increasing_input_coordinate",
    "accumulator_rounding": "float32_round_to_nearest_ties_to_even_after_each_add",
    "output_rounding": "bfloat16_round_to_nearest_ties_to_even_after_reduction",
    "bias_rule": "no_bias_operand_or_bias_addition",
    "scope": "Standalone finite unbiased linear projection using the shared singleton-batch/head row reduction. No native GEMM or unrestricted primitive qualification.",
}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Unbiased linear source changed after import")
    return {**instruction._sources(), **attention._sources(), Path(__file__).name: digest}


def linear_candidate(input_bits: Any, weight_bits: Any, *, retain_steps: bool = False,
                     max_scalar_products: int = DEFAULT_MAX_SCALAR_PRODUCTS) -> dict[str, Any]:
    inputs = [list(row) for row in biased._matrix(input_bits, "input_bits")]
    weights = [list(row) for row in biased._matrix(weight_bits, "weight_bits")]
    sources = _sources()
    reduction = attention.attention_matmul_candidate("MATMUL_QK", [[inputs]], [[weights]],
        retain_steps=retain_steps, max_scalar_products=max_scalar_products)
    if sources != _sources():
        raise ValueError("Unbiased linear source changed during execution")
    body = {"schema_version": 1, "status": "candidate_executed_uncompared", "operation": "LINEAR",
            "profile": copy.deepcopy(PROFILE), "source_sha256": sources,
            "input_sha256": hashlib.sha256(canonical_json({"inputs": inputs, "weights": weights}).encode()).hexdigest(),
            "geometry": {"rows": len(inputs), "outputs": len(weights), "input_width": len(inputs[0])},
            "output_bits": reduction["output_bits"][0][0], "trace_retained": retain_steps,
            "steps": reduction["steps"], "reduction_result_sha256": reduction["result_sha256"],
            "execution_limits": {"max_scalar_products": max_scalar_products},
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "result_sha256")


def make_linear_profile(program: Any, instruction_id: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Unbiased linear execution requires intact verified IR")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Expected positive integer B and S bindings")
    nodes = [node for node in program["instructions"] if node["id"] == instruction_id]
    if len(nodes) != 1:
        raise ValueError("Unknown unbiased linear instruction")
    node = nodes[0]
    if node["opcode"] != "LINEAR" or len(node["inputs"]) != 1 or len(node["outputs"]) != 1 or len(node["parameter_refs"]) != 1 or node["attributes"] != {} or program["configuration"]["dtype"] != "torch.bfloat16":
        raise ValueError("Unsupported unbiased linear instruction contract")
    input_shape = instruction._resolved(program, node["inputs"][0], bindings)
    output_shape = instruction._resolved(program, node["outputs"][0], bindings)
    if input_shape[:-1] != output_shape[:-1]:
        raise ValueError("Unbiased linear leading dimensions must match")
    weight_shape = [output_shape[-1], input_shape[-1]]
    name = node["parameter_refs"][0]
    commitment = program["parameter_commitments"][name]
    if set(commitment) != {"shape", "dtype", "numel", "sha256"} or commitment["shape"] != weight_shape or commitment["dtype"] != "torch.bfloat16" or type(commitment["numel"]) is not int or commitment["numel"] != math.prod(weight_shape) or not isinstance(commitment["sha256"], str) or re.fullmatch("[0-9a-f]{64}", commitment["sha256"]) is None:
        raise ValueError("Unbiased linear parameter commitment disagrees with its instruction geometry")
    instruction._shape(commitment["shape"])
    if math.prod(input_shape) * output_shape[-1] > DEFAULT_MAX_SCALAR_PRODUCTS:
        raise ValueError("Unbiased linear geometry exceeds the scalar-product limit")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "program_sha256": program["program_sha256"], "instruction_id": node["id"], "instruction_sha256": node["instruction_sha256"],
            "bindings": copy.deepcopy(bindings), "input_shapes": {node["inputs"][0]: input_shape},
            "output_shapes": {node["outputs"][0]: output_shape}, "parameter_commitments": {name: copy.deepcopy(commitment)},
            "candidate_profile": copy.deepcopy(PROFILE), "limits": {"max_scalar_products": DEFAULT_MAX_SCALAR_PRODUCTS},
            "source_sha256": _sources(), "primitive_semantics_qualified": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_linear_instruction(program: Any, profile: Any, input_snapshots: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict):
        raise ValueError("Invalid unbiased linear profile")
    profile = copy.deepcopy(profile)
    expected = make_linear_profile(program, profile.get("instruction_id"), profile.get("bindings"))
    if canonical_json(expected) != canonical_json(profile):
        raise ValueError("Unbiased linear profile binding mismatch")
    if not isinstance(input_snapshots, dict) or set(input_snapshots) != set(profile["input_shapes"]) or not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Unbiased linear snapshot coverage mismatch")
    input_name, input_shape = next(iter(profile["input_shapes"].items()))
    flat, input_descriptor = instruction._snapshot(input_snapshots[input_name], input_shape)
    width = input_shape[-1]
    rows = [flat[index:index + width] for index in range(0, len(flat), width)]
    weight_name, commitment = next(iter(profile["parameter_commitments"].items()))
    weights, weight_descriptor = instruction._snapshot(parameter_snapshots[weight_name], commitment["shape"])
    if weight_descriptor["sha256"] != commitment["sha256"]:
        raise ValueError("Unbiased projection bytes differ from the frozen IR")
    result = linear_candidate(rows, instruction._reshape(weights, commitment["shape"]), retain_steps=retain_steps, **profile["limits"])
    output_name, output_shape = next(iter(profile["output_shapes"].items()))
    output = instruction.make_bfloat16_snapshot(instruction._reshape([bits for row in result["output_bits"] for bits in row], output_shape), output_shape)
    if profile["source_sha256"] != _sources():
        raise ValueError("Unbiased linear source changed during instruction execution")
    body = {"profile": profile, "candidate_result": result, "input_descriptors": {input_name: input_descriptor},
            "parameter_descriptors": {weight_name: weight_descriptor}, "output_snapshots": {output_name: output},
            "primitive_semantics_qualified": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_linear_candidate(input_bits: Any, weight_bits: Any, report: Any, *, max_scalar_products: int = DEFAULT_MAX_SCALAR_PRODUCTS) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = linear_candidate(input_bits, weight_bits, retain_steps=report.get("trace_retained"), max_scalar_products=max_scalar_products)
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
