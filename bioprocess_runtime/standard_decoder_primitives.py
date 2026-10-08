from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import gemma_reduction_semantics as f32
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-linear-bias-sequential-f32-v1"
CANDIDATE_OPCODES = {"LINEAR_BIAS"}
DEFAULT_MAX_SCALAR_PRODUCTS = 65536
PROFILE = {
    "profile_id": PROFILE_ID,
    "opcode": "LINEAR_BIAS",
    "input_dtype": "bfloat16",
    "weight_dtype": "bfloat16",
    "bias_dtype": "bfloat16",
    "output_dtype": "bfloat16",
    "accumulator_dtype": "float32",
    "product_rounding": "round_to_nearest_ties_to_even_float32",
    "reduction_order": "left_to_right_increasing_input_coordinate",
    "accumulator_initial_bits": 0,
    "accumulator_rounding": "round_to_nearest_ties_to_even_float32_after_each_add",
    "bias_placement": "float32_add_after_reduction_before_bfloat16_output_cast",
    "output_rounding": "round_to_nearest_ties_to_even_bfloat16",
    "subnormal_policy": "gradual_underflow",
    "nonfinite_policy": "reject_inputs_and_any_nonfinite_rounded_intermediate_or_output",
    "scope": "Explicit arithmetic candidate on finite bfloat16 matrices. This order is not identified as a deployed GEMM kernel, a complete decoder, or hardware semantics.",
}


class UnsupportedCandidateArithmetic(ValueError):
    pass


def _source_hashes() -> dict[str, str]:
    return {
        Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in (__file__, bf16.__file__, f32.__file__)
    }


def _vector(values: Any, label: str) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{label} must be a nonempty vector of finite bfloat16 bits")
    result = tuple(values)
    for bits in result:
        bf16.decode_finite_bfloat16(bits)
    return result


def _matrix(values: Any, label: str) -> tuple[tuple[int, ...], ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{label} must be a nonempty matrix")
    rows = tuple(_vector(row, label) for row in values)
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"{label} must be rectangular")
    return rows


def _finite_f32(bits: int) -> int:
    if bits & f32.FLOAT32_EXPONENT_MASK == f32.FLOAT32_EXPONENT_MASK:
        raise UnsupportedCandidateArithmetic("Float32 overflow is outside the candidate domain")
    return bits


def _product(left_bits: int, right_bits: int) -> int:
    left, left_zero = bf16.decode_finite_bfloat16(left_bits)
    right, right_zero = bf16.decode_finite_bfloat16(right_bits)
    value = left * right
    negative = (left < 0 or left_zero) != (right < 0 or right_zero)
    return _finite_f32(f32.encode_float32_rne(value, negative_zero=value == 0 and negative))


def _add(left_bits: int, right_bits: int) -> int:
    left, left_zero = f32.decode_finite_float32(left_bits)
    right, right_zero = f32.decode_finite_float32(right_bits)
    value = left + right
    return _finite_f32(f32.encode_float32_rne(value, negative_zero=value == 0 and left_zero and right_zero))


def linear_bias_candidate(input_bits: Any, weight_bits: Any, bias_bits: Any, *,
                          retain_steps: bool = False,
                          max_scalar_products: int = DEFAULT_MAX_SCALAR_PRODUCTS) -> dict[str, Any]:
    if type(retain_steps) is not bool or type(max_scalar_products) is not int or max_scalar_products <= 0:
        raise ValueError("Invalid trace or scalar-product limit")
    inputs = _matrix(input_bits, "input_bits")
    weights = _matrix(weight_bits, "weight_bits")
    biases = _vector(bias_bits, "bias_bits")
    rows, outputs, width = len(inputs), len(weights), len(inputs[0])
    if len(weights[0]) != width or len(biases) != outputs:
        raise ValueError("Expected input [M,K], weights [N,K], and bias [N]")
    if rows * outputs * width > max_scalar_products:
        raise ValueError("Requested geometry exceeds the scalar-product limit")
    source_hashes = _source_hashes()
    output_bits = []
    traces = []
    for row_index, row in enumerate(inputs):
        output_row = []
        for output_index, (weight, bias) in enumerate(zip(weights, biases)):
            accumulator = 0
            products = []
            accumulators = []
            for left, right in zip(row, weight):
                product = _product(left, right)
                accumulator = _add(accumulator, product)
                if retain_steps:
                    products.append(product)
                    accumulators.append(accumulator)
            biased = _add(accumulator, bias << 16)
            value, negative_zero = f32.decode_finite_float32(biased)
            result = bf16.encode_bfloat16_rne(value, negative_zero=negative_zero)
            if result & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
                raise UnsupportedCandidateArithmetic("Bfloat16 output overflow is outside the candidate domain")
            output_row.append(result)
            if retain_steps:
                traces.append({"row": row_index, "output_coordinate": output_index,
                               "product_f32_bits": products,
                               "accumulator_f32_bits": accumulators,
                               "biased_f32_bits": biased, "output_bfloat16_bits": result})
        output_bits.append(output_row)
    if source_hashes != _source_hashes():
        raise ValueError("Candidate arithmetic source changed during execution")
    body = {
        "schema_version": 1,
        "status": "candidate_executed_uncompared",
        "profile": copy.deepcopy(PROFILE),
        "source_sha256": source_hashes,
        "input_sha256": hashlib.sha256(canonical_json({"inputs": inputs, "weights": weights, "biases": biases}).encode("utf-8")).hexdigest(),
        "geometry": {"rows": rows, "outputs": outputs, "input_width": width},
        "output_bits": output_bits,
        "trace_retained": retain_steps,
        "steps": traces,
        "framework_arithmetic_fallback_used": False,
        "native_comparison_performed": False,
        "primitive_semantics_qualified": False,
        "full_model_qualified": False,
        "deployed_backend_correspondence_established": False,
        "global_exactness_activation_allowed": False,
    }
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()}


def verify_linear_bias_candidate(input_bits: Any, weight_bits: Any, bias_bits: Any,
                                 result: Any, *,
                                 max_scalar_products: int = DEFAULT_MAX_SCALAR_PRODUCTS) -> dict[str, bool]:
    if not isinstance(result, dict):
        return {"valid": False}
    try:
        expected = linear_bias_candidate(input_bits, weight_bits, bias_bits,
                                         retain_steps=result.get("trace_retained"),
                                         max_scalar_products=max_scalar_products)
        return {"valid": result == expected, "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, OSError):
        return {"valid": False}
