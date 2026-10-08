from __future__ import annotations

import copy
import hashlib
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import gemma_reduction_semantics as f32
from . import standard_decoder_primitives as linear
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-rms-norm-plain-sequential-f32-v1"
CANDIDATE_OPCODES = {"RMS_NORM_PLAIN"}
DEFAULT_MAX_ELEMENTS = 65536
MAX_FINITE_F32_BITS = 0x7F7FFFFF
PROFILE = {
    "profile_id": PROFILE_ID,
    "opcode": "RMS_NORM_PLAIN",
    "input_dtype": "bfloat16",
    "weight_dtype": "bfloat16",
    "epsilon_dtype": "float32",
    "output_dtype": "bfloat16",
    "square_rounding": "round_to_nearest_ties_to_even_float32",
    "reduction_order": "left_to_right_increasing_last_axis_coordinate",
    "accumulator_initial_bits": 0,
    "accumulator_rounding": "round_to_nearest_ties_to_even_float32_after_each_add",
    "mean_rule": "round_float32_accumulator_divided_by_exact_integer_width_to_float32",
    "epsilon_rule": "positive_finite_float32_bits_added_after_mean_with_float32_rounding",
    "reciprocal_sqrt_rule": "correctly_rounded_float32_rne_using_exact_squared_midpoint_comparisons",
    "normalization_rule": "float32_multiply_then_bfloat16_rne_before_weight_multiply",
    "weight_rule": "finite_bfloat16_multiply_rounded_to_bfloat16",
    "subnormal_policy": "gradual_underflow",
    "nonfinite_policy": "reject_inputs_and_any_nonfinite_rounded_intermediate_or_output",
    "scope": "Standalone finite arithmetic candidate. Sequential reduction and correctly rounded reciprocal square root are not identified as deployed backend semantics.",
}


def _source_hashes() -> dict[str, str]:
    return {
        Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in (__file__, linear.__file__, bf16.__file__, f32.__file__)
    }


def _round_reciprocal_sqrt(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("Reciprocal square root requires a positive value")
    low, high = 0, MAX_FINITE_F32_BITS
    while low < high:
        middle = (low + high + 1) // 2
        coordinate = f32.decode_finite_float32(middle)[0]
        if coordinate * coordinate * value <= 1:
            low = middle
        else:
            high = middle - 1
    if low == MAX_FINITE_F32_BITS:
        raise linear.UnsupportedCandidateArithmetic("Reciprocal square root exceeds the candidate domain")
    lower = f32.decode_finite_float32(low)[0]
    upper = f32.decode_finite_float32(low + 1)[0]
    midpoint = (lower + upper) / 2
    comparison = midpoint * midpoint * value - 1
    return low + int(comparison < 0 or (comparison == 0 and low & 1))


def reciprocal_sqrt_f32_bits(bits: int) -> int:
    value, _ = f32.decode_finite_float32(bits)
    return _round_reciprocal_sqrt(value)


def _multiply_f32(left_bits: int, right_bits: int) -> int:
    left, left_zero = f32.decode_finite_float32(left_bits)
    right, right_zero = f32.decode_finite_float32(right_bits)
    value = left * right
    negative = (left < 0 or left_zero) != (right < 0 or right_zero)
    return linear._finite_f32(f32.encode_float32_rne(value, negative_zero=value == 0 and negative))


def _cast_bfloat16(bits: int) -> int:
    value, negative_zero = f32.decode_finite_float32(bits)
    result = bf16.encode_bfloat16_rne(value, negative_zero=negative_zero)
    if result & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
        raise linear.UnsupportedCandidateArithmetic("Bfloat16 normalization overflow is outside the candidate domain")
    return result


def rms_norm_plain_candidate(input_bits: Any, weight_bits: Any, epsilon_f32_bits: int, *,
                             retain_steps: bool = False,
                             max_elements: int = DEFAULT_MAX_ELEMENTS) -> dict[str, Any]:
    if type(retain_steps) is not bool or type(max_elements) is not int or max_elements <= 0:
        raise ValueError("Invalid trace or element limit")
    inputs = linear._matrix(input_bits, "input_bits")
    weights = linear._vector(weight_bits, "weight_bits")
    rows, width = len(inputs), len(inputs[0])
    if len(weights) != width:
        raise ValueError("Expected input [M,K] and weights [K]")
    if rows * width > max_elements:
        raise ValueError("Requested geometry exceeds the element limit")
    epsilon, _ = f32.decode_finite_float32(epsilon_f32_bits)
    if epsilon <= 0:
        raise ValueError("Epsilon must be a positive finite float32 value")
    sources = _source_hashes()
    outputs, steps = [], []
    for row_index, row in enumerate(inputs):
        accumulator = 0
        squares, accumulators = [], []
        for bits in row:
            square = linear._product(bits, bits)
            accumulator = linear._add(accumulator, square)
            if retain_steps:
                squares.append(square)
                accumulators.append(accumulator)
        mean = linear._finite_f32(f32.encode_float32_rne(f32.decode_finite_float32(accumulator)[0] / width))
        denominator = linear._add(mean, epsilon_f32_bits)
        inverse = reciprocal_sqrt_f32_bits(denominator)
        normalized = [_multiply_f32(bits << 16, inverse) for bits in row]
        cast_values = [_cast_bfloat16(bits) for bits in normalized]
        output = [bf16.bfloat16_multiply_bits(bits, weight) for bits, weight in zip(cast_values, weights)]
        if any(bits & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK for bits in output):
            raise linear.UnsupportedCandidateArithmetic("Bfloat16 weight multiplication overflow is outside the candidate domain")
        outputs.append(output)
        if retain_steps:
            steps.append({"row": row_index, "square_f32_bits": squares,
                          "accumulator_f32_bits": accumulators, "mean_f32_bits": mean,
                          "denominator_f32_bits": denominator, "reciprocal_sqrt_f32_bits": inverse,
                          "normalized_f32_bits": normalized, "normalized_bfloat16_bits": cast_values,
                          "output_bfloat16_bits": output})
    if sources != _source_hashes():
        raise ValueError("Candidate arithmetic source changed during execution")
    body = {
        "schema_version": 1,
        "status": "candidate_executed_uncompared",
        "profile": copy.deepcopy(PROFILE),
        "source_sha256": sources,
        "input_sha256": hashlib.sha256(canonical_json({"inputs": inputs, "weights": weights,
                                                     "epsilon_f32_bits": epsilon_f32_bits}).encode()).hexdigest(),
        "geometry": {"rows": rows, "input_width": width},
        "output_bits": outputs,
        "trace_retained": retain_steps,
        "steps": steps,
        "framework_arithmetic_fallback_used": False,
        "native_comparison_performed": False,
        "primitive_semantics_qualified": False,
        "full_model_qualified": False,
        "deployed_backend_correspondence_established": False,
        "global_exactness_activation_allowed": False,
    }
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def verify_rms_norm_plain_candidate(input_bits: Any, weight_bits: Any, epsilon_f32_bits: int,
                                    result: Any, *, max_elements: int = DEFAULT_MAX_ELEMENTS) -> dict[str, bool]:
    if not isinstance(result, dict):
        return {"valid": False}
    try:
        expected = rms_norm_plain_candidate(input_bits, weight_bits, epsilon_f32_bits,
                                             retain_steps=result.get("trace_retained"),
                                             max_elements=max_elements)
        return {"valid": result == expected, "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, OSError):
        return {"valid": False}
