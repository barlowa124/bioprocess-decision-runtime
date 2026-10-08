from __future__ import annotations

import copy
import hashlib
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import gemma_reduction_semantics as f32
from . import serialization
from . import standard_decoder_primitives as linear
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-bounded-rotary-v1"
CANDIDATE_OPCODES = {"ROTARY_TABLE", "ROTARY_APPLY_PAIR"}
MAX_ABSOLUTE_ANGLE = 32
MAX_POSITION_INDEX = 65535
MAX_SERIES_TERMS = 192
MAX_TABLE_ELEMENTS = 65536
MAX_ROTATION_ELEMENTS = 65536
F32_ONE = 0x3F800000
PROFILE = {
    "profile_id": PROFILE_ID,
    "table": {
        "frequency_dtype": "float32",
        "position_domain": {"minimum": 0, "maximum": MAX_POSITION_INDEX},
        "angle_domain": {"minimum": -MAX_ABSOLUTE_ANGLE, "maximum": MAX_ABSOLUTE_ANGLE},
        "position_rule": "float32_rne_cast_then_float32_rne_division_by_positive_position_scale",
        "angle_rule": "float32_rne_product_of_scaled_position_and_nonnegative_finite_frequency",
        "trigonometric_rule": "float32_rne_only_when_exact_alternating_taylor_interval_endpoints_round_identically",
        "attention_scaling": "one_only",
        "output_rule": "bfloat16_rne_cast_then_duplicate_frequency_half",
        "position_batch_rule": "singleton_or_matching_batch",
    },
    "application": {
        "operand_dtype": "bfloat16",
        "rotation_rule": "concatenate_negated_second_half_and_first_half",
        "product_rule": "two_separate_bfloat16_rne_products",
        "sum_rule": "bfloat16_rne_add_of_rounded_products_without_fusion",
        "table_batch_rule": "singleton_or_matching_query_key_batch",
        "table_generation_verified": False,
    },
    "limits": {"max_series_terms": MAX_SERIES_TERMS, "max_table_elements": MAX_TABLE_ELEMENTS,
               "max_rotation_elements": MAX_ROTATION_ELEMENTS},
    "subnormal_policy": "gradual_underflow",
    "nonfinite_policy": "reject_inputs_and_any_nonfinite_rounded_intermediate_or_output",
    "scope": "Standalone bounded rotary arithmetic candidates, not identified native transcendental or fused-kernel semantics. Connected decoder execution is not established.",
}
_SOURCE_FILES = (__file__, bf16.__file__, f32.__file__, linear.__file__, serialization.__file__)
_IMPORTED_SOURCES = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in _SOURCE_FILES}


def _sources() -> dict[str, str]:
    actual = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in _SOURCE_FILES}
    if actual != _IMPORTED_SOURCES:
        raise ValueError("Rotary candidate source changed after import")
    return actual


def _record_fraction(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def _series(value: Fraction, sine: bool, max_terms: int) -> dict[str, Any]:
    term = total = value if sine else Fraction(1)
    square = value * value
    for degree in range(max_terms):
        first = 2 * degree + (2 if sine else 1)
        denominator = first * (first + 1)
        next_term = -term * square / denominator
        if square <= denominator:
            lower, upper = sorted((total, total + next_term))
            lower_bits = f32.encode_float32_rne(lower)
            if lower_bits == f32.encode_float32_rne(upper):
                return {"f32_bits": lower_bits, "terms": degree + 1,
                        "lower": _record_fraction(lower), "upper": _record_fraction(upper)}
        total += next_term
        term = next_term
    raise linear.UnsupportedCandidateArithmetic("Trigonometric rounding is unresolved within the series-term limit")


def sincos_f32_candidate(angle_f32_bits: int, *, max_terms: int = MAX_SERIES_TERMS) -> dict[str, Any]:
    if type(max_terms) is not int or not 1 <= max_terms <= MAX_SERIES_TERMS:
        raise ValueError("Invalid trigonometric series-term limit")
    angle, negative_zero = f32.decode_finite_float32(angle_f32_bits)
    if abs(angle) > MAX_ABSOLUTE_ANGLE:
        raise linear.UnsupportedCandidateArithmetic("Angle is outside the bounded rotary profile")
    if angle == 0:
        sine = {"f32_bits": f32.FLOAT32_SIGN_MASK if negative_zero else 0, "terms": 0,
                "lower": _record_fraction(Fraction(0)), "upper": _record_fraction(Fraction(0))}
        cosine = {"f32_bits": F32_ONE, "terms": 0,
                  "lower": _record_fraction(Fraction(1)), "upper": _record_fraction(Fraction(1))}
    else:
        sine, cosine = _series(angle, True, max_terms), _series(angle, False, max_terms)
    return {"sine_f32_bits": sine["f32_bits"], "cosine_f32_bits": cosine["f32_bits"],
            "rounding_intervals": {"sine": sine, "cosine": cosine}}


def _multiply_f32(left_bits: int, right_bits: int) -> int:
    left, left_zero = f32.decode_finite_float32(left_bits)
    right, right_zero = f32.decode_finite_float32(right_bits)
    value = left * right
    negative = (left < 0 or left_zero) != (right < 0 or right_zero)
    return linear._finite_f32(f32.encode_float32_rne(value, negative_zero=value == 0 and negative))


def _cast_bf16(bits: int) -> int:
    value, negative_zero = f32.decode_finite_float32(bits)
    output = bf16.encode_bfloat16_rne(value, negative_zero=negative_zero)
    if output & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
        raise linear.UnsupportedCandidateArithmetic("BF16 overflow is outside rotary candidate semantics")
    return output


def _result(operation: str, inputs: Any, values: dict[str, Any], steps: list,
            retain_steps: bool) -> dict[str, Any]:
    body = {"schema_version": 1, "status": "candidate_executed_uncompared", "operation": operation,
            "profile": copy.deepcopy(PROFILE), "source_sha256": _sources(),
            "input_sha256": hashlib.sha256(canonical_json(inputs).encode()).hexdigest(),
            **values, "trace_retained": retain_steps, "steps": steps,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def rotary_table_candidate(position_ids: Any, inverse_frequency_f32_bits: Any, *, batch_size: int = 1,
                           position_scale_f32_bits: int = F32_ONE, attention_scale_f32_bits: int = F32_ONE,
                           retain_steps: bool = False, max_terms: int = MAX_SERIES_TERMS) -> dict[str, Any]:
    if type(batch_size) is not int or batch_size <= 0 or type(retain_steps) is not bool or type(max_terms) is not int or not 1 <= max_terms <= MAX_SERIES_TERMS:
        raise ValueError("Invalid batch, trace, or series limit")
    positions, frequencies = copy.deepcopy((position_ids, inverse_frequency_f32_bits))
    if not isinstance(positions, list) or len(positions) not in {1, batch_size} or not all(isinstance(row, list) and row for row in positions):
        raise ValueError("Positions require a nonempty singleton or matching-batch matrix")
    sequence = len(positions[0])
    if any(len(row) != sequence or any(type(position) is not int or not 0 <= position <= MAX_POSITION_INDEX for position in row) for row in positions):
        raise ValueError("Position index domain or rectangular shape mismatch")
    if not isinstance(frequencies, list) or not frequencies:
        raise ValueError("Inverse frequencies require a nonempty FP32-bit vector")
    for bits in frequencies:
        if f32.decode_finite_float32(bits)[0] < 0:
            raise ValueError("Inverse frequencies must be nonnegative finite FP32 values")
    if batch_size * sequence * len(frequencies) * 2 > MAX_TABLE_ELEMENTS:
        raise ValueError("Rotary table geometry exceeds the element limit")
    scale, _ = f32.decode_finite_float32(position_scale_f32_bits)
    if scale <= 0 or type(attention_scale_f32_bits) is not int or attention_scale_f32_bits != F32_ONE:
        raise ValueError("Positive finite position scaling and unit attention scaling are required")
    sources, cosine, sine, steps = _sources(), [], [], []
    for batch in range(batch_size):
        cosine_rows, sine_rows = [], []
        for index, position in enumerate(positions[0 if len(positions) == 1 else batch]):
            position_bits = f32.encode_float32_rne(Fraction(position))
            scaled = linear._finite_f32(f32.encode_float32_rne(f32.decode_finite_float32(position_bits)[0] / scale))
            cos_half, sin_half = [], []
            for coordinate, frequency in enumerate(frequencies):
                angle = _multiply_f32(scaled, frequency)
                trig = sincos_f32_candidate(angle, max_terms=max_terms)
                cos_bits, sin_bits = _cast_bf16(trig["cosine_f32_bits"]), _cast_bf16(trig["sine_f32_bits"])
                cos_half.append(cos_bits)
                sin_half.append(sin_bits)
                if retain_steps:
                    steps.append({"batch": batch, "position_coordinate": index, "frequency_coordinate": coordinate,
                                  "position_f32_bits": position_bits, "scaled_position_f32_bits": scaled,
                                  "inverse_frequency_f32_bits": frequency, "angle_f32_bits": angle,
                                  "trigonometric_rounding": trig, "cosine_bfloat16_bits": cos_bits, "sine_bfloat16_bits": sin_bits})
            cosine_rows.append(cos_half + cos_half)
            sine_rows.append(sin_half + sin_half)
        cosine.append(cosine_rows)
        sine.append(sine_rows)
    if sources != _sources():
        raise ValueError("Rotary table source changed during execution")
    return _result("ROTARY_TABLE", {"positions": positions, "frequencies": frequencies, "batch_size": batch_size,
                                    "position_scale_f32_bits": position_scale_f32_bits,
                                    "attention_scale_f32_bits": attention_scale_f32_bits, "max_terms": max_terms},
                   {"cosine_bits": cosine, "sine_bits": sine,
                    "geometry": {"batch": batch_size, "sequence": sequence, "head_dimension": len(frequencies) * 2}}, steps, retain_steps)


def _tensor(values: Any, rank: int) -> list[int]:
    shape, node = [], values
    for _ in range(rank):
        if not isinstance(node, list) or not node:
            raise ValueError("Expected nonempty rotary operand tensor")
        shape.append(len(node))
        node = node[0]

    def check(value, depth):
        if depth == rank:
            bf16.decode_finite_bfloat16(value)
        elif not isinstance(value, list) or len(value) != shape[depth]:
            raise ValueError("Rotary operand is not rectangular")
        else:
            for child in value:
                check(child, depth + 1)
    check(values, 0)
    return shape


def _finite_bf16(bits: int) -> int:
    if bits & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
        raise linear.UnsupportedCandidateArithmetic("Nonfinite rounded rotation intermediate is outside the candidate domain")
    return bits


def rotary_apply_pair_candidate(query_bits: Any, key_bits: Any, cosine_bits: Any, sine_bits: Any, *,
                                retain_steps: bool = False) -> dict[str, Any]:
    if type(retain_steps) is not bool:
        raise ValueError("Invalid rotation trace option")
    query, key, cosine, sine = copy.deepcopy((query_bits, key_bits, cosine_bits, sine_bits))
    query_shape, key_shape, cosine_shape, sine_shape = _tensor(query, 4), _tensor(key, 4), _tensor(cosine, 3), _tensor(sine, 3)
    batch, _, sequence, dimension = query_shape
    if key_shape[0] != batch or key_shape[2:] != [sequence, dimension] or dimension % 2 or cosine_shape != sine_shape or cosine_shape[0] not in {1, batch} or cosine_shape[1:] != [sequence, dimension]:
        raise ValueError("Query/key/table batch, sequence, or even head-dimension mismatch")
    if math.prod(query_shape) + math.prod(key_shape) > MAX_ROTATION_ELEMENTS:
        raise ValueError("Rotation geometry exceeds the element limit")
    sources, steps = _sources(), []

    def rotate(value, label):
        output = []
        for b, heads in enumerate(value):
            output_heads = []
            for h, rows in enumerate(heads):
                output_rows = []
                for s, row in enumerate(rows):
                    output_row = []
                    table_batch = 0 if len(cosine) == 1 else b
                    for d, bits in enumerate(row):
                        half = dimension // 2
                        rotated = row[d + half] ^ bf16.BFLOAT16_SIGN_MASK if d < half else row[d - half]
                        direct = _finite_bf16(bf16.bfloat16_multiply_bits(bits, cosine[table_batch][s][d]))
                        cross = _finite_bf16(bf16.bfloat16_multiply_bits(rotated, sine[table_batch][s][d]))
                        result = _finite_bf16(bf16.bfloat16_add_bits(direct, cross))
                        output_row.append(result)
                        if retain_steps:
                            steps.append({"operand": label, "batch": b, "head": h, "position": s, "coordinate": d,
                                          "rotated_input_bits": rotated, "direct_product_bits": direct,
                                          "cross_product_bits": cross, "output_bits": result})
                    output_rows.append(output_row)
                output_heads.append(output_rows)
            output.append(output_heads)
        return output

    query_output, key_output = rotate(query, "query"), rotate(key, "key")
    if sources != _sources():
        raise ValueError("Rotary application source changed during execution")
    return _result("ROTARY_APPLY_PAIR", {"query": query, "key": key, "cosine": cosine, "sine": sine},
                   {"query_output_bits": query_output, "key_output_bits": key_output,
                    "geometry": {"query_shape": query_shape, "key_shape": key_shape, "table_shape": cosine_shape},
                    "table_values_generation_verified": False}, steps, retain_steps)


def verify_rotary_table_candidate(position_ids: Any, inverse_frequency_f32_bits: Any, result: Any, **options) -> dict[str, bool]:
    if not isinstance(result, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = rotary_table_candidate(position_ids, inverse_frequency_f32_bits,
                                           retain_steps=result.get("trace_retained"), **options)
        return {"valid": canonical_json(expected) == canonical_json(result), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}


def verify_rotary_apply_pair_candidate(query_bits: Any, key_bits: Any, cosine_bits: Any, sine_bits: Any, result: Any) -> dict[str, bool]:
    if not isinstance(result, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = rotary_apply_pair_candidate(query_bits, key_bits, cosine_bits, sine_bits,
                                                retain_steps=result.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(result), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
