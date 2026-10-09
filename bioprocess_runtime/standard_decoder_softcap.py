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


PROFILE_ID = "standard-decoder-softcap-bf16-intermediates-bounded-tanh-v1"
CANDIDATE_OPCODES = {"SOFTCAP"}
MAX_ABSOLUTE_NORMALIZED_INPUT = 16
MAX_TAYLOR_TERMS = 192
MAX_ELEMENTS = 4096
PROFILE = {
    "profile_id": PROFILE_ID, "opcode": "SOFTCAP",
    "input_dtype": "bfloat16", "output_dtype": "bfloat16",
    "cap_rule": "positive_finite_float32_bit_pattern",
    "division_rule": "exact_input_divided_by_cap_then_float32_rne_then_bfloat16_rne",
    "tanh_rule": "exact_tanh_of_rounded_bfloat16_ratio_then_float32_rne_then_bfloat16_rne",
    "product_rule": "rounded_bfloat16_tanh_times_cap_then_float32_rne_then_bfloat16_rne",
    "exponential_bound_rule": "positive_taylor_partial_sum_and_geometric_tail_for_exp_of_twice_absolute_ratio",
    "rounding_acceptance_rule": "both_rational_tanh_interval_endpoints_round_to_identical_float32_bits",
    "normalized_input_domain": {"finite_only": True, "minimum": -16, "maximum": 16},
    "signed_zero_rule": "preserve_input_zero_sign_at_each_stage",
    "subnormal_policy": "gradual_underflow",
    "max_taylor_terms": MAX_TAYLOR_TERMS, "max_elements": MAX_ELEMENTS,
    "abstention_policy": "reject_nonfinite_or_out_of_domain_values_and_unresolved_rounding",
    "scope": "Standalone bounded softcap arithmetic candidate with BF16 intermediate casts. Native tanh or deployed-backend correspondence is unestablished.",
}


def _source_hashes() -> dict[str, str]:
    return {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, linear.__file__, bf16.__file__, f32.__file__)}


_PINNED_SOURCES = _source_hashes()


def _sources() -> dict[str, str]:
    sources = _source_hashes()
    if sources != _PINNED_SOURCES:
        raise ValueError("Softcap arithmetic source changed after import")
    return sources


def _fraction_record(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def _validate_terms(max_terms: int) -> None:
    if type(max_terms) is not int or not 1 <= max_terms <= MAX_TAYLOR_TERMS:
        raise ValueError("Invalid softcap Taylor-term limit")


def _cast(bits: int) -> int:
    value, zero_sign = f32.decode_finite_float32(linear._finite_f32(bits))
    result = bf16.encode_bfloat16_rne(value, negative_zero=zero_sign)
    if result & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
        raise linear.UnsupportedCandidateArithmetic("Softcap BF16 intermediate overflow")
    return result


def tanh_f32_candidate(input_bfloat16_bits: int, *, max_terms: int = MAX_TAYLOR_TERMS) -> dict[str, Any]:
    _validate_terms(max_terms)
    value, negative_zero = bf16.decode_finite_bfloat16(input_bfloat16_bits)
    magnitude = abs(value)
    if magnitude > MAX_ABSOLUTE_NORMALIZED_INPUT:
        raise linear.UnsupportedCandidateArithmetic("Normalized input is outside the bounded softcap domain")
    if value == 0:
        return {"tanh_f32_bits": f32.encode_float32_rne(value, negative_zero=negative_zero),
                "terms": 0, "rounding_basis": "exact_signed_zero",
                "lower": _fraction_record(value), "upper": _fraction_record(value)}
    argument = 2 * magnitude
    term = total = Fraction(1)
    for degree in range(1, max_terms + 1):
        term = term * argument / degree
        total += term
        ratio = argument / (degree + 2)
        if ratio >= 1:
            continue
        upper_exp = total + term * argument / (degree + 1) / (1 - ratio)
        lower = (total - 1) / (total + 1)
        upper = (upper_exp - 1) / (upper_exp + 1)
        if value < 0:
            lower, upper = -upper, -lower
        lower_bits = f32.encode_float32_rne(lower)
        if lower_bits == f32.encode_float32_rne(upper):
            return {"tanh_f32_bits": lower_bits, "terms": degree,
                    "rounding_basis": "rational_interval",
                    "lower": _fraction_record(lower), "upper": _fraction_record(upper)}
    raise linear.UnsupportedCandidateArithmetic("Tanh rounding is unresolved within the Taylor-term limit")


def softcap_candidate(input_bits: Any, cap_f32_bits: int, *, retain_steps: bool = False,
                      max_elements: int = MAX_ELEMENTS,
                      max_terms: int = MAX_TAYLOR_TERMS) -> dict[str, Any]:
    if type(retain_steps) is not bool or type(max_elements) is not int or not 1 <= max_elements <= MAX_ELEMENTS:
        raise ValueError("Invalid softcap trace or element limit")
    _validate_terms(max_terms)
    sources = _sources()
    inputs = linear._matrix(input_bits, "input_bits")
    rows, width = len(inputs), len(inputs[0])
    if rows * width > max_elements:
        raise ValueError("Softcap geometry exceeds the element limit")
    cap, _ = f32.decode_finite_float32(cap_f32_bits)
    if cap <= 0:
        raise ValueError("Softcap cap must be positive and finite")
    ratios = []
    for row in inputs:
        ratio_row = []
        for bits in row:
            value, negative_zero = bf16.decode_finite_bfloat16(bits)
            division = linear._finite_f32(f32.encode_float32_rne(value / cap, negative_zero=negative_zero))
            normalized = _cast(division)
            if abs(bf16.decode_finite_bfloat16(normalized)[0]) > MAX_ABSOLUTE_NORMALIZED_INPUT:
                raise linear.UnsupportedCandidateArithmetic("Normalized input is outside the bounded softcap domain")
            ratio_row.append((division, normalized))
        ratios.append(ratio_row)
    outputs, steps = [], []
    for row_index, row in enumerate(ratios):
        output_row = []
        for coordinate, (division, normalized) in enumerate(row):
            tangent = tanh_f32_candidate(normalized, max_terms=max_terms)
            tangent_bf16 = _cast(tangent["tanh_f32_bits"])
            value, negative_zero = bf16.decode_finite_bfloat16(tangent_bf16)
            product = linear._finite_f32(f32.encode_float32_rne(value * cap, negative_zero=negative_zero))
            result = _cast(product)
            output_row.append(result)
            if retain_steps:
                steps.append({"row": row_index, "coordinate": coordinate,
                              "division_f32_bits": division, "division_bfloat16_bits": normalized,
                              "tanh_rounding": tangent, "tanh_bfloat16_bits": tangent_bf16,
                              "product_f32_bits": product, "output_bfloat16_bits": result})
        outputs.append(output_row)
    if sources != _sources():
        raise ValueError("Softcap arithmetic source changed during execution")
    body = {
        "schema_version": 1, "status": "candidate_executed_uncompared", "operation": "SOFTCAP",
        "profile": copy.deepcopy(PROFILE), "source_sha256": sources,
        "input_sha256": hashlib.sha256(canonical_json({"inputs": inputs, "cap_f32_bits": cap_f32_bits}).encode()).hexdigest(),
        "geometry": {"rows": rows, "width": width}, "output_bits": outputs,
        "trace_retained": retain_steps, "steps": steps,
        "execution_limits": {"max_elements": max_elements, "max_terms": max_terms},
        "input_origin": "caller_supplied_values_not_upstream_verified",
        "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
        "primitive_semantics_qualified": False, "full_model_qualified": False,
        "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False,
    }
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def verify_softcap_candidate(input_bits: Any, cap_f32_bits: int, report: Any, *,
                             max_elements: int = MAX_ELEMENTS,
                             max_terms: int = MAX_TAYLOR_TERMS) -> dict[str, bool]:
    verdict = {"valid": False, "global_exactness_activation_allowed": False}
    if not isinstance(report, dict):
        return verdict
    try:
        expected = softcap_candidate(input_bits, cap_f32_bits, retain_steps=report.get("trace_retained"),
                                     max_elements=max_elements, max_terms=max_terms)
        return {**verdict, "valid": canonical_json(expected) == canonical_json(report)}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return verdict
