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


PROFILE_ID = "standard-decoder-silu-bounded-sigmoid-f32-v1"
CANDIDATE_OPCODES = {"SILU"}
MAX_ABSOLUTE_INPUT = 16
MAX_TAYLOR_TERMS = 192
DEFAULT_MAX_ELEMENTS = 4096
PROFILE = {
    "profile_id": PROFILE_ID,
    "opcode": "SILU",
    "input_dtype": "bfloat16",
    "output_dtype": "bfloat16",
    "input_domain": {"finite_only": True, "minimum": -16, "maximum": 16},
    "sigmoid_rule": "round_exact_sigmoid_to_float32_rne_only_when_rational_interval_endpoints_round_identically",
    "exponential_bound_rule": "positive_taylor_partial_sum_and_geometric_tail_upper_bound",
    "max_taylor_terms": MAX_TAYLOR_TERMS,
    "product_rule": "multiply_input_by_rounded_sigmoid_then_round_to_float32_rne",
    "output_rounding": "round_to_nearest_ties_to_even_bfloat16",
    "subnormal_policy": "gradual_underflow",
    "abstention_policy": "reject_out_of_domain_inputs_or_unresolved_sigmoid_rounding",
    "scope": "Standalone bounded arithmetic candidate. Exact sigmoid rounding followed by separate float32 multiplication is not identified as a deployed fused SILU kernel.",
}


def _source_hashes() -> dict[str, str]:
    return {
        Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in (__file__, linear.__file__, bf16.__file__, f32.__file__)
    }


def _fraction_record(value: Fraction) -> dict[str, int]:
    return {"numerator": value.numerator, "denominator": value.denominator}


def _sigmoid_interval(value: Fraction, lower_exp: Fraction,
                      upper_exp: Fraction) -> tuple[Fraction, Fraction]:
    if value >= 0:
        return lower_exp / (1 + lower_exp), upper_exp / (1 + upper_exp)
    return 1 / (1 + upper_exp), 1 / (1 + lower_exp)


def sigmoid_f32_candidate(input_bfloat16_bits: int, *,
                          max_terms: int = MAX_TAYLOR_TERMS) -> dict[str, Any]:
    if type(max_terms) is not int or not 1 <= max_terms <= MAX_TAYLOR_TERMS:
        raise ValueError("Invalid Taylor-term limit")
    value, _ = bf16.decode_finite_bfloat16(input_bfloat16_bits)
    magnitude = abs(value)
    if magnitude > MAX_ABSOLUTE_INPUT:
        raise linear.UnsupportedCandidateArithmetic("Input is outside the bounded SILU profile")
    if value == 0:
        return {"sigmoid_f32_bits": 0x3F000000, "terms": 0,
                "lower": _fraction_record(Fraction(1, 2)),
                "upper": _fraction_record(Fraction(1, 2))}
    term = total = Fraction(1)
    for degree in range(1, max_terms + 1):
        term = term * magnitude / degree
        total += term
        next_term = term * magnitude / (degree + 1)
        ratio_bound = magnitude / (degree + 2)
        if ratio_bound >= 1:
            continue
        lower_exp = total
        upper_exp = total + next_term / (1 - ratio_bound)
        lower, upper = _sigmoid_interval(value, lower_exp, upper_exp)
        lower_bits = f32.encode_float32_rne(lower)
        if lower_bits == f32.encode_float32_rne(upper):
            return {"sigmoid_f32_bits": lower_bits, "terms": degree,
                    "lower": _fraction_record(lower), "upper": _fraction_record(upper)}
    raise linear.UnsupportedCandidateArithmetic("Sigmoid rounding is unresolved within the Taylor-term limit")


def silu_candidate(input_bits: Any, *, retain_steps: bool = False,
                   max_elements: int = DEFAULT_MAX_ELEMENTS,
                   max_terms: int = MAX_TAYLOR_TERMS) -> dict[str, Any]:
    if type(retain_steps) is not bool or type(max_elements) is not int or max_elements <= 0:
        raise ValueError("Invalid trace or element limit")
    if type(max_terms) is not int or not 1 <= max_terms <= MAX_TAYLOR_TERMS:
        raise ValueError("Invalid Taylor-term limit")
    inputs = linear._matrix(input_bits, "input_bits")
    rows, width = len(inputs), len(inputs[0])
    if rows * width > max_elements:
        raise ValueError("Requested geometry exceeds the element limit")
    if any(abs(bf16.decode_finite_bfloat16(bits)[0]) > MAX_ABSOLUTE_INPUT for row in inputs for bits in row):
        raise linear.UnsupportedCandidateArithmetic("Input is outside the bounded SILU profile")
    sources = _source_hashes()
    outputs, steps = [], []
    for row_index, row in enumerate(inputs):
        output_row = []
        for coordinate, bits in enumerate(row):
            sigmoid = sigmoid_f32_candidate(bits, max_terms=max_terms)
            value, negative_zero = bf16.decode_finite_bfloat16(bits)
            product = value * f32.decode_finite_float32(sigmoid["sigmoid_f32_bits"])[0]
            product_bits = linear._finite_f32(f32.encode_float32_rne(product, negative_zero=product == 0 and (value < 0 or negative_zero)))
            rounded, zero_sign = f32.decode_finite_float32(product_bits)
            output = bf16.encode_bfloat16_rne(rounded, negative_zero=zero_sign)
            if output & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
                raise linear.UnsupportedCandidateArithmetic("Bfloat16 output overflow is outside the candidate domain")
            output_row.append(output)
            if retain_steps:
                steps.append({"row": row_index, "coordinate": coordinate,
                              "sigmoid_rounding": sigmoid, "product_f32_bits": product_bits,
                              "output_bfloat16_bits": output})
        outputs.append(output_row)
    if sources != _source_hashes():
        raise ValueError("Candidate arithmetic source changed during execution")
    body = {
        "schema_version": 1,
        "status": "candidate_executed_uncompared",
        "profile": copy.deepcopy(PROFILE),
        "source_sha256": sources,
        "input_sha256": hashlib.sha256(canonical_json({"inputs": inputs}).encode()).hexdigest(),
        "geometry": {"rows": rows, "input_width": width},
        "output_bits": outputs,
        "trace_retained": retain_steps,
        "steps": steps,
        "execution_limits": {"max_elements": max_elements, "max_terms": max_terms},
        "framework_arithmetic_fallback_used": False,
        "native_comparison_performed": False,
        "primitive_semantics_qualified": False,
        "full_model_qualified": False,
        "deployed_backend_correspondence_established": False,
        "global_exactness_activation_allowed": False,
    }
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def verify_silu_candidate(input_bits: Any, result: Any, *,
                          max_elements: int = DEFAULT_MAX_ELEMENTS,
                          max_terms: int = MAX_TAYLOR_TERMS) -> dict[str, bool]:
    if not isinstance(result, dict):
        return {"valid": False}
    try:
        expected = silu_candidate(input_bits, retain_steps=result.get("trace_retained"),
                                  max_elements=max_elements, max_terms=max_terms)
        return {"valid": result == expected, "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, OSError):
        return {"valid": False}
