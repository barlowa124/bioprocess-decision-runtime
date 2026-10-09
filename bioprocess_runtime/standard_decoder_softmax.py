from __future__ import annotations

import copy
import hashlib
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import standard_decoder_attention as attention
from . import standard_decoder_primitives as linear
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-score-softmax-sequential-f32-v1"
CANDIDATE_OPCODES = {"SOFTMAX"}
MAX_ELEMENTS = 65536
MAX_EXP_TERMS = 512
EXP_ZERO_CUTOFF = -128
BF16_MIN_FINITE = 0xFF7F
PROFILE = {
    "profile_id": PROFILE_ID,
    "score_dtype": "bfloat16", "output_dtype": "bfloat16",
    "scale_rule": "positive_float32_scalar_then_float32_rne_product_then_bfloat16_rne",
    "mask_rule": "singleton_batch_head_causal_mask_zero_or_minimum_finite_bfloat16",
    "mask_add_rule": "bfloat16_rne_add_with_explicit_singleton_batch_head_broadcast",
    "maximum_rule": "exact_finite_numeric_row_maximum",
    "shift_rule": "float32_rne_subtraction_with_positive_zero_on_exact_cancellation",
    "exponential_rule": "float32_rne_from_exact_rational_positive_taylor_sum_and_tail_bounds",
    "underflow_rule": "x<=-128_implies_exp(x)<2^-150_using_e>5/2_and_(5/2)^128>2^150",
    "denominator_rule": "positive_zero_initialized_left_to_right_float32_rne_sum",
    "division_rule": "float32_rne_of_rounded_exponential_divided_by_rounded_denominator",
    "final_cast_rule": "bfloat16_rne_without_probability_renormalization",
    "max_elements": MAX_ELEMENTS, "max_exp_terms": MAX_EXP_TERMS,
    "nonfinite_policy": "reject_nonfinite_inputs_or_rounded_intermediates",
    "scope": "Bounded score-processing candidates with declared arithmetic order. Not identified native softmax/GEMM/SDPA semantics or complete attention qualification.",
}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Score-processing source changed after import")
    return {**attention._sources(), Path(__file__).name: digest}


def float32_scalar_bits(value: Any) -> int:
    if type(value) not in (int, float) or value <= 0 or (type(value) is float and not math.isfinite(value)):
        raise ValueError("Score scaling must be positive and finite")
    bits = linear._finite_f32(attention.f32.encode_float32_rne(Fraction(value)))
    if attention.f32.decode_finite_float32(bits)[0] <= 0:
        raise ValueError("Score scaling underflows outside the candidate domain")
    return bits


def exp_nonpositive_f32_candidate(bits: int, *, max_terms: int = MAX_EXP_TERMS) -> dict[str, Any]:
    if type(max_terms) is not int or not 1 <= max_terms <= MAX_EXP_TERMS:
        raise ValueError("Invalid exponential term limit")
    value, _ = attention.f32.decode_finite_float32(bits)
    if value > 0:
        raise ValueError("Softmax exponential requires a nonpositive shifted value")
    if value == 0:
        return {"f32_bits": 0x3F800000, "terms": 0, "rounding_basis": "exact_exp_zero"}
    if value <= EXP_ZERO_CUTOFF:
        if Fraction(5, 2) ** (-EXP_ZERO_CUTOFF) <= 2 ** 150:
            raise ValueError("Exponential underflow premise failed")
        return {"f32_bits": 0, "terms": 0, "rounding_basis": "exact_underflow_bound"}
    magnitude = -value
    term = total = Fraction(1)
    for degree in range(1, max_terms + 1):
        term = term * magnitude / degree
        total += term
        ratio = magnitude / (degree + 2)
        if ratio >= 1:
            continue
        upper_exp = total + term * magnitude / (degree + 1) / (1 - ratio)
        lower, upper = 1 / upper_exp, 1 / total
        lower_bits = attention.f32.encode_float32_rne(lower)
        if lower_bits == attention.f32.encode_float32_rne(upper):
            return {"f32_bits": lower_bits, "terms": degree, "rounding_basis": "rational_interval",
                    "lower": {"numerator": lower.numerator, "denominator": lower.denominator},
                    "upper": {"numerator": upper.numerator, "denominator": upper.denominator}}
    raise linear.UnsupportedCandidateArithmetic("Exponential rounding is unresolved within the term limit")


def _cast(bits: int) -> int:
    value, negative_zero = attention.f32.decode_finite_float32(bits)
    result = attention.bf16.encode_bfloat16_rne(value, negative_zero=negative_zero)
    if result & attention.bf16.BFLOAT16_EXPONENT_MASK == attention.bf16.BFLOAT16_EXPONENT_MASK:
        raise linear.UnsupportedCandidateArithmetic("Score-processing BF16 overflow")
    return result


def _result(operation, operands, output, steps, retain_steps, sources):
    if sources != _sources():
        raise ValueError("Score-processing source changed during execution")
    body = {"schema_version": 1, "status": "candidate_executed_uncompared", "operation": operation,
            "profile": copy.deepcopy(PROFILE), "source_sha256": sources,
            "input_sha256": hashlib.sha256(canonical_json(operands).encode()).hexdigest(),
            "output_bits": output, "steps": steps, "trace_retained": retain_steps,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_attention_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def _scores(value):
    shape = attention._tensor(value)
    if math.prod(shape) > MAX_ELEMENTS:
        raise ValueError("Score tensor exceeds the element limit")
    return shape


def scale_score_candidate(score_bits: Any, scalar_f32_bits: int, *, retain_steps: bool = False) -> dict[str, Any]:
    if type(retain_steps) is not bool:
        raise ValueError("Invalid score trace option")
    score = copy.deepcopy(score_bits)
    _scores(score)
    scalar, _ = attention.f32.decode_finite_float32(scalar_f32_bits)
    if scalar <= 0:
        raise ValueError("Score scalar must be positive and finite")
    sources, output, steps = _sources(), [], []
    for b, heads in enumerate(score):
        out_heads = []
        for h, rows in enumerate(heads):
            out_rows = []
            for q, row in enumerate(rows):
                out_row = []
                for k, bits in enumerate(row):
                    value, negative_zero = attention.bf16.decode_finite_bfloat16(bits)
                    product = linear._finite_f32(attention.f32.encode_float32_rne(value * scalar, negative_zero=negative_zero))
                    result = _cast(product)
                    out_row.append(result)
                    if retain_steps:
                        steps.append({"batch": b, "head": h, "query": q, "key": k,
                                      "product_f32_bits": product, "output_bfloat16_bits": result})
                out_rows.append(out_row)
            out_heads.append(out_rows)
        output.append(out_heads)
    return _result("SCALE", {"scores": score, "scalar_f32_bits": scalar_f32_bits}, output, steps, retain_steps, sources)


def causal_mask_candidate(sequence_length: int, *, sliding_window: int | None = None) -> dict[str, Any]:
    if type(sequence_length) is not int or sequence_length <= 0 or sequence_length ** 2 > MAX_ELEMENTS:
        raise ValueError("Invalid causal-mask geometry")
    if sliding_window is not None and (type(sliding_window) is not int or sliding_window <= 0):
        raise ValueError("Sliding window must be a positive integer")
    sources = _sources()
    mask = [[[[0 if k <= q and (sliding_window is None or k > q - sliding_window) else BF16_MIN_FINITE
               for k in range(sequence_length)] for q in range(sequence_length)]]]
    return _result("CAUSAL_MASK", {"sequence_length": sequence_length, "sliding_window": sliding_window}, mask, [], False, sources)


def add_score_mask_candidate(score_bits: Any, mask_bits: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if type(retain_steps) is not bool:
        raise ValueError("Invalid mask-add trace option")
    scores, mask = copy.deepcopy((score_bits, mask_bits))
    shape, mask_shape = _scores(scores), _scores(mask)
    if mask_shape != [1, 1, shape[2], shape[3]]:
        raise ValueError("Score mask requires explicit singleton batch/head broadcasting")
    if any(bits not in {0, BF16_MIN_FINITE} for row in mask[0][0] for bits in row):
        raise ValueError("Score mask must contain zero or the minimum finite BF16 value")
    sources, output, steps = _sources(), [], []
    for b, heads in enumerate(scores):
        out_heads = []
        for h, rows in enumerate(heads):
            out_rows = []
            for q, row in enumerate(rows):
                out_row = []
                for k, bits in enumerate(row):
                    result = attention.bf16.bfloat16_add_bits(bits, mask[0][0][q][k])
                    if result & attention.bf16.BFLOAT16_EXPONENT_MASK == attention.bf16.BFLOAT16_EXPONENT_MASK:
                        raise linear.UnsupportedCandidateArithmetic("Nonfinite masked BF16 score")
                    out_row.append(result)
                    if retain_steps:
                        steps.append({"batch": b, "head": h, "query": q, "key": k, "output_bfloat16_bits": result})
                out_rows.append(out_row)
            out_heads.append(out_rows)
        output.append(out_heads)
    return _result("ADD", {"scores": scores, "mask": mask}, output, steps, retain_steps, sources)


def softmax_candidate(score_bits: Any, *, retain_steps: bool = False, max_exp_terms: int = MAX_EXP_TERMS) -> dict[str, Any]:
    if type(retain_steps) is not bool or type(max_exp_terms) is not int or not 1 <= max_exp_terms <= MAX_EXP_TERMS:
        raise ValueError("Invalid softmax trace or exponential term limit")
    scores = copy.deepcopy(score_bits)
    _scores(scores)
    sources, output, steps = _sources(), [], []
    for b, heads in enumerate(scores):
        out_heads = []
        for h, rows in enumerate(heads):
            out_rows = []
            for q, row in enumerate(rows):
                values = [attention.bf16.decode_finite_bfloat16(bits)[0] for bits in row]
                maximum = max(values)
                shifts = [linear._finite_f32(attention.f32.encode_float32_rne(value - maximum)) for value in values]
                evidence = [exp_nonpositive_f32_candidate(bits, max_terms=max_exp_terms) for bits in shifts]
                exponentials = [item["f32_bits"] for item in evidence]
                denominator, sums = 0, []
                for bits in exponentials:
                    denominator = linear._add(denominator, bits)
                    sums.append(denominator)
                divisor = attention.f32.decode_finite_float32(denominator)[0]
                if divisor <= 0:
                    raise linear.UnsupportedCandidateArithmetic("Invalid softmax denominator")
                probability_bits = [linear._finite_f32(attention.f32.encode_float32_rne(attention.f32.decode_finite_float32(bits)[0] / divisor))
                                    for bits in exponentials]
                out_rows.append([_cast(bits) for bits in probability_bits])
                if retain_steps:
                    steps.append({"batch": b, "head": h, "query": q, "shifted_f32_bits": shifts,
                                  "exponential_rounding": evidence, "denominator_accumulator_f32_bits": sums,
                                  "denominator_f32_bits": denominator, "probability_f32_bits": probability_bits})
            out_heads.append(out_rows)
        output.append(out_heads)
    return _result("SOFTMAX", {"scores": scores, "max_exp_terms": max_exp_terms}, output, steps, retain_steps, sources)
