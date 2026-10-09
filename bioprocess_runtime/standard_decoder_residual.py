from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import standard_decoder_execution as instruction
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-residual-add-bf16-rne-v1"
CANDIDATE_OPCODES = {"ADD"}
MAX_ELEMENTS = 65536
PROFILE = {
    "profile_id": PROFILE_ID, "opcode": "ADD", "operand_dtype": "bfloat16", "output_dtype": "bfloat16",
    "shape_rule": "equal_explicit_rank_three_B_S_H_without_broadcasting",
    "addition_rule": "exact_rational_sum_then_one_bfloat16_round_to_nearest_ties_to_even",
    "zero_rule": "negative_zero_only_when_both_operands_are_negative_zero",
    "subnormal_policy": "gradual_underflow", "nonfinite_policy": "reject_inputs_and_rounded_output",
    "max_elements": MAX_ELEMENTS,
    "scope": "Bounded equal-shape residual addition candidate. No native backend correspondence or full decoder qualification.",
}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Residual candidate source changed after import")
    return {**instruction._sources(), Path(__file__).name: digest}


def _snapshot(bits):
    shape, current = [], bits
    for _ in range(3):
        if not isinstance(current, list) or not current:
            raise ValueError("Residual operands require nonempty rank-three tensors")
        shape.append(len(current))
        current = current[0]
    if math.prod(shape) > MAX_ELEMENTS:
        raise ValueError("Residual geometry exceeds the element limit")
    return instruction.make_bfloat16_snapshot(bits, shape)


def residual_add_candidate(left_bits: Any, right_bits: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if type(retain_steps) is not bool:
        raise ValueError("Invalid residual trace option")
    sources = _sources()
    left, right = _snapshot(left_bits), _snapshot(right_bits)
    if left["shape"] != right["shape"]:
        raise ValueError("Residual operands must have equal explicit dimensions")
    shape = left["shape"]
    output, steps = [], []
    for index, (a, b) in enumerate(zip(instruction._flatten(left["bits"], shape), instruction._flatten(right["bits"], shape))):
        result = bf16.bfloat16_add_bits(a, b)
        if result & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
            raise instruction.linear.UnsupportedCandidateArithmetic("Residual BF16 output overflow")
        output.append(result)
        if retain_steps:
            steps.append({"flat_index": index, "left_bfloat16_bits": a, "right_bfloat16_bits": b, "output_bfloat16_bits": result})
    if sources != _sources():
        raise ValueError("Residual source changed during execution")
    body = {"schema_version": 1, "status": "candidate_executed_uncompared", "operation": "ADD",
            "profile": copy.deepcopy(PROFILE), "source_sha256": sources,
            "input_sha256": hashlib.sha256(canonical_json({"left": left, "right": right}).encode()).hexdigest(),
            "output_bits": instruction._reshape(output, shape), "shape": shape,
            "trace_retained": retain_steps, "steps": steps,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "result_sha256")


def verify_residual_add_candidate(left_bits: Any, right_bits: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = residual_add_candidate(left_bits, right_bits, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
