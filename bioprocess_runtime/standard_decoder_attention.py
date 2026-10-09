from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import gemma_reduction_semantics as f32
from . import serialization
from . import standard_decoder_primitives as linear
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-attention-matmul-sequential-f32-v1"
CANDIDATE_OPCODES = {"MATMUL_QK", "MATMUL_AV"}
DEFAULT_MAX_SCALAR_PRODUCTS = 65536
PROFILE = {
    "profile_id": PROFILE_ID,
    "operand_dtype": "bfloat16",
    "output_dtype": "bfloat16",
    "qk_shapes": {"left": "[B,H,Q,D]", "right": "[B,H,K,D]", "output": "[B,H,Q,K]"},
    "av_shapes": {"left": "[B,H,Q,K]", "right": "[B,H,K,D]", "output": "[B,H,Q,D]"},
    "batch_head_rule": "equal_explicit_batch_and_head_dimensions_without_broadcasting",
    "product_rounding": "float32_round_to_nearest_ties_to_even",
    "accumulator_initial_bits": 0,
    "reduction_order": "left_to_right_increasing_contracted_coordinate",
    "accumulator_rounding": "float32_round_to_nearest_ties_to_even_after_each_add",
    "output_rounding": "bfloat16_round_to_nearest_ties_to_even_after_reduction",
    "fusion_rule": "separate_rounded_product_and_add_no_fused_multiply_add",
    "subnormal_policy": "gradual_underflow",
    "nonfinite_policy": "reject_inputs_and_any_nonfinite_rounded_intermediate_or_output",
    "default_max_scalar_products": DEFAULT_MAX_SCALAR_PRODUCTS,
    "scope": "Standalone bounded attention matrix-product candidates. Reduction order is not identified as native GEMM/SDPA semantics; probability provenance and full attention qualification are unestablished.",
}
_SOURCE_FILES = (__file__, bf16.__file__, f32.__file__, linear.__file__, serialization.__file__)
_IMPORTED_SOURCES = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in _SOURCE_FILES}


def _sources() -> dict[str, str]:
    actual = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in _SOURCE_FILES}
    if actual != _IMPORTED_SOURCES:
        raise ValueError("Attention candidate source changed after import")
    return actual


def _tensor(values: Any) -> list[int]:
    shape, node = [], values
    for _ in range(4):
        if not isinstance(node, list) or not node:
            raise ValueError("Attention operands require nonempty rank-four tensors")
        shape.append(len(node))
        node = node[0]

    def check(value, depth):
        if depth == len(shape):
            if type(value) is not int:
                raise ValueError("Attention operands require integer BF16 bits")
            bf16.decode_finite_bfloat16(value)
        elif not isinstance(value, list) or len(value) != shape[depth]:
            raise ValueError("Attention operand is not rectangular")
        else:
            for child in value:
                check(child, depth + 1)
    check(values, 0)
    return shape


def attention_matmul_candidate(opcode: str, left_bits: Any, right_bits: Any, *, retain_steps: bool = False,
                               max_scalar_products: int = DEFAULT_MAX_SCALAR_PRODUCTS) -> dict[str, Any]:
    if not isinstance(opcode, str) or opcode not in CANDIDATE_OPCODES or type(retain_steps) is not bool or type(max_scalar_products) is not int or max_scalar_products <= 0:
        raise ValueError("Invalid attention operation, trace option, or scalar-product limit")
    left, right = copy.deepcopy((left_bits, right_bits))
    left_shape, right_shape = _tensor(left), _tensor(right)
    if left_shape[:2] != right_shape[:2]:
        raise ValueError("Attention batch/head dimensions must match explicitly")
    batch, heads, rows, width = left_shape
    if opcode == "MATMUL_QK":
        outputs = right_shape[2]
        aligned = right_shape[3] == width
    else:
        outputs = right_shape[3]
        aligned = right_shape[2] == width
    if not aligned:
        raise ValueError("Attention contraction dimensions do not match")
    if batch * heads * rows * outputs * width > max_scalar_products:
        raise ValueError("Attention geometry exceeds the scalar-product limit")
    sources, output, steps = _sources(), [], []
    for b in range(batch):
        output_heads = []
        for h in range(heads):
            output_rows = []
            for row in range(rows):
                output_row = []
                for column in range(outputs):
                    accumulator, products, accumulators = 0, [], []
                    for coordinate in range(width):
                        right_value = right[b][h][column][coordinate] if opcode == "MATMUL_QK" else right[b][h][coordinate][column]
                        product = linear._product(left[b][h][row][coordinate], right_value)
                        accumulator = linear._add(accumulator, product)
                        if retain_steps:
                            products.append(product)
                            accumulators.append(accumulator)
                    value, negative_zero = f32.decode_finite_float32(accumulator)
                    result = bf16.encode_bfloat16_rne(value, negative_zero=negative_zero)
                    if result & bf16.BFLOAT16_EXPONENT_MASK == bf16.BFLOAT16_EXPONENT_MASK:
                        raise linear.UnsupportedCandidateArithmetic("BF16 attention output overflow is outside the candidate domain")
                    output_row.append(result)
                    if retain_steps:
                        steps.append({"batch": b, "head": h, "row": row, "column": column,
                                      "product_f32_bits": products, "accumulator_f32_bits": accumulators,
                                      "output_bfloat16_bits": result})
                output_rows.append(output_row)
            output_heads.append(output_rows)
        output.append(output_heads)
    if sources != _sources():
        raise ValueError("Attention source changed during execution")
    body = {"schema_version": 1, "status": "candidate_executed_uncompared", "operation": opcode,
            "profile": copy.deepcopy(PROFILE), "source_sha256": sources,
            "input_sha256": hashlib.sha256(canonical_json({"left": left, "right": right}).encode()).hexdigest(),
            "geometry": {"left_shape": left_shape, "right_shape": right_shape,
                         "output_shape": [batch, heads, rows, outputs], "contraction_width": width},
            "output_bits": output, "trace_retained": retain_steps, "steps": steps,
            "execution_limits": {"max_scalar_products": max_scalar_products},
            "input_origin": "caller_supplied_primitive_operands",
            "attention_probability_generation_verified": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_attention_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return {**body, "result_sha256": hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def verify_attention_matmul_candidate(opcode: str, left_bits: Any, right_bits: Any, report: Any, *,
                                      max_scalar_products: int = DEFAULT_MAX_SCALAR_PRODUCTS) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = attention_matmul_candidate(opcode, left_bits, right_bits,
                                              retain_steps=report.get("trace_retained"),
                                              max_scalar_products=max_scalar_products)
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
