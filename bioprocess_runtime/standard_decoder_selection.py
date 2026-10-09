from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import standard_decoder_execution as instruction
from . import standard_decoder_layout as layout
from . import standard_decoder_residual as residual
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-finite-bf16-lowest-index-argmax-v1"
CANDIDATE_OPCODES = {"ARGMAX"}
MAX_LOGIT_VALUES = residual.MAX_ELEMENTS
PROFILE = {
    "profile_id": PROFILE_ID, "opcode": "ARGMAX", "input_dtype": "bfloat16", "output_dtype": "int64",
    "shape_rule": "nonempty_explicit_B_1_V_without_broadcasting",
    "comparison_rule": "exact_rational_numeric_greater_than_in_increasing_vocabulary_index_order",
    "tie_rule": "lowest_vocabulary_index", "signed_zero_rule": "positive_and_negative_zero_compare_equal",
    "nonfinite_rule": "reject_entire_request_before_comparisons", "max_logit_values": MAX_LOGIT_VALUES,
    "scope": "Bounded finite BF16 argmax candidate. Caller logits do not establish upstream model execution or deployed-backend qualification.",
}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Selection source changed after import")
    return {**residual._sources(), **layout._sources(), Path(__file__).name: digest}


def argmax_candidate(logit_bits: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if type(retain_steps) is not bool:
        raise ValueError("Invalid token-selection trace option")
    sources = _sources()
    snapshot = residual._snapshot(logit_bits)
    batch, positions, vocabulary = snapshot["shape"]
    if positions != 1 or snapshot["numel"] > MAX_LOGIT_VALUES:
        raise ValueError("Selection requires bounded [B,1,V] last-token logits")
    indices, winners, steps = [], [], []
    for b, rows in enumerate(snapshot["bits"]):
        row = rows[0]
        winner = 0
        maximum = bf16.decode_finite_bfloat16(row[0])[0]
        for index in range(1, vocabulary):
            value = bf16.decode_finite_bfloat16(row[index])[0]
            previous = winner
            greater = value > maximum
            if greater:
                winner, maximum = index, value
            if retain_steps:
                steps.append({"batch": b, "vocabulary_index": index, "logit_bfloat16_bits": row[index],
                              "previous_winner_index": previous, "strictly_greater": greater, "winner_index": winner})
        indices.append(winner)
        winners.append({"batch": b, "selected_token_id": winner, "selected_logit_bfloat16_bits": row[winner]})
    output = layout.make_int64_snapshot(indices, [batch])
    if sources != _sources():
        raise ValueError("Selection source changed during execution")
    body = {"schema_version": 1, "status": "candidate_executed_uncompared", "operation": "ARGMAX",
            "profile": copy.deepcopy(PROFILE), "source_sha256": sources,
            "input_descriptor": {key: value for key, value in snapshot.items() if key != "bits"},
            "output_snapshot": output, "selected_token_ids": indices, "winners": winners,
            "comparison_count": batch * (vocabulary - 1), "trace_retained": retain_steps, "steps": steps,
            "input_origin": "caller_supplied_logits_not_upstream_verified",
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "result_sha256")


def verify_argmax_candidate(logit_bits: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = argmax_candidate(logit_bits, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
