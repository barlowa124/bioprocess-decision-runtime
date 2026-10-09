from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import standard_decoder_cone_v14 as v14
from . import standard_decoder_cone_v15 as v15
from . import standard_decoder_execution as instruction
from . import standard_decoder_generation as generation
from . import standard_decoder_generation_eos as eos
from . import standard_decoder_generation_batch_eos as batch
from . import standard_decoder_selection as selection
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-replay-verified-logit-inspection-v1"
DEFAULT_TOP_K = 5
MAX_TOP_K = 8
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Inspection source changed after import")
    return {**batch._sources(), Path(__file__).name: digest}


def _top_k(value: Any) -> int:
    if type(value) is not int or not 1 <= value <= MAX_TOP_K:
        raise ValueError("Inspection top_k must be an integer between 1 and 8")
    return value


def _rank_logits(bits: Any, top_k: int) -> dict[str, Any]:
    _top_k(top_k)
    if not isinstance(bits, list) or not 1 <= len(bits) <= selection.MAX_LOGIT_VALUES:
        raise ValueError("Inspection requires a bounded nonempty finite BF16 logit row")
    decoded = [bf16.decode_finite_bfloat16(value) for value in bits]
    order = sorted(range(len(bits)), key=lambda index: (-decoded[index][0], index))
    maximum = decoded[order[0]][0]
    top = []
    for index in order[:top_k]:
        value, negative_zero = decoded[index]
        top.append({"token_id": index, "bfloat16_bits": bits[index],
                    "exact_value": {"numerator": value.numerator, "denominator": value.denominator},
                    "negative_zero": negative_zero})
    return {"top": top, "argmax_token_id": order[0],
            "maximum_tie_count": sum(value == maximum for value, _ in decoded)}


def _backend(profile: dict[str, Any]):
    profile_id = profile.get("profile_id")
    for module in (generation, eos, batch):
        if profile_id == module.PROFILE_ID:
            return module
    raise ValueError("Inspection supports only v16, v17 and v18 generation profiles")


def _row_sources(report: dict[str, Any], profile_id: str):
    if profile_id == batch.PROFILE_ID:
        for row, row_report in enumerate(report["row_reports"]):
            yield row, row_report, 0, report["trace"][row]["trace_sha256"]
    else:
        for row in range(report["profile"]["bindings"]["B"]):
            yield row, report, row, None


def _step_summary(child: dict[str, Any], child_batch: int, step: int,
                  generation_trace: dict[str, Any], batch_trace: str | None,
                  top_k: int) -> dict[str, Any]:
    raw_snapshot = child["prefix_execution"]["target_snapshot"]
    capped = child["profile"]["profile_id"] == v15.PROFILE_ID
    if not capped and child["profile"]["profile_id"] != v14.PROFILE_ID:
        raise ValueError("Inspection requires a bound raw or capped token-selection child")
    selection_snapshot = child["softcap_output_snapshot"] if capped else raw_snapshot
    raw_ranking = _rank_logits(raw_snapshot["bits"][child_batch][0], top_k)
    selection_ranking = (_rank_logits(selection_snapshot["bits"][child_batch][0], top_k)
                         if capped else copy.deepcopy(raw_ranking))
    selected = child["selected_token_ids"][child_batch]
    if type(selected) is not int or selected != selection_ranking["argmax_token_id"]:
        raise ValueError("Verified token selection does not match exact finite BF16 ranking")
    sequence = child["root_token_descriptor"]["shape"][1]
    return {"step_index": step, "child_batch_index": child_batch,
            "input_sequence_length": sequence, "append_position": sequence,
            "selected_token_id": selected,
            "selected_logit_bfloat16_bits": selection_snapshot["bits"][child_batch][0][selected],
            "selection_input": "logits.final" if capped else "logits.last",
            "raw_ranking": raw_ranking, "selection_ranking": selection_ranking,
            "softcap_changed_winner": capped and selected != raw_ranking["argmax_token_id"],
            "raw_logits_descriptor": {key: value for key, value in raw_snapshot.items() if key != "bits"},
            "selection_logits_descriptor": {key: value for key, value in selection_snapshot.items() if key != "bits"},
            "input_history_sha256": child["root_token_descriptor"]["sha256"],
            "child_profile_sha256": child["profile"]["profile_sha256"],
            "child_execution_sha256": child["execution_sha256"],
            "child_trace_final_sha256": child["trace_final_sha256"],
            "generation_trace_sha256": generation_trace["trace_sha256"],
            "batch_row_trace_sha256": batch_trace}


def inspect_generation(program: Any, profile: Any, token_ids: Any,
                       parameter_snapshots: Any, report: Any, *,
                       top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    _top_k(top_k)
    if not isinstance(profile, dict) or not isinstance(report, dict):
        raise ValueError("Inspection requires the original generation profile and receipt")
    program, profile, token_ids, parameter_snapshots, report = copy.deepcopy(
        (program, profile, token_ids, parameter_snapshots, report))
    sources = _sources()
    backend = _backend(profile)
    replay = backend.execute_generation(program, profile, token_ids, parameter_snapshots,
                                        retain_steps=report.get("trace_retained"))
    if canonical_json(replay) != canonical_json(report):
        raise ValueError("Generation receipt failed complete candidate replay before inspection")
    rows = []
    for row, row_report, child_batch, batch_trace in _row_sources(replay, profile["profile_id"]):
        steps = [_step_summary(child, child_batch, index, row_report["trace"][index], batch_trace, top_k)
                 for index, child in enumerate(row_report["step_reports"])]
        fixed = row_report["profile"]["profile_id"] == generation.PROFILE_ID
        rows.append({"row_index": row, "input_token_ids": copy.deepcopy(token_ids[row]),
                     "generated_token_ids": copy.deepcopy(row_report["generated_token_ids"][child_batch]),
                     "final_token_ids": copy.deepcopy(row_report["final_token_ids"][child_batch]),
                     "termination_reason": "fixed_steps" if fixed else row_report["termination_reason"],
                     "eos_token_id": None if fixed else row_report["eos_token_id"],
                     "steps": steps})
    if sources != _sources():
        raise ValueError("Inspection source changed during execution")
    body = {"schema_version": 1, "status": "candidate_replay_verified_generation_inspected",
            "profile_id": PROFILE_ID,
            "scope": "Exact finite BF16 logit ordering from replay-verified bounded candidate generation. This reports numerical observations, not semantic reasoning, causal attribution or deployed-backend correspondence.",
            "program_sha256": program["program_sha256"],
            "generation_profile_sha256": profile["profile_sha256"],
            "source_generation_execution_sha256": replay["execution_sha256"],
            "source_generation_trace_root_sha256": replay["trace_root_sha256"],
            "source_generation_trace_final_sha256": replay["trace_final_sha256"],
            "source_sha256": sources, "top_k": top_k,
            "ranking_rule": "descending_exact_finite_bfloat16_numeric_value_then_increasing_vocabulary_index",
            "value_display_rule": "exact_rational_numerator_denominator_and_original_bfloat16_bits",
            "maximum_tie_count_rule": "count_all_vocabulary_entries_equal_to_the_numeric_maximum_not_only_top_k",
            "rows": rows, "candidate_replay_verified": True,
            "native_comparison_performed": False, "framework_arithmetic_fallback_used": False,
            "tokenizer_decode_performed": False, "semantic_interpretation_established": False,
            "causal_attribution_established": False, "primitive_semantics_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "inspection_sha256")


def verify_inspection(program: Any, profile: Any, token_ids: Any,
                      parameter_snapshots: Any, report: Any, inspection: Any, *,
                      top_k: int = DEFAULT_TOP_K) -> dict[str, bool]:
    verdict = {"valid": False, "global_exactness_activation_allowed": False}
    if not isinstance(inspection, dict):
        return verdict
    try:
        expected = inspect_generation(program, profile, token_ids, parameter_snapshots, report, top_k=top_k)
        return {**verdict, "valid": canonical_json(expected) == canonical_json(inspection)}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return verdict
