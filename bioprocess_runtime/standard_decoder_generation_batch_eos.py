from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from . import standard_decoder_cone as v1
from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_generation as generation
from . import standard_decoder_generation_eos as eos
from . import standard_decoder_execution as instruction
from . import standard_decoder_layout as layout
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-independent-row-eos-generation-v18"
MAX_BATCH_ROWS = 8
MAX_TOTAL_INSTRUCTIONS = generation.MAX_TOTAL_INSTRUCTIONS
MAX_TOTAL_MATRIX_SCALAR_PRODUCTS = generation.MAX_TOTAL_MATRIX_SCALAR_PRODUCTS
MAX_TOTAL_OUTPUT_ELEMENTS = generation.MAX_TOTAL_OUTPUT_ELEMENTS
MAX_FINAL_TOKEN_VALUES = generation.MAX_FINAL_TOKEN_VALUES
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

COUNT_FIELDS = ("instruction_executions", "matrix_scalar_products",
                "decoder_output_elements", "token_history_elements",
                "generated_token_elements", "total_output_elements",
                "selection_comparisons", "softcap_taylor_term_budget")


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Batch EOS generation source changed after import")
    return {**eos._sources(), **layout._sources(),
            Path(__file__).name: digest}


def _combine_counts(row_counts: list[dict[str, int]],
                    root_values: int) -> dict[str, int]:
    totals = {key: sum(counts[key] for counts in row_counts)
              for key in COUNT_FIELDS}
    totals["token_history_elements"] += root_values
    totals["total_output_elements"] += root_values
    return totals


def make_generation_profile(program: Any, bindings: dict[str, int],
                            max_steps: int,
                            eos_token_ids: Any) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Batch EOS generation requires an intact verified IR")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Batch EOS generation bindings must be exactly the positive integers B and S")
    batch, seq = bindings["B"], bindings["S"]
    if batch > MAX_BATCH_ROWS:
        raise ValueError("Batch EOS generation admits at most 8 rows")
    if type(max_steps) is not int or not 1 <= max_steps <= generation.MAX_GENERATION_STEPS:
        raise ValueError("Batch EOS generation requires an integer step bound between 1 and 8")
    if batch * (seq + max_steps) > MAX_FINAL_TOKEN_VALUES:
        raise ValueError("Final token history exceeds the generation element limit")
    declaration = program["tensors"].get("input_ids")
    if declaration is None or declaration["shape"] != ["B", "S"] or declaration["dtype"] != "torch.int64":
        raise ValueError("Batch EOS generation requires the declared int64 input token matrix")
    row_profile = eos.make_generation_profile(
        program, {"B": 1, "S": seq}, max_steps, eos_token_ids)
    eos_ids = list(row_profile["eos_token_ids"])
    worst = _combine_counts(
        [row_profile["worst_case_counts"] for _ in range(batch)],
        batch * seq)
    if (worst["instruction_executions"] > MAX_TOTAL_INSTRUCTIONS
            or worst["matrix_scalar_products"] > MAX_TOTAL_MATRIX_SCALAR_PRODUCTS
            or worst["total_output_elements"] > MAX_TOTAL_OUTPUT_ELEMENTS):
        raise ValueError("Batch EOS generation request exceeds the aggregate execution budgets")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Independent-row autoregressive generation where each batch row runs the v17 single-row EOS profile sequentially in increasing input index with full recompute. Shared caller-supplied EOS IDs apply to every row. No padding, dummy finished-row calls, KV cache, sampling, tokenizer decode or numerical/backend qualification.",
            "program_sha256": program["program_sha256"],
            "bindings": copy.deepcopy(bindings), "max_steps": max_steps,
            "eos_token_ids": eos_ids,
            "backend_profile_id": row_profile["backend_profile_id"],
            "row_profile": row_profile,
            "parameter_commitments": copy.deepcopy(
                row_profile["parameter_commitments"]),
            "initial_history_shape": [batch, seq],
            "max_final_history_token_values": batch * (seq + max_steps),
            "batch_root_token_values": batch * seq,
            "worst_case_counts": worst,
            "limits": {"max_batch_rows": MAX_BATCH_ROWS,
                       "max_generation_steps": generation.MAX_GENERATION_STEPS,
                       "max_final_token_values": MAX_FINAL_TOKEN_VALUES,
                       "max_total_instructions": MAX_TOTAL_INSTRUCTIONS,
                       "max_total_matrix_scalar_products": MAX_TOTAL_MATRIX_SCALAR_PRODUCTS,
                       "max_total_output_elements": MAX_TOTAL_OUTPUT_ELEMENTS},
            "row_extraction_rule": "copy_initial_B_S_row_b_to_1_S_without_arithmetic",
            "row_execution_order": "increasing_input_row_index_with_independent_full_recompute",
            "output_layout": "ragged_per_row_int64_snapshots_without_padding",
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_generation_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def _check_child_receipt(child: Any, row_profile: dict[str, Any],
                         extracted: dict[str, Any], input_row: list[int],
                         max_steps: int, eos_ids: set,
                         vocab: int) -> int:
    if not isinstance(child, dict):
        raise ValueError("Row execution returned a non-object receipt")
    sealed = {key: value for key, value in child.items()
              if key != "execution_sha256"}
    if instruction._seal(copy.deepcopy(sealed), "execution_sha256")["execution_sha256"] != child.get("execution_sha256"):
        raise ValueError("Row receipt failed its own sealed execution hash")
    for key in ("primitive_semantics_qualified",
                "full_generation_qualified", "full_model_qualified",
                "deployed_backend_correspondence_established",
                "global_exactness_activation_allowed",
                "native_comparison_performed",
                "framework_arithmetic_fallback_used", "kv_cache_used",
                "sampling_used", "cached_activation_inputs_used"):
        if child.get(key) is not False:
            raise ValueError("Row receipt carries an inadmissible flag")
    if child.get("eos_stopping_used") is not True:
        raise ValueError("Row receipt must record EOS stopping semantics")
    if canonical_json(child.get("profile")) != canonical_json(row_profile):
        raise ValueError("Row receipt profile does not match the bound v17 profile")
    descriptor = child["initial_token_descriptor"]
    for key in ("dtype", "shape", "numel", "sha256"):
        if descriptor[key] != extracted[key]:
            raise ValueError("Row receipt root does not match the extracted input row")
    if child["trace_root_sha256"] != extracted["sha256"]:
        raise ValueError("Row receipt trace root does not match the extracted input row")
    completed = child["steps_completed"]
    if type(completed) is not int or not 1 <= completed <= max_steps:
        raise ValueError("Row receipt step count is outside the admitted bound")
    generated = child["generated_token_ids"]
    final = child["final_token_ids"]
    if canonical_json(child["generated_token_snapshot"]) != canonical_json(layout.make_int64_snapshot(generated, [1, completed])) or canonical_json(child["final_token_snapshot"]) != canonical_json(layout.make_int64_snapshot(final, [1, len(input_row) + completed])):
        raise ValueError("Row receipt snapshots failed canonical int64 sealing")
    if final[0] != input_row + generated[0]:
        raise ValueError("Row receipt final history is not the input row plus generated row")
    if any(type(value) is not int or not 0 <= value < vocab for value in generated[0]):
        raise ValueError("Generated row tokens must be in-vocabulary integers")
    if canonical_json(child["actual_counts"]) != canonical_json(eos._counts(row_profile["planned_generation_profile"], completed)):
        raise ValueError("Row receipt actual counts do not match completed declared work")
    if len(child["trace"]) != completed or child["trace"][-1]["trace_sha256"] != child["trace_final_sha256"]:
        raise ValueError("Row receipt trace does not match completed steps")
    if type(child["stopped_on_eos"]) is not bool:
        raise ValueError("Row receipt stop flag must be a strict boolean")
    stopped = child["stopped_on_eos"]
    if stopped != (generated[0][-1] in eos_ids) or any(value in eos_ids for value in generated[0][:-1]):
        raise ValueError("Row receipt EOS termination is inconsistent")
    if not stopped and completed != max_steps:
        raise ValueError("Row receipt ended early without an EOS stop")
    eos_id = child["eos_token_id"]
    if stopped:
        if type(eos_id) is not int or eos_id != generated[0][-1]:
            raise ValueError("Row receipt EOS token ID is inconsistent")
    elif eos_id is not None:
        raise ValueError("Row receipt EOS token ID is inconsistent")
    if child["termination_reason"] != ("eos" if stopped else "max_steps"):
        raise ValueError("Row receipt termination summary is inconsistent")
    return completed


def execute_generation(program: Any, profile: Any, token_ids: Any,
                       parameter_snapshots: Any, *,
                       retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid batch EOS generation profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_generation_profile(
        program, profile.get("bindings"), profile.get("max_steps"),
        profile.get("eos_token_ids"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Batch EOS generation profile failed source/program/binding sealing")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Generation bank must exactly cover reached parameters; cached logits, histories or token IDs are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    batch, seq, max_steps = (profile["bindings"]["B"],
                             profile["bindings"]["S"],
                             profile["max_steps"])
    eos_ids = set(profile["eos_token_ids"])
    vocab = program["configuration"]["vocabulary_size"]
    token_descriptor = v1._tokens(token_ids, {"bindings": {"B": batch, "S": seq}, "vocabulary_size": vocab})
    batch_history = layout.make_int64_snapshot(token_ids, token_descriptor["shape"])
    batch_descriptor = {key: value for key, value in batch_history.items() if key != "bits"}
    row_profile = profile["row_profile"]
    records, row_reports = [], []
    generated_rows, final_rows = [], []
    generated_snapshots, final_snapshots = [], []
    steps_per_row, reasons, eos_per_row = [], [], []
    previous = batch_history["sha256"]
    for row in range(batch):
        input_row = copy.deepcopy(token_ids[row])
        extracted = layout.make_int64_snapshot([input_row], [1, seq])
        child = eos.execute_generation(program, row_profile, [copy.deepcopy(token_ids[row])], snapshots, retain_steps=retain_steps)
        completed = _check_child_receipt(child, row_profile, extracted, input_row, max_steps, eos_ids, vocab)
        records.append(instruction._seal({"row_index": row,
                                         "batch_profile_sha256": profile["profile_sha256"],
                                         "previous_batch_trace_sha256": previous,
                                         "initial_batch_descriptor": batch_descriptor,
                                         "row_extraction_rule": profile["row_extraction_rule"],
                                         "input_row_descriptor": {key: value for key, value in extracted.items() if key != "bits"},
                                         "row_profile_sha256": row_profile["profile_sha256"],
                                         "row_execution_sha256": child["execution_sha256"],
                                         "row_trace_root_sha256": child["trace_root_sha256"],
                                         "row_trace_final_sha256": child["trace_final_sha256"],
                                         "generated_row_descriptor": {key: value for key, value in child["generated_token_snapshot"].items() if key != "bits"},
                                         "final_row_descriptor": {key: value for key, value in child["final_token_snapshot"].items() if key != "bits"},
                                         "termination_reason": child["termination_reason"],
                                         "steps_completed": completed}, "trace_sha256"))
        row_reports.append(child)
        generated_rows.append(child["generated_token_ids"][0])
        final_rows.append(child["final_token_ids"][0])
        generated_snapshots.append(child["generated_token_snapshot"])
        final_snapshots.append(child["final_token_snapshot"])
        steps_per_row.append(completed)
        reasons.append(child["termination_reason"])
        eos_per_row.append(child["eos_token_id"])
        previous = records[-1]["trace_sha256"]
    if profile["source_sha256"] != _sources():
        raise ValueError("Batch EOS generation source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_independent_row_eos_generation_executed_uncompared",
            "profile": profile,
            "initial_token_descriptor": token_descriptor,
            "parameter_descriptors": parameter_descriptors,
            "row_reports": row_reports,
            "generated_token_ids": generated_rows,
            "final_token_ids": final_rows,
            "row_generated_token_snapshots": generated_snapshots,
            "row_final_token_snapshots": final_snapshots,
            "steps_completed_per_row": steps_per_row,
            "termination_reasons": reasons,
            "eos_token_ids_per_row": eos_per_row,
            "rows_completed": batch,
            "total_decoder_steps": sum(steps_per_row),
            "trace": records,
            "trace_root_sha256": token_descriptor["sha256"],
            "trace_final_sha256": records[-1]["trace_sha256"],
            "actual_counts": _combine_counts(
                [child["actual_counts"] for child in row_reports],
                batch * seq),
            "actual_counts_scope": "derived_declared_work_for_completed_rows_including_batch_root_not_measured_native_kernel_work",
            "trace_retained": retain_steps,
            "independent_row_execution": True, "no_padding_used": True,
            "each_row_executed_once": True,
            "full_recompute_each_step": True, "eos_stopping_used": True,
            "kv_cache_used": False, "cached_activation_inputs_used": False,
            "sampling_used": False,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_generation_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_generation(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_generation(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return {"valid": False, "global_exactness_activation_allowed": False}
