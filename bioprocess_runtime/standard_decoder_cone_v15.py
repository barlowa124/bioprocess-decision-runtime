from __future__ import annotations

import copy
import hashlib
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_cone_v13 as v13
from . import standard_decoder_execution as instruction
from . import standard_decoder_selection as selection
from . import standard_decoder_softcap as softcap
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-final-softcap-selection-v15"
TARGETS = {"logits.final", "selected_token_id"}
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v15 source changed after import")
    return {**v13._sources(), **softcap._sources(), **selection._sources(),
            Path(__file__).name: digest}


def _cap_bits(value):
    if type(value) not in (int, float) or value <= 0 or (type(value) is float and not math.isfinite(value)):
        raise ValueError('Final softcap must be positive and finite')
    exact = Fraction(value)
    bits = softcap.linear._finite_f32(softcap.f32.encode_float32_rne(exact))
    if softcap.f32.decode_finite_float32(bits)[0] != exact:
        raise ValueError('Final softcap must be exactly representable in FP32')
    return bits


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid or not isinstance(target, str) or target not in TARGETS or target not in program["tensors"]:
        raise ValueError("V15 requires intact IR and a final softcap output or its selected token")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("V15 bindings must be exactly the positive integers B and S")
    batch, vocab = bindings["B"], program["configuration"]["vocabulary_size"]
    logits_shape = [batch, 1, vocab]
    if "logits.last" not in program["tensors"] or "logits.final" not in program["tensors"] or instruction._resolved(program, "logits.last", bindings) != logits_shape or instruction._resolved(program, "logits.final", bindings) != logits_shape:
        raise ValueError("Final softcap operands must be resolved BF16 [B,1,V] tensors")
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    cap_node = producers.get("logits.final")
    if cap_node is None or cap_node["opcode"] != "SOFTCAP" or cap_node["inputs"] != ["logits.last"] or cap_node["outputs"] != ["logits.final"] or cap_node["parameter_refs"] or cap_node["layer"] is not None or set(cap_node["attributes"]) != {"cap"}:
        raise ValueError("V15 requires a genuine final SOFTCAP of raw last logits")
    cap_bits = _cap_bits(cap_node["attributes"]["cap"])
    suffix = [cap_node]
    if target == "selected_token_id":
        declaration = program["tensors"][target]
        if declaration["shape"] != ["B"] or declaration["dtype"] != "torch.int64":
            raise ValueError("Selected token IDs must have the declared int64 batch-vector shape")
        argmax_node = producers.get(target)
        if argmax_node is None or argmax_node["opcode"] != "ARGMAX" or argmax_node["inputs"] != ["logits.final"] or argmax_node["outputs"] != [target] or argmax_node["parameter_refs"] or argmax_node["layer"] is not None or argmax_node["attributes"] != {"axis": -1} or type(argmax_node["attributes"].get("axis")) is not int:
            raise ValueError("V15 selection requires direct ARGMAX of capped final logits")
        suffix.append(argmax_node)
    if batch * vocab > softcap.MAX_ELEMENTS or (target == "selected_token_id" and batch * vocab > selection.MAX_LOGIT_VALUES):
        raise ValueError("Final softcap logit geometry exceeds the bounded candidate domains")
    prefix = v13.make_connected_profile(program, "logits.last", bindings)
    identifiers = prefix["required_instruction_ids"] + [node["id"] for node in suffix]
    needed, canonical_ids = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            canonical_ids.append(node["id"])
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    canonical_ids.reverse()
    if needed != {"input_ids"} or len(set(identifiers)) != len(identifiers) or identifiers != canonical_ids:
        raise ValueError("Final softcap cone must contain exactly its fresh raw-logit prefix and declared suffix")
    output_elements = prefix["tensor_output_elements"] + batch * vocab + (batch if target == "selected_token_id" else 0)
    limits = copy.deepcopy(prefix["limits"])
    if len(identifiers) > limits["max_instructions"] or prefix["matrix_scalar_products"] > limits["max_matrix_scalar_products"] or output_elements > limits["max_output_elements"]:
        raise ValueError("Final softcap cone exceeds the inherited aggregate budgets")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "One fresh complete raw-logit prefix, one bounded final SOFTCAP on the fresh logits and an optional finite BF16 lowest-index ARGMAX. No attention softcap, sampling, multi-step generation or numerical/backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "required_instruction_ids": identifiers, "canonical_required_instruction_ids": canonical_ids,
            "evaluation_order": "one_fresh_v13_raw_logit_prefix_then_bounded_final_softcap_then_optional_exact_numeric_argmax",
            "prefix_profile": prefix, "suffix_instructions": copy.deepcopy(suffix),
            "softcap_profile": copy.deepcopy(softcap.PROFILE),
            "selection_profile": copy.deepcopy(selection.PROFILE) if target == "selected_token_id" else None,
            "cap_f32_bits": cap_bits,
            "cap_binding_rule": "positive_exactly_representable_finite_float32_without_scalar_rounding",
            "layout_rule": "copy_B_1_V_to_B_V_and_restore_B_1_V_without_arithmetic",
            "softcap_execution_limits": {"max_elements": softcap.MAX_ELEMENTS, "max_terms": softcap.MAX_TAYLOR_TERMS},
            "softcap_values": batch * vocab, "softcap_taylor_term_budget": batch * vocab * softcap.MAX_TAYLOR_TERMS,
            "selection_comparisons": batch * (vocab - 1) if target == "selected_token_id" else 0,
            "parameter_commitments": copy.deepcopy(prefix["parameter_commitments"]),
            "logits_shape": logits_shape, "output_shape": logits_shape if target == "logits.final" else [batch],
            "limits": limits, "matrix_scalar_products": prefix["matrix_scalar_products"],
            "tensor_output_elements": output_elements, "source_sha256": _sources(),
            "primitive_semantics_qualified": False, "full_softcap_qualified": False,
            "full_selection_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v15 final-softcap profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v15 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V15 bank must exactly cover reached parameters; cached logits or token IDs are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    prefix = v13.execute_connected(program, profile["prefix_profile"], token_ids, snapshots, retain_steps=retain_steps)
    raw = prefix["target_snapshot"]
    instruction._snapshot(raw, profile["logits_shape"])
    flattened = [batch[0] for batch in raw["bits"]]
    cap_node = profile["suffix_instructions"][0]
    capped = softcap.softcap_candidate(flattened, profile["cap_f32_bits"], retain_steps=retain_steps, **profile["softcap_execution_limits"])
    capped_snapshot = instruction.make_bfloat16_snapshot([[row] for row in capped["output_bits"]], profile["logits_shape"])
    raw_descriptor = {key: value for key, value in raw.items() if key != "bits"}
    capped_descriptor = {key: value for key, value in capped_snapshot.items() if key != "bits"}
    records = [instruction._seal({"instruction_id": cap_node["id"], "opcode": "SOFTCAP",
                                 "instruction_sha256": cap_node["instruction_sha256"],
                                 "connected_profile_sha256": profile["profile_sha256"],
                                 "prefix_execution_sha256": prefix["execution_sha256"],
                                 "previous_trace_sha256": prefix["trace_final_sha256"],
                                 "inputs": {"logits.last": raw_descriptor}, "parameters": {},
                                 "outputs": {"logits.final": capped_descriptor},
                                 "candidate_result_sha256": capped["result_sha256"]}, "trace_sha256")]
    operations = {cap_node["id"]: capped}
    target_snapshot = capped_snapshot
    selected = None
    if profile["target"] == "selected_token_id":
        argmax_node = profile["suffix_instructions"][1]
        selected = selection.argmax_candidate(capped_snapshot["bits"], retain_steps=retain_steps)
        output = selected["output_snapshot"]
        records.append(instruction._seal({"instruction_id": argmax_node["id"], "opcode": "ARGMAX",
                                         "instruction_sha256": argmax_node["instruction_sha256"],
                                         "connected_profile_sha256": profile["profile_sha256"],
                                         "prefix_execution_sha256": prefix["execution_sha256"],
                                         "previous_trace_sha256": records[-1]["trace_sha256"],
                                         "inputs": {"logits.final": capped_descriptor}, "parameters": {},
                                         "outputs": {profile["target"]: {key: value for key, value in output.items() if key != "bits"}},
                                         "candidate_result_sha256": selected["result_sha256"]}, "trace_sha256"))
        operations[argmax_node["id"]] = selected
        target_snapshot = output
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v15 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_final_softcap_executed_uncompared",
            "profile": profile, "prefix_execution": prefix, "operation_reports": operations,
            "root_token_descriptor": prefix["root_token_descriptor"], "parameter_descriptors": parameter_descriptors,
            "trace": prefix["trace"] + records, "trace_root_sha256": prefix["trace_root_sha256"],
            "trace_final_sha256": records[-1]["trace_sha256"],
            "softcap_output_snapshot": capped_snapshot, "target_snapshot": target_snapshot,
            "trace_retained": retain_steps, "raw_logits_reused_from_same_fresh_prefix": True,
            "capped_logits_generated_in_this_run": True,
            "token_selection_generated_in_this_run": profile["target"] == "selected_token_id",
            "all_model_layers_executed": True, "each_reached_instruction_executed_once": True,
            "prefix_trace_original_profile_binding_preserved": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_softcap_qualified": False,
            "full_selection_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    if selected is not None:
        body["selected_token_ids"] = selected["selected_token_ids"]
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return {"valid": False, "global_exactness_activation_allowed": False}
