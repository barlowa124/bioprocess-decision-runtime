from __future__ import annotations

import copy
import hashlib
import math
import re
import struct
from pathlib import Path
from typing import Any

from . import standard_decoder_execution as instruction
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-cone-v1"
SUPPORTED = {"EMBEDDING", "RMS_NORM_PLAIN", "LINEAR_BIAS", "SILU"}
MAX_TOKEN_COUNT = 4096
MAX_EMBEDDING_TABLE_ELEMENTS = 65536
MAX_EMBEDDING_OUTPUT_ELEMENTS = 65536
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected execution source changed after import")
    return {**instruction._sources(), Path(__file__).name: digest}


def _nodes(program: Any, target: str) -> list[dict[str, Any]]:
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (TypeError, ValueError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Connected execution requires an intact verified IR")
    if not isinstance(target, str) or target == "input_ids" or target not in program["tensors"]:
        raise ValueError("Target must name a produced IR tensor")
    needed, nodes = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            nodes.append(node)
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    nodes.reverse()
    if needed != {"input_ids"}:
        raise ValueError("Target dependency cone is not rooted at token inputs")
    missing = sorted({node["opcode"] for node in nodes} - SUPPORTED)
    if missing:
        raise ValueError("Unsupported connected opcodes: " + ", ".join(missing))
    available = {"input_ids"}
    for node in nodes:
        if any(name not in available for name in node["inputs"]) or available.intersection(node["outputs"]):
            raise ValueError("Missing producer or duplicate write in connected target cone")
        available.update(node["outputs"])
    return nodes


def make_connected_profile(program: Any, target: str,
                           bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    nodes = _nodes(program, target)
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Bindings must contain positive integer B and S")
    if bindings["B"] * bindings["S"] > MAX_TOKEN_COUNT:
        raise ValueError("Token count exceeds the connected profile limit")
    if program["configuration"]["dtype"] != instruction.DTYPE or program["tensors"]["input_ids"] != {"shape": ["B", "S"], "dtype": "torch.int64", "producer": "EXTERNAL"}:
        raise ValueError("Connected profile requires BF16 IR and the declared token root")
    vocabulary = program["configuration"]["vocabulary_size"]
    hidden = program["configuration"]["hidden_size"]
    if type(vocabulary) is not int or vocabulary <= 0 or type(hidden) is not int or hidden <= 0:
        raise ValueError("Invalid embedding geometry")
    profiles, commitments = {}, {}
    for node in nodes:
        if node["opcode"] == "EMBEDDING":
            refs = node["parameter_refs"]
            if node["inputs"] != ["input_ids"] or len(node["outputs"]) != 1 or len(refs) != 1 or node["attributes"] != {}:
                raise ValueError("Unsupported embedding instruction contract")
            shape = instruction._resolved(program, node["outputs"][0], bindings)
            table_shape = [vocabulary, hidden]
            if shape != [bindings["B"], bindings["S"], hidden]:
                raise ValueError("Embedding output shape differs from the token geometry")
            if vocabulary * hidden > MAX_EMBEDDING_TABLE_ELEMENTS or math.prod(shape) > MAX_EMBEDDING_OUTPUT_ELEMENTS:
                raise ValueError("Embedding geometry exceeds the connected profile limits")
            expected = program["parameter_commitments"][refs[0]]
            if set(expected) != {"shape", "dtype", "numel", "sha256"} or expected["shape"] != table_shape or expected["dtype"] != instruction.DTYPE or type(expected["numel"]) is not int or expected["numel"] != vocabulary * hidden or not isinstance(expected["sha256"], str) or re.fullmatch("[0-9a-f]{64}", expected["sha256"]) is None:
                raise ValueError("Embedding commitment does not match its IR geometry")
            instruction._shape(expected["shape"])
            profile = {"opcode": "EMBEDDING", "instruction_id": node["id"],
                       "instruction_sha256": node["instruction_sha256"],
                       "input_shape": [bindings["B"], bindings["S"]], "output_shape": shape,
                       "parameter_commitments": {refs[0]: copy.deepcopy(expected)},
                       "semantics": "exact_full_table_indexed_bfloat16_bits",
                       "target_domain_qualified": False}
        else:
            profile = instruction.make_instruction_profile(program, node["id"], bindings)
        profiles[node["id"]] = profile
        for name, commitment in profile["parameter_commitments"].items():
            if name in commitments and commitments[name] != commitment:
                raise ValueError("Conflicting reached parameter commitments")
            commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Fresh token-rooted execution of the selected supported dependency cone. No boundary activation input, original backend comparison, or full decoder qualification.",
            "program_sha256": program["program_sha256"], "target": target,
            "bindings": copy.deepcopy(bindings), "vocabulary_size": vocabulary,
            "required_instruction_ids": [node["id"] for node in nodes], "instruction_profiles": profiles,
            "parameter_commitments": commitments,
            "limits": {"max_tokens": MAX_TOKEN_COUNT, "max_embedding_table_elements": MAX_EMBEDDING_TABLE_ELEMENTS,
                       "max_embedding_output_elements": MAX_EMBEDDING_OUTPUT_ELEMENTS},
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def _tokens(value: Any, profile: dict[str, Any]) -> dict[str, Any]:
    shape = [profile["bindings"]["B"], profile["bindings"]["S"]]
    if not isinstance(value, list) or len(value) != shape[0] or any(not isinstance(row, list) or len(row) != shape[1] for row in value):
        raise ValueError("Token IDs must match the declared batch and sequence dimensions")
    if any(type(token) is not int or not 0 <= token < profile["vocabulary_size"] for row in value for token in row):
        raise ValueError("Token IDs must be integers inside the frozen vocabulary")
    raw = b"".join(struct.pack("<q", token) for row in value for token in row)
    metadata = f"{tuple(shape)}|torch.int64|torch.strided".encode()
    return {"dtype": "torch.int64", "shape": shape, "numel": math.prod(shape),
            "sha256": hashlib.sha256(metadata + raw).hexdigest()}


def execute_connected(program: Any, profile: Any, token_ids: Any,
                      parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid connected execution profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected profile failed source/program/target binding")
    token_descriptor = _tokens(token_ids, profile)
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Snapshot bank must exactly cover reached parameters; boundary activations are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {}
    for name, commitment in profile["parameter_commitments"].items():
        _, descriptor = instruction._snapshot(snapshots[name], commitment["shape"])
        if descriptor["sha256"] != commitment["sha256"]:
            raise ValueError("Parameter bytes do not match the frozen connected IR")
        parameter_descriptors[name] = descriptor
    states, descriptors, traces, operation_reports = {}, {"input_ids": token_descriptor}, [], {}
    previous = token_descriptor["sha256"]
    for node in _nodes(program, profile["target"]):
        node_profile = profile["instruction_profiles"][node["id"]]
        if node["opcode"] == "EMBEDDING":
            table = snapshots[node["parameter_refs"][0]]["bits"]
            bits = [[copy.deepcopy(table[token]) for token in row] for row in token_ids]
            output = instruction.make_bfloat16_snapshot(bits, node_profile["output_shape"])
            generated = {node["outputs"][0]: output}
            operation_hash = None
        else:
            report = instruction.execute_candidate_instruction(
                program, node_profile, {name: states[name] for name in node["inputs"]},
                {name: snapshots[name] for name in node["parameter_refs"]}, retain_steps=retain_steps)
            generated = report["output_snapshots"]
            operation_reports[node["id"]] = report
            operation_hash = report["execution_sha256"]
        states.update(generated)
        output_descriptors = {name: {key: value for key, value in snapshot.items() if key != "bits"}
                              for name, snapshot in generated.items()}
        record = instruction._seal({"instruction_id": node["id"], "opcode": node["opcode"],
                                   "instruction_sha256": node["instruction_sha256"],
                                   "connected_profile_sha256": profile["profile_sha256"],
                                   "previous_trace_sha256": previous,
                                   "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                                   "outputs": output_descriptors, "operation_report_sha256": operation_hash}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        descriptors.update(output_descriptors)
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected source binding changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_cone_executed_uncompared",
            "profile": profile, "root_token_descriptor": token_descriptor,
            "parameter_descriptors": parameter_descriptors, "trace": traces,
            "trace_root_sha256": token_descriptor["sha256"], "trace_final_sha256": previous,
            "operation_reports": operation_reports,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any,
                     parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots,
                                     retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report),
                "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
