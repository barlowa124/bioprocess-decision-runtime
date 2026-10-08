from __future__ import annotations

import copy
import hashlib
import math
import re
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import gemma_float_semantics as bf16
from . import gemma_ir as ir
from . import gemma_reduction_semantics as f32
from . import serialization
from . import standard_decoder_norm as norm
from . import standard_decoder_primitives as linear
from . import standard_decoder_silu as silu
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-instruction-candidate-v1"
SNAPSHOT_FORMAT = "bfloat16_tensor_bits_le_v1"
DTYPE = "torch.bfloat16"
CANDIDATES = {"LINEAR_BIAS": linear, "RMS_NORM_PLAIN": norm, "SILU": silu}
_SOURCE_FILES = (__file__, ir.__file__, linear.__file__, norm.__file__, silu.__file__,
                 bf16.__file__, f32.__file__, serialization.__file__)
_IMPORTED_SOURCES = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                     for path in _SOURCE_FILES}


def _seal(body: dict[str, Any], key: str) -> dict[str, Any]:
    return {**body, key: hashlib.sha256(canonical_json(body).encode()).hexdigest()}


def _sources() -> dict[str, str]:
    actual = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
              for path in _SOURCE_FILES}
    if actual != _IMPORTED_SOURCES:
        raise ValueError("Instruction execution source changed after import")
    return actual


def _shape(shape: Any) -> list[int]:
    if not isinstance(shape, list) or not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError("Snapshot shape must contain positive integer dimensions")
    return shape


def _flatten(bits: Any, shape: list[int]) -> list[int]:
    if not shape:
        bf16.decode_finite_bfloat16(bits)
        if type(bits) is not int:
            raise ValueError("Snapshot bits must be integers")
        return [bits]
    if not isinstance(bits, list) or len(bits) != shape[0]:
        raise ValueError("Snapshot bits do not match their shape")
    return [item for child in bits for item in _flatten(child, shape[1:])]


def _reshape(flat: list[int], shape: list[int]) -> Any:
    if len(shape) == 1:
        return flat[:]
    stride = math.prod(shape[1:])
    return [_reshape(flat[index * stride:(index + 1) * stride], shape[1:])
            for index in range(shape[0])]


def make_bfloat16_snapshot(bits: Any, shape: list[int]) -> dict[str, Any]:
    shape = _shape(copy.deepcopy(shape))
    bits = copy.deepcopy(bits)
    flat = _flatten(bits, shape)
    metadata = f"{tuple(shape)}|{DTYPE}|torch.strided".encode()
    raw = b"".join(struct.pack("<H", value) for value in flat)
    return {"format": SNAPSHOT_FORMAT, "shape": shape, "dtype": DTYPE,
            "numel": len(flat), "sha256": hashlib.sha256(metadata + raw).hexdigest(), "bits": bits}


def _snapshot(value: Any, shape: list[int]) -> tuple[list[int], dict[str, Any]]:
    if not isinstance(value, dict) or set(value) != {"format", "shape", "dtype", "numel", "sha256", "bits"}:
        raise ValueError("Malformed BF16 tensor snapshot")
    if value["shape"] != shape or type(value["numel"]) is not int:
        raise ValueError("Snapshot shape or element count mismatch")
    expected = make_bfloat16_snapshot(value["bits"], value["shape"])
    if canonical_json(value) != canonical_json(expected):
        raise ValueError("Snapshot descriptor or byte commitment mismatch")
    descriptor = {key: item for key, item in expected.items() if key != "bits"}
    return _flatten(expected["bits"], shape), descriptor


def _resolved(program: dict[str, Any], name: str, bindings: dict[str, int]) -> list[int]:
    declaration = program["tensors"][name]
    if declaration["dtype"] != DTYPE:
        raise ValueError("Candidate instruction tensors must use BF16")
    return _shape([bindings[dimension] if isinstance(dimension, str) else dimension
                   for dimension in declaration["shape"]])


def _epsilon_bits(value: Any) -> int:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("RMS epsilon must be positive and finite")
    bits = linear._finite_f32(f32.encode_float32_rne(Fraction(value)))
    if f32.decode_finite_float32(bits)[0] <= 0:
        raise ValueError("RMS epsilon underflows outside the candidate domain")
    return bits


def make_instruction_profile(program: Any, instruction_id: str,
                             bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = ir.verify_gemma_ir(program).get("valid")
    except (TypeError, ValueError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Candidate execution requires an intact verified IR")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Bindings must contain positive integer B and S")
    if not isinstance(instruction_id, str):
        raise ValueError("Instruction ID must be a string")
    matches = [node for node in program["instructions"] if node["id"] == instruction_id]
    if len(matches) != 1 or matches[0]["opcode"] not in CANDIDATES:
        raise ValueError("Instruction has no registered standalone candidate")
    node = matches[0]
    opcode, refs, attributes = node["opcode"], node["parameter_refs"], node["attributes"]
    if len(node["inputs"]) != 1 or len(node["outputs"]) != 1 or len(set(refs)) != len(refs):
        raise ValueError("Unsupported candidate instruction arity")
    if program["configuration"]["dtype"] != DTYPE:
        raise ValueError("Candidate execution profile requires BF16 IR")
    input_shape = _resolved(program, node["inputs"][0], bindings)
    output_shape = _resolved(program, node["outputs"][0], bindings)
    width, rows = input_shape[-1], math.prod(input_shape[:-1])
    epsilon_bits = None
    if opcode == "LINEAR_BIAS":
        if attributes != {} or len(refs) != 2 or output_shape[:-1] != input_shape[:-1]:
            raise ValueError("Unsupported LINEAR_BIAS contract")
        shapes = [output_shape[-1], width], [output_shape[-1]]
        limits = {"max_scalar_products": linear.DEFAULT_MAX_SCALAR_PRODUCTS}
        if rows * width * output_shape[-1] > limits["max_scalar_products"]:
            raise ValueError("Projection geometry exceeds the candidate work limit")
    else:
        if output_shape != input_shape:
            raise ValueError("Elementwise normalization or activation shape mismatch")
        if opcode == "RMS_NORM_PLAIN":
            if not isinstance(attributes, dict) or set(attributes) != {"epsilon"} or len(refs) != 1:
                raise ValueError("Unsupported RMS_NORM_PLAIN contract")
            epsilon_bits = _epsilon_bits(attributes["epsilon"])
            shapes = ([width],)
            limits = {"max_elements": norm.DEFAULT_MAX_ELEMENTS}
        else:
            if attributes != {} or refs:
                raise ValueError("Unsupported SILU contract")
            shapes = ()
            limits = {"max_elements": silu.DEFAULT_MAX_ELEMENTS, "max_terms": silu.MAX_TAYLOR_TERMS}
        if rows * width > limits["max_elements"]:
            raise ValueError("Input geometry exceeds the candidate work limit")
    commitments = {}
    for name, shape in zip(refs, shapes):
        commitment = program["parameter_commitments"][name]
        if set(commitment) != {"shape", "dtype", "numel", "sha256"} or commitment["shape"] != shape or commitment["dtype"] != DTYPE or type(commitment["numel"]) is not int or commitment["numel"] != math.prod(shape) or not isinstance(commitment["sha256"], str) or re.fullmatch("[0-9a-f]{64}", commitment["sha256"]) is None:
            raise ValueError("Parameter commitment does not match the candidate contract")
        _shape(commitment["shape"])
        commitments[name] = copy.deepcopy(commitment)
    candidate = CANDIDATES[opcode]
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Single IR instruction on caller-supplied boundary values. Upstream execution and deployed backend correspondence are unestablished.",
            "program_sha256": program["program_sha256"],
            "instruction_id": instruction_id, "instruction_sha256": node["instruction_sha256"],
            "opcode": opcode, "bindings": copy.deepcopy(bindings),
            "input_shapes": {node["inputs"][0]: input_shape},
            "output_shapes": {node["outputs"][0]: output_shape},
            "parameter_commitments": commitments,
            "epsilon_f32_bits": epsilon_bits,
            "candidate_profile": copy.deepcopy(candidate.PROFILE),
            "limits": limits, "tensor_byte_order": "little",
            "source_sha256": _sources(),
            "primitive_semantics_qualified": False,
            "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return _seal(body, "profile_sha256")


def execute_candidate_instruction(program: Any, profile: Any, input_snapshots: Any,
                                  parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid instruction execution profile or trace option")
    program = copy.deepcopy(program)
    profile = copy.deepcopy(profile)
    expected = make_instruction_profile(program, profile.get("instruction_id"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Instruction profile failed source/program/semantics binding")
    if not isinstance(input_snapshots, dict) or set(input_snapshots) != set(profile["input_shapes"]):
        raise ValueError("Input snapshots must exactly cover the selected instruction")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Parameter snapshots must exactly cover the selected instruction")
    inputs, parameters = copy.deepcopy(input_snapshots), copy.deepcopy(parameter_snapshots)
    input_name, input_shape = next(iter(profile["input_shapes"].items()))
    flat, input_descriptor = _snapshot(inputs[input_name], input_shape)
    width = input_shape[-1]
    rows = [flat[offset:offset + width] for offset in range(0, len(flat), width)]
    parameter_bits, parameter_descriptors = {}, {}
    for name, commitment in profile["parameter_commitments"].items():
        bits, descriptor = _snapshot(parameters[name], commitment["shape"])
        if descriptor["sha256"] != commitment["sha256"]:
            raise ValueError("Parameter bytes do not match the frozen IR commitment")
        parameter_bits[name] = _reshape(bits, commitment["shape"])
        parameter_descriptors[name] = descriptor
    node = next(node for node in program["instructions"] if node["id"] == profile["instruction_id"])
    refs = node["parameter_refs"]
    if profile["opcode"] == "LINEAR_BIAS":
        result = linear.linear_bias_candidate(rows, parameter_bits[refs[0]], parameter_bits[refs[1]], retain_steps=retain_steps, **profile["limits"])
    elif profile["opcode"] == "RMS_NORM_PLAIN":
        result = norm.rms_norm_plain_candidate(rows, parameter_bits[refs[0]], profile["epsilon_f32_bits"], retain_steps=retain_steps, **profile["limits"])
    else:
        result = silu.silu_candidate(rows, retain_steps=retain_steps, **profile["limits"])
    output_name, output_shape = next(iter(profile["output_shapes"].items()))
    output_flat = [bits for row in result["output_bits"] for bits in row]
    if len(output_flat) != math.prod(output_shape):
        raise ValueError("Candidate output does not match the declared IR shape")
    output = make_bfloat16_snapshot(_reshape(output_flat, output_shape), output_shape)
    if profile["source_sha256"] != _sources():
        raise ValueError("Instruction source binding changed during execution")
    trace = _seal({"instruction_id": node["id"], "instruction_sha256": node["instruction_sha256"],
                   "program_sha256": profile["program_sha256"], "profile_sha256": profile["profile_sha256"],
                   "inputs": {input_name: input_descriptor}, "parameters": parameter_descriptors,
                   "outputs": {output_name: {key: value for key, value in output.items() if key != "bits"}},
                   "candidate_result_sha256": result["result_sha256"]}, "trace_sha256")
    body = {"schema_version": 1, "status": "candidate_instruction_executed_uncompared",
            "profile": profile, "candidate_result": result,
            "output_snapshots": {output_name: output}, "trace": trace, "trace_retained": retain_steps,
            "input_origin": "caller_supplied_boundary_not_upstream_verified",
            "selected_parameter_snapshots_verified": True,
            "upstream_execution_established": False,
            "framework_arithmetic_fallback_used": False,
            "primitive_semantics_qualified": False,
            "full_model_qualified": False,
            "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return _seal(body, "execution_sha256")


def verify_candidate_instruction(program: Any, profile: Any, input_snapshots: Any,
                                 parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False}
    try:
        expected = execute_candidate_instruction(program, profile, input_snapshots, parameter_snapshots,
                                                 retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report),
                "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False}
