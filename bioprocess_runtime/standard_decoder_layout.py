from __future__ import annotations

import copy
import hashlib
import math
import struct
from pathlib import Path
from typing import Any

from . import standard_decoder_execution as core
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-coordinate-layout-v1"
SUPPORTED = {"ARANGE", "RESHAPE_TRANSPOSE_HEADS", "TRANSPOSE_RESHAPE_HEADS", "REPEAT_KV"}
MAX_LAYOUT_ELEMENTS = 65536
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Layout source changed after import")
    return {**core._sources(), Path(__file__).name: digest}


def make_int64_snapshot(bits: Any, shape: list[int]) -> dict[str, Any]:
    shape, bits = core._shape(copy.deepcopy(shape)), copy.deepcopy(bits)
    if math.prod(shape) > MAX_LAYOUT_ELEMENTS:
        raise ValueError("Integer tensor exceeds the layout element limit")

    def flatten(value, dimensions):
        if not dimensions:
            if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
                raise ValueError("Expected signed int64 tensor values")
            return [value]
        if not isinstance(value, list) or len(value) != dimensions[0]:
            raise ValueError("Integer tensor shape mismatch")
        return [item for child in value for item in flatten(child, dimensions[1:])]

    values = flatten(bits, shape)
    raw = b"".join(struct.pack("<q", value) for value in values)
    digest = hashlib.sha256(f"{tuple(shape)}|torch.int64|torch.strided".encode() + raw).hexdigest()
    return {"format": "int64_tensor_bits_le_v1", "dtype": "torch.int64", "shape": shape,
            "numel": len(values), "sha256": digest, "bits": bits}


def make_layout_profile(program: Any, instruction_id: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    if not core.ir.verify_gemma_ir(program).get("valid"):
        raise ValueError("Layout execution requires intact verified IR")
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Expected positive integer B and S bindings")
    nodes = [node for node in program["instructions"] if node["id"] == instruction_id]
    if len(nodes) != 1 or nodes[0]["opcode"] not in SUPPORTED:
        raise ValueError("No declared coordinate layout for the instruction")
    node = nodes[0]
    if len(node["inputs"]) != 1 or len(node["outputs"]) != 1 or node["parameter_refs"]:
        raise ValueError("Unsupported layout arity or parameter reference")
    input_name, output_name = node["inputs"][0], node["outputs"][0]
    attributes = node["attributes"]
    if node["opcode"] == "ARANGE":
        if input_name != "input_ids" or program["tensors"][input_name] != {"shape": ["B", "S"], "dtype": "torch.int64", "producer": "EXTERNAL"} or attributes != {"sequence_length": "S"}:
            raise ValueError("Unsupported position-index contract")
        input_shape, output_shape = [bindings["B"], bindings["S"]], [1, bindings["S"]]
        declaration = program["tensors"][output_name]
        if declaration["shape"] != [1, "S"] or declaration["dtype"] != "torch.int64":
            raise ValueError("Position-index output declaration mismatch")
    else:
        input_shape, output_shape = core._resolved(program, input_name, bindings), core._resolved(program, output_name, bindings)
        if node["opcode"] in {"RESHAPE_TRANSPOSE_HEADS", "TRANSPOSE_RESHAPE_HEADS"}:
            if not isinstance(attributes, dict) or set(attributes) != {"heads", "head_dimension"} or any(type(value) is not int or value <= 0 for value in attributes.values()):
                raise ValueError("Invalid head-layout attributes")
            heads, dimension = attributes["heads"], attributes["head_dimension"]
            flat = [bindings["B"], bindings["S"], heads * dimension]
            split = [bindings["B"], heads, bindings["S"], dimension]
            expected = (flat, split) if node["opcode"] == "RESHAPE_TRANSPOSE_HEADS" else (split, flat)
            if (input_shape, output_shape) != expected:
                raise ValueError("Head-layout shape/attribute disagreement")
        else:
            if not isinstance(attributes, dict) or set(attributes) != {"repetitions"} or type(attributes["repetitions"]) is not int or attributes["repetitions"] <= 0 or len(input_shape) != 4:
                raise ValueError("Invalid KV repetition attributes")
            batch, heads, sequence, dimension = input_shape
            if batch != bindings["B"] or sequence != bindings["S"] or output_shape != [batch, heads * attributes["repetitions"], sequence, dimension]:
                raise ValueError("KV repetition shape disagreement")
    if max(math.prod(input_shape), math.prod(output_shape)) > MAX_LAYOUT_ELEMENTS:
        raise ValueError("Layout geometry exceeds the element limit")
    body = {"schema_version": 1, "profile_id": PROFILE_ID, "opcode": node["opcode"],
            "program_sha256": program["program_sha256"], "instruction_id": instruction_id,
            "instruction_sha256": node["instruction_sha256"], "bindings": copy.deepcopy(bindings),
            "input_shapes": {input_name: input_shape}, "output_shapes": {output_name: output_shape},
            "attributes": copy.deepcopy(attributes), "parameter_commitments": {},
            "limits": {"max_elements": MAX_LAYOUT_ELEMENTS}, "source_sha256": _sources(),
            "primitive_semantics_qualified": False, "global_exactness_activation_allowed": False}
    return core._seal(body, "profile_sha256")


def execute_layout(program: Any, profile: Any, input_snapshots: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        raise ValueError("Invalid coordinate layout profile")
    profile = copy.deepcopy(profile)
    expected = make_layout_profile(program, profile.get("instruction_id"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Layout profile binding mismatch")
    if not isinstance(input_snapshots, dict) or set(input_snapshots) != set(profile["input_shapes"]):
        raise ValueError("Layout inputs must exactly cover its declared input")
    name, shape = next(iter(profile["input_shapes"].items()))
    snapshot = copy.deepcopy(input_snapshots[name])
    opcode = profile["opcode"]
    if opcode == "ARANGE":
        if not isinstance(snapshot, dict) or set(snapshot) != {"format", "dtype", "shape", "numel", "sha256", "bits"}:
            raise ValueError("Malformed integer input snapshot")
        actual = make_int64_snapshot(snapshot["bits"], shape)
        if canonical_json(snapshot) != canonical_json(actual):
            raise ValueError("Integer input snapshot binding mismatch")
        bits = [list(range(profile["bindings"]["S"]))]
    else:
        core._snapshot(snapshot, shape)
        value, attributes = snapshot["bits"], profile["attributes"]
        if opcode == "RESHAPE_TRANSPOSE_HEADS":
            heads, dimension = attributes["heads"], attributes["head_dimension"]
            bits = [[[[value[batch][position][head * dimension + coordinate]
                       for coordinate in range(dimension)] for position in range(shape[1])]
                     for head in range(heads)] for batch in range(shape[0])]
        elif opcode == "TRANSPOSE_RESHAPE_HEADS":
            bits = [[[value[batch][head][position][coordinate]
                      for head in range(shape[1]) for coordinate in range(shape[3])]
                     for position in range(shape[2])] for batch in range(shape[0])]
        else:
            bits = [[copy.deepcopy(value[batch][head // attributes["repetitions"]])
                     for head in range(shape[1] * attributes["repetitions"])] for batch in range(shape[0])]
    output_name, output_shape = next(iter(profile["output_shapes"].items()))
    output = make_int64_snapshot(bits, output_shape) if opcode == "ARANGE" else core.make_bfloat16_snapshot(bits, output_shape)
    if profile["source_sha256"] != _sources():
        raise ValueError("Layout source changed during execution")
    body = {"schema_version": 1, "status": "coordinate_layout_executed_uncompared", "profile": profile,
            "output_snapshots": {output_name: output},
            "input_descriptors": {name: {key: item for key, item in snapshot.items() if key != "bits"}},
            "framework_arithmetic_fallback_used": False, "primitive_semantics_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return core._seal(body, "execution_sha256")
