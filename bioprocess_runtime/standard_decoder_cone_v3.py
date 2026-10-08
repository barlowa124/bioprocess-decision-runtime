from __future__ import annotations

import copy
import hashlib
import math
import re
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import standard_decoder_cone as v1
from . import standard_decoder_cone_v2 as v2
from . import standard_decoder_execution as instruction
from . import standard_decoder_layout as layout
from . import standard_decoder_rotary as rotary
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-cone-v3"
SUPPORTED = v2.SUPPORTED | {"ROTARY_TABLE", "ROTARY_APPLY_PAIR"}
F32_SNAPSHOT_FORMAT = "float32_tensor_bits_le_v1"
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v3 execution source changed after import")
    return {**v2._sources(), **rotary._sources(), Path(__file__).name: digest}


def make_float32_snapshot(bits: Any, shape: list[int]) -> dict[str, Any]:
    shape, bits = instruction._shape(copy.deepcopy(shape)), copy.deepcopy(bits)
    if math.prod(shape) > rotary.MAX_TABLE_ELEMENTS:
        raise ValueError("FP32 snapshot exceeds the rotary element limit")

    def flatten(value, dimensions):
        if not dimensions:
            if type(value) is not int:
                raise ValueError("FP32 snapshot bits must be integers")
            rotary.f32.decode_finite_float32(value)
            return [value]
        if not isinstance(value, list) or len(value) != dimensions[0]:
            raise ValueError("FP32 snapshot shape mismatch")
        return [item for child in value for item in flatten(child, dimensions[1:])]
    values = flatten(bits, shape)
    raw = b"".join(struct.pack("<I", value) for value in values)
    digest = hashlib.sha256(f"{tuple(shape)}|torch.float32|torch.strided".encode() + raw).hexdigest()
    return {"format": F32_SNAPSHOT_FORMAT, "dtype": "torch.float32", "shape": shape,
            "numel": len(values), "sha256": digest, "bits": bits}


def _snapshot(value: Any, commitment: dict[str, Any]) -> dict[str, Any]:
    if commitment["dtype"] == instruction.DTYPE:
        _, descriptor = instruction._snapshot(value, commitment["shape"])
    else:
        if not isinstance(value, dict) or set(value) != {"format", "dtype", "shape", "numel", "sha256", "bits"}:
            raise ValueError("Malformed FP32 frequency snapshot")
        expected = make_float32_snapshot(value["bits"], commitment["shape"])
        if canonical_json(expected) != canonical_json(value):
            raise ValueError("FP32 snapshot descriptor or byte commitment mismatch")
        descriptor = {key: item for key, item in expected.items() if key != "bits"}
    if descriptor["sha256"] != commitment["sha256"]:
        raise ValueError("Parameter bytes do not match the frozen connected v3 IR")
    return descriptor


def _nodes(program: Any, target: str) -> list[dict[str, Any]]:
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (TypeError, ValueError, KeyError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("Connected v3 execution requires an intact verified IR")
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
        raise ValueError("Unsupported connected v3 opcodes: " + ", ".join(missing))
    available = {"input_ids"}
    for node in nodes:
        if len(set(node["outputs"])) != len(node["outputs"]) or any(name not in available for name in node["inputs"]) or available.intersection(node["outputs"]):
            raise ValueError("Missing producer or duplicate write in connected v3 target cone")
        available.update(node["outputs"])
    return nodes


def _position_scale_bits(value: Any) -> int:
    if type(value) not in (int, float) or value <= 0 or (type(value) is float and not math.isfinite(value)):
        raise ValueError("Rotary position scaling must be positive and finite")
    bits = instruction.linear._finite_f32(rotary.f32.encode_float32_rne(Fraction(value)))
    if rotary.f32.decode_finite_float32(bits)[0] <= 0:
        raise ValueError("Rotary position scaling underflows outside the candidate domain")
    return bits


def _rotary_profile(program: dict[str, Any], node: dict[str, Any], bindings: dict[str, int]) -> dict[str, Any]:
    if len(node["outputs"]) != 2 or len(set(node["outputs"])) != 2:
        raise ValueError("Rotary instructions require exactly two distinct outputs")
    dimension = program["configuration"]["head_dimension"]
    if type(dimension) is not int or dimension <= 0 or dimension % 2:
        raise ValueError("Full even head dimensions are required")
    attributes = node["attributes"]
    commitments, options = {}, {}
    input_shapes = {}
    output_shapes = {name: instruction._resolved(program, name, bindings) for name in node["outputs"]}
    batch, sequence = bindings["B"], bindings["S"]
    if node["opcode"] == "ROTARY_TABLE":
        if len(node["inputs"]) != 2 or node["inputs"][1] != "position_ids" or len(node["parameter_refs"]) != 1 or not isinstance(attributes, dict) or not {"attention_scaling"} <= set(attributes) <= {"attention_scaling", "position_scaling"}:
            raise ValueError("Unsupported rotary table contract")
        if type(attributes["attention_scaling"]) not in (int, float) or attributes["attention_scaling"] != 1:
            raise ValueError("Rotary attention scaling must be one")
        positions = program["tensors"]["position_ids"]
        producer = next(item for item in program["instructions"] if item["id"] == positions["producer"])
        if positions["shape"] != [1, "S"] or positions["dtype"] != "torch.int64" or producer["opcode"] != "ARANGE":
            raise ValueError("Rotary positions must be generated by the declared ARANGE")
        input_shapes = {node["inputs"][0]: instruction._resolved(program, node["inputs"][0], bindings),
                        "position_ids": [1, sequence]}
        if input_shapes[node["inputs"][0]] != [batch, sequence, program["configuration"]["hidden_size"]]:
            raise ValueError("Rotary shape carrier does not match batch/sequence/hidden dimensions")
        output_names = node["outputs"]
        mode = next((mode for mode in ("global", "local")
                     if output_names == [f"rotary.{mode}.cosine", f"rotary.{mode}.sine"]), None)
        frequency_name = "model.rotary_emb.inv_freq" if mode == "global" else "model.rotary_emb_local.inv_freq"
        if mode is None or node["parameter_refs"] != [frequency_name] or any(shape != [batch, sequence, dimension] for shape in output_shapes.values()):
            raise ValueError("Rotary table outputs/frequency namespace disagreement")
        expected = program["parameter_commitments"][frequency_name]
        if set(expected) != {"shape", "dtype", "numel", "sha256"} or expected["shape"] != [dimension // 2] or expected["dtype"] != "torch.float32" or type(expected["numel"]) is not int or expected["numel"] != dimension // 2 or not isinstance(expected["sha256"], str) or re.fullmatch("[0-9a-f]{64}", expected["sha256"]) is None:
            raise ValueError("Inverse-frequency commitment must bind the full FP32 vector")
        instruction._shape(expected["shape"])
        commitments[frequency_name] = copy.deepcopy(expected)
        options = {"batch_size": batch,
                   "position_scale_f32_bits": _position_scale_bits(attributes.get("position_scaling", 1.0)),
                   "attention_scale_f32_bits": rotary.F32_ONE}
        if sequence - 1 > rotary.MAX_POSITION_INDEX or batch * sequence * dimension > rotary.MAX_TABLE_ELEMENTS:
            raise ValueError("Rotary table geometry exceeds the bounded profile")
    else:
        if len(node["inputs"]) != 4 or node["parameter_refs"] or not isinstance(attributes, dict) or set(attributes) != {"rotary_profile"} or attributes["rotary_profile"] not in {"global", "local"}:
            raise ValueError("Unsupported rotary pair contract")
        mode = attributes["rotary_profile"]
        if node["inputs"][2:] != [f"rotary.{mode}.cosine", f"rotary.{mode}.sine"]:
            raise ValueError("Rotary application table namespace mismatch")
        table_declarations = [program["tensors"][name] for name in node["inputs"][2:]]
        if table_declarations[0]["producer"] != table_declarations[1]["producer"]:
            raise ValueError("Rotary cosine and sine must share a fresh table producer")
        producer = next(item for item in program["instructions"] if item["id"] == table_declarations[0]["producer"])
        if producer["opcode"] != "ROTARY_TABLE" or producer["outputs"] != node["inputs"][2:]:
            raise ValueError("Rotary application requires a declared table-generation instruction")
        input_shapes = {name: instruction._resolved(program, name, bindings) for name in node["inputs"]}
        query_shape, key_shape = [input_shapes[name] for name in node["inputs"][:2]]
        heads, kv_heads = program["configuration"]["attention_heads"], program["configuration"]["key_value_heads"]
        if type(heads) is not int or heads <= 0 or type(kv_heads) is not int or kv_heads <= 0 or query_shape != [batch, heads, sequence, dimension] or key_shape != [batch, kv_heads, sequence, dimension] or [output_shapes[name] for name in node["outputs"]] != [query_shape, key_shape] or any(input_shapes[name] != [batch, sequence, dimension] for name in node["inputs"][2:]):
            raise ValueError("Rotary query/key/table shape disagreement")
        if math.prod(query_shape) + math.prod(key_shape) > rotary.MAX_ROTATION_ELEMENTS:
            raise ValueError("Rotary application geometry exceeds the bounded profile")
    return {"opcode": node["opcode"], "instruction_id": node["id"],
            "instruction_sha256": node["instruction_sha256"], "input_shapes": input_shapes,
            "output_shapes": output_shapes, "parameter_commitments": commitments, "options": options,
            "candidate_profile": copy.deepcopy(rotary.PROFILE), "angle_unit": "radians",
            "primitive_semantics_qualified": False, "global_exactness_activation_allowed": False}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    nodes = _nodes(program, target)
    if not isinstance(bindings, dict) or set(bindings) != {"B", "S"} or any(type(value) is not int or value <= 0 for value in bindings.values()):
        raise ValueError("Bindings must contain positive integer B and S")
    if bindings["B"] * bindings["S"] > v1.MAX_TOKEN_COUNT:
        raise ValueError("Token count exceeds the connected profile limit")
    if program["configuration"]["dtype"] != instruction.DTYPE or program["tensors"]["input_ids"] != {"shape": ["B", "S"], "dtype": "torch.int64", "producer": "EXTERNAL"}:
        raise ValueError("Connected v3 profile requires BF16 IR and the declared token root")
    vocabulary = program["configuration"]["vocabulary_size"]
    if type(vocabulary) is not int or not 0 < vocabulary <= (1 << 63):
        raise ValueError("Invalid frozen vocabulary size")
    profiles, commitments = {}, {}
    for node in nodes:
        if node["opcode"] in rotary.CANDIDATE_OPCODES:
            profile = _rotary_profile(program, node, bindings)
        elif node["opcode"] in layout.SUPPORTED:
            profile = layout.make_layout_profile(program, node["id"], bindings)
        elif node["opcode"] == "EMBEDDING":
            prefix = v1.make_connected_profile(program, node["outputs"][0], bindings)
            profile = prefix["instruction_profiles"][node["id"]]
        else:
            profile = instruction.make_instruction_profile(program, node["id"], bindings)
        profiles[node["id"]] = profile
        for name, commitment in profile["parameter_commitments"].items():
            if name in commitments and commitments[name] != commitment:
                raise ValueError("Conflicting reached parameter commitments")
            commitments[name] = copy.deepcopy(commitment)
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Fresh token-rooted candidate cone with bound FP32 frequencies and generated rotary tables. No native backend comparison or complete attention/decoder qualification.",
            "program_sha256": program["program_sha256"], "target": target,
            "bindings": copy.deepcopy(bindings), "vocabulary_size": vocabulary,
            "required_instruction_ids": [node["id"] for node in nodes], "instruction_profiles": profiles,
            "parameter_commitments": commitments,
            "limits": {"max_tokens": v1.MAX_TOKEN_COUNT, "max_embedding_table_elements": v1.MAX_EMBEDDING_TABLE_ELEMENTS,
                       "max_embedding_output_elements": v1.MAX_EMBEDDING_OUTPUT_ELEMENTS,
                       "max_layout_elements": layout.MAX_LAYOUT_ELEMENTS,
                       "max_rotary_table_elements": rotary.MAX_TABLE_ELEMENTS,
                       "max_rotary_application_elements": rotary.MAX_ROTATION_ELEMENTS,
                       "max_absolute_angle_radians": rotary.MAX_ABSOLUTE_ANGLE},
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def _preflight_frequencies(profile: dict[str, Any], snapshots: dict[str, Any]) -> None:
    for node_profile in profile["instruction_profiles"].values():
        if node_profile["opcode"] != "ROTARY_TABLE":
            continue
        name = next(iter(node_profile["parameter_commitments"]))
        frequencies = snapshots[name]["bits"]
        scale = rotary.f32.decode_finite_float32(node_profile["options"]["position_scale_f32_bits"])[0]
        last = instruction.linear._finite_f32(rotary.f32.encode_float32_rne(Fraction(profile["bindings"]["S"] - 1) / scale))
        for bits in frequencies:
            if rotary.f32.decode_finite_float32(bits)[0] < 0:
                raise ValueError("Inverse frequencies must be nonnegative")
            angle = rotary._multiply_f32(last, bits)
            if abs(rotary.f32.decode_finite_float32(angle)[0]) > rotary.MAX_ABSOLUTE_ANGLE:
                raise instruction.linear.UnsupportedCandidateArithmetic("Frequency/position combination exceeds the rotary angle domain")


def execute_connected(program: Any, profile: Any, token_ids: Any,
                      parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid connected v3 profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v3 profile failed source/program/target binding")
    token_descriptor = v1._tokens(token_ids, profile)
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("Snapshot bank must exactly cover reached parameters; activation/table inputs are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: _snapshot(snapshots[name], commitment)
                             for name, commitment in profile["parameter_commitments"].items()}
    _preflight_frequencies(profile, snapshots)
    states = {"input_ids": layout.make_int64_snapshot(token_ids, token_descriptor["shape"])}
    descriptors, traces, operation_reports = {"input_ids": token_descriptor}, [], {}
    previous = token_descriptor["sha256"]
    for node in _nodes(program, profile["target"]):
        node_profile = profile["instruction_profiles"][node["id"]]
        if node["opcode"] == "EMBEDDING":
            table = snapshots[node["parameter_refs"][0]]["bits"]
            bits = [[copy.deepcopy(table[token]) for token in row] for row in token_ids]
            output = instruction.make_bfloat16_snapshot(bits, node_profile["output_shape"])
            generated, operation_hash = {node["outputs"][0]: output}, None
        else:
            inputs = {name: states[name] for name in node["inputs"]}
            if node["opcode"] == "ROTARY_TABLE":
                result = rotary.rotary_table_candidate(inputs[node["inputs"][1]]["bits"],
                    snapshots[node["parameter_refs"][0]]["bits"], retain_steps=retain_steps, **node_profile["options"])
                generated = {name: instruction.make_bfloat16_snapshot(result[key], node_profile["output_shapes"][name])
                             for name, key in zip(node["outputs"], ("cosine_bits", "sine_bits"))}
                report = instruction._seal({"candidate_result": result, "output_snapshots": generated}, "execution_sha256")
            elif node["opcode"] == "ROTARY_APPLY_PAIR":
                result = rotary.rotary_apply_pair_candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
                generated = {name: instruction.make_bfloat16_snapshot(result[key], node_profile["output_shapes"][name])
                             for name, key in zip(node["outputs"], ("query_output_bits", "key_output_bits"))}
                report = instruction._seal({"candidate_result": result, "output_snapshots": generated}, "execution_sha256")
            elif node["opcode"] in layout.SUPPORTED:
                report = layout.execute_layout(program, node_profile, inputs)
                generated = report["output_snapshots"]
            else:
                report = instruction.execute_candidate_instruction(
                    program, node_profile, inputs, {name: snapshots[name] for name in node["parameter_refs"]},
                    retain_steps=retain_steps)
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
        raise ValueError("Connected v3 source binding changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_cone_executed_uncompared",
            "profile": profile, "root_token_descriptor": token_descriptor,
            "parameter_descriptors": parameter_descriptors, "trace": traces,
            "trace_root_sha256": token_descriptor["sha256"], "trace_final_sha256": previous,
            "operation_reports": operation_reports,
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "rotary_tables_generated_in_this_run": any(record["opcode"] == "ROTARY_TABLE" for record in traces),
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
    except (ValueError, TypeError, KeyError, AttributeError, OSError, StopIteration):
        return {"valid": False, "global_exactness_activation_allowed": False}
