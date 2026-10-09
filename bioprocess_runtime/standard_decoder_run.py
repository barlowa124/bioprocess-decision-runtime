from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .standard_decoder_cone import (
    PROFILE_ID as CONE_PROFILE_V1,
    execute_connected,
    make_connected_profile,
    verify_connected,
)
from .standard_decoder_cone_v2 import (
    PROFILE_ID as CONE_PROFILE_V2,
    execute_connected as execute_connected_v2,
    make_connected_profile as make_connected_profile_v2,
    verify_connected as verify_connected_v2,
)
from .standard_decoder_cone_v3 import (
    PROFILE_ID as CONE_PROFILE_V3,
    execute_connected as execute_connected_v3,
    make_connected_profile as make_connected_profile_v3,
    verify_connected as verify_connected_v3,
)
from .standard_decoder_cone_v4 import (
    PROFILE_ID as CONE_PROFILE_V4,
    execute_connected as execute_connected_v4,
    make_connected_profile as make_connected_profile_v4,
    verify_connected as verify_connected_v4,
)
from .standard_decoder_cone_v5 import (
    PROFILE_ID as CONE_PROFILE_V5,
    execute_connected as execute_connected_v5,
    make_connected_profile as make_connected_profile_v5,
    verify_connected as verify_connected_v5,
)
from .standard_decoder_cone_v6 import (
    PROFILE_ID as CONE_PROFILE_V6,
    execute_connected as execute_connected_v6,
    make_connected_profile as make_connected_profile_v6,
    verify_connected as verify_connected_v6,
)
from .standard_decoder_cone_v7 import (
    PROFILE_ID as CONE_PROFILE_V7,
    execute_connected as execute_connected_v7,
    make_connected_profile as make_connected_profile_v7,
    verify_connected as verify_connected_v7,
)
from .standard_decoder_cone_v8 import (
    PROFILE_ID as CONE_PROFILE_V8,
    execute_connected as execute_connected_v8,
    make_connected_profile as make_connected_profile_v8,
    verify_connected as verify_connected_v8,
)
from .standard_decoder_cone_v9 import (
    PROFILE_ID as CONE_PROFILE_V9,
    execute_connected as execute_connected_v9,
    make_connected_profile as make_connected_profile_v9,
    verify_connected as verify_connected_v9,
)
from .standard_decoder_cone_v10 import (
    PROFILE_ID as CONE_PROFILE_V10,
    execute_connected as execute_connected_v10,
    make_connected_profile as make_connected_profile_v10,
    verify_connected as verify_connected_v10,
)
from .standard_decoder_cone_v11 import (
    PROFILE_ID as CONE_PROFILE_V11,
    execute_connected as execute_connected_v11,
    make_connected_profile as make_connected_profile_v11,
    verify_connected as verify_connected_v11,
)
from .standard_decoder_cone_v12 import (
    PROFILE_ID as CONE_PROFILE_V12,
    execute_connected as execute_connected_v12,
    make_connected_profile as make_connected_profile_v12,
    verify_connected as verify_connected_v12,
)
from .standard_decoder_cone_v13 import (
    PROFILE_ID as CONE_PROFILE_V13,
    execute_connected as execute_connected_v13,
    make_connected_profile as make_connected_profile_v13,
    verify_connected as verify_connected_v13,
)
from .standard_decoder_cone_v14 import (
    PROFILE_ID as CONE_PROFILE_V14,
    execute_connected as execute_connected_v14,
    make_connected_profile as make_connected_profile_v14,
    verify_connected as verify_connected_v14,
)
from .standard_decoder_cone_v15 import (
    PROFILE_ID as CONE_PROFILE_V15,
    execute_connected as execute_connected_v15,
    make_connected_profile as make_connected_profile_v15,
    verify_connected as verify_connected_v15,
)
from .standard_decoder_generation import (
    execute_generation,
    make_generation_profile,
    verify_generation,
)
from .standard_decoder_generation_eos import (
    execute_generation as execute_generation_eos,
    make_generation_profile as make_generation_profile_eos,
    verify_generation as verify_generation_eos,
)
from .standard_decoder_generation_batch_eos import (
    execute_generation as execute_generation_eos_batch,
    make_generation_profile as make_generation_profile_eos_batch,
    verify_generation as verify_generation_eos_batch,
)
from .standard_decoder_inspection import (
    inspect_generation,
    verify_inspection,
)
from .serialization import canonical_json
from .standard_decoder_execution import (
    execute_candidate_instruction,
    make_instruction_profile,
    verify_candidate_instruction,
)
from .standard_decoder_rotary import (
    rotary_apply_pair_candidate,
    rotary_table_candidate,
)
from .standard_decoder_attention import (
    attention_matmul_candidate,
)
from .standard_decoder_softmax import (
    softmax_candidate,
)
from .standard_decoder_linear import (
    linear_candidate,
)
from .standard_decoder_softcap import (
    softcap_candidate,
)


def _load_json(path: Path) -> Any:
    def pairs(items: list) -> dict:
        mapping: dict = {}
        for key, value in items:
            if key in mapping:
                raise ValueError(f"Duplicate JSON object key: {key}")
            mapping[key] = value
        return mapping

    return json.loads(path.read_text(encoding="utf-8"),
                      object_pairs_hook=pairs)


def _check_output(output: Path, inputs: list[Path]) -> None:
    resolved_inputs = {path.resolve() for path in inputs}
    if output.resolve() in resolved_inputs:
        raise ValueError("Output path must be distinct from inputs")
    if output.exists():
        raise ValueError(f"Output path already exists: {output}")


def _emit(payload: Any, output: Path | None, inputs: list[Path]) -> int:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output is not None:
        _check_output(output, inputs)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(text)
    sys.stdout.write(text)
    return 0


def _cone_backend(profile: Any):
    profile_id = (profile.get("profile_id")
                  if isinstance(profile, dict) else None)
    if profile_id == CONE_PROFILE_V1:
        return execute_connected, verify_connected
    if profile_id == CONE_PROFILE_V2:
        return execute_connected_v2, verify_connected_v2
    if profile_id == CONE_PROFILE_V3:
        return execute_connected_v3, verify_connected_v3
    if profile_id == CONE_PROFILE_V4:
        return execute_connected_v4, verify_connected_v4
    if profile_id == CONE_PROFILE_V5:
        return execute_connected_v5, verify_connected_v5
    if profile_id == CONE_PROFILE_V6:
        return execute_connected_v6, verify_connected_v6
    if profile_id == CONE_PROFILE_V7:
        return execute_connected_v7, verify_connected_v7
    if profile_id == CONE_PROFILE_V8:
        return execute_connected_v8, verify_connected_v8
    if profile_id == CONE_PROFILE_V9:
        return execute_connected_v9, verify_connected_v9
    if profile_id == CONE_PROFILE_V10:
        return execute_connected_v10, verify_connected_v10
    if profile_id == CONE_PROFILE_V11:
        return execute_connected_v11, verify_connected_v11
    if profile_id == CONE_PROFILE_V12:
        return execute_connected_v12, verify_connected_v12
    if profile_id == CONE_PROFILE_V13:
        return execute_connected_v13, verify_connected_v13
    if profile_id == CONE_PROFILE_V14:
        return execute_connected_v14, verify_connected_v14
    if profile_id == CONE_PROFILE_V15:
        return execute_connected_v15, verify_connected_v15
    raise ValueError("Unsupported connected profile ID")


_LINEAR_REQUIRED = {"input_bits", "weight_bits"}
_LINEAR_ALLOWED = _LINEAR_REQUIRED | {
    "retain_steps", "max_scalar_products"}


def _linear_request(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Linear request must be a JSON object")
    unknown = set(payload) - _LINEAR_ALLOWED
    if unknown:
        raise ValueError(
            f"Unknown linear request keys: {sorted(unknown)}")
    missing = _LINEAR_REQUIRED - set(payload)
    if missing:
        raise ValueError(
            f"Missing linear request keys: {sorted(missing)}")
    return payload


_SOFTCAP_REQUIRED = {"input_bits", "cap_f32_bits"}
_SOFTCAP_ALLOWED = _SOFTCAP_REQUIRED | {
    "retain_steps", "max_elements", "max_terms"}


def _softcap_request(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Softcap request must be a JSON object")
    unknown = set(payload) - _SOFTCAP_ALLOWED
    if unknown:
        raise ValueError(
            f"Unknown softcap request keys: {sorted(unknown)}")
    missing = _SOFTCAP_REQUIRED - set(payload)
    if missing:
        raise ValueError(
            f"Missing softcap request keys: {sorted(missing)}")
    return payload


_SOFTMAX_REQUIRED = {"score_bits"}
_SOFTMAX_ALLOWED = _SOFTMAX_REQUIRED | {
    "retain_steps", "max_exp_terms"}


def _softmax_request(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Softmax request must be a JSON object")
    unknown = set(payload) - _SOFTMAX_ALLOWED
    if unknown:
        raise ValueError(
            f"Unknown softmax request keys: {sorted(unknown)}")
    missing = _SOFTMAX_REQUIRED - set(payload)
    if missing:
        raise ValueError(
            f"Missing softmax request keys: {sorted(missing)}")
    return payload


_ATTENTION_REQUIRED = {"opcode", "left_bits", "right_bits"}
_ATTENTION_ALLOWED = _ATTENTION_REQUIRED | {
    "retain_steps", "max_scalar_products"}


def _attention_request(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Attention request must be a JSON object")
    unknown = set(payload) - _ATTENTION_ALLOWED
    if unknown:
        raise ValueError(
            f"Unknown attention request keys: {sorted(unknown)}")
    missing = _ATTENTION_REQUIRED - set(payload)
    if missing:
        raise ValueError(
            f"Missing attention request keys: {sorted(missing)}")
    return payload


_ROTARY_TABLE_REQUIRED = {"position_ids", "inverse_frequency_f32_bits"}
_ROTARY_TABLE_ALLOWED = _ROTARY_TABLE_REQUIRED | {
    "batch_size", "position_scale_f32_bits", "attention_scale_f32_bits",
    "retain_steps", "max_terms"}
_ROTARY_APPLY_REQUIRED = {"query_bits", "key_bits", "cosine_bits",
                          "sine_bits"}
_ROTARY_APPLY_ALLOWED = _ROTARY_APPLY_REQUIRED | {"retain_steps"}


def _rotary_request(payload: Any, required: set, allowed: set) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Rotary request must be a JSON object")
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(
            f"Unknown rotary request keys: {sorted(unknown)}")
    missing = required - set(payload)
    if missing:
        raise ValueError(
            f"Missing rotary request keys: {sorted(missing)}")
    return payload


def _rotary_candidate(operation: str, request: Any) -> dict:
    if operation == "table":
        return rotary_table_candidate(**_rotary_request(
            request, _ROTARY_TABLE_REQUIRED, _ROTARY_TABLE_ALLOWED))
    return rotary_apply_pair_candidate(**_rotary_request(
        request, _ROTARY_APPLY_REQUIRED, _ROTARY_APPLY_ALLOWED))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run standalone instructions or token-rooted candidate dependency cones")
    commands = parser.add_subparsers(dest="command", required=True)
    profile_cmd = commands.add_parser("profile")
    profile_cmd.add_argument("--program", type=Path, required=True)
    profile_cmd.add_argument("--instruction", required=True)
    profile_cmd.add_argument("--batch-size", type=int, required=True)
    profile_cmd.add_argument("--sequence-length", type=int, required=True)
    profile_cmd.add_argument("--output", type=Path)
    execute_cmd = commands.add_parser("execute")
    execute_cmd.add_argument("--program", type=Path, required=True)
    execute_cmd.add_argument("--profile", type=Path, required=True)
    execute_cmd.add_argument("--inputs", type=Path, required=True)
    execute_cmd.add_argument("--parameters", type=Path, required=True)
    execute_cmd.add_argument("--output", type=Path)
    execute_cmd.add_argument("--retain-steps", action="store_true")
    verify_cmd = commands.add_parser("verify")
    verify_cmd.add_argument("--program", type=Path, required=True)
    verify_cmd.add_argument("--profile", type=Path, required=True)
    verify_cmd.add_argument("--inputs", type=Path, required=True)
    verify_cmd.add_argument("--parameters", type=Path, required=True)
    verify_cmd.add_argument("--report", type=Path, required=True)
    cone_profile_cmd = commands.add_parser("cone-profile")
    cone_profile_cmd.add_argument("--program", type=Path, required=True)
    cone_profile_cmd.add_argument("--target", required=True)
    cone_profile_cmd.add_argument("--batch-size", type=int, required=True)
    cone_profile_cmd.add_argument("--sequence-length", type=int,
                                  required=True)
    cone_profile_cmd.add_argument(
        "--profile-version",
        choices=["v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                 "v9", "v10", "v11", "v12", "v13", "v14", "v15"],
        default="v1")
    cone_profile_cmd.add_argument("--output", type=Path)
    cone_execute_cmd = commands.add_parser("cone-execute")
    cone_execute_cmd.add_argument("--program", type=Path, required=True)
    cone_execute_cmd.add_argument("--profile", type=Path, required=True)
    cone_execute_cmd.add_argument("--tokens", type=Path, required=True)
    cone_execute_cmd.add_argument("--parameters", type=Path, required=True)
    cone_execute_cmd.add_argument("--output", type=Path)
    cone_execute_cmd.add_argument("--retain-steps", action="store_true")
    cone_verify_cmd = commands.add_parser("cone-verify")
    cone_verify_cmd.add_argument("--program", type=Path, required=True)
    cone_verify_cmd.add_argument("--profile", type=Path, required=True)
    cone_verify_cmd.add_argument("--tokens", type=Path, required=True)
    cone_verify_cmd.add_argument("--parameters", type=Path, required=True)
    cone_verify_cmd.add_argument("--report", type=Path, required=True)
    generation_profile_cmd = commands.add_parser("generation-profile")
    generation_profile_cmd.add_argument("--program", type=Path,
                                        required=True)
    generation_profile_cmd.add_argument("--batch-size", type=int,
                                        required=True)
    generation_profile_cmd.add_argument("--sequence-length", type=int,
                                        required=True)
    generation_profile_cmd.add_argument("--steps", type=int,
                                        required=True)
    generation_profile_cmd.add_argument("--output", type=Path)
    generation_execute_cmd = commands.add_parser("generation-execute")
    generation_execute_cmd.add_argument("--program", type=Path,
                                        required=True)
    generation_execute_cmd.add_argument("--profile", type=Path,
                                        required=True)
    generation_execute_cmd.add_argument("--tokens", type=Path,
                                        required=True)
    generation_execute_cmd.add_argument("--parameters", type=Path,
                                        required=True)
    generation_execute_cmd.add_argument("--output", type=Path)
    generation_execute_cmd.add_argument("--retain-steps",
                                        action="store_true")
    generation_verify_cmd = commands.add_parser("generation-verify")
    generation_verify_cmd.add_argument("--program", type=Path,
                                       required=True)
    generation_verify_cmd.add_argument("--profile", type=Path,
                                       required=True)
    generation_verify_cmd.add_argument("--tokens", type=Path,
                                       required=True)
    generation_verify_cmd.add_argument("--parameters", type=Path,
                                       required=True)
    generation_verify_cmd.add_argument("--report", type=Path,
                                       required=True)
    generation_eos_profile_cmd = commands.add_parser(
        "generation-eos-profile")
    generation_eos_profile_cmd.add_argument("--program", type=Path,
                                            required=True)
    generation_eos_profile_cmd.add_argument("--batch-size", type=int,
                                            required=True)
    generation_eos_profile_cmd.add_argument("--sequence-length", type=int,
                                            required=True)
    generation_eos_profile_cmd.add_argument("--max-steps", type=int,
                                            required=True)
    generation_eos_profile_cmd.add_argument("--eos-token-ids", type=int,
                                            nargs="+", required=True)
    generation_eos_profile_cmd.add_argument("--output", type=Path)
    generation_eos_execute_cmd = commands.add_parser(
        "generation-eos-execute")
    generation_eos_execute_cmd.add_argument("--program", type=Path,
                                            required=True)
    generation_eos_execute_cmd.add_argument("--profile", type=Path,
                                            required=True)
    generation_eos_execute_cmd.add_argument("--tokens", type=Path,
                                            required=True)
    generation_eos_execute_cmd.add_argument("--parameters", type=Path,
                                            required=True)
    generation_eos_execute_cmd.add_argument("--output", type=Path)
    generation_eos_execute_cmd.add_argument("--retain-steps",
                                            action="store_true")
    generation_eos_verify_cmd = commands.add_parser(
        "generation-eos-verify")
    generation_eos_verify_cmd.add_argument("--program", type=Path,
                                           required=True)
    generation_eos_verify_cmd.add_argument("--profile", type=Path,
                                           required=True)
    generation_eos_verify_cmd.add_argument("--tokens", type=Path,
                                           required=True)
    generation_eos_verify_cmd.add_argument("--parameters", type=Path,
                                           required=True)
    generation_eos_verify_cmd.add_argument("--report", type=Path,
                                           required=True)
    batch_profile_cmd = commands.add_parser("generation-eos-batch-profile")
    batch_profile_cmd.add_argument("--program", type=Path, required=True)
    batch_profile_cmd.add_argument("--batch-size", type=int,
                                   required=True)
    batch_profile_cmd.add_argument("--sequence-length", type=int,
                                   required=True)
    batch_profile_cmd.add_argument("--max-steps", type=int,
                                   required=True)
    batch_profile_cmd.add_argument("--eos-token-ids", type=int,
                                   nargs="+", required=True)
    batch_profile_cmd.add_argument("--output", type=Path)
    batch_execute_cmd = commands.add_parser("generation-eos-batch-execute")
    batch_execute_cmd.add_argument("--program", type=Path, required=True)
    batch_execute_cmd.add_argument("--profile", type=Path, required=True)
    batch_execute_cmd.add_argument("--tokens", type=Path, required=True)
    batch_execute_cmd.add_argument("--parameters", type=Path,
                                   required=True)
    batch_execute_cmd.add_argument("--output", type=Path)
    batch_execute_cmd.add_argument("--retain-steps", action="store_true")
    batch_verify_cmd = commands.add_parser("generation-eos-batch-verify")
    batch_verify_cmd.add_argument("--program", type=Path, required=True)
    batch_verify_cmd.add_argument("--profile", type=Path, required=True)
    batch_verify_cmd.add_argument("--tokens", type=Path, required=True)
    batch_verify_cmd.add_argument("--parameters", type=Path,
                                  required=True)
    batch_verify_cmd.add_argument("--report", type=Path, required=True)
    inspect_cmd = commands.add_parser("generation-inspect")
    inspect_cmd.add_argument("--program", type=Path, required=True)
    inspect_cmd.add_argument("--profile", type=Path, required=True)
    inspect_cmd.add_argument("--tokens", type=Path, required=True)
    inspect_cmd.add_argument("--parameters", type=Path, required=True)
    inspect_cmd.add_argument("--report", type=Path, required=True)
    inspect_cmd.add_argument("--top-k", type=int, default=5)
    inspect_cmd.add_argument("--output", type=Path)
    inspect_verify_cmd = commands.add_parser("generation-inspect-verify")
    inspect_verify_cmd.add_argument("--program", type=Path,
                                    required=True)
    inspect_verify_cmd.add_argument("--profile", type=Path,
                                    required=True)
    inspect_verify_cmd.add_argument("--tokens", type=Path,
                                    required=True)
    inspect_verify_cmd.add_argument("--parameters", type=Path,
                                    required=True)
    inspect_verify_cmd.add_argument("--report", type=Path,
                                    required=True)
    inspect_verify_cmd.add_argument("--inspection", type=Path,
                                    required=True)
    inspect_verify_cmd.add_argument("--top-k", type=int, default=5)
    rotary_table_cmd = commands.add_parser("rotary-table")
    rotary_table_cmd.add_argument("--request", type=Path, required=True)
    rotary_table_cmd.add_argument("--output", type=Path)
    rotary_apply_cmd = commands.add_parser("rotary-apply")
    rotary_apply_cmd.add_argument("--request", type=Path, required=True)
    rotary_apply_cmd.add_argument("--output", type=Path)
    rotary_verify_cmd = commands.add_parser("rotary-verify")
    rotary_verify_cmd.add_argument("--operation",
                                   choices=["table", "apply"],
                                   required=True)
    rotary_verify_cmd.add_argument("--request", type=Path, required=True)
    rotary_verify_cmd.add_argument("--report", type=Path, required=True)
    attention_matmul_cmd = commands.add_parser("attention-matmul")
    attention_matmul_cmd.add_argument("--request", type=Path,
                                      required=True)
    attention_matmul_cmd.add_argument("--output", type=Path)
    attention_verify_cmd = commands.add_parser("attention-verify")
    attention_verify_cmd.add_argument("--request", type=Path,
                                      required=True)
    attention_verify_cmd.add_argument("--report", type=Path, required=True)
    softmax_cmd = commands.add_parser("softmax")
    softmax_cmd.add_argument("--request", type=Path, required=True)
    softmax_cmd.add_argument("--output", type=Path)
    softmax_verify_cmd = commands.add_parser("softmax-verify")
    softmax_verify_cmd.add_argument("--request", type=Path, required=True)
    softmax_verify_cmd.add_argument("--report", type=Path, required=True)
    linear_cmd = commands.add_parser("linear")
    linear_cmd.add_argument("--request", type=Path, required=True)
    linear_cmd.add_argument("--output", type=Path)
    linear_verify_cmd = commands.add_parser("linear-verify")
    linear_verify_cmd.add_argument("--request", type=Path, required=True)
    linear_verify_cmd.add_argument("--report", type=Path, required=True)
    softcap_cmd = commands.add_parser("softcap")
    softcap_cmd.add_argument("--request", type=Path, required=True)
    softcap_cmd.add_argument("--output", type=Path)
    softcap_verify_cmd = commands.add_parser("softcap-verify")
    softcap_verify_cmd.add_argument("--request", type=Path, required=True)
    softcap_verify_cmd.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "profile":
            if args.output is not None:
                _check_output(args.output, [args.program])
            program = _load_json(args.program)
            payload = make_instruction_profile(
                program, args.instruction,
                {"B": args.batch_size, "S": args.sequence_length})
            return _emit(payload, args.output, [args.program])
        if args.command == "execute":
            if args.output is not None:
                _check_output(args.output,
                              [args.program, args.profile, args.inputs,
                               args.parameters])
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            inputs = _load_json(args.inputs)
            parameters = _load_json(args.parameters)
            payload = execute_candidate_instruction(
                program, profile, inputs, parameters,
                retain_steps=args.retain_steps)
            return _emit(payload, args.output,
                         [args.program, args.profile, args.inputs,
                          args.parameters])
        if args.command == "cone-profile":
            if args.output is not None:
                _check_output(args.output, [args.program])
            program = _load_json(args.program)
            maker = {"v1": make_connected_profile,
                     "v2": make_connected_profile_v2,
                     "v3": make_connected_profile_v3,
                     "v4": make_connected_profile_v4,
                     "v5": make_connected_profile_v5,
                     "v6": make_connected_profile_v6,
                     "v7": make_connected_profile_v7,
                     "v8": make_connected_profile_v8,
                     "v9": make_connected_profile_v9,
                     "v10": make_connected_profile_v10,
                     "v11": make_connected_profile_v11,
                     "v12": make_connected_profile_v12,
                     "v13": make_connected_profile_v13,
                     "v14": make_connected_profile_v14,
                     "v15": make_connected_profile_v15}[args.profile_version]
            payload = maker(
                program, args.target,
                {"B": args.batch_size, "S": args.sequence_length})
            return _emit(payload, args.output, [args.program])
        if args.command == "cone-execute":
            input_paths = [args.program, args.profile, args.tokens,
                           args.parameters]
            if args.output is not None:
                _check_output(args.output, input_paths)
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            executor, _ = _cone_backend(profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            payload = executor(
                program, profile, tokens, parameters,
                retain_steps=args.retain_steps)
            return _emit(payload, args.output, input_paths)
        if args.command == "generation-profile":
            if args.output is not None:
                _check_output(args.output, [args.program])
            program = _load_json(args.program)
            payload = make_generation_profile(
                program, {"B": args.batch_size, "S": args.sequence_length},
                args.steps)
            return _emit(payload, args.output, [args.program])
        if args.command == "generation-execute":
            input_paths = [args.program, args.profile, args.tokens,
                           args.parameters]
            if args.output is not None:
                _check_output(args.output, input_paths)
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            payload = execute_generation(
                program, profile, tokens, parameters,
                retain_steps=args.retain_steps)
            return _emit(payload, args.output, input_paths)
        if args.command == "generation-verify":
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            report = _load_json(args.report)
            verdict = verify_generation(
                program, profile, tokens, parameters, report)
            if not isinstance(verdict, dict):
                raise ValueError("Verifier returned a non-object verdict")
            if verdict.get("global_exactness_activation_allowed") is True:
                raise ValueError("Verifier returned an inadmissible verdict")
            verdict = {**verdict,
                       "valid": verdict.get("valid") is True,
                       "global_exactness_activation_allowed": False}
            sys.stdout.write(json.dumps(
                verdict, indent=2, sort_keys=True) + "\n")
            return 0 if verdict["valid"] else 1
        if args.command == "generation-eos-profile":
            if args.output is not None:
                _check_output(args.output, [args.program])
            program = _load_json(args.program)
            payload = make_generation_profile_eos(
                program, {"B": args.batch_size, "S": args.sequence_length},
                args.max_steps, args.eos_token_ids)
            return _emit(payload, args.output, [args.program])
        if args.command == "generation-eos-execute":
            input_paths = [args.program, args.profile, args.tokens,
                           args.parameters]
            if args.output is not None:
                _check_output(args.output, input_paths)
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            payload = execute_generation_eos(
                program, profile, tokens, parameters,
                retain_steps=args.retain_steps)
            return _emit(payload, args.output, input_paths)
        if args.command == "generation-eos-verify":
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            report = _load_json(args.report)
            verdict = verify_generation_eos(
                program, profile, tokens, parameters, report)
            if not isinstance(verdict, dict):
                raise ValueError("Verifier returned a non-object verdict")
            if verdict.get("global_exactness_activation_allowed") is True:
                raise ValueError("Verifier returned an inadmissible verdict")
            verdict = {**verdict,
                       "valid": verdict.get("valid") is True,
                       "global_exactness_activation_allowed": False}
            sys.stdout.write(json.dumps(
                verdict, indent=2, sort_keys=True) + "\n")
            return 0 if verdict["valid"] else 1
        if args.command == "generation-eos-batch-profile":
            if args.output is not None:
                _check_output(args.output, [args.program])
            program = _load_json(args.program)
            payload = make_generation_profile_eos_batch(
                program, {"B": args.batch_size, "S": args.sequence_length},
                args.max_steps, args.eos_token_ids)
            return _emit(payload, args.output, [args.program])
        if args.command == "generation-eos-batch-execute":
            input_paths = [args.program, args.profile, args.tokens,
                           args.parameters]
            if args.output is not None:
                _check_output(args.output, input_paths)
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            payload = execute_generation_eos_batch(
                program, profile, tokens, parameters,
                retain_steps=args.retain_steps)
            return _emit(payload, args.output, input_paths)
        if args.command == "generation-eos-batch-verify":
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            report = _load_json(args.report)
            verdict = verify_generation_eos_batch(
                program, profile, tokens, parameters, report)
            if not isinstance(verdict, dict):
                raise ValueError("Verifier returned a non-object verdict")
            if verdict.get("global_exactness_activation_allowed") is True:
                raise ValueError("Verifier returned an inadmissible verdict")
            verdict = {**verdict,
                       "valid": verdict.get("valid") is True,
                       "global_exactness_activation_allowed": False}
            sys.stdout.write(json.dumps(
                verdict, indent=2, sort_keys=True) + "\n")
            return 0 if verdict["valid"] else 1
        if args.command == "generation-inspect":
            input_paths = [args.program, args.profile, args.tokens,
                           args.parameters, args.report]
            if args.output is not None:
                _check_output(args.output, input_paths)
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            report = _load_json(args.report)
            payload = inspect_generation(
                program, profile, tokens, parameters, report,
                top_k=args.top_k)
            return _emit(payload, args.output, input_paths)
        if args.command == "generation-inspect-verify":
            program = _load_json(args.program)
            profile = _load_json(args.profile)
            tokens = _load_json(args.tokens)
            parameters = _load_json(args.parameters)
            report = _load_json(args.report)
            inspection = _load_json(args.inspection)
            verdict = verify_inspection(
                program, profile, tokens, parameters, report, inspection,
                top_k=args.top_k)
            if not isinstance(verdict, dict):
                raise ValueError("Verifier returned a non-object verdict")
            if verdict.get("global_exactness_activation_allowed") is True:
                raise ValueError("Verifier returned an inadmissible verdict")
            verdict = {**verdict,
                       "valid": verdict.get("valid") is True,
                       "global_exactness_activation_allowed": False}
            sys.stdout.write(json.dumps(
                verdict, indent=2, sort_keys=True) + "\n")
            return 0 if verdict["valid"] else 1
        if args.command in ("rotary-table", "rotary-apply"):
            if args.output is not None:
                _check_output(args.output, [args.request])
            request = _load_json(args.request)
            operation = args.command.removeprefix("rotary-")
            payload = _rotary_candidate(operation, request)
            return _emit(payload, args.output, [args.request])
        if args.command == "rotary-verify":
            request = _load_json(args.request)
            report = _load_json(args.report)
            expected = _rotary_candidate(args.operation, request)
            valid = (isinstance(report, dict)
                     and canonical_json(expected) == canonical_json(report))
            sys.stdout.write(json.dumps(
                {"valid": valid,
                 "global_exactness_activation_allowed": False},
                indent=2, sort_keys=True) + "\n")
            return 0 if valid else 1
        if args.command == "attention-matmul":
            if args.output is not None:
                _check_output(args.output, [args.request])
            request = _load_json(args.request)
            payload = attention_matmul_candidate(
                **_attention_request(request))
            return _emit(payload, args.output, [args.request])
        if args.command == "attention-verify":
            request = _load_json(args.request)
            report = _load_json(args.report)
            expected = attention_matmul_candidate(
                **_attention_request(request))
            valid = (isinstance(report, dict)
                     and canonical_json(expected) == canonical_json(report))
            sys.stdout.write(json.dumps(
                {"valid": valid,
                 "global_exactness_activation_allowed": False},
                indent=2, sort_keys=True) + "\n")
            return 0 if valid else 1
        if args.command == "softmax":
            if args.output is not None:
                _check_output(args.output, [args.request])
            request = _load_json(args.request)
            payload = softmax_candidate(**_softmax_request(request))
            return _emit(payload, args.output, [args.request])
        if args.command == "softmax-verify":
            request = _load_json(args.request)
            report = _load_json(args.report)
            expected = softmax_candidate(**_softmax_request(request))
            valid = (isinstance(report, dict)
                     and canonical_json(expected) == canonical_json(report))
            sys.stdout.write(json.dumps(
                {"valid": valid,
                 "global_exactness_activation_allowed": False},
                indent=2, sort_keys=True) + "\n")
            return 0 if valid else 1
        if args.command == "linear":
            if args.output is not None:
                _check_output(args.output, [args.request])
            request = _load_json(args.request)
            payload = linear_candidate(**_linear_request(request))
            return _emit(payload, args.output, [args.request])
        if args.command == "linear-verify":
            request = _load_json(args.request)
            report = _load_json(args.report)
            expected = linear_candidate(**_linear_request(request))
            valid = (isinstance(report, dict)
                     and canonical_json(expected) == canonical_json(report))
            sys.stdout.write(json.dumps(
                {"valid": valid,
                 "global_exactness_activation_allowed": False},
                indent=2, sort_keys=True) + "\n")
            return 0 if valid else 1
        if args.command == "softcap":
            if args.output is not None:
                _check_output(args.output, [args.request])
            request = _load_json(args.request)
            payload = softcap_candidate(**_softcap_request(request))
            return _emit(payload, args.output, [args.request])
        if args.command == "softcap-verify":
            request = _load_json(args.request)
            report = _load_json(args.report)
            expected = softcap_candidate(**_softcap_request(request))
            valid = (isinstance(report, dict)
                     and canonical_json(expected) == canonical_json(report))
            sys.stdout.write(json.dumps(
                {"valid": valid,
                 "global_exactness_activation_allowed": False},
                indent=2, sort_keys=True) + "\n")
            return 0 if valid else 1
        program = _load_json(args.program)
        profile = _load_json(args.profile)
        parameters = _load_json(args.parameters)
        report = _load_json(args.report)
        if args.command == "verify":
            inputs = _load_json(args.inputs)
            verdict = verify_candidate_instruction(
                program, profile, inputs, parameters, report)
        else:
            tokens = _load_json(args.tokens)
            _, verifier = _cone_backend(profile)
            verdict = verifier(
                program, profile, tokens, parameters, report)
        if not isinstance(verdict, dict):
            raise ValueError("Verifier returned a non-object verdict")
        if verdict.get("global_exactness_activation_allowed") is True:
            raise ValueError("Verifier returned an inadmissible verdict")
        verdict = {**verdict,
                   "valid": verdict.get("valid") is True,
                   "global_exactness_activation_allowed": False}
        sys.stdout.write(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
        return 0 if verdict["valid"] else 1
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        sys.stderr.write(
            json.dumps({"status": "rejected", "valid": False,
                        "global_exactness_activation_allowed": False,
                        "error": str(exc)},
                       sort_keys=True) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
