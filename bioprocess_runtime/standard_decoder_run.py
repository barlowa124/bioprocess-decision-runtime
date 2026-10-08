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
    raise ValueError("Unsupported connected profile ID")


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
    cone_profile_cmd.add_argument("--profile-version",
                                  choices=["v1", "v2", "v3"], default="v1")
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
                     "v3": make_connected_profile_v3}[args.profile_version]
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
