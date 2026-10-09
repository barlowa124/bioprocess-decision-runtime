from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import gemma_qualification as workflow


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare, acquire, assess, freeze and verify Gemma "
                    "qualification workflow artifacts")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("--output", type=Path, required=True)
    acquire_cmd = commands.add_parser("acquire")
    acquire_cmd.add_argument("--plan", type=Path, required=True)
    acquire_cmd.add_argument("--model-path", type=Path, required=True)
    acquire_cmd.add_argument("--stage", choices=list(workflow.STAGES),
                             required=True)
    acquire_cmd.add_argument("--development", type=Path)
    acquire_cmd.add_argument("--freeze", type=Path)
    acquire_cmd.add_argument("--output", type=Path, required=True)
    assess_cmd = commands.add_parser("assess")
    assess_cmd.add_argument("--plan", type=Path, required=True)
    assess_cmd.add_argument("--acquisition", type=Path, required=True)
    assess_cmd.add_argument("--stage", choices=list(workflow.STAGES),
                            required=True)
    assess_cmd.add_argument("--output", type=Path)
    freeze_cmd = commands.add_parser("freeze")
    freeze_cmd.add_argument("--plan", type=Path, required=True)
    freeze_cmd.add_argument("--development", type=Path, required=True)
    freeze_cmd.add_argument("--output", type=Path, required=True)
    verify_cmd = commands.add_parser("verify")
    verify_cmd.add_argument("--plan", type=Path, required=True)
    verify_cmd.add_argument("--development", type=Path, required=True)
    verify_cmd.add_argument("--freeze", type=Path, required=True)
    verify_cmd.add_argument("--heldout", type=Path, required=True)
    verify_cmd.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            _check_output(args.output, [])
            payload = workflow.prepare_plan()
            return _emit(payload, args.output, [])
        if args.command == "acquire":
            inputs = [args.plan, args.model_path]
            if args.development is not None:
                inputs.append(args.development)
            if args.freeze is not None:
                inputs.append(args.freeze)
            _check_output(args.output, inputs)
            if args.output.resolve().is_relative_to(
                    args.model_path.resolve()):
                raise ValueError(
                    "Acquisition output must not live inside the pinned "
                    "model asset directory")
            plan = _load_json(args.plan)
            development = (_load_json(args.development)
                           if args.development is not None else None)
            frozen = (_load_json(args.freeze)
                      if args.freeze is not None else None)
            if args.stage == "heldout":
                if development is None or frozen is None:
                    raise ValueError(
                        "Heldout acquisition requires --development and "
                        "--freeze")
            elif development is not None or frozen is not None:
                raise ValueError(
                    "Development acquisition accepts no --development or "
                    "--freeze inputs")
            from . import gemma_qualification_acquire as acquire
            payload = acquire.acquire(plan, args.model_path, args.stage,
                                      development=development,
                                      frozen=frozen)
            return _emit(payload, args.output, inputs)
        if args.command == "assess":
            plan = _load_json(args.plan)
            acquisition = _load_json(args.acquisition)
            inputs = [args.plan, args.acquisition]
            if args.output is not None:
                _check_output(args.output, inputs)
            result = workflow.assess_acquisition(plan, acquisition,
                                                 args.stage)
            payload = workflow.seal(result, "assessment_sha256")
            _emit(payload, args.output, inputs)
            return 0 if payload["all_declared_checks_pass"] else 1
        if args.command == "freeze":
            inputs = [args.plan, args.development]
            _check_output(args.output, inputs)
            plan = _load_json(args.plan)
            development = _load_json(args.development)
            payload = workflow.freeze_hypothesis(plan, development)
            return _emit(payload, args.output, inputs)
        plan = _load_json(args.plan)
        development = _load_json(args.development)
        frozen = _load_json(args.freeze)
        heldout = _load_json(args.heldout)
        inputs = [args.plan, args.development, args.freeze, args.heldout]
        if args.output is not None:
            _check_output(args.output, inputs)
        payload = workflow.qualification_report(plan, development,
                                                frozen, heldout)
        _emit(payload, args.output, inputs)
        return 0 if payload["declared_case_evidence_supports_hypothesis"] else 1
    except (ValueError, TypeError, KeyError, AttributeError, OSError,
            RuntimeError) as exc:
        sys.stderr.write(
            json.dumps({"valid": False, "status": "rejected",
                        "error": str(exc),
                        "global_exactness_activation_allowed": False},
                       sort_keys=True) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
