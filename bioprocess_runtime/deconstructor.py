from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .gemma_ir import compile_gemma_ir, verify_gemma_ir
from .serialization import canonical_json


ADAPTERS = {
    "gemma": {"adapter": "gemma-decoder-v1", "classes": ("GemmaForCausalLM",)},
    "gemma2": {"adapter": "gemma-decoder-v1", "classes": ("Gemma2ForCausalLM",)},
    "gemma3_text": {"adapter": "gemma-decoder-v1", "classes": ("Gemma3ForCausalLM",)},
    "qwen2": {"adapter": "standard-decoder-v1", "classes": ("Qwen2ForCausalLM",)},
    "llama": {"adapter": "standard-decoder-v1", "classes": ("LlamaForCausalLM",)},
}
SCHEMA_VERSION = 1
SCOPE = (
    "Offline architecture-manifest inspection and structural IR lowering. "
    "No model inference, numerical equivalence certificate, independent primitive "
    "qualification, or deployed-backend correspondence is established."
)
FLOAT_DTYPES = frozenset({"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"})


def adapter_catalog() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "adapters": [
            {"model_type": name, "adapter": entry["adapter"],
             "model_classes": list(entry["classes"]), "status": "candidate"}
            for name, entry in sorted(ADAPTERS.items())
        ],
        "independent_primitive_execution_qualified": False,
    }


def _source_declaration(filename: str, name: str) -> tuple[Any, str]:
    source = Path(__file__).with_name(filename).read_bytes()
    tree = ast.parse(source)
    assignments = [node.value for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError(f"Expected one source declaration for {name}")
    value = assignments[0]
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset" and len(value.args) == 1 and not value.keywords:
        value = value.args[0]
    return ast.literal_eval(value), hashlib.sha256(source).hexdigest()


def independent_execution_coverage(program: Any, *, target: str = "selected_token_id",
                                   primitive_certificate: Any = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scope": "Offline dependency-cone and source-declaration inventory. Declared implementations and historical bounded conformance do not qualify this program or authorize execution.",
        "status": "rejected",
        "program_sha256": program.get("program_sha256") if isinstance(program, dict) and isinstance(program.get("program_sha256"), str) else None,
        "target": target if isinstance(target, str) else None,
        "source_sha256": {},
        "engine_program_sha256": None,
        "engine_program_binding_matches": False,
        "required_instruction_ids": [],
        "opcodes": [],
        "standalone_arithmetic_candidates": [],
        "missing_independent_opcodes": [],
        "unresolved_qualification_opcodes": [],
        "bounded_index_certificate": {"status": "not_supplied", "reexecution_performed": False},
        "blockers": [],
        "all_reached_primitive_semantics_qualified": False,
        "independent_primitive_execution_qualified": False,
        "bit_exact_numerical_execution_qualified": False,
        "deployed_backend_correspondence_established": False,
        "global_exactness_activation_allowed": False,
    }

    def finish() -> dict[str, Any]:
        digest = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
        return {**body, "coverage_sha256": digest}

    def blocker(code: str, detail: str) -> None:
        body["blockers"].append({"code": code, "detail": detail})

    try:
        valid = verify_gemma_ir(program).get("valid")
    except (TypeError, ValueError, KeyError, AttributeError):
        valid = False
    if not valid:
        blocker("invalid_program", "Coverage requires an intact structurally verified IR")
        return finish()
    if not isinstance(target, str) or target == "input_ids" or target not in program["tensors"]:
        body["target"] = target if isinstance(target, str) else None
        blocker("invalid_target", "Target must name a produced IR tensor")
        return finish()
    needed = {target}
    nodes = []
    for instruction in reversed(program["instructions"]):
        if needed.intersection(instruction["outputs"]):
            nodes.append(instruction)
            needed.difference_update(instruction["outputs"])
            needed.update(instruction["inputs"])
    nodes.reverse()
    if needed != {"input_ids"}:
        blocker("disconnected_target", "Target cone must terminate at token inputs")
        return finish()
    body["required_instruction_ids"] = [node["id"] for node in nodes]
    grouped = {}
    for node in nodes:
        grouped.setdefault(node["opcode"], []).append(node["id"])
    try:
        supported, engine_hash = _source_declaration("gemma_independent.py", "SUPPORTED")
        engine_program, binding_hash = _source_declaration("gemma_first_layer.py", "PROGRAM_SHA256")
        index_opcodes, primitive_hash = _source_declaration("gemma_ir_primitives.py", "EXACT_INDEX_OPCODES")
        if not isinstance(supported, set) or not isinstance(index_opcodes, set) or not all(isinstance(op, str) for op in supported | index_opcodes):
            raise ValueError("Opcode declarations must be sets of strings")
        if not isinstance(engine_program, str) or len(engine_program) != 64 or any(char not in "0123456789abcdef" for char in engine_program):
            raise ValueError("Engine program binding must be a SHA256 value")
        body["source_sha256"] = {"gemma_independent.py": engine_hash,
                                 "gemma_first_layer.py": binding_hash,
                                 "gemma_ir_primitives.py": primitive_hash}
    except (OSError, SyntaxError, ValueError, TypeError) as exc:
        blocker("unavailable_engine_declarations", str(exc))
        return finish()
    candidate_profiles: dict[str, list[str]] = {}
    for source_file in ("standard_decoder_primitives.py", "standard_decoder_norm.py",
                        "standard_decoder_silu.py", "standard_decoder_rotary.py",
                        "standard_decoder_attention.py",
                        "standard_decoder_softmax.py",
                        "standard_decoder_linear.py",
                        "standard_decoder_residual.py",
                        "standard_decoder_product.py",
                        "standard_decoder_selection.py",
                        "standard_decoder_softcap.py"):
        try:
            candidate_opcodes, candidate_hash = _source_declaration(source_file, "CANDIDATE_OPCODES")
            candidate_profile, profile_hash = _source_declaration(source_file, "PROFILE_ID")
            if not isinstance(candidate_opcodes, set) or not all(isinstance(op, str) for op in candidate_opcodes) or not isinstance(candidate_profile, str) or not candidate_profile or candidate_hash != profile_hash:
                raise ValueError("Standalone candidate declarations are invalid or changed during inspection")
            body["standalone_arithmetic_candidates"].append({
                "profile_id": candidate_profile, "opcodes": sorted(candidate_opcodes),
                "source_file": source_file,
                "source_sha256": candidate_hash,
                "scope": "Explicit standalone arithmetic candidate, not registered with the pinned independent dispatcher or qualified against a deployed backend",
                "primitive_semantics_qualified": False,
            })
            for opcode in candidate_opcodes:
                candidate_profiles.setdefault(opcode, []).append(candidate_profile)
        except (OSError, SyntaxError, ValueError, TypeError) as exc:
            blocker("unavailable_candidate_declarations", f"{source_file}: {exc}")
    body["engine_program_sha256"] = engine_program
    body["engine_program_binding_matches"] = program["program_sha256"] == engine_program
    if not body["engine_program_binding_matches"]:
        blocker("engine_program_binding_mismatch", "The existing independent engine admits only its pinned Gemma program")
    certificate_valid = False
    tested = set()
    if primitive_certificate is not None:
        try:
            from .gemma_ir_primitives import verify_primitive_qualification_certificate

            verification = verify_primitive_qualification_certificate(primitive_certificate, reexecute=False)
            certificate_valid = verification.get("valid") is True
        except (TypeError, ValueError, RuntimeError, AttributeError, ImportError):
            verification = {"valid": False, "reexecution_performed": False}
        body["bounded_index_certificate"] = {
            "status": "valid_historical_bounded_conformance" if certificate_valid else "invalid",
            "verification": verification,
            "certificate_sha256": primitive_certificate.get("certificate_sha256") if isinstance(primitive_certificate, dict) and isinstance(primitive_certificate.get("certificate_sha256"), str) else None,
            "reexecution_performed": False,
            "target_domain_applicability_established": False,
        }
        if certificate_valid:
            tested = set(primitive_certificate["independently_tested_opcodes"])
        else:
            blocker("invalid_index_certificate", "The supplied bounded index certificate failed its existing verifier")
    for opcode, instruction_ids in sorted(grouped.items()):
        implemented = opcode in supported
        if not implemented:
            body["missing_independent_opcodes"].append(opcode)
        body["opcodes"].append({
            "opcode": opcode,
            "instruction_ids": instruction_ids,
            "instruction_count": len(instruction_ids),
            "kind": "index_or_data_movement" if opcode in index_opcodes else "floating_point",
            "implementation_declared": implemented,
            "standalone_candidate_profile_ids": sorted(candidate_profiles.get(opcode, [])),
            "historical_bounded_index_conformance_available": opcode in tested,
            "target_domain_applicability_established": False,
            "primitive_semantics_qualified": False,
        })
    body["unresolved_qualification_opcodes"] = sorted(grouped)
    if body["missing_independent_opcodes"]:
        blocker("missing_independent_implementations", "Reached operations lack an independent dispatcher implementation")
    blocker("execution_inputs_not_verified", "Token inputs, parameter snapshots, primitive providers and execution profiles have not been validated")
    blocker("primitive_qualification_unresolved", "Source declarations and bounded conformance do not establish unrestricted primitive semantics")
    body["status"] = "blocked"
    return finish()


def verify_independent_execution_coverage(program: Any, report: Any, *,
                                         target: str = "selected_token_id",
                                         primitive_certificate: Any = None) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False}
    try:
        expected = independent_execution_coverage(program, target=target,
                                                  primitive_certificate=primitive_certificate)
        return {"valid": report == expected,
                "global_exactness_activation_allowed": False}
    except (TypeError, ValueError, KeyError, AttributeError):
        return {"valid": False}


def _expected_parameter_shapes(program: dict[str, Any]) -> dict[str, list[int]]:
    shapes = {}
    tensors = program["tensors"]
    configuration = program["configuration"]
    for instruction in program["instructions"]:
        refs = instruction["parameter_refs"]
        if not refs:
            continue
        opcode = instruction["opcode"]
        if opcode == "EMBEDDING":
            shapes[refs[0]] = [configuration["vocabulary_size"], configuration["hidden_size"]]
        elif opcode in {"LINEAR", "LINEAR_BIAS"}:
            width = tensors[instruction["inputs"][0]]["shape"][-1]
            output = tensors[instruction["outputs"][0]]["shape"][-1]
            shapes[refs[0]] = [output, width]
            if opcode == "LINEAR_BIAS":
                shapes[refs[1]] = [output]
        elif opcode in {"RMS_NORM", "RMS_NORM_PLAIN"}:
            shapes[refs[0]] = [tensors[instruction["inputs"][0]]["shape"][-1]]
        elif opcode == "ROTARY_TABLE":
            shapes[refs[0]] = [configuration["head_dimension"] // 2]
    return shapes


def deconstruct_manifest(manifest: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "status": "rejected",
        "adapter": None,
        "model_type": None,
        "model_class": None,
        "source_manifest_sha256": None,
        "blockers": [],
        "structural_verification": None,
        "independent_execution_coverage": None,
        "program_sha256": None,
        "opcode_counts": {},
        "unbound_parameters": [],
        "unused_buffers": [],
        "bit_exact_numerical_execution_qualified": False,
        "independent_primitive_execution_qualified": False,
        "deployed_backend_correspondence_established": False,
    }

    def reject(code: str, detail: str) -> dict[str, Any]:
        report["blockers"].append({"code": code, "detail": detail})
        return {"report": report, "program": None}

    if not isinstance(manifest, dict) or not isinstance(manifest.get("model"), dict):
        return reject("invalid_manifest", "Manifest must contain a model mapping")
    model = manifest["model"]
    config = model.get("config")
    if not isinstance(config, dict):
        return reject("invalid_configuration", "Manifest must contain model configuration")
    report["model_class"] = model.get("class")
    report["model_type"] = config.get("model_type")
    report["source_manifest_sha256"] = manifest.get("manifest_sha256")
    try:
        body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        digest = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        return reject("invalid_manifest", "Manifest must contain finite JSON values")
    if digest != manifest.get("manifest_sha256"):
        return reject("manifest_hash_mismatch", "Manifest content does not match its declared hash")
    model_type = config.get("model_type")
    model_class = model.get("class")
    if model_type is None:
        matches = [name for name, entry in ADAPTERS.items() if model_class in entry["classes"]]
        model_type = matches[0] if len(matches) == 1 else None
    entry = ADAPTERS.get(model_type) if isinstance(model_type, str) else None
    if entry is None:
        return reject("unsupported_architecture", f"No explicit adapter for model_type={model_type!r}")
    report["model_type"] = model_type
    report["adapter"] = entry["adapter"]
    if model_class not in entry["classes"]:
        return reject("architecture_identity_mismatch", "Model class and configuration must select the same adapter")
    if config.get("quantization_config") is not None:
        return reject("unsupported_quantization", "Quantized parameter semantics are not bound by this adapter")
    rotary_factor = config.get("partial_rotary_factor", 1.0)
    if not isinstance(rotary_factor, (int, float)) or isinstance(rotary_factor, bool) or rotary_factor != 1.0:
        return reject("unsupported_partial_rotary", "Partial rotary dimensions require a separate lowering")
    if model_type == "qwen2" and config.get("use_sliding_window") is True:
        return reject("unsupported_attention_schedule", "Qwen2 sliding-window layer scheduling is not bound by this adapter")
    for field in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
                  "num_key_value_heads", "vocab_size"):
        value = config.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            return reject("invalid_dimensions", f"{field} must be a positive integer")
    head_dimension = config.get("head_dim")
    if head_dimension is None:
        if config["hidden_size"] % config["num_attention_heads"]:
            return reject("invalid_dimensions", "Derived attention head dimension must be integral")
        head_dimension = config["hidden_size"] // config["num_attention_heads"]
    if not isinstance(head_dimension, int) or isinstance(head_dimension, bool) or head_dimension <= 0 or head_dimension % 2:
        return reject("invalid_dimensions", "Rotary head dimension must be positive and even")
    epsilon = config.get("rms_norm_eps")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0:
        return reject("invalid_normalization", "RMS epsilon must be finite and positive")
    descriptors = []
    parameter_names = set()
    buffer_names = set()
    for field, names in (("parameter_tensors", parameter_names), ("buffer_tensors", buffer_names)):
        values = model.get(field, [])
        if not isinstance(values, list):
            return reject("invalid_tensor_inventory", f"{field} must be a list")
        for descriptor in values:
            if not isinstance(descriptor, dict) or not isinstance(descriptor.get("name"), str):
                return reject("invalid_tensor_inventory", "Every tensor must have a string name")
            name = descriptor["name"]
            if name in parameter_names or name in buffer_names:
                return reject("invalid_tensor_inventory", f"Duplicate tensor name: {name}")
            names.add(name)
            shape = descriptor.get("shape")
            if not isinstance(shape, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape):
                return reject("invalid_tensor_inventory", f"Invalid tensor shape: {name}")
            numel = descriptor.get("numel")
            if not isinstance(numel, int) or isinstance(numel, bool) or numel != math.prod(shape):
                return reject("invalid_tensor_inventory", f"Tensor element count does not match shape: {name}")
            dtype = descriptor.get("dtype")
            if not isinstance(dtype, str) or dtype not in FLOAT_DTYPES:
                return reject("unsupported_tensor_dtype", f"Unsupported tensor dtype: {name}")
            descriptors.append(descriptor)
    if "lm_head.weight" not in parameter_names and config.get("tie_word_embeddings") is not True:
        return reject("unbound_output_head", "A missing output head requires an explicit tied-embedding configuration")
    try:
        program = compile_gemma_ir(manifest)
        verification = verify_gemma_ir(program, manifest)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return reject("lowering_rejected", str(exc))
    report["structural_verification"] = verification
    if not verification.get("valid"):
        return reject("structural_verification_failed", "Compiled IR failed structural verification")
    expected_shapes = _expected_parameter_shapes(program)
    execution_dtype = program["configuration"]["dtype"]
    if execution_dtype not in FLOAT_DTYPES:
        return reject("unsupported_execution_dtype", "IR execution dtype must be a supported floating-point type")
    typed_refs = {
        name for instruction in program["instructions"]
        if instruction["opcode"] in {"EMBEDDING", "LINEAR", "LINEAR_BIAS", "RMS_NORM", "RMS_NORM_PLAIN"}
        for name in instruction["parameter_refs"]
    }
    scalar_refs = {
        name for instruction in program["instructions"] if instruction["opcode"] == "SCALE"
        for name in instruction["parameter_refs"]
    }
    for descriptor in descriptors:
        name = descriptor["name"]
        expected = expected_shapes.get(name)
        if expected is not None and descriptor["shape"] != expected:
            return reject("tensor_shape_mismatch", f"{name} requires shape {expected}, received {descriptor['shape']}")
        if name in scalar_refs and descriptor["numel"] != 1:
            return reject("tensor_shape_mismatch", f"{name} must bind a single scalar value")
        if name in typed_refs and descriptor["dtype"] != execution_dtype:
            return reject("tensor_dtype_mismatch", f"{name} must match declared execution dtype {execution_dtype}")
    referenced = {name for instruction in program["instructions"] for name in instruction["parameter_refs"]}
    report["unbound_parameters"] = sorted(parameter_names - referenced)
    report["unused_buffers"] = sorted(buffer_names - referenced)
    if report["unbound_parameters"]:
        return reject("unbound_parameters", "Trainable tensor bindings remain outside the compiled program")
    report["status"] = "compiled"
    report["program_sha256"] = program["program_sha256"]
    report["opcode_counts"] = dict(sorted(Counter(i["opcode"] for i in program["instructions"]).items()))
    report["independent_execution_coverage"] = independent_execution_coverage(program)
    return {"report": report, "program": program}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and lower a frozen model architecture manifest")
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--coverage", type=Path)
    parser.add_argument("--primitive-certificate", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--program", type=Path)
    args = parser.parse_args(argv)
    if args.catalog:
        if args.manifest or args.coverage or args.report or args.program or args.primitive_certificate or args.target:
            parser.error("--catalog cannot be combined with input or output options")
        print(json.dumps(adapter_catalog(), indent=2, sort_keys=True))
        return 0
    if (args.manifest is None) == (args.coverage is None):
        parser.error("Select exactly one of --manifest or --coverage")
    if args.coverage is None and (args.target is not None or args.primitive_certificate is not None):
        parser.error("--target and --primitive-certificate require --coverage")
    if args.coverage is not None and args.program is not None:
        parser.error("--program is only an output for manifest compilation")
    paths = [p.resolve() for p in (args.report, args.program) if p is not None]
    inputs = [p.resolve() for p in (args.manifest, args.coverage, args.primitive_certificate) if p is not None]
    if len(paths) != len(set(paths)) or set(inputs).intersection(paths):
        parser.error("Input and output paths must be distinct")
    if any(p.exists() for p in paths):
        parser.error("Output paths must be new")
    try:
        if args.coverage is not None:
            program = json.loads(args.coverage.read_text(encoding="utf-8"))
            certificate = json.loads(args.primitive_certificate.read_text(encoding="utf-8")) if args.primitive_certificate is not None else None
            result = {"report": independent_execution_coverage(
                program, target=args.target if args.target is not None else "selected_token_id",
                primitive_certificate=certificate), "program": None}
            exit_code = 1 if result["report"]["status"] == "rejected" else 0
        else:
            result = deconstruct_manifest(json.loads(args.manifest.read_text(encoding="utf-8")))
            exit_code = 0 if result["program"] is not None else 1
        report = json.dumps(result["report"], indent=2, sort_keys=True)
        if args.program is not None and result["program"] is not None:
            with args.program.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(result["program"], indent=2, sort_keys=True) + "\n")
        if args.report is not None:
            with args.report.open("x", encoding="utf-8") as handle:
                handle.write(report + "\n")
        print(report)
        return exit_code
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
