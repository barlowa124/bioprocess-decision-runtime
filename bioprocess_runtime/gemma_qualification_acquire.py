from __future__ import annotations

import copy
import hashlib
import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import gemma_qualification as workflow
from .serialization import canonical_json


HASH_CHUNK_BYTES = 1 << 20


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _platform_guard() -> None:
    if sys.platform == "darwin":
        raise RuntimeError("Gemma acquisition is disabled on the Mac; prepare and verify artifacts offline, then acquire on the pinned CUDA machine")
    if sys.platform not in ("linux", "win32"):
        raise RuntimeError("Acquisition requires the declared Linux or Windows CUDA runtime")


def acquire(plan: Any, model_path: str | Path, stage: str, *,
            development: Any = None, frozen: Any = None) -> dict[str, Any]:
    workflow.validate_plan(plan)
    if stage not in workflow.STAGES:
        raise ValueError("Unknown acquisition stage")
    if stage == "heldout":
        if canonical_json(frozen) != canonical_json(workflow.freeze_hypothesis(plan, development)):
            raise ValueError("Heldout acquisition requires the frozen passing development evidence")
    _platform_guard()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
        raise RuntimeError("Acquisition requires CUBLAS_WORKSPACE_CONFIG=:4096:8 in its process")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gemma3 import modeling_gemma3 as g3
    from .gemma_ir import compile_gemma_ir
    from .gemma_ir_interpreter import bind_model_tensors, execute_gemma_ir
    from .operational_semantics import build_architecture_manifest, tensor_descriptor

    if not torch.cuda.is_available():
        raise RuntimeError("Pinned Gemma acquisition requires CUDA; CPU/MPS fallback is forbidden")
    if torch.__version__ != plan["runtime_contract"]["torch"] or transformers.__version__ != plan["runtime_contract"]["transformers"] or torch.cuda.get_device_name(0) != plan["runtime_contract"]["gpu"]:
        raise RuntimeError("Torch, Transformers or GPU identity differs from the declared runtime")
    sources = workflow.source_bindings()
    if sources != plan["source_sha256"]:
        raise ValueError("Acquisition source bindings drifted")
    directory = Path(model_path)
    assets = {name: _file_sha256(directory / name) for name in plan["model_assets"]}
    if assets != plan["model_assets"]:
        raise ValueError("Checkpoint or tokenizer bytes differ from pinned Gemma assets")
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(directory), local_files_only=True, use_safetensors=True,
                                               trust_remote_code=False, torch_dtype=torch.bfloat16,
                                               attn_implementation="eager").to("cuda:0")
    model.eval()
    if type(model).__name__ != "Gemma3ForCausalLM" or model.config.num_hidden_layers != 18 or model.config.num_attention_heads != 4 or model.config.head_dim != 256:
        raise RuntimeError("Loaded architecture differs from the pinned Gemma text checkpoint")
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if type(eos_ids) is int else eos_ids
    if not isinstance(eos_ids, list) or not eos_ids or any(type(value) is not int or not 0 <= value < 262144 for value in eos_ids):
        raise RuntimeError("Pinned generation configuration has no valid EOS IDs")
    manifest = build_architecture_manifest(model, tokenizer, directory)
    program = compile_gemma_ir(manifest)
    parameters = bind_model_tensors(program, model, verify_hashes=True)
    target_sites = [tuple(site) for site in plan["hypothesis"]["target_sites"]]
    control_sites = [tuple(site) for site in plan["hypothesis"]["control_sites"]]
    capture_sites = set(target_sites + control_sites)

    def forward(context):
        if context.shape[1] > plan["max_context_tokens"]:
            raise RuntimeError("Untruncated context exceeds the declared acquisition budget")
        with torch.inference_mode():
            logits = model(input_ids=context, use_cache=False, logits_to_keep=1).logits
        if logits.dtype != torch.bfloat16 or list(logits.shape) != [1, 1, 262144] or not bool(torch.isfinite(logits).all().item()):
            raise RuntimeError("Native output is outside the declared finite BF16 logit contract")
        return logits

    def point(logits):
        selected = int(torch.argmax(logits[0, 0]).item())
        return {"selected_token_id": selected, "selected_piece": tokenizer.decode([selected]).strip(),
                "logits": tensor_descriptor(logits)}

    @contextmanager
    def instrument(captured, patches):
        original = g3.eager_attention_forward

        def wrapped(module, *args, **kwargs):
            output, weights = original(module, *args, **kwargs)
            if list(output.shape[-2:]) != [4, 256] or output.dtype != torch.bfloat16:
                raise RuntimeError("Attention output does not match the declared head boundary")
            for layer, head in capture_sites:
                if module.layer_idx == layer:
                    captured[(layer, head)] = output[0, -1, head].detach().clone()
            applicable = [replacement for replacement in patches if any(layer == module.layer_idx for layer, _ in replacement)]
            if applicable:
                output = output.clone()
                for replacement in applicable:
                    for (layer, head), vector in replacement.items():
                        if layer == module.layer_idx:
                            if list(vector.shape) != [256] or vector.dtype != output.dtype or vector.device != output.device:
                                raise RuntimeError("Causal replacement violates the bound head-vector contract")
                            output[0, -1, head] = vector
            return output, weights

        g3.eager_attention_forward = wrapped
        try:
            yield
        finally:
            g3.eager_attention_forward = original

    def generate(variant, budget):
        initial = tokenizer.apply_chat_template([{"role": "user", "content": variant["prompt"]}],
                                               add_generation_prompt=True, return_tensors="pt").to("cuda:0")
        context = initial.clone()
        generated, comparisons, contexts = [], [], []
        for _ in range(budget):
            native = forward(context)
            with torch.inference_mode():
                predicted = execute_gemma_ir(program, parameters, context)
            if predicted.logits.dtype != native.dtype or list(predicted.logits.shape) != list(native.shape):
                raise RuntimeError("Typed IR logits violate the native comparison shape/dtype contract")
            mismatch = int((native.view(torch.int16) != predicted.logits.view(torch.int16)).sum().item())
            comparisons.append({"context_token_ids": context[0].detach().cpu().tolist(),
                                "native_logits": tensor_descriptor(native), "ir_logits": tensor_descriptor(predicted.logits),
                                "mismatch_count": mismatch, "ir_trace_root_sha256": predicted.root_sha256})
            contexts.append(context.clone())
            selected = int(torch.argmax(native[0, 0]).item())
            generated.append(selected)
            context = torch.cat((context, torch.tensor([[selected]], dtype=torch.int64, device=context.device)), dim=1)
            if selected in eos_ids:
                break
        record = {"name": variant["name"], "prompt_sha256": variant["prompt_sha256"],
                  "prompt_token_ids": initial[0].detach().cpu().tolist(),
                  "output_text": tokenizer.decode(generated, skip_special_tokens=True),
                  "output_token_ids": generated, "comparisons": comparisons}
        return record, contexts

    def causal_probe(case, records, contexts):
        ids_a, ids_b = records["a"]["output_token_ids"], records["b"]["output_token_ids"]
        decision = next((index for index, (a, b) in enumerate(zip(ids_a, ids_b)) if a != b), None)
        if decision is None or [tokenizer.decode([ids[decision]]).strip() for ids in (ids_a, ids_b)] != case["decision_digits"]:
            return {"eligible": False, "reason": "No shared-prefix decision between the declared answer digits"}
        baselines, vectors = {}, {}
        for name in ("a", "b"):
            baseline = forward(contexts[name][decision])
            captured = {}
            with instrument(captured, []):
                noop = forward(contexts[name][decision])
            if tensor_descriptor(noop)["sha256"] != tensor_descriptor(baseline)["sha256"] or set(captured) != capture_sites:
                raise RuntimeError("Instrumentation changes the unmodified forward or lacks a required site")
            if tensor_descriptor(baseline)["sha256"] != records[name]["comparisons"][decision]["native_logits"]["sha256"]:
                raise RuntimeError("Causal baseline does not reproduce its recorded native generation decision")
            baselines[name], vectors[name] = point(baseline), captured
        directions = []
        for recipient, donor in (("b", "a"), ("a", "b")):
            recipient_vectors = {site: vectors[recipient][site] for site in target_sites}
            donor_vectors = {site: vectors[donor][site] for site in target_sites}
            control_vectors = {site: vectors[donor][site] for site in control_sites}
            norm_vectors = {}
            for site in target_sites:
                r, d = recipient_vectors[site].float(), donor_vectors[site].float()
                r_norm, d_norm = torch.linalg.vector_norm(r), torch.linalg.vector_norm(d)
                if not bool(torch.isfinite(r_norm).item()) or not bool(torch.isfinite(d_norm).item()) or float(r_norm.item()) == 0:
                    return {"eligible": False, "reason": "Magnitude-only control is undefined for a zero or nonfinite recipient norm"}
                norm_vectors[site] = (r * (d_norm / r_norm)).to(torch.bfloat16)
            replacements = {"sham": [recipient_vectors], "donor_patch": [donor_vectors],
                            "norm_control": [norm_vectors], "site_control": [control_vectors],
                            "rescue": [donor_vectors, recipient_vectors]}
            conditions = {"baseline": baselines[recipient]}
            for name, patches in replacements.items():
                with instrument({}, patches):
                    conditions[name] = point(forward(contexts[recipient][decision]))
            directions.append({"recipient": recipient, "donor": donor, "conditions": conditions,
                               "recipient_vector_sha256": {f"{layer}:{head}": tensor_descriptor(vector)["sha256"] for (layer, head), vector in recipient_vectors.items()},
                               "donor_vector_sha256": {f"{layer}:{head}": tensor_descriptor(vector)["sha256"] for (layer, head), vector in donor_vectors.items()}})
        return {"eligible": True, "decision_step": decision, "directions": directions}

    observed = []
    for case in (item for item in plan["cases"] if item["stage"] == stage):
        records, contexts = {}, {}
        for variant in case["variants"]:
            records[variant["name"]], contexts[variant["name"]] = generate(variant, plan["max_new_tokens"][case["track"]])
        observed.append({"case_id": case["case_id"], "variants": [records[variant["name"]] for variant in case["variants"]],
                         "causal": causal_probe(case, records, contexts)})
    if workflow.source_bindings() != sources or {name: _file_sha256(directory / name) for name in assets} != assets:
        raise ValueError("Sources or model assets changed during acquisition")
    runtime = {**copy.deepcopy(plan["runtime_contract"]), "python": sys.version, "platform": platform.platform(),
               "cuda_runtime": torch.version.cuda, "device_ordinal": 0}
    body = {"schema_version": 1, "protocol_id": workflow.PROTOCOL_ID, "stage": stage,
            "plan_sha256": plan["plan_sha256"], "source_sha256": sources, "model_assets": assets,
            "runtime": runtime, "acquisition_mode": "native_recorded", "cases": observed,
            "manifest_sha256": manifest["manifest_sha256"], "program_sha256": program["program_sha256"],
            "backend_comparison_scope": "native_Gemma_eager_vs_typed_IR_shared_PyTorch_primitives_on_recorded_contexts",
            "independent_primitive_semantics_qualified": False, "global_exactness_activation_allowed": False}
    if stage == "heldout":
        body["freeze_sha256"] = frozen["freeze_sha256"]
    return workflow.seal(body, "acquisition_sha256")
