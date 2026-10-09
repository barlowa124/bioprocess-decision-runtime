from __future__ import annotations

import copy
import hashlib
import math
import re
from pathlib import Path
from typing import Any

from . import standard_decoder_attention as attention
from . import standard_decoder_cone as v1
from . import standard_decoder_cone_v3 as v3
from . import standard_decoder_execution as instruction
from . import standard_decoder_layout as layout
from . import standard_decoder_linear as linear
from . import standard_decoder_product as product
from . import standard_decoder_residual as residual
from . import standard_decoder_rotary as rotary
from . import standard_decoder_softmax as score_ops
from .serialization import canonical_json


PROFILE_ID = "standard-decoder-token-rooted-multi-layer-v12"
MAX_LAYERS = 64
MAX_INSTRUCTIONS = 4096
MAX_MATRIX_SCALAR_PRODUCTS = 1 << 20
MAX_OUTPUT_ELEMENTS = 1 << 20
_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sources():
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise ValueError("Connected v12 source changed after import")
    return {**v3._sources(), **linear._sources(), **score_ops._sources(), **product._sources(), Path(__file__).name: digest}


def make_connected_profile(program: Any, target: str, bindings: dict[str, int]) -> dict[str, Any]:
    program = copy.deepcopy(program)
    try:
        valid = instruction.ir.verify_gemma_ir(program).get("valid")
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    match = re.fullmatch(r"hidden\.([1-9][0-9]*)", target) if isinstance(target, str) else None
    if not valid or match is None or target not in program["tensors"]:
        raise ValueError("V12 requires intact IR and a complete-layer hidden.N target")
    count = int(match.group(1))
    config = program["configuration"]
    if type(config["layers"]) is not int or not 1 <= count <= min(config["layers"], MAX_LAYERS):
        raise ValueError("Requested layer prefix is outside the declared bounded model")
    root = v1.make_connected_profile(program, "hidden.0", bindings)
    batch, sequence = bindings["B"], bindings["S"]
    hidden, intermediate, heads, kv_heads, dimension = (config[name] for name in
        ("hidden_size", "intermediate_size", "attention_heads", "key_value_heads", "head_dimension"))
    if any(type(value) is not int or value <= 0 for value in (hidden, intermediate, heads, kv_heads, dimension)) or heads % kv_heads:
        raise ValueError("Invalid standard-decoder layer geometry")
    if not isinstance(config["layer_types"], list) or len(config["layer_types"]) != config["layers"] or any(mode not in {"full_attention", "sliding_attention"} for mode in config["layer_types"][:count]):
        raise ValueError("Unsupported reached layer attention types")
    shapes = {"hidden": [batch, sequence, hidden], "mlp": [batch, sequence, intermediate],
              "scores": [batch, heads, sequence, sequence], "mask": [1, 1, sequence, sequence]}
    producers = {name: node for node in program["instructions"] for name in node["outputs"]}
    plans = {}

    def bind(opcode, inputs, outputs, refs=(), attributes=None, layer=None, kind=None):
        node = producers.get(next(iter(outputs)))
        if node is None or node["opcode"] != opcode or node["inputs"] != inputs or node["outputs"] != list(outputs) or node["parameter_refs"] != list(refs) or node["attributes"] != (attributes or {}) or (node["layer"] is not None if layer is None else type(node["layer"]) is not int or node["layer"] != layer):
            raise ValueError("Reached instruction does not match its declared standard-decoder role")
        if node["id"] in plans:
            raise ValueError("Duplicate role in the multi-layer schedule")
        if opcode != "ARANGE" and any(instruction._resolved(program, name, bindings) != shape for name, shape in outputs.items()):
            raise ValueError("Reached tensor geometry differs from its standard-decoder role")
        if opcode == "EMBEDDING":
            profile = root["instruction_profiles"][node["id"]]
        elif opcode in layout.SUPPORTED:
            profile = layout.make_layout_profile(program, node["id"], bindings)
        elif opcode in instruction.CANDIDATES:
            profile = instruction.make_instruction_profile(program, node["id"], bindings)
        elif opcode == "LINEAR":
            profile = linear.make_linear_profile(program, node["id"], bindings)
        elif opcode in rotary.CANDIDATE_OPCODES:
            profile = v3._rotary_profile(program, node, bindings)
        else:
            candidate = (attention if opcode in {"MATMUL_QK", "MATMUL_AV"} else product if opcode == "MUL"
                         else residual if kind == "residual" else score_ops)
            profile = {"opcode": opcode, "parameter_commitments": {}, "output_shapes": copy.deepcopy(outputs),
                       "candidate_profile": copy.deepcopy(candidate.PROFILE)}
            if opcode in {"MATMUL_QK", "MATMUL_AV"}:
                work = batch * heads * sequence * sequence * dimension
                if work > attention.DEFAULT_MAX_SCALAR_PRODUCTS:
                    raise ValueError("Attention matrix geometry exceeds its candidate limit")
                profile["matrix_scalar_products"] = work
            elif opcode in {"SCALE", "SOFTMAX"} or kind == "score_mask":
                if math.prod(shapes["scores"]) > score_ops.MAX_ELEMENTS:
                    raise ValueError("Attention score geometry exceeds its candidate limit")
                if opcode == "SCALE":
                    profile["scalar_f32_bits"] = score_ops.float32_scalar_bits(attributes["scalar"])
            elif opcode == "CAUSAL_MASK":
                window = attributes["sliding_window"]
                if sequence ** 2 > score_ops.MAX_ELEMENTS or (window is not None and (type(window) is not int or window <= 0)):
                    raise ValueError("Unsupported shared mask geometry or window")
                profile["sliding_window"] = window
            elif opcode in {"ADD", "MUL"}:
                limit = residual.MAX_ELEMENTS if opcode == "ADD" else product.MAX_ELEMENTS
                if any(math.prod(shape) > limit for shape in outputs.values()):
                    raise ValueError("Elementwise layer geometry exceeds its candidate limit")
            else:
                raise ValueError("Unsupported multi-layer opcode")
        plans[node["id"]] = {"kind": kind or opcode, "profile": profile}
        return node

    def projection(layer, input_name, output_name, output_shape, weight):
        bias = weight.removesuffix(".weight") + ".bias"
        refs = [weight] + ([bias] if bias in program["parameter_commitments"] else [])
        return bind("LINEAR_BIAS" if len(refs) == 2 else "LINEAR", [input_name], {output_name: output_shape}, refs, layer=layer)

    bind("ARANGE", ["input_ids"], {"position_ids": [1, sequence]}, attributes={"sequence_length": "S"})
    bind("EMBEDDING", ["input_ids"], {"hidden.0": shapes["hidden"]}, ["model.embed_tokens.weight"])
    modes, masks = set(), set()
    for layer in range(count):
        mode = config["layer_types"][layer]
        masks.add("sliding" if mode == "sliding_attention" else "full")
        modes.add("local" if mode == "sliding_attention" and "model.rotary_emb_local.inv_freq" in program["parameter_commitments"] else "global")
    for mode in sorted(modes):
        attributes = {"attention_scaling": 1.0}
        scale = config.get("rotary_position_scaling", 1.0)
        if mode == "global" and scale != 1.0:
            attributes["position_scaling"] = scale
        frequency = "model.rotary_emb.inv_freq" if mode == "global" else "model.rotary_emb_local.inv_freq"
        bind("ROTARY_TABLE", ["hidden.0", "position_ids"],
             {f"rotary.{mode}.{function}": [batch, sequence, dimension] for function in ("cosine", "sine")}, [frequency], attributes)
    for mode in sorted(masks):
        bind("CAUSAL_MASK", ["input_ids", "hidden.0"], {f"mask.{mode}": shapes["mask"]},
             attributes={"sequence_length": "S", "sliding_window": config["sliding_window"] if mode == "sliding" else None})
    for layer in range(count):
        stem, weight_stem = f"layer.{layer}", f"model.layers.{layer}"
        normalized = f"{stem}.attention.normalized"
        epsilon = {"epsilon": config["rms_norm_epsilon"]}
        bind("RMS_NORM_PLAIN", [f"hidden.{layer}"], {normalized: shapes["hidden"]}, [f"{weight_stem}.input_layernorm.weight"], epsilon, layer)
        for branch, head_count, short in (("query", heads, "q"), ("key", kv_heads, "k"), ("value", kv_heads, "v")):
            flat, split = f"{stem}.{branch}.flat", f"{stem}.{branch}.heads"
            projection(layer, normalized, flat, [batch, sequence, head_count * dimension], f"{weight_stem}.self_attn.{short}_proj.weight")
            bind("RESHAPE_TRANSPOSE_HEADS", [flat], {split: [batch, head_count, sequence, dimension]},
                 attributes={"heads": head_count, "head_dimension": dimension}, layer=layer)
        rotated_inputs = []
        for branch, head_count, short in (("query", heads, "q"), ("key", kv_heads, "k")):
            split = f"{stem}.{branch}.heads"
            weight = f"{weight_stem}.self_attn.{short}_norm.weight"
            if weight in program["parameter_commitments"]:
                name = f"{stem}.{branch}.normalized"
                bind("RMS_NORM_PLAIN", [split], {name: [batch, head_count, sequence, dimension]}, [weight], epsilon, layer)
                split = name
            rotated_inputs.append(split)
        mode = "local" if config["layer_types"][layer] == "sliding_attention" and "local" in modes else "global"
        bind("ROTARY_APPLY_PAIR", rotated_inputs + [f"rotary.{mode}.cosine", f"rotary.{mode}.sine"],
             {f"{stem}.query.rotary": [batch, heads, sequence, dimension], f"{stem}.key.rotary": [batch, kv_heads, sequence, dimension]},
             attributes={"rotary_profile": mode}, layer=layer)
        for branch, source in (("key", f"{stem}.key.rotary"), ("value", f"{stem}.value.heads")):
            bind("REPEAT_KV", [source], {f"{stem}.{branch}.repeated": [batch, heads, sequence, dimension]},
                 attributes={"repetitions": heads // kv_heads}, layer=layer)
        bind("MATMUL_QK", [f"{stem}.query.rotary", f"{stem}.key.repeated"], {f"{stem}.attention.unscaled_scores": shapes["scores"]}, layer=layer)
        bind("SCALE", [f"{stem}.attention.unscaled_scores"], {f"{stem}.attention.scaled_scores": shapes["scores"]},
             attributes={"scalar": config["attention_scale"]}, layer=layer)
        mask = "mask.sliding" if config["layer_types"][layer] == "sliding_attention" else "mask.full"
        bind("ADD", [f"{stem}.attention.scaled_scores", mask], {f"{stem}.attention.masked_scores": shapes["scores"]},
             attributes={"output_dtype": instruction.DTYPE}, layer=layer, kind="score_mask")
        bind("SOFTMAX", [f"{stem}.attention.masked_scores"], {f"{stem}.attention.probability": shapes["scores"]},
             attributes={"axis": -1, "accumulation_dtype": "torch.float32", "output_dtype": instruction.DTYPE}, layer=layer)
        bind("MATMUL_AV", [f"{stem}.attention.probability", f"{stem}.value.repeated"], {f"{stem}.attention.head_output": [batch, heads, sequence, dimension]}, layer=layer)
        bind("TRANSPOSE_RESHAPE_HEADS", [f"{stem}.attention.head_output"], {f"{stem}.attention.concatenated": [batch, sequence, heads * dimension]},
             attributes={"heads": heads, "head_dimension": dimension}, layer=layer)
        projection(layer, f"{stem}.attention.concatenated", f"{stem}.attention.projected", shapes["hidden"], f"{weight_stem}.self_attn.o_proj.weight")
        bind("ADD", [f"hidden.{layer}", f"{stem}.attention.projected"], {f"{stem}.post_attention_residual": shapes["hidden"]},
             attributes={"output_dtype": instruction.DTYPE}, layer=layer, kind="residual")
        bind("RMS_NORM_PLAIN", [f"{stem}.post_attention_residual"], {f"{stem}.mlp.normalized": shapes["hidden"]},
             [f"{weight_stem}.post_attention_layernorm.weight"], epsilon, layer)
        for branch in ("gate", "up"):
            projection(layer, f"{stem}.mlp.normalized", f"{stem}.mlp.{branch}", shapes["mlp"], f"{weight_stem}.mlp.{branch}_proj.weight")
        bind("SILU", [f"{stem}.mlp.gate"], {f"{stem}.mlp.activated_gate": shapes["mlp"]}, layer=layer)
        bind("MUL", [f"{stem}.mlp.activated_gate", f"{stem}.mlp.up"], {f"{stem}.mlp.product": shapes["mlp"]},
             attributes={"output_dtype": instruction.DTYPE}, layer=layer)
        projection(layer, f"{stem}.mlp.product", f"{stem}.mlp.down", shapes["hidden"], f"{weight_stem}.mlp.down_proj.weight")
        bind("ADD", [f"{stem}.post_attention_residual", f"{stem}.mlp.down"], {f"hidden.{layer + 1}": shapes["hidden"]},
             attributes={"output_dtype": instruction.DTYPE}, layer=layer, kind="residual")
    needed, nodes = {target}, []
    for node in reversed(program["instructions"]):
        if needed.intersection(node["outputs"]):
            nodes.append(node)
            needed.difference_update(node["outputs"])
            needed.update(node["inputs"])
    nodes.reverse()
    identifiers = [node["id"] for node in nodes]
    if needed != {"input_ids"} or len(nodes) > MAX_INSTRUCTIONS or len(set(identifiers)) != len(identifiers) or set(identifiers) != set(plans):
        raise ValueError("Reached cone must match exactly the admitted complete-layer prefix")
    available, commitments, matrix_work, output_elements = {"input_ids"}, {}, 0, 0
    for node in nodes:
        if any(name not in available for name in node["inputs"]) or available.intersection(node["outputs"]):
            raise ValueError("Multi-layer schedule has missing dependencies or duplicate writes")
        available.update(node["outputs"])
        profile = plans[node["id"]]["profile"]
        if node["opcode"] in {"LINEAR", "LINEAR_BIAS"}:
            input_shape = next(iter(profile["input_shapes"].values()))
            output_shape = next(iter(profile["output_shapes"].values()))
            matrix_work += math.prod(input_shape) * output_shape[-1]
        matrix_work += profile.get("matrix_scalar_products", 0)
        for name in node["outputs"]:
            shape = [bindings[dim] if isinstance(dim, str) else dim for dim in program["tensors"][name]["shape"]]
            output_elements += math.prod(shape)
        for name, commitment in profile["parameter_commitments"].items():
            if name in commitments and commitments[name] != commitment:
                raise ValueError("Conflicting multi-layer parameter commitment")
            commitments[name] = copy.deepcopy(commitment)
    if matrix_work > MAX_MATRIX_SCALAR_PRODUCTS or output_elements > MAX_OUTPUT_ELEMENTS:
        raise ValueError("Multi-layer prefix exceeds its aggregate work/storage budget")
    body = {"schema_version": 1, "profile_id": PROFILE_ID,
            "scope": "Fresh state-retaining canonical execution of a bounded plain-RMS/SILU decoder layer prefix. Shared positions/tables/masks run once. No final normalization/logits or numerical/backend qualification.",
            "program_sha256": program["program_sha256"], "target": target, "bindings": copy.deepcopy(bindings),
            "layer_count": count, "layers": list(range(count)), "required_instruction_ids": identifiers,
            "evaluation_order": "canonical_IR_dependency_order_once_with_shared_global_states",
            "embedding_admission_profile": root, "instruction_plans": plans,
            "parameter_commitments": commitments, "vocabulary_size": root["vocabulary_size"],
            "output_shape": shapes["hidden"], "matrix_scalar_products": matrix_work, "tensor_output_elements": output_elements,
            "limits": {"max_layers": MAX_LAYERS, "max_instructions": MAX_INSTRUCTIONS,
                       "max_matrix_scalar_products": MAX_MATRIX_SCALAR_PRODUCTS, "max_output_elements": MAX_OUTPUT_ELEMENTS},
            "source_sha256": _sources(), "primitive_semantics_qualified": False,
            "full_layer_prefix_qualified": False, "full_attention_qualified": False, "full_mlp_qualified": False,
            "full_model_qualified": False, "deployed_backend_correspondence_established": False,
            "global_exactness_activation_allowed": False}
    return instruction._seal(body, "profile_sha256")


def _execute_node(program, profile, node, states, snapshots, retain_steps):
    opcode, plan = node["opcode"], profile["instruction_plans"][node["id"]]
    candidate_profile = plan["profile"]
    inputs = {name: states[name] for name in node["inputs"]}
    parameters = {name: snapshots[name] for name in node["parameter_refs"]}
    if opcode == "EMBEDDING":
        table = parameters[node["parameter_refs"][0]]["bits"]
        bits = [[copy.deepcopy(table[token]) for token in row] for row in inputs["input_ids"]["bits"]]
        output = instruction.make_bfloat16_snapshot(bits, candidate_profile["output_shape"])
        return instruction._seal({"output_snapshots": {node["outputs"][0]: output}}, "execution_sha256")
    if opcode in layout.SUPPORTED:
        return layout.execute_layout(program, candidate_profile, inputs)
    if opcode in instruction.CANDIDATES:
        return instruction.execute_candidate_instruction(program, candidate_profile, inputs, parameters, retain_steps=retain_steps)
    if opcode == "LINEAR":
        return linear.execute_linear_instruction(program, candidate_profile, inputs, parameters, retain_steps=retain_steps)
    if opcode == "ROTARY_TABLE":
        result = rotary.rotary_table_candidate(inputs["position_ids"]["bits"], parameters[node["parameter_refs"][0]]["bits"], retain_steps=retain_steps, **candidate_profile["options"])
        generated = {name: instruction.make_bfloat16_snapshot(result[key], candidate_profile["output_shapes"][name]) for name, key in zip(node["outputs"], ("cosine_bits", "sine_bits"))}
    elif opcode == "ROTARY_APPLY_PAIR":
        result = rotary.rotary_apply_pair_candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        generated = {name: instruction.make_bfloat16_snapshot(result[key], candidate_profile["output_shapes"][name]) for name, key in zip(node["outputs"], ("query_output_bits", "key_output_bits"))}
    else:
        if opcode in {"MATMUL_QK", "MATMUL_AV"}:
            result = attention.attention_matmul_candidate(opcode, *(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        elif opcode == "SCALE":
            result = score_ops.scale_score_candidate(inputs[node["inputs"][0]]["bits"], candidate_profile["scalar_f32_bits"], retain_steps=retain_steps)
        elif opcode == "CAUSAL_MASK":
            result = score_ops.causal_mask_candidate(profile["bindings"]["S"], sliding_window=candidate_profile["sliding_window"])
        elif opcode == "ADD":
            candidate = score_ops.add_score_mask_candidate if plan["kind"] == "score_mask" else residual.residual_add_candidate
            result = candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        elif opcode == "MUL":
            result = product.multiply_candidate(*(inputs[name]["bits"] for name in node["inputs"]), retain_steps=retain_steps)
        elif opcode == "SOFTMAX":
            result = score_ops.softmax_candidate(inputs[node["inputs"][0]]["bits"], retain_steps=retain_steps)
        else:
            raise ValueError("Unsupported v12 instruction")
        name = node["outputs"][0]
        generated = {name: instruction.make_bfloat16_snapshot(result["output_bits"], candidate_profile["output_shapes"][name])}
    return instruction._seal({"candidate_result": result, "output_snapshots": generated}, "execution_sha256")


def execute_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, *, retain_steps: bool = False) -> dict[str, Any]:
    if not isinstance(profile, dict) or type(retain_steps) is not bool:
        raise ValueError("Invalid v12 profile or trace option")
    program, profile, token_ids = copy.deepcopy((program, profile, token_ids))
    expected = make_connected_profile(program, profile.get("target"), profile.get("bindings"))
    if canonical_json(profile) != canonical_json(expected):
        raise ValueError("Connected v12 profile failed source/program/target binding")
    if not isinstance(parameter_snapshots, dict) or set(parameter_snapshots) != set(profile["parameter_commitments"]):
        raise ValueError("V12 bank must exactly cover reached parameters; cached layer/global states are not accepted")
    snapshots = copy.deepcopy(parameter_snapshots)
    parameter_descriptors = {name: v3._snapshot(snapshots[name], commitment) for name, commitment in profile["parameter_commitments"].items()}
    token_descriptor = v1._tokens(token_ids, profile)
    rotary_profiles = {identifier: plan["profile"] for identifier, plan in profile["instruction_plans"].items() if plan["kind"] == "ROTARY_TABLE"}
    v3._preflight_frequencies({"bindings": profile["bindings"], "instruction_profiles": rotary_profiles}, snapshots)
    states = {"input_ids": layout.make_int64_snapshot(token_ids, token_descriptor["shape"])}
    descriptors, traces, operations = {"input_ids": token_descriptor}, [], {}
    previous = token_descriptor["sha256"]
    nodes = {node["id"]: node for node in program["instructions"]}
    for identifier in profile["required_instruction_ids"]:
        node = nodes[identifier]
        report = _execute_node(program, profile, node, states, snapshots, retain_steps)
        generated = report["output_snapshots"]
        output_descriptors = {name: {key: value for key, value in snapshot.items() if key != "bits"} for name, snapshot in generated.items()}
        record = instruction._seal({"instruction_id": identifier, "opcode": node["opcode"], "layer": node["layer"],
                                   "instruction_sha256": node["instruction_sha256"], "connected_profile_sha256": profile["profile_sha256"],
                                   "previous_trace_sha256": previous, "inputs": {name: descriptors[name] for name in node["inputs"]},
                                   "parameters": {name: parameter_descriptors[name] for name in node["parameter_refs"]},
                                   "outputs": output_descriptors, "operation_report_sha256": report["execution_sha256"]}, "trace_sha256")
        traces.append(record)
        previous = record["trace_sha256"]
        states.update(generated)
        descriptors.update(output_descriptors)
        operations[identifier] = report
    if profile["source_sha256"] != _sources():
        raise ValueError("Connected v12 source changed during execution")
    body = {"schema_version": 1, "status": "token_rooted_candidate_multi_layer_executed_uncompared",
            "profile": profile, "root_token_descriptor": token_descriptor, "parameter_descriptors": parameter_descriptors,
            "trace": traces, "trace_root_sha256": token_descriptor["sha256"], "trace_final_sha256": previous,
            "operation_reports": operations, "layer_outputs": {f"hidden.{layer + 1}": states[f"hidden.{layer + 1}"] for layer in profile["layers"]},
            "target_snapshot": states[profile["target"]], "trace_retained": retain_steps,
            "layers_executed": profile["layers"], "each_reached_instruction_executed_once": True,
            "layer_inputs_reused_from_same_fresh_execution": True, "shared_dependencies_generated_in_this_run": True,
            "token_rooted_candidate_execution": True, "all_target_dependencies_executed": True,
            "boundary_activation_inputs_used": False, "stored_intermediate_predictions_used": False,
            "framework_arithmetic_fallback_used": False, "native_comparison_performed": False,
            "primitive_semantics_qualified": False, "full_layer_prefix_qualified": False,
            "full_attention_qualified": False, "full_mlp_qualified": False, "full_model_qualified": False,
            "deployed_backend_correspondence_established": False, "global_exactness_activation_allowed": False}
    return instruction._seal(body, "execution_sha256")


def verify_connected(program: Any, profile: Any, token_ids: Any, parameter_snapshots: Any, report: Any) -> dict[str, bool]:
    if not isinstance(report, dict):
        return {"valid": False, "global_exactness_activation_allowed": False}
    try:
        expected = execute_connected(program, profile, token_ids, parameter_snapshots, retain_steps=report.get("trace_retained"))
        return {"valid": canonical_json(expected) == canonical_json(report), "global_exactness_activation_allowed": False}
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return {"valid": False, "global_exactness_activation_allowed": False}
