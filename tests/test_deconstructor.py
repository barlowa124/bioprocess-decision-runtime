import copy
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from bioprocess_runtime.deconstructor import (
    adapter_catalog,
    deconstruct_manifest,
    main,
)
from bioprocess_runtime.gemma_ir import (
    ALLOWED_OPCODES,
    LEGACY_OPCODES,
    compile_gemma_ir,
)
from bioprocess_runtime.serialization import canonical_json


ZERO_HASH = "0" * 64
ROOT = Path(__file__).resolve().parent.parent

QWEN_CONFIG = {
    "model_type": "qwen2",
    "hidden_size": 8,
    "intermediate_size": 12,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "vocab_size": 16,
    "rms_norm_eps": 1e-6,
    "torch_dtype": "float32",
    "use_sliding_window": False,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
}


def _tensor(name, shape, dtype="torch.float32"):
    return {
        "name": name,
        "shape": list(shape),
        "dtype": dtype,
        "numel": math.prod(shape),
        "sha256": ZERO_HASH,
    }


def _parameters(include_qkv_bias=True, include_lm_head=True):
    names = [
        ("model.embed_tokens.weight", [16, 8]),
        ("model.norm.weight", [8]),
        ("model.layers.0.self_attn.q_proj.weight", [8, 8]),
        ("model.layers.0.self_attn.k_proj.weight", [4, 8]),
        ("model.layers.0.self_attn.v_proj.weight", [4, 8]),
        ("model.layers.0.self_attn.o_proj.weight", [8, 8]),
        ("model.layers.0.input_layernorm.weight", [8]),
        ("model.layers.0.post_attention_layernorm.weight", [8]),
        ("model.layers.0.mlp.gate_proj.weight", [12, 8]),
        ("model.layers.0.mlp.up_proj.weight", [12, 8]),
        ("model.layers.0.mlp.down_proj.weight", [8, 12]),
    ]
    if include_qkv_bias:
        names.extend([
            ("model.layers.0.self_attn.q_proj.bias", [8]),
            ("model.layers.0.self_attn.k_proj.bias", [4]),
            ("model.layers.0.self_attn.v_proj.bias", [4]),
        ])
    if include_lm_head:
        names.append(("lm_head.weight", [16, 8]))
    return [_tensor(name, shape) for name, shape in names]


def _buffers():
    return [_tensor("model.rotary_emb.inv_freq", [2])]


def _rehash(manifest):
    manifest["manifest_sha256"] = hashlib.sha256(
        canonical_json(
            {key: value for key, value in manifest.items()
             if key != "manifest_sha256"}
        ).encode("utf-8")
    ).hexdigest()
    return manifest


def _manifest(config=None, parameters=None, buffers=None,
              model_class="Qwen2ForCausalLM"):
    body = {
        "model": {
            "class": model_class,
            "config": dict(QWEN_CONFIG) if config is None else config,
            "parameter_tensors": (_parameters()
                                  if parameters is None else parameters),
            "buffer_tensors": _buffers() if buffers is None else buffers,
        },
        "tokenizer": {},
        "modules": [],
        "runtime": {},
    }
    body["manifest_sha256"] = hashlib.sha256(
        canonical_json(body).encode("utf-8")).hexdigest()
    return body


class DeconstructReportTests(unittest.TestCase):

    def _assert_rejected(self, result, code):
        report = result["report"]
        self.assertIsNone(result["program"])
        self.assertEqual(report["status"], "rejected")
        self.assertIn(code,
                      {blocker["code"] for blocker in report["blockers"]})
        return report

    def test_qwen2_manifest_compiles(self):
        manifest = _manifest()
        before = copy.deepcopy(manifest)
        result = deconstruct_manifest(manifest)
        report = result["report"]
        program = result["program"]
        self.assertEqual(report["status"], "compiled")
        self.assertEqual(report["adapter"], "standard-decoder-v1")
        self.assertEqual(report["model_type"], "qwen2")
        self.assertEqual(report["model_class"], "Qwen2ForCausalLM")
        self.assertEqual(
            report["source_manifest_sha256"],
            manifest["manifest_sha256"])
        self.assertEqual(report["blockers"], [])
        self.assertTrue(
            report["structural_verification"]["valid"])
        self.assertEqual(program, compile_gemma_ir(manifest))
        self.assertEqual(report["program_sha256"],
                         program["program_sha256"])
        self.assertEqual(
            sum(report["opcode_counts"].values()),
            len(program["instructions"]))
        self.assertFalse(
            report["bit_exact_numerical_execution_qualified"])
        self.assertFalse(
            report["independent_primitive_execution_qualified"])
        self.assertFalse(
            report["deployed_backend_correspondence_established"])
        self.assertEqual(report["unbound_parameters"], [])
        self.assertEqual(manifest, before)

    def test_llama_variant_compiles_without_qkv_bias(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, model_type="llama"),
            parameters=_parameters(include_qkv_bias=False),
            model_class="LlamaForCausalLM")
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        self.assertEqual(result["report"]["unbound_parameters"], [])

    def test_gemma_variant_uses_legacy_semantics(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, model_type="gemma",
                        hidden_act="gelu_pytorch_tanh"),
            parameters=_parameters(include_qkv_bias=False),
            model_class="GemmaForCausalLM")
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        program = result["program"]
        self.assertEqual(program, compile_gemma_ir(manifest))
        self.assertEqual(set(program["semantics"]), LEGACY_OPCODES)
        scale = [i for i in program["instructions"]
                 if i["opcode"] == "SCALE"
                 and "hidden.0" in i["outputs"]]
        self.assertEqual(len(scale), 1)
        self.assertEqual(scale[0]["parameter_refs"], [])
        self.assertAlmostEqual(scale[0]["attributes"]["scalar"],
                               math.sqrt(8))

    def test_catalog_lists_registry_identities(self):
        catalog = adapter_catalog()
        entries = {entry["model_type"]: entry
                   for entry in catalog["adapters"]}
        self.assertEqual(
            set(entries),
            {"gemma", "gemma2", "gemma3_text", "qwen2", "llama"})
        self.assertEqual(entries["gemma2"]["model_classes"],
                         ["Gemma2ForCausalLM"])
        self.assertEqual(entries["gemma3_text"]["model_classes"],
                         ["Gemma3ForCausalLM"])
        self.assertTrue(all(entry["status"] == "candidate"
                            for entry in entries.values()))
        self.assertFalse(
            catalog["independent_primitive_execution_qualified"])

    def test_class_fallback_when_model_type_absent(self):
        config = {key: value for key, value in QWEN_CONFIG.items()
                  if key != "model_type"}
        manifest = _manifest(config=config)
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        self.assertEqual(result["report"]["model_type"], "qwen2")

    def test_contradictory_class_and_type_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG),
            model_class="LlamaForCausalLM")
        self._assert_rejected(deconstruct_manifest(manifest),
                              "architecture_identity_mismatch")

    def test_unknown_architectures_rejected(self):
        for model_type, model_class in (
                ("phi3", "Phi3ForCausalLM"),
                ("mixtral", "MixtralForCausalLM"),
                ("gemma9", "Gemma9ForCausalLM")):
            manifest = _manifest(
                config=dict(QWEN_CONFIG, model_type=model_type),
                model_class=model_class)
            self._assert_rejected(deconstruct_manifest(manifest),
                                  "unsupported_architecture")

    def test_unbound_extra_parameter_rejected(self):
        parameters = _parameters() + [
            _tensor("model.layers.0.self_attn.extra.weight", [1])]
        manifest = _manifest(parameters=parameters)
        report = self._assert_rejected(
            deconstruct_manifest(manifest), "unbound_parameters")
        self.assertIn("model.layers.0.self_attn.extra.weight",
                      report["unbound_parameters"])

    def test_unused_buffer_reported_not_required(self):
        buffers = _buffers() + [_tensor("model.spare_buffer", [1])]
        manifest = _manifest(buffers=buffers)
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        self.assertEqual(result["report"]["unused_buffers"],
                         ["model.spare_buffer"])

    def test_tensor_shape_mismatch_rejected(self):
        parameters = _parameters()
        for descriptor in parameters:
            if descriptor["name"] == ("model.layers.0.self_attn."
                                      "q_proj.weight"):
                descriptor["shape"] = [8, 7]
                descriptor["numel"] = 56
        manifest = _manifest(parameters=parameters)
        self._assert_rejected(deconstruct_manifest(manifest),
                              "tensor_shape_mismatch")

    def test_integer_dtype_rejected(self):
        parameters = _parameters()
        parameters[0]["dtype"] = "torch.int64"
        manifest = _manifest(parameters=parameters)
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unsupported_tensor_dtype")

    def test_nonstring_descriptor_dtype_rejected(self):
        for dtype in ({}, []):
            parameters = _parameters()
            parameters[0]["dtype"] = dtype
            manifest = _manifest(parameters=parameters)
            self._assert_rejected(deconstruct_manifest(manifest),
                                  "unsupported_tensor_dtype")

    def test_bool_partial_rotary_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, partial_rotary_factor=True))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unsupported_partial_rotary")

    def test_execution_dtype_mismatch_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, torch_dtype="bfloat16"))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "tensor_dtype_mismatch")

    def test_unsupported_execution_dtype_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, torch_dtype="int8"))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unsupported_execution_dtype")

    def test_gemma_embed_scale_buffer_binding(self):
        config = dict(QWEN_CONFIG, model_type="gemma",
                      hidden_act="gelu_pytorch_tanh")
        manifest = _manifest(
            config=config,
            parameters=_parameters(include_qkv_bias=False),
            buffers=_buffers() + [
                _tensor("model.embed_tokens.embed_scale", [2])],
            model_class="GemmaForCausalLM")
        self._assert_rejected(deconstruct_manifest(manifest),
                              "tensor_shape_mismatch")

        manifest = _manifest(
            config=config,
            parameters=_parameters(include_qkv_bias=False),
            buffers=_buffers() + [
                _tensor("model.embed_tokens.embed_scale", [])],
            model_class="GemmaForCausalLM")
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        self.assertEqual(result["program"], compile_gemma_ir(manifest))
        scale = [i for i in result["program"]["instructions"]
                 if i["opcode"] == "SCALE"
                 and "hidden.0" in i["outputs"]][0]
        self.assertEqual(scale["parameter_refs"],
                         ["model.embed_tokens.embed_scale"])

    def test_duplicate_name_across_parameter_and_buffer_rejected(self):
        manifest = _manifest(
            buffers=_buffers() + [
                _tensor("model.norm.weight", [8])])
        self._assert_rejected(deconstruct_manifest(manifest),
                              "invalid_tensor_inventory")

    def test_invalid_numel_rejected(self):
        parameters = _parameters()
        parameters[0]["numel"] += 1
        manifest = _manifest(parameters=parameters)
        self._assert_rejected(deconstruct_manifest(manifest),
                              "invalid_tensor_inventory")

    def test_manifest_hash_tamper_rejected(self):
        manifest = _manifest()
        manifest["model"]["config"]["hidden_size"] = 16
        self._assert_rejected(deconstruct_manifest(manifest),
                              "manifest_hash_mismatch")

    def test_garbage_descriptor_hash_lowering_rejected(self):
        parameters = _parameters()
        parameters[0]["sha256"] = "not-a-hash"
        manifest = _manifest(parameters=parameters)
        self._assert_rejected(deconstruct_manifest(manifest),
                              "lowering_rejected")

    def test_quantization_config_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, quantization_config={}))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unsupported_quantization")

    def test_partial_rotary_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, partial_rotary_factor=0.5))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unsupported_partial_rotary")

    def test_qwen2_sliding_window_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, use_sliding_window=True,
                        sliding_window=8))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unsupported_attention_schedule")

    def test_odd_head_dimension_rejected(self):
        manifest = _manifest(config=dict(QWEN_CONFIG, head_dim=3))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "invalid_dimensions")

    def test_nonpositive_and_bool_dimensions_rejected(self):
        for value in (0, True):
            manifest = _manifest(
                config=dict(QWEN_CONFIG, hidden_size=value))
            self._assert_rejected(deconstruct_manifest(manifest),
                                  "invalid_dimensions")

    def test_bool_epsilon_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, rms_norm_eps=True))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "invalid_normalization")

    def test_unsupported_activation_lowering_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, hidden_act="gelu_new"))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "lowering_rejected")

    def test_unsupported_rope_type_lowering_rejected(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG,
                        rope_scaling={"rope_type": "yarn",
                                      "factor": 8.0}))
        self._assert_rejected(deconstruct_manifest(manifest),
                              "lowering_rejected")

    def test_missing_lm_head_requires_tie(self):
        parameters = _parameters(include_lm_head=False)
        manifest = _manifest(parameters=parameters)
        self._assert_rejected(deconstruct_manifest(manifest),
                              "unbound_output_head")

    def test_tied_embedding_compiles_and_reuses_embed(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, tie_word_embeddings=True),
            parameters=_parameters(include_lm_head=False))
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        head = [i for i in result["program"]["instructions"]
                if "logits.last" in i["outputs"]][0]
        self.assertEqual(head["parameter_refs"],
                         ["model.embed_tokens.weight"])

    def test_api_rejects_invalid_inputs(self):
        for payload in (None, [], {"model": {}}):
            result = deconstruct_manifest(payload)
            self.assertIsNone(result["program"])
            self.assertEqual(result["report"]["status"], "rejected")
            self.assertTrue(result["report"]["blockers"])

    def test_nonfinite_manifest_field_rejected(self):
        manifest = _manifest()
        manifest["model"]["config"]["rope_theta"] = float("nan")
        manifest["manifest_sha256"] = ZERO_HASH
        self._assert_rejected(deconstruct_manifest(manifest),
                              "invalid_manifest")


class DeconstructCliTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.manifest_path = self.tmp / "manifest.json"
        self.manifest_path.write_text(
            json.dumps(_manifest()), encoding="utf-8")

    def _run(self, argv):
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = main(argv)
        return code, stream.getvalue()

    def test_subprocess_catalog(self):
        completed = subprocess.run(
            [sys.executable, "-m", "bioprocess_runtime.deconstructor",
             "--catalog"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        catalog = json.loads(completed.stdout)
        self.assertFalse(
            catalog["independent_primitive_execution_qualified"])
        self.assertTrue(all(entry["status"] == "candidate"
                            for entry in catalog["adapters"]))

    def test_catalog_in_process(self):
        code, out = self._run(["--catalog"])
        self.assertEqual(code, 0)
        catalog = json.loads(out)
        self.assertEqual(len(catalog["adapters"]), 5)

    def test_report_and_program_written(self):
        report_path = self.tmp / "report.json"
        program_path = self.tmp / "program.json"
        code, out = self._run([
            "--manifest", str(self.manifest_path),
            "--report", str(report_path),
            "--program", str(program_path)])
        self.assertEqual(code, 0)
        api = deconstruct_manifest(
            json.loads(self.manifest_path.read_text()))
        self.assertEqual(json.loads(report_path.read_text()),
                         api["report"])
        self.assertEqual(json.loads(program_path.read_text()),
                         api["program"])
        self.assertEqual(json.loads(out), api["report"])

    def test_unsupported_manifest_exit_one_keeps_report(self):
        manifest = _manifest(
            config=dict(QWEN_CONFIG, model_type="phi3"),
            model_class="Phi3ForCausalLM")
        path = self.tmp / "phi.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        report_path = self.tmp / "report.json"
        program_path = self.tmp / "program.json"
        code, _ = self._run([
            "--manifest", str(path),
            "--report", str(report_path),
            "--program", str(program_path)])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(report_path.read_text())["status"],
                         "rejected")
        self.assertFalse(program_path.exists())

    def test_preexisting_output_not_overwritten(self):
        report_path = self.tmp / "report.json"
        report_path.write_text("KEEP", encoding="utf-8")
        with self.assertRaises(SystemExit) as raised:
            self._run(["--manifest", str(self.manifest_path),
                       "--report", str(report_path)])
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(report_path.read_text(), "KEEP")

    def test_same_input_output_rejected(self):
        with self.assertRaises(SystemExit) as raised:
            self._run(["--manifest", str(self.manifest_path),
                       "--report", str(self.manifest_path)])
        self.assertEqual(raised.exception.code, 2)
        shared = self.tmp / "shared.json"
        with self.assertRaises(SystemExit) as raised:
            self._run(["--manifest", str(self.manifest_path),
                       "--report", str(shared),
                       "--program", str(shared)])
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse(shared.exists())

    def test_missing_manifest_argument_rejected(self):
        with self.assertRaises(SystemExit) as raised:
            self._run([])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
