import copy
import json
import subprocess
import sys
import unittest
from unittest import mock

from bioprocess_runtime import standard_decoder_cone_v3 as v3
from bioprocess_runtime import standard_decoder_cone_v11 as v11
from bioprocess_runtime import standard_decoder_cone_v12 as v12
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from tests.test_deconstructor import QWEN_CONFIG, _manifest
from tests.test_standard_decoder_cone_v11 import _down_fixture
from tests.test_standard_decoder_execution import _rehash


def _multi_layer_fixture(layers=2, unbiased_qkv=False, mixed_attention=False, qk_norm=False, zero_later=False, large_later_gate=False, biased_down=False):
    _, bank = _down_fixture(biased=biased_down)
    for layer in range(1, layers):
        for name, snapshot in list(bank.items()):
            if name.startswith("model.layers.0."):
                bank[name.replace("model.layers.0.", f"model.layers.{layer}.")] = copy.deepcopy(snapshot)
    for layer in range(layers):
        stem = f"model.layers.{layer}"
        if unbiased_qkv:
            for branch in ("q", "k", "v"):
                del bank[f"{stem}.self_attn.{branch}_proj.bias"]
        if qk_norm:
            for branch in ("q", "k"):
                bank[f"{stem}.self_attn.{branch}_norm.weight"] = make_bfloat16_snapshot([0x3F80] * 4, [4])
        if zero_later and layer > 0:
            for component, shape in (("self_attn.o_proj", [8, 8]), ("mlp.down_proj", [8, 12])):
                bank[f"{stem}.{component}.weight"] = make_bfloat16_snapshot([[0] * shape[1] for _ in range(shape[0])], shape)
        if large_later_gate and layer > 0:
            bank[f"{stem}.mlp.gate_proj.weight"] = make_bfloat16_snapshot([[0x4200] + [0] * 7 for _ in range(12)], [12, 8])
    config = dict(QWEN_CONFIG, num_hidden_layers=layers, torch_dtype="bfloat16", rms_norm_eps=1.0)
    buffers = {"model.rotary_emb.inv_freq"}
    if mixed_attention:
        config.update(use_sliding_window=True, sliding_window=1,
            layer_types=["sliding_attention" if layer % 2 == 0 else "full_attention" for layer in range(layers)])
        name = "model.rotary_emb_local.inv_freq"
        bank[name] = v3.make_float32_snapshot([0x3F000000, 0x3E800000], [2])
        buffers.add(name)
    fields = ("shape", "dtype", "numel", "sha256")
    parameters = [{"name": name, **{key: value[key] for key in fields}} for name, value in bank.items() if name not in buffers]
    descriptors = [{"name": name, **{key: bank[name][key] for key in fields}} for name in sorted(buffers)]
    return compile_gemma_ir(_manifest(config=config, parameters=parameters, buffers=descriptors)), bank


def _output_snapshots(value):
    found = {}
    if isinstance(value, dict):
        found.update(value.get("output_snapshots", {}))
        for child in value.values():
            found.update(_output_snapshots(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_output_snapshots(child))
    return found


class StandardDecoderConeV12Tests(unittest.TestCase):
    def setUp(self):
        self.program, self.bank = _multi_layer_fixture()
        self.tokens = [[0]]

    def _case(self, target="hidden.2", bindings=None):
        profile = v12.make_connected_profile(self.program, target, bindings or {"B": 1, "S": 1})
        return profile, {name: self.bank[name] for name in profile["parameter_commitments"]}

    def test_two_and_three_layer_fixed_bit_cases(self):
        for layers, expected in ((2, (0x425F, 0x4301)), (3, (0x425F, 0x4301, 0x434A))):
            self.program, self.bank = _multi_layer_fixture(layers=layers)
            profile, parameters = self._case(f"hidden.{layers}")
            report = v12.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=True)
            for layer, bits in enumerate(expected):
                self.assertEqual(report["layer_outputs"][f"hidden.{layer + 1}"]["bits"], [[[bits] * 8]])
            self.assertEqual(report["layers_executed"], list(range(layers)))
            self.assertEqual(report["target_snapshot"], report["layer_outputs"][f"hidden.{layers}"])
            self.assertTrue(v12.verify_connected(self.program, profile, self.tokens, parameters, report)["valid"])

    def test_biased_down_projection_at_each_layer_preserves_staged_rounding(self):
        self.program, self.bank = _multi_layer_fixture(biased_down=True)
        profile, parameters = self._case()
        report = v12.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["layer_outputs"]["hidden.1"]["bits"], [[[0x4263] * 8]])
        self.assertEqual(report["target_snapshot"]["bits"], [[[0x4303] * 8]])
        for layer in range(2):
            self.assertIn(f"model.layers.{layer}.mlp.down_proj.bias", parameters)

    def test_layer_inputs_are_previous_fresh_outputs_and_each_node_runs_once(self):
        profile, parameters = self._case()
        with mock.patch.object(v12, "_execute_node", wraps=v12._execute_node) as execute:
            report = v12.execute_connected(self.program, profile, self.tokens, parameters)
        ids = [call.args[2]["id"] for call in execute.call_args_list]
        self.assertEqual(ids, profile["required_instruction_ids"])
        self.assertEqual(len(ids), len(set(ids)))
        normalized = next(record for record in report["trace"] if "layer.1.attention.normalized" in record["outputs"])
        self.assertEqual(normalized["inputs"]["hidden.1"]["sha256"], report["layer_outputs"]["hidden.1"]["sha256"])
        for opcode in ("ARANGE", "EMBEDDING", "ROTARY_TABLE", "CAUSAL_MASK"):
            self.assertEqual(sum(record["opcode"] == opcode for record in report["trace"]), 1)
        for previous, current in zip(report["trace"], report["trace"][1:]):
            self.assertEqual(current["previous_trace_sha256"], previous["trace_sha256"])
        self.assertEqual(report["trace"][0]["previous_trace_sha256"], report["root_token_descriptor"]["sha256"])
        self.assertEqual(report["trace_final_sha256"], report["trace"][-1]["trace_sha256"])

    def test_single_layer_snapshots_equal_v11_without_changing_old_executor(self):
        self.program, self.bank = _multi_layer_fixture(layers=1)
        profile, parameters = self._case("hidden.1", {"B": 1, "S": 3})
        tokens = [[0, 1, 2]]
        report = v12.execute_connected(self.program, profile, tokens, parameters)
        old_profile = v11.make_connected_profile(self.program, "hidden.1", {"B": 1, "S": 3})
        prior = v11.execute_connected(self.program, old_profile, tokens, parameters)
        self.assertEqual(report["target_snapshot"], prior["target_snapshot"])
        expected, actual = _output_snapshots(prior), _output_snapshots(report)
        for name, snapshot in expected.items():
            self.assertEqual(actual[name], snapshot, name)
        self.assertNotEqual(profile["required_instruction_ids"], old_profile["required_instruction_ids"])

    def test_unbiased_qkv_fixed_bits_and_presence_driven_binding(self):
        self.program, self.bank = _multi_layer_fixture(unbiased_qkv=True)
        profile, parameters = self._case()
        report = v12.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["layer_outputs"]["hidden.1"]["bits"], [[[0x423F] * 8]])
        self.assertEqual(report["target_snapshot"]["bits"], [[[0x42E3] * 8]])
        self.assertFalse(any("self_attn." in name and name.endswith(".bias") for name in parameters))
        with self.assertRaises(ValueError):
            v11.make_connected_profile(self.program, "hidden.1", {"B": 1, "S": 1})

    def test_optional_qk_norm_and_shared_mixed_masks_tables(self):
        self.program, self.bank = _multi_layer_fixture(mixed_attention=True, qk_norm=True)
        profile, parameters = self._case(bindings={"B": 2, "S": 3})
        tokens = [[0, 1, 2], [0, 1, 2]]
        report = v12.execute_connected(self.program, profile, tokens, parameters)
        for opcode in ("ROTARY_TABLE", "CAUSAL_MASK"):
            self.assertEqual(sum(record["opcode"] == opcode for record in report["trace"]), 2)
        for name in ("mask.full", "mask.sliding", "rotary.global.cosine", "rotary.local.cosine"):
            self.assertEqual(sum(name in record["outputs"] for record in report["trace"]), 1)
        self.assertEqual(report["target_snapshot"]["shape"], [2, 3, 8])
        self.assertEqual(report["target_snapshot"]["bits"][0], report["target_snapshot"]["bits"][1])
        states = _output_snapshots(report)
        identity = [[0x3F80, 0, 0], [0, 0x3F80, 0], [0, 0, 0x3F80]]
        self.assertEqual(states["layer.0.attention.probability"]["bits"], [[identity, identity], [identity, identity]])
        for layer in range(2):
            for branch in ("q", "k"):
                self.assertIn(f"model.layers.{layer}.self_attn.{branch}_norm.weight", parameters)
        first, first_parameters = self._case("hidden.1", {"B": 1, "S": 1})
        self.assertIn("model.rotary_emb_local.inv_freq", first_parameters)
        self.assertNotIn("model.rotary_emb.inv_freq", first_parameters)
        self.assertNotIn("model.layers.1.input_layernorm.weight", first_parameters)

    def test_zero_later_outputs_preserve_carried_layer_bits(self):
        self.program, self.bank = _multi_layer_fixture(zero_later=True)
        profile, parameters = self._case()
        report = v12.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(report["target_snapshot"], report["layer_outputs"]["hidden.1"])

    def test_all_later_parameter_bytes_validated_before_any_arithmetic(self):
        profile, parameters = self._case()
        name = "model.layers.1.mlp.down_proj.weight"
        wrong = copy.deepcopy(parameters)
        wrong[name] = make_bfloat16_snapshot([[0] * 12 for _ in range(8)], [8, 12])
        dtype = copy.deepcopy(parameters)
        dtype["model.layers.1.input_layernorm.weight"]["dtype"] = "torch.float32"
        missing = {key: value for key, value in parameters.items() if key != name}
        cases = [wrong, dtype, missing]
        for cached in ("hidden.1", "hidden.2", "rotary.global.cosine", "mask.full"):
            cases.append({**parameters, cached: {}})
        for bank in cases:
            with mock.patch.object(v12, "_execute_node") as execute:
                with self.assertRaises(ValueError):
                    v12.execute_connected(self.program, profile, self.tokens, bank)
                execute.assert_not_called()

    def test_frequency_domain_preflight_precedes_all_nodes(self):
        profile, parameters = self._case()
        snapshots = copy.deepcopy(parameters)
        name = "model.rotary_emb.inv_freq"
        snapshot = v3.make_float32_snapshot([0xBF800000, 0x3F000000], [2])
        snapshots[name] = snapshot
        program = copy.deepcopy(self.program)
        program["parameter_commitments"][name] = {key: value for key, value in snapshot.items() if key not in {"bits", "format"}}
        _rehash(program, "program_sha256")
        profile = v12.make_connected_profile(program, "hidden.2", {"B": 1, "S": 1})
        with mock.patch.object(v12, "_execute_node") as execute:
            with self.assertRaises(ValueError):
                v12.execute_connected(program, profile, self.tokens, snapshots)
            execute.assert_not_called()

    def test_rehashed_cross_layer_roles_and_unsupported_ops_reject(self):
        cases = [("layer.1.attention.normalized", "inputs", ["hidden.0"]),
                 ("layer.1.attention.normalized", "parameter_refs", ["model.layers.0.input_layernorm.weight"]),
                 ("layer.1.query.flat", "parameter_refs", ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.bias"]),
                 ("layer.1.mlp.activated_gate", "opcode", "GELU_TANH"),
                 ("hidden.2", "inputs", ["layer.0.post_attention_residual", "layer.1.mlp.down"])]
        for output, field, value in cases:
            changed = copy.deepcopy(self.program)
            node = next(item for item in changed["instructions"] if item["outputs"] == [output])
            node[field] = value
            _rehash(node, "instruction_sha256")
            _rehash(changed, "program_sha256")
            with self.assertRaises(ValueError):
                v12.make_connected_profile(changed, "hidden.2", {"B": 1, "S": 1})
        for target in ("hidden.0", "hidden.3", "hidden.final", "hidden.last", "logits", "selected_token_id", "layer.1.mlp.down"):
            with self.assertRaises(ValueError):
                self._case(target)

    def test_runtime_abstention_in_later_layer_does_not_skip_it(self):
        self.program, self.bank = _multi_layer_fixture(large_later_gate=True)
        profile, parameters = self._case()
        with mock.patch.object(v12, "_execute_node", wraps=v12._execute_node) as execute:
            with self.assertRaises(ValueError):
                v12.execute_connected(self.program, profile, self.tokens, parameters)
        outputs = [call.args[2]["outputs"] for call in execute.call_args_list]
        self.assertIn(["hidden.1"], outputs)
        self.assertIn(["layer.1.mlp.activated_gate"], outputs)
        self.assertNotIn(["hidden.2"], outputs)

    def test_prefix_scoping_and_aggregate_limits(self):
        profile, parameters = self._case("hidden.1")
        self.assertEqual(profile["layers"], [0])
        self.assertFalse(any(name.startswith("model.layers.1.") for name in parameters))
        for field in ("MAX_LAYERS", "MAX_INSTRUCTIONS", "MAX_MATRIX_SCALAR_PRODUCTS", "MAX_OUTPUT_ELEMENTS"):
            with mock.patch.object(v12, field, 1):
                with self.assertRaises(ValueError):
                    self._case()

    def test_replay_profile_report_tampering_nonmutation_and_false_flags(self):
        profile, parameters = self._case()
        before = copy.deepcopy((self.program, profile, self.tokens, parameters))
        report = v12.execute_connected(self.program, profile, self.tokens, parameters)
        self.assertEqual(before, (self.program, profile, self.tokens, parameters))
        self.assertEqual(report, v12.execute_connected(self.program, profile, self.tokens, parameters))
        altered = copy.deepcopy(profile)
        altered["required_instruction_ids"] = altered["required_instruction_ids"][::-1]
        _rehash(altered, "profile_sha256")
        with self.assertRaises(ValueError):
            v12.execute_connected(self.program, altered, self.tokens, parameters)
        for field in ("each_reached_instruction_executed_once", "layer_inputs_reused_from_same_fresh_execution", "global_exactness_activation_allowed", "full_model_qualified"):
            changed = copy.deepcopy(report)
            changed[field] = not changed[field]
            _rehash(changed, "execution_sha256")
            self.assertFalse(v12.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        changed = copy.deepcopy(report)
        changed["layer_outputs"]["hidden.1"]["bits"][0][0][0] = 0
        _rehash(changed, "execution_sha256")
        self.assertFalse(v12.verify_connected(self.program, profile, self.tokens, parameters, changed)["valid"])
        for field in ("primitive_semantics_qualified", "full_layer_prefix_qualified", "full_attention_qualified", "full_mlp_qualified", "full_model_qualified", "deployed_backend_correspondence_established", "global_exactness_activation_allowed", "native_comparison_performed", "framework_arithmetic_fallback_used"):
            self.assertIs(report[field], False)

    def test_source_drift_and_invalid_trace_options_fail_before_arithmetic(self):
        profile, parameters = self._case()
        with mock.patch.object(v12, "_SOURCE_SHA256", "0" * 64), mock.patch.object(v12, "_execute_node") as execute:
            with self.assertRaises(ValueError):
                v12.execute_connected(self.program, profile, self.tokens, parameters)
            execute.assert_not_called()
        for option in (1, None, "true"):
            with self.assertRaises(ValueError):
                v12.execute_connected(self.program, profile, self.tokens, parameters, retain_steps=option)

    def test_without_framework_arithmetic(self):
        code = "import sys,json;sys.modules['torch']=None;sys.modules['numpy']=None;from bioprocess_runtime import standard_decoder_cone_v12 as v12;from tests.test_standard_decoder_cone_v12 import _multi_layer_fixture;p,b=_multi_layer_fixture();f=v12.make_connected_profile(p,'hidden.2',{'B':1,'S':1});r=v12.execute_connected(p,f,[[0]],{n:b[n] for n in f['parameter_commitments']});print(json.dumps(r['target_snapshot']['bits']))"
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), [[[0x4301] * 8]])


if __name__ == "__main__":
    unittest.main()
