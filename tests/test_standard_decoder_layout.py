import copy
import unittest

from bioprocess_runtime.standard_decoder_execution import make_bfloat16_snapshot
from bioprocess_runtime.standard_decoder_layout import make_int64_snapshot, make_layout_profile, execute_layout
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from tests.test_deconstructor import QWEN_CONFIG, _manifest, _tensor
from tests.test_standard_decoder_execution import _fixture, _rehash


class StandardDecoderLayoutTests(unittest.TestCase):
    def setUp(self):
        self.program, _ = _fixture()
        self.bindings = {"B": 2, "S": 3}

    def _profile(self, opcode):
        node = next(node for node in self.program["instructions"] if node["opcode"] == opcode)
        return node, make_layout_profile(self.program, node["id"], self.bindings)

    def test_split_heads_coordinate_mapping(self):
        _, profile = self._profile("RESHAPE_TRANSPOSE_HEADS")
        value = [[[0x3F80 + batch * 24 + position * 8 + coordinate for coordinate in range(8)]
                  for position in range(3)] for batch in range(2)]
        name = next(iter(profile["input_shapes"]))
        result = execute_layout(self.program, profile, {name: make_bfloat16_snapshot(value, [2, 3, 8])})
        output = next(iter(result["output_snapshots"].values()))
        self.assertEqual(output["shape"], [2, 2, 3, 4])
        for batch in range(2):
            for head in range(2):
                for position in range(3):
                    for coordinate in range(4):
                        self.assertEqual(output["bits"][batch][head][position][coordinate],
                                         0x3F80 + batch * 24 + position * 8 + head * 4 + coordinate)
        self.assertFalse(result["primitive_semantics_qualified"])

    def test_concatenate_heads_is_inverse_coordinate_mapping(self):
        _, split = self._profile("RESHAPE_TRANSPOSE_HEADS")
        _, concatenate = self._profile("TRANSPOSE_RESHAPE_HEADS")
        value = [[[0x3F80 + batch * 24 + position * 8 + coordinate for coordinate in range(8)]
                  for position in range(3)] for batch in range(2)]
        input_name = next(iter(split["input_shapes"]))
        heads = next(iter(execute_layout(self.program, split,
            {input_name: make_bfloat16_snapshot(value, [2, 3, 8])})["output_snapshots"].values()))
        input_name = next(iter(concatenate["input_shapes"]))
        output = next(iter(execute_layout(self.program, concatenate, {input_name: heads})["output_snapshots"].values()))
        self.assertEqual(output["bits"], value)
        self.assertEqual(output["shape"], [2, 3, 8])

    def test_kv_repetition_uses_contiguous_head_groups(self):
        _, profile = self._profile("REPEAT_KV")
        value = [[[[0x3F80 + batch * 12 + position * 4 + coordinate for coordinate in range(4)]
                    for position in range(3)]] for batch in range(2)]
        name = next(iter(profile["input_shapes"]))
        output = next(iter(execute_layout(self.program, profile,
            {name: make_bfloat16_snapshot(value, [2, 1, 3, 4])})["output_snapshots"].values()))
        self.assertEqual(output["shape"], [2, 2, 3, 4])
        for batch in range(2):
            self.assertEqual(output["bits"][batch], [value[batch][0], value[batch][0]])
        output["bits"][0][0][0][0] = 0
        self.assertNotEqual(output["bits"][0][0], output["bits"][0][1])

    def test_kv_repetition_distinguishes_two_source_heads(self):
        descriptors = [{"name": name, **value} for name, value in self.program["parameter_commitments"].items()
                       if name != "model.rotary_emb.inv_freq"]
        config = dict(QWEN_CONFIG, torch_dtype="bfloat16", num_attention_heads=4,
                      num_key_value_heads=2, head_dim=2)
        program = compile_gemma_ir(_manifest(config=config, parameters=descriptors,
                                            buffers=[_tensor("model.rotary_emb.inv_freq", [1])]))
        node = next(node for node in program["instructions"] if node["opcode"] == "REPEAT_KV")
        profile = make_layout_profile(program, node["id"], self.bindings)
        value = [[[[0x3F80 + batch * 12 + head * 6 + position * 2 + coordinate
                    for coordinate in range(2)] for position in range(3)]
                  for head in range(2)] for batch in range(2)]
        output = next(iter(execute_layout(program, profile,
            {node["inputs"][0]: make_bfloat16_snapshot(value, [2, 2, 3, 2])})["output_snapshots"].values()))
        self.assertEqual(output["shape"], [2, 4, 3, 2])
        for batch in range(2):
            self.assertEqual(output["bits"][batch], [value[batch][0], value[batch][0], value[batch][1], value[batch][1]])

    def test_arange_preserves_single_row_position_contract(self):
        _, profile = self._profile("ARANGE")
        result = execute_layout(self.program, profile, {"input_ids": make_int64_snapshot([[1, 2, 3], [4, 5, 6]], [2, 3])})
        output = next(iter(result["output_snapshots"].values()))
        self.assertEqual(output["shape"], [1, 3])
        self.assertEqual(output["bits"], [[0, 1, 2]])
        self.assertEqual(output["dtype"], "torch.int64")
        self.assertFalse(result["global_exactness_activation_allowed"])

    def test_invalid_attributes_geometry_snapshots_and_profile(self):
        node, profile = self._profile("RESHAPE_TRANSPOSE_HEADS")
        for attributes in ({"heads": True, "head_dimension": 4}, {"heads": 3, "head_dimension": 4},
                           {"heads": 2, "head_dimension": 0}, {}):
            program = copy.deepcopy(self.program)
            altered = program["instructions"][int(node["id"][1:])]
            altered["attributes"] = attributes
            _rehash(altered, "instruction_sha256")
            _rehash(program, "program_sha256")
            with self.assertRaises(ValueError):
                make_layout_profile(program, node["id"], self.bindings)
        with self.assertRaises(ValueError):
            execute_layout(self.program, profile, {})
        altered = copy.deepcopy(profile)
        altered["limits"]["max_elements"] *= 2
        _rehash(altered, "profile_sha256")
        with self.assertRaises(ValueError):
            execute_layout(self.program, altered, {})
        with self.assertRaises(ValueError):
            make_layout_profile(self.program, node["id"], {"B": 1, "S": 10000})

    def test_int64_snapshot_rejects_bad_types_and_ranges(self):
        for bits in ([[True]], [[1.0]], [[1 << 63]], [[-(1 << 63) - 1]], [[]]):
            with self.assertRaises(ValueError):
                make_int64_snapshot(bits, [1, 1])
        for value in (-(1 << 63), (1 << 63) - 1):
            self.assertEqual(make_int64_snapshot([[value]], [1, 1])["bits"], [[value]])


if __name__ == "__main__":
    unittest.main()
