import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v11 as cone_v11
from bioprocess_runtime import standard_decoder_cone_v12 as cone_v12
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v12 import _multi_layer_fixture
from tests.test_standard_decoder_execution import _rehash

L1_DOWN = "model.layers.1.mlp.down_proj.weight"
L1_DOWN_BIAS = "model.layers.1.mlp.down_proj.bias"


class StandardDecoderConeV12RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _multi_layer_fixture(layers=3)
        self.tokens = [[0]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v12 = cone_v12.make_connected_profile(
            self.program, "hidden.2", {"B": 1, "S": 1})
        self.profile_v12_path = self._write("profile_v12.json",
                                            self.profile_v12)
        self.parameters_v12 = {
            name: self.bank[name]
            for name in self.profile_v12["parameter_commitments"]}
        self.parameters_v12_path = self._write(
            "parameters_v12.json", self.parameters_v12)
        self.report_v12 = cone_v12.execute_connected(
            self.program, self.profile_v12, self.tokens,
            self.parameters_v12, retain_steps=True)
        self.report_v12_path = self._write("report_v12.json",
                                           self.report_v12)

    def _write(self, name, value):
        path = self.tmp / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def _assert_diagnostic(self, err):
        diagnostic = json.loads(err)
        self.assertFalse(diagnostic["valid"])
        self.assertEqual(diagnostic["status"], "rejected")
        self.assertFalse(
            diagnostic["global_exactness_activation_allowed"])

    def _execute_argv(self, profile_path, parameters_path=None,
                      program_path=None, tokens_path=None):
        return ["cone-execute", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_v12_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path,
                     program_path=None, tokens_path=None):
        return ["cone-verify", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_targets_profile_execute_verify_roundtrip(self):
        for target in ("hidden.1", "hidden.2", "hidden.3"):
            profile = cone_v12.make_connected_profile(
                self.program, target, {"B": 1, "S": 1})
            parameters = {name: self.bank[name]
                          for name in profile["parameter_commitments"]}
            if target == "hidden.1":
                self.assertFalse(any(
                    name.startswith("model.layers.1.")
                    for name in parameters))
            if target == "hidden.2":
                self.assertTrue(any(
                    name.startswith("model.layers.1.")
                    for name in parameters))
            profile_path = self._write(f"prof_{target}.json", profile)
            parameters_path = self._write(f"params_{target}.json",
                                          parameters)
            profile_out = self.tmp / f"profile_out_{target}.json"
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v12",
                "--output", str(profile_out)])
            self.assertEqual(code, 0, target)
            self.assertEqual(json.loads(profile_out.read_text()),
                             profile)

            output = self.tmp / f"exec_out_{target}.json"
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path)
                + ["--output", str(output), "--retain-steps"])
            self.assertEqual(code, 0, target)
            report = json.loads(out)
            expected = cone_v12.execute_connected(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
            self.assertEqual(report, expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            self.assertEqual(report["layers_executed"],
                             profile["layers"])
            self.assertEqual(report["target_snapshot"],
                             expected["target_snapshot"])
            self.assertTrue(
                report["layer_inputs_reused_from_same_fresh_execution"])
            self.assertFalse(report["full_layer_prefix_qualified"])
            self.assertFalse(
                report["global_exactness_activation_allowed"])

            report_path = self._write(f"report_{target}.json", report)
            code, out, _ = self._run(
                self._verify_argv(profile_path, parameters_path,
                                  report_path))
            self.assertEqual(code, 0, target)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_quiet_report_replay(self):
        quiet_report = cone_v12.execute_connected(
            self.program, self.profile_v12, self.tokens,
            self.parameters_v12)
        quiet_path = self._write("report_quiet.json", quiet_report)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v12_path,
                              self.parameters_v12_path, quiet_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_architecture_variants_accepted(self):
        cases = [
            (_multi_layer_fixture(layers=2, unbiased_qkv=True),
             [[0]], {"B": 1, "S": 1}),
            (_multi_layer_fixture(layers=2, mixed_attention=True),
             [[0, 1, 2]], {"B": 1, "S": 3}),
            (_multi_layer_fixture(layers=2, qk_norm=True),
             [[0]], {"B": 1, "S": 1}),
        ]
        for index, (case, tokens, bindings) in enumerate(cases):
            program, bank = case
            program_path = self._write(f"var_prog_{index}.json",
                                       program)
            tokens_path = self._write(f"var_tokens_{index}.json",
                                      tokens)
            profile = cone_v12.make_connected_profile(
                program, "hidden.2", bindings)
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"var_prof_{index}.json",
                                       profile)
            parameters_path = self._write(f"var_params_{index}.json",
                                          parameters)
            expected = cone_v12.execute_connected(
                program, profile, tokens, parameters,
                retain_steps=True)
            output = self.tmp / f"var_out_{index}.json"
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   program_path, tokens_path)
                + ["--output", str(output), "--retain-steps"])
            self.assertEqual(code, 0, index)
            self.assertEqual(json.loads(out), expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            report_path = self._write(f"var_report_{index}.json",
                                      expected)
            code, out, _ = self._run(
                self._verify_argv(profile_path, parameters_path,
                                  report_path, program_path,
                                  tokens_path))
            self.assertEqual(code, 0, index)
            self.assertEqual(json.loads(out),
                             {"valid": True,
                              "global_exactness_activation_allowed":
                              False})

    def test_bad_bank_rejected_before_execution(self):
        cases = []
        wrong_dtype = copy.deepcopy(self.parameters_v12)
        wrong_dtype[L1_DOWN] = dict(wrong_dtype[L1_DOWN],
                                    dtype="torch.float32")
        cases.append(wrong_dtype)
        original = self.parameters_v12[L1_DOWN]
        resealed = copy.deepcopy(self.parameters_v12)
        resealed[L1_DOWN] = make_bfloat16_snapshot(
            [[bits ^ 0x0001 for bits in row]
             for row in original["bits"]], original["shape"])
        cases.append(resealed)
        missing = {name: value for name, value in
                   self.parameters_v12.items() if name != L1_DOWN}
        cases.append(missing)
        filler = self.parameters_v12[L1_DOWN]
        for activation in ("hidden.1", "rotary.global.cosine",
                           "mask.full"):
            cases.append({**self.parameters_v12, activation: filler})
        for index, parameters in enumerate(cases):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    cone_v12, "_execute_node") as node_exec:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v12_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            node_exec.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_biased_down_wrong_bias_rejected_before_execution(self):
        program, bank = _multi_layer_fixture(
            layers=3, biased_down=True)
        program_path = self._write("biased_prog.json", program)
        profile = cone_v12.make_connected_profile(
            program, "hidden.2", {"B": 1, "S": 1})
        self.assertIn(L1_DOWN_BIAS,
                      profile["parameter_commitments"])
        profile_path = self._write("biased_prof.json", profile)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        original = parameters[L1_DOWN_BIAS]
        parameters[L1_DOWN_BIAS] = make_bfloat16_snapshot(
            [bits ^ 0x0001 for bits in original["bits"]],
            original["shape"])
        parameters_path = self._write("bad_bias_params.json",
                                      parameters)
        output = self.tmp / "bad_bias_out.json"
        with mock.patch.object(
                cone_v12, "_execute_node") as node_exec:
            code, _, err = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   program_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        node_exec.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v12)
        tampered["target_snapshot"]["bits"][0][0][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v12_path,
                              self.parameters_v12_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        for field, value in (("layers_executed", 1),
                             ("layer_inputs_reused_from_same_fresh_"
                              "execution", False)):
            tampered = copy.deepcopy(self.report_v12)
            tampered[field] = value
            _rehash(tampered, "execution_sha256")
            flag_path = self._write(f"tampered_{field}.json", tampered)
            code, out, _ = self._run(
                self._verify_argv(self.profile_v12_path,
                                  self.parameters_v12_path,
                                  flag_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_silu_domain_rejection_via_cli(self):
        program, bank = _multi_layer_fixture(
            layers=2, large_later_gate=True)
        program_path = self._write("big_gate_program.json", program)
        profile = cone_v12.make_connected_profile(
            program, "hidden.2", {"B": 1, "S": 1})
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        profile_path = self._write("bg_profile.json", profile)
        parameters_path = self._write("bg_params.json", parameters)
        output = self.tmp / "big_gate_out.json"
        code, _, err = self._run(
            self._execute_argv(profile_path, parameters_path,
                               program_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_out.json"
        for target in ("hidden.0", "hidden.4", "hidden.final",
                       "logits", "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v12", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v12_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v12_path),
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_older_versions_and_forgery_unchanged(self):
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "1"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "hidden.1",
            "--batch-size", "1", "--sequence-length", "1",
            "--profile-version", "v11"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v11.PROFILE_ID)

        profile_v11 = cone_v11.make_connected_profile(
            self.program, "hidden.1", {"B": 1, "S": 1})
        forged = copy.deepcopy(profile_v11)
        forged["profile_id"] = cone_v12.PROFILE_ID
        _rehash(forged, "profile_sha256")
        forged_path = self._write("forged_profile.json", forged)
        parameters = {name: self.bank[name]
                      for name in forged["parameter_commitments"]}
        parameters_path = self._write("forged_params.json", parameters)
        output = self.tmp / "forged_out.json"
        code, _, err = self._run(
            self._execute_argv(forged_path, parameters_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_output_guards_run_before_v12_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v12") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v12_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v12") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v12_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
