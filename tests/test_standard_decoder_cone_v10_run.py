import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v9 as cone_v9
from bioprocess_runtime import standard_decoder_cone_v10 as cone_v10
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v10 import _mlp_fixture
from tests.test_standard_decoder_execution import _rehash

TARGET = "layer.0.mlp.product"
GATE_WEIGHT = "model.layers.0.mlp.gate_proj.weight"
UP_WEIGHT = "model.layers.0.mlp.up_proj.weight"
UP_BIAS = "model.layers.0.mlp.up_proj.bias"
TARGETS = ("layer.0.mlp.gate", "layer.0.mlp.up",
           "layer.0.mlp.activated_gate", TARGET)


class StandardDecoderConeV10RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _mlp_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v10 = cone_v10.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 3})
        self.profile_v10_path = self._write("profile_v10.json",
                                            self.profile_v10)
        self.parameters_v10 = {
            name: self.bank[name]
            for name in self.profile_v10["parameter_commitments"]}
        self.parameters_v10_path = self._write(
            "parameters_v10.json", self.parameters_v10)
        self.report_v10 = cone_v10.execute_connected(
            self.program, self.profile_v10, self.tokens,
            self.parameters_v10, retain_steps=True)
        self.report_v10_path = self._write("report_v10.json",
                                           self.report_v10)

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
                      program_path=None):
        return ["cone-execute", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_v10_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path,
                     program_path=None):
        return ["cone-verify", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_all_targets_profile_execute_verify_roundtrip(self):
        for target in TARGETS:
            profile = cone_v10.make_connected_profile(
                self.program, target, {"B": 1, "S": 3})
            parameters = {name: self.bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"prof_{target}.json", profile)
            parameters_path = self._write(f"params_{target}.json",
                                          parameters)
            profile_out = self.tmp / f"profile_out_{target}.json"
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v10",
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
            expected = cone_v10.execute_connected(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
            self.assertEqual(report, expected)
            self.assertTrue(
                report["normalization_reused_from_same_fresh_prefix"])
            self.assertFalse(report["global_exactness_activation_allowed"])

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
        quiet_report = cone_v10.execute_connected(
            self.program, self.profile_v10, self.tokens,
            self.parameters_v10)
        quiet_path = self._write("report_quiet.json", quiet_report)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v10_path,
                              self.parameters_v10_path, quiet_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_biased_fixture_accepted(self):
        program, bank = _mlp_fixture(biased=True)
        program_path = self._write("biased_program.json", program)
        profile = cone_v10.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        self.assertIn(UP_BIAS, profile["parameter_commitments"])
        profile_path = self._write("biased_profile.json", profile)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("biased_params.json", parameters)
        expected = cone_v10.execute_connected(
            program, profile, self.tokens, parameters,
            retain_steps=True)
        output = self.tmp / "biased_out.json"
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               program_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        report_path = self._write("biased_report.json", expected)
        code, out, _ = self._run(
            self._verify_argv(profile_path, parameters_path,
                              report_path, program_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_bad_bank_rejected_before_prefix(self):
        cases = []
        for name in (GATE_WEIGHT, UP_WEIGHT):
            wrong_dtype = copy.deepcopy(self.parameters_v10)
            wrong_dtype[name] = dict(wrong_dtype[name],
                                     dtype="torch.float32")
            cases.append(wrong_dtype)
            resealed = copy.deepcopy(self.parameters_v10)
            original = self.parameters_v10[name]
            resealed[name] = make_bfloat16_snapshot(
                [[bits ^ 0x0001 for bits in row]
                 for row in original["bits"]], original["shape"])
            cases.append(resealed)
        missing = {name: value for name, value in
                   self.parameters_v10.items() if name != UP_WEIGHT}
        cases.append(missing)
        filler = self.parameters_v10[GATE_WEIGHT]
        for activation in ("layer.0.mlp.normalized", "layer.0.mlp.gate",
                           "layer.0.mlp.activated_gate",
                           "layer.0.mlp.up"):
            cases.append({**self.parameters_v10, activation: filler})
        program, bank = _mlp_fixture(biased=True)
        biased_profile = cone_v10.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        biased_parameters = {
            name: bank[name]
            for name in biased_profile["parameter_commitments"]}
        wrong_bias = copy.deepcopy(biased_parameters)
        original = biased_parameters[UP_BIAS]
        wrong_bias[UP_BIAS] = make_bfloat16_snapshot(
            [bits ^ 0x0001 for bits in original["bits"]],
            original["shape"])
        biased_profile_path = self._write("biased_prof.json",
                                          biased_profile)
        program_path = self._write("biased_prog.json", program)
        for index, parameters in enumerate(cases):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    cone_v10.v9, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v10_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        parameters_path = self._write("params_bias.json", wrong_bias)
        output = self.tmp / "bad_out_bias.json"
        with mock.patch.object(
                cone_v10.v9, "execute_connected") as prefix:
            code, _, err = self._run(
                self._execute_argv(biased_profile_path,
                                   parameters_path, program_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        prefix.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v10)
        tampered["target_snapshot"]["bits"][0][0][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v10_path,
                              self.parameters_v10_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        tampered = copy.deepcopy(self.report_v10)
        tampered["normalization_reused_from_same_fresh_prefix"] = False
        _rehash(tampered, "execution_sha256")
        flag_path = self._write("tampered_flag.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v10_path,
                              self.parameters_v10_path, flag_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

    def test_silu_domain_rejection_via_cli(self):
        program, bank = _mlp_fixture(gate_weight=0x4200)
        program_path = self._write("big_gate_program.json", program)
        output = self.tmp / "big_gate_out.json"
        for target in ("layer.0.mlp.activated_gate", TARGET):
            profile = cone_v10.make_connected_profile(
                program, target, {"B": 1, "S": 3})
            parameters = {
                name: bank[name]
                for name in profile["parameter_commitments"]}
            profile_path = self._write(f"bg_{target}.json", profile)
            parameters_path = self._write(f"bg_params_{target}.json",
                                          parameters)
            code, _, err = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   program_path)
                + ["--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_out.json"
        for target in ("layer.0.mlp.down", "hidden.1",
                       "logits", "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v10", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v10_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v10_path),
            "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_older_versions_and_forgery_unchanged(self):
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.mlp.normalized",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v9"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v9.PROFILE_ID)

        profile_v9 = cone_v9.make_connected_profile(
            self.program, "layer.0.mlp.normalized",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v9)
        forged["profile_id"] = cone_v10.PROFILE_ID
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

    def test_output_guards_run_before_v10_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v10") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v10_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v10") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v10_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
