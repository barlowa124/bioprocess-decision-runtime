import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v10 as cone_v10
from bioprocess_runtime import standard_decoder_cone_v11 as cone_v11
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v11 import _down_fixture
from tests.test_standard_decoder_execution import _rehash

TARGET = "hidden.1"
DOWN_TARGET = "layer.0.mlp.down"
DOWN_WEIGHT = "model.layers.0.mlp.down_proj.weight"
DOWN_BIAS = "model.layers.0.mlp.down_proj.bias"
TARGETS = (DOWN_TARGET, TARGET)


class StandardDecoderConeV11RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _down_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v11 = cone_v11.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 3})
        self.profile_v11_path = self._write("profile_v11.json",
                                            self.profile_v11)
        self.parameters_v11 = {
            name: self.bank[name]
            for name in self.profile_v11["parameter_commitments"]}
        self.parameters_v11_path = self._write(
            "parameters_v11.json", self.parameters_v11)
        self.report_v11 = cone_v11.execute_connected(
            self.program, self.profile_v11, self.tokens,
            self.parameters_v11, retain_steps=True)
        self.report_v11_path = self._write("report_v11.json",
                                           self.report_v11)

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
                str(parameters_path or self.parameters_v11_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path,
                     program_path=None):
        return ["cone-verify", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_both_targets_profile_execute_verify_roundtrip(self):
        for target in TARGETS:
            profile = cone_v11.make_connected_profile(
                self.program, target, {"B": 1, "S": 3})
            self.assertIn(DOWN_WEIGHT,
                          profile["parameter_commitments"])
            self.assertNotIn(DOWN_BIAS,
                             profile["parameter_commitments"])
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
                "--profile-version", "v11",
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
            expected = cone_v11.execute_connected(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
            self.assertEqual(report, expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            self.assertEqual(
                report["first_layer_output_generated_in_this_run"],
                target == TARGET)
            self.assertFalse(
                report["full_first_layer_qualified"])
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
        quiet_report = cone_v11.execute_connected(
            self.program, self.profile_v11, self.tokens,
            self.parameters_v11)
        quiet_path = self._write("report_quiet.json", quiet_report)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v11_path,
                              self.parameters_v11_path, quiet_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

    def test_biased_fixture_accepted(self):
        program, bank = _down_fixture(biased=True)
        program_path = self._write("biased_program.json", program)
        profile = cone_v11.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        self.assertIn(DOWN_BIAS, profile["parameter_commitments"])
        profile_path = self._write("biased_profile.json", profile)
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        parameters_path = self._write("biased_params.json", parameters)
        expected = cone_v11.execute_connected(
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
        wrong_dtype = copy.deepcopy(self.parameters_v11)
        wrong_dtype[DOWN_WEIGHT] = dict(wrong_dtype[DOWN_WEIGHT],
                                        dtype="torch.float32")
        cases.append(wrong_dtype)
        original = self.parameters_v11[DOWN_WEIGHT]
        resealed = copy.deepcopy(self.parameters_v11)
        resealed[DOWN_WEIGHT] = make_bfloat16_snapshot(
            [[bits ^ 0x0001 for bits in row]
             for row in original["bits"]], original["shape"])
        cases.append(resealed)
        missing = {name: value for name, value in
                   self.parameters_v11.items() if name != DOWN_WEIGHT}
        cases.append(missing)
        filler = self.parameters_v11[DOWN_WEIGHT]
        for activation in ("layer.0.mlp.product", DOWN_TARGET,
                           "layer.0.post_attention_residual", TARGET):
            cases.append({**self.parameters_v11, activation: filler})
        program, bank = _down_fixture(biased=True)
        biased_profile = cone_v11.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
        biased_parameters = {
            name: bank[name]
            for name in biased_profile["parameter_commitments"]}
        bias_dtype = copy.deepcopy(biased_parameters)
        bias_dtype[DOWN_BIAS] = dict(bias_dtype[DOWN_BIAS],
                                     dtype="torch.float32")
        bias_bytes = copy.deepcopy(biased_parameters)
        original = biased_parameters[DOWN_BIAS]
        bias_bytes[DOWN_BIAS] = make_bfloat16_snapshot(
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
                    cone_v11.v10, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v11_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        for index, parameters in enumerate((bias_dtype, bias_bytes)):
            parameters_path = self._write(f"params_b_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_b_{index}.json"
            with mock.patch.object(
                    cone_v11.v10, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(biased_profile_path,
                                       parameters_path, program_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v11)
        tampered["target_snapshot"]["bits"][0][0][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v11_path,
                              self.parameters_v11_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        for field in ("full_first_layer_qualified",
                      "residual_reused_from_same_fresh_prefix"):
            tampered = copy.deepcopy(self.report_v11)
            tampered[field] = not tampered[field]
            _rehash(tampered, "execution_sha256")
            flag_path = self._write(f"tampered_{field}.json", tampered)
            code, out, _ = self._run(
                self._verify_argv(self.profile_v11_path,
                                  self.parameters_v11_path,
                                  flag_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_silu_domain_rejection_via_cli(self):
        program, bank = _down_fixture(gate_weight=0x4200)
        program_path = self._write("big_gate_program.json", program)
        profile = cone_v11.make_connected_profile(
            program, TARGET, {"B": 1, "S": 3})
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
        for target in ("hidden.2", "hidden.final", "hidden.last",
                       "logits", "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v11", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v11_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v11_path),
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
            "--target", "layer.0.mlp.product",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v10"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v10.PROFILE_ID)

        profile_v10 = cone_v10.make_connected_profile(
            self.program, "layer.0.mlp.product",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v10)
        forged["profile_id"] = cone_v11.PROFILE_ID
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

    def test_output_guards_run_before_v11_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v11") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v11_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v11") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v11_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
