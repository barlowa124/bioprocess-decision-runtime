import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v13 as cone_v13
from bioprocess_runtime import standard_decoder_cone_v14 as cone_v14
from bioprocess_runtime import standard_decoder_cone_v15 as cone_v15
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v13 import _output_fixture
from tests.test_standard_decoder_cone_v15 import _softcap_fixture
from tests.test_standard_decoder_execution import _rehash

TARGET = "selected_token_id"
HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"


class StandardDecoderConeV15RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _softcap_fixture()
        self.tokens = [[0]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v15 = cone_v15.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 1})
        self.profile_v15_path = self._write("profile_v15.json",
                                            self.profile_v15)
        self.parameters_v15 = {
            name: self.bank[name]
            for name in self.profile_v15["parameter_commitments"]}
        self.parameters_v15_path = self._write(
            "parameters_v15.json", self.parameters_v15)
        self.report_v15 = cone_v15.execute_connected(
            self.program, self.profile_v15, self.tokens,
            self.parameters_v15, retain_steps=True)
        self.report_v15_path = self._write("report_v15.json",
                                           self.report_v15)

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
                str(parameters_path or self.parameters_v15_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path,
                     program_path=None, tokens_path=None):
        return ["cone-verify", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_both_targets_profile_execute_verify_roundtrip(self):
        for target, dtype, shape in (("logits.final", "torch.bfloat16",
                                      [1, 1, 16]),
                                     (TARGET, "torch.int64", [1])):
            profile = cone_v15.make_connected_profile(
                self.program, target, {"B": 1, "S": 1})
            profile_out = self.tmp / f"profile_{target}.json"
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v15",
                "--output", str(profile_out)])
            self.assertEqual(code, 0, target)
            self.assertEqual(json.loads(profile_out.read_text()),
                             profile)

            parameters = {name: self.bank[name]
                          for name in profile["parameter_commitments"]}
            parameters_path = self._write(f"params_{target}.json",
                                          parameters)
            profile_path = self._write(f"prof_{target}.json", profile)
            expected = cone_v15.execute_connected(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
            output = self.tmp / f"exec_{target}.json"
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path)
                + ["--output", str(output), "--retain-steps"])
            self.assertEqual(code, 0, target)
            report = json.loads(out)
            self.assertEqual(report, expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            self.assertEqual(report["target_snapshot"]["dtype"], dtype)
            self.assertEqual(report["target_snapshot"]["shape"], shape)
            self.assertTrue(
                report["raw_logits_reused_from_same_fresh_prefix"])
            self.assertTrue(
                report["capped_logits_generated_in_this_run"])
            self.assertEqual(
                report["token_selection_generated_in_this_run"],
                target == TARGET)
            self.assertFalse(report["full_softcap_qualified"])
            self.assertFalse(report["full_selection_qualified"])
            self.assertFalse(
                report["global_exactness_activation_allowed"])

            quiet_report = cone_v15.execute_connected(
                self.program, profile, self.tokens, parameters)
            quiet_path = self._write(f"quiet_{target}.json",
                                     quiet_report)
            report_path = self._write(f"saved_{target}.json", expected)
            for path in (report_path, quiet_path):
                code, out, _ = self._run(
                    self._verify_argv(profile_path, parameters_path,
                                      path))
                self.assertEqual(code, 0, path)
                self.assertEqual(
                    json.loads(out),
                    {"valid": True,
                     "global_exactness_activation_allowed": False})

    def test_multibatch_and_fixture_variants(self):
        tokens = [[0], [1]]
        tokens_path = self._write("tokens_b2.json", tokens)
        profile = cone_v15.make_connected_profile(
            self.program, TARGET, {"B": 2, "S": 1})
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        profile_path = self._write("prof_b2.json", profile)
        parameters_path = self._write("params_b2.json", parameters)
        expected = cone_v15.execute_connected(
            self.program, profile, tokens, parameters)
        self.assertEqual(expected["selected_token_ids"], [1, 2])
        output = self.tmp / "out_b2.json"
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               tokens_path=tokens_path)
            + ["--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)

        for index, case in enumerate((
                _softcap_fixture(tied=True),
                _softcap_fixture(head_bias=True),
                _softcap_fixture(cap=1, saturated=True))):
            program, bank = case
            program_path = self._write(f"var_prog_{index}.json",
                                       program)
            profile = cone_v15.make_connected_profile(
                program, TARGET, {"B": 1, "S": 1})
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"var_prof_{index}.json",
                                       profile)
            parameters_path = self._write(f"var_params_{index}.json",
                                          parameters)
            expected = cone_v15.execute_connected(
                program, profile, self.tokens, parameters,
                retain_steps=True)
            output = self.tmp / f"var_out_{index}.json"
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   program_path)
                + ["--output", str(output), "--retain-steps"])
            self.assertEqual(code, 0, index)
            self.assertEqual(json.loads(out), expected)
            report_path = self._write(f"var_report_{index}.json",
                                      expected)
            code, out, _ = self._run(
                self._verify_argv(profile_path, parameters_path,
                                  report_path, program_path))
            self.assertEqual(code, 0, index)
            self.assertEqual(json.loads(out),
                             {"valid": True,
                              "global_exactness_activation_allowed":
                              False})

    def test_bad_bank_rejected_before_prefix(self):
        cases = []
        wrong_dtype = copy.deepcopy(self.parameters_v15)
        wrong_dtype[FINAL_WEIGHT] = dict(
            wrong_dtype[FINAL_WEIGHT], dtype="torch.float32")
        cases.append(wrong_dtype)
        for name in (FINAL_WEIGHT, HEAD_WEIGHT):
            original = self.parameters_v15[name]
            bits = original["bits"]
            if isinstance(bits[0], list):
                bits = [[value ^ 0x0001 for value in row]
                        for row in bits]
            else:
                bits = [value ^ 0x0001 for value in bits]
            resealed = copy.deepcopy(self.parameters_v15)
            resealed[name] = make_bfloat16_snapshot(
                bits, original["shape"])
            cases.append(resealed)
        missing = {name: value for name, value in
                   self.parameters_v15.items() if name != HEAD_WEIGHT}
        cases.append(missing)
        filler = self.parameters_v15[FINAL_WEIGHT]
        for activation in ("logits.last", "logits.final", TARGET):
            cases.append({**self.parameters_v15, activation: filler})
        program, bank = _softcap_fixture(head_bias=True)
        biased_profile = cone_v15.make_connected_profile(
            program, TARGET, {"B": 1, "S": 1})
        biased_parameters = {
            name: bank[name]
            for name in biased_profile["parameter_commitments"]}
        bias_name = "lm_head.bias"
        original = biased_parameters[bias_name]
        wrong_bias = copy.deepcopy(biased_parameters)
        wrong_bias[bias_name] = make_bfloat16_snapshot(
            [value ^ 0x0001 for value in original["bits"]],
            original["shape"])
        biased_profile_path = self._write("biased_prof.json",
                                          biased_profile)
        program_path = self._write("biased_prog.json", program)
        for index, parameters in enumerate(cases):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    cone_v15.v13, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v15_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        parameters_path = self._write("params_bias.json", wrong_bias)
        output = self.tmp / "bad_out_bias.json"
        with mock.patch.object(
                cone_v15.v13, "execute_connected") as prefix:
            code, _, err = self._run(
                self._execute_argv(biased_profile_path,
                                   parameters_path, program_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        prefix.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v15)
        tampered["softcap_output_snapshot"]["bits"][0][0][0] = 0
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v15_path,
                              self.parameters_v15_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        for field, value in (("selected_token_ids", [0]),
                             ("full_softcap_qualified", True),
                             ("full_selection_qualified", True),
                             ("capped_logits_generated_in_this_run",
                              False),
                             ("raw_logits_reused_from_same_fresh_prefix",
                              False)):
            tampered = copy.deepcopy(self.report_v15)
            tampered[field] = value
            _rehash(tampered, "execution_sha256")
            flag_path = self._write(f"tampered_{field}.json", tampered)
            code, out, _ = self._run(
                self._verify_argv(self.profile_v15_path,
                                  self.parameters_v15_path,
                                  flag_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_uncapped_and_v14_programs_rejected(self):
        program, bank = _output_fixture()
        program_path = self._write("uncapped_prog.json", program)
        for target in ("logits.final", TARGET):
            blocked = self.tmp / f"blocked_{target}.json"
            code, _, err = self._run([
                "cone-profile", "--program", str(program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v15", "--output", str(blocked)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(blocked.exists())

        blocked = self.tmp / "blocked_v14.json"
        code, _, err = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "1",
            "--profile-version", "v14", "--output", str(blocked)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(blocked.exists())

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_targets.json"
        for target in ("logits.last", "hidden.final", "hidden.2"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v15", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v15_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v15_path),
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
            "--target", "logits.last",
            "--batch-size", "1", "--sequence-length", "1",
            "--profile-version", "v13"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v13.PROFILE_ID)
        program, bank = _output_fixture()
        program_path = self._write("forged_prog.json", program)
        profile_v14 = cone_v14.make_connected_profile(
            program, TARGET, {"B": 1, "S": 1})
        forged = copy.deepcopy(profile_v14)
        forged["profile_id"] = cone_v15.PROFILE_ID
        _rehash(forged, "profile_sha256")
        forged_path = self._write("forged_profile.json", forged)
        parameters = {name: bank[name]
                      for name in forged["parameter_commitments"]}
        parameters_path = self._write("forged_params.json", parameters)
        output = self.tmp / "forged_out.json"
        code, _, err = self._run(
            self._execute_argv(forged_path, parameters_path,
                               program_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_output_guards_run_before_v15_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v15") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v15_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        tokens_bytes = self.tokens_path.read_bytes()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v15") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v15_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(self.tokens_path.read_bytes(), tokens_bytes)


if __name__ == "__main__":
    unittest.main()
