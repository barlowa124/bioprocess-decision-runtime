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
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v13 import _output_fixture
from tests.test_standard_decoder_cone_v14 import _selection_fixture
from tests.test_standard_decoder_execution import _rehash

TARGET = "selected_token_id"
HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"


class StandardDecoderConeV14RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v14 = cone_v14.make_connected_profile(
            self.program, TARGET, {"B": 1, "S": 1})
        self.profile_v14_path = self._write("profile_v14.json",
                                            self.profile_v14)
        self.parameters_v14 = {
            name: self.bank[name]
            for name in self.profile_v14["parameter_commitments"]}
        self.parameters_v14_path = self._write(
            "parameters_v14.json", self.parameters_v14)
        self.report_v14 = cone_v14.execute_connected(
            self.program, self.profile_v14, self.tokens,
            self.parameters_v14, retain_steps=True)
        self.report_v14_path = self._write("report_v14.json",
                                           self.report_v14)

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
                str(parameters_path or self.parameters_v14_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path,
                     program_path=None, tokens_path=None):
        return ["cone-verify", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_selection_profile_execute_verify_roundtrip(self):
        profile_out = self.tmp / "profile_out.json"
        code, _, err = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "1",
            "--profile-version", "v14",
            "--output", str(profile_out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(profile_out.read_text()),
                         self.profile_v14)

        output = self.tmp / "exec_out.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v14_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v14)
        self.assertEqual(json.loads(output.read_text()),
                         self.report_v14)
        self.assertEqual(report["target_snapshot"]["dtype"],
                         "torch.int64")
        self.assertEqual(report["target_snapshot"]["shape"], [1])
        self.assertTrue(
            report["raw_logits_reused_from_same_fresh_prefix"])
        self.assertFalse(report["full_selection_qualified"])
        self.assertFalse(
            report["global_exactness_activation_allowed"])

        quiet_report = cone_v14.execute_connected(
            self.program, self.profile_v14, self.tokens,
            self.parameters_v14)
        quiet_path = self._write("report_quiet.json", quiet_report)
        for path in (self.report_v14_path, quiet_path):
            code, out, _ = self._run(
                self._verify_argv(self.profile_v14_path,
                                  self.parameters_v14_path, path))
            self.assertEqual(code, 0, path)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_multibatch_and_fixture_variants(self):
        tokens = [[0], [1]]
        tokens_path = self._write("tokens_b2.json", tokens)
        profile = cone_v14.make_connected_profile(
            self.program, TARGET, {"B": 2, "S": 1})
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        profile_path = self._write("prof_b2.json", profile)
        parameters_path = self._write("params_b2.json", parameters)
        expected = cone_v14.execute_connected(
            self.program, profile, tokens, parameters)
        output = self.tmp / "out_b2.json"
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               tokens_path=tokens_path)
            + ["--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)

        for index, case in enumerate((
                _selection_fixture(tied=True),
                _selection_fixture(head_bias=True),
                _selection_fixture(all_equal=True))):
            program, bank = case
            program_path = self._write(f"var_prog_{index}.json",
                                       program)
            profile = cone_v14.make_connected_profile(
                program, TARGET, {"B": 1, "S": 1})
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"var_prof_{index}.json",
                                       profile)
            parameters_path = self._write(f"var_params_{index}.json",
                                          parameters)
            expected = cone_v14.execute_connected(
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
        wrong_dtype = copy.deepcopy(self.parameters_v14)
        wrong_dtype[FINAL_WEIGHT] = dict(
            wrong_dtype[FINAL_WEIGHT], dtype="torch.float32")
        cases.append(wrong_dtype)
        for name in (FINAL_WEIGHT, HEAD_WEIGHT):
            original = self.parameters_v14[name]
            bits = original["bits"]
            if isinstance(bits[0], list):
                bits = [[value ^ 0x0001 for value in row]
                        for row in bits]
            else:
                bits = [value ^ 0x0001 for value in bits]
            resealed = copy.deepcopy(self.parameters_v14)
            resealed[name] = make_bfloat16_snapshot(
                bits, original["shape"])
            cases.append(resealed)
        missing = {name: value for name, value in
                   self.parameters_v14.items() if name != HEAD_WEIGHT}
        cases.append(missing)
        filler = self.parameters_v14[FINAL_WEIGHT]
        for activation in ("logits.last", TARGET):
            cases.append({**self.parameters_v14, activation: filler})
        program, bank = _selection_fixture(head_bias=True)
        biased_profile = cone_v14.make_connected_profile(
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
                    cone_v14.v13, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v14_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        parameters_path = self._write("params_bias.json", wrong_bias)
        output = self.tmp / "bad_out_bias.json"
        with mock.patch.object(
                cone_v14.v13, "execute_connected") as prefix:
            code, _, err = self._run(
                self._execute_argv(biased_profile_path,
                                   parameters_path, program_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        prefix.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v14)
        tampered["target_snapshot"]["bits"][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v14_path,
                              self.parameters_v14_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        for field in ("full_selection_qualified",
                      "raw_logits_reused_from_same_fresh_prefix"):
            tampered = copy.deepcopy(self.report_v14)
            tampered[field] = not tampered[field]
            _rehash(tampered, "execution_sha256")
            flag_path = self._write(f"tampered_{field}.json", tampered)
            code, out, _ = self._run(
                self._verify_argv(self.profile_v14_path,
                                  self.parameters_v14_path,
                                  flag_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_softcap_program_rejected(self):
        program, bank = _output_fixture(softcap=True)
        program_path = self._write("softcap_prog.json", program)
        blocked = self.tmp / "softcap_blocked.json"
        code, _, err = self._run([
            "cone-profile", "--program", str(program_path),
            "--target", TARGET,
            "--batch-size", "1", "--sequence-length", "1",
            "--profile-version", "v14", "--output", str(blocked)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(blocked.exists())

        profile_path = self._write("softcap_prof.json",
                                   self.profile_v14)
        parameters = {name: bank[name]
                      for name in
                      self.profile_v14["parameter_commitments"]
                      if name in bank}
        parameters_path = self._write("softcap_params.json",
                                      parameters)
        with mock.patch.object(
                cone_v14.v13, "execute_connected") as prefix:
            code, _, err = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   program_path)
                + ["--output", str(blocked)])
        self.assertEqual(code, 1)
        prefix.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(blocked.exists())

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_out.json"
        for target in ("logits.last", "logits.final",
                       "hidden.final"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v14", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v14_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v14_path),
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

        profile_v13 = cone_v13.make_connected_profile(
            self.program, "logits.last", {"B": 1, "S": 1})
        forged = copy.deepcopy(profile_v13)
        forged["profile_id"] = cone_v14.PROFILE_ID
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

    def test_output_guards_run_before_v14_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v14") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v14_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v14") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v14_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
