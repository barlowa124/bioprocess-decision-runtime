import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v12 as cone_v12
from bioprocess_runtime import standard_decoder_cone_v13 as cone_v13
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v13 import _output_fixture
from tests.test_standard_decoder_execution import _rehash

HEAD_WEIGHT = "lm_head.weight"
HEAD_BIAS = "lm_head.bias"
FINAL_WEIGHT = "model.norm.weight"
EMBED_WEIGHT = "model.embed_tokens.weight"
TARGETS = ("hidden.final", "hidden.last", "logits.last")


class StandardDecoderConeV13RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _output_fixture()
        self.tokens = [[0]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v13 = cone_v13.make_connected_profile(
            self.program, "logits.last", {"B": 1, "S": 1})
        self.profile_v13_path = self._write("profile_v13.json",
                                            self.profile_v13)
        self.parameters_v13 = {
            name: self.bank[name]
            for name in self.profile_v13["parameter_commitments"]}
        self.parameters_v13_path = self._write(
            "parameters_v13.json", self.parameters_v13)
        self.report_v13 = cone_v13.execute_connected(
            self.program, self.profile_v13, self.tokens,
            self.parameters_v13, retain_steps=True)
        self.report_v13_path = self._write("report_v13.json",
                                           self.report_v13)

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
                str(parameters_path or self.parameters_v13_path)]

    def _verify_argv(self, profile_path, parameters_path, report_path,
                     program_path=None, tokens_path=None):
        return ["cone-verify", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)]

    def test_all_targets_profile_execute_verify_roundtrip(self):
        for target in TARGETS:
            profile = cone_v13.make_connected_profile(
                self.program, target, {"B": 1, "S": 1})
            self.assertIn(FINAL_WEIGHT,
                          profile["parameter_commitments"])
            self.assertEqual(HEAD_WEIGHT in
                             profile["parameter_commitments"],
                             target == "logits.last")
            parameters = {name: self.bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"prof_{target}.json", profile)
            parameters_path = self._write(f"params_{target}.json",
                                          parameters)
            profile_out = self.tmp / f"profile_out_{target}.json"
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v13",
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
            expected = cone_v13.execute_connected(
                self.program, profile, self.tokens, parameters,
                retain_steps=True)
            self.assertEqual(report, expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            self.assertTrue(report["all_model_layers_executed"])
            self.assertEqual(
                report["raw_last_logits_generated_in_this_run"],
                target == "logits.last")
            self.assertFalse(report["full_logits_qualified"])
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

    def test_quiet_and_multibatch_replay(self):
        quiet_report = cone_v13.execute_connected(
            self.program, self.profile_v13, self.tokens,
            self.parameters_v13)
        quiet_path = self._write("report_quiet.json", quiet_report)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v13_path,
                              self.parameters_v13_path, quiet_path))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out),
                         {"valid": True,
                          "global_exactness_activation_allowed": False})

        tokens = [[0], [1]]
        tokens_path = self._write("tokens_b2.json", tokens)
        profile = cone_v13.make_connected_profile(
            self.program, "logits.last", {"B": 2, "S": 1})
        parameters = {name: self.bank[name]
                      for name in profile["parameter_commitments"]}
        profile_path = self._write("prof_b2.json", profile)
        parameters_path = self._write("params_b2.json", parameters)
        expected = cone_v13.execute_connected(
            self.program, profile, tokens, parameters,
            retain_steps=True)
        self.assertEqual(expected["target_snapshot"]["shape"],
                         [2, 1, 16])
        output = self.tmp / "out_b2.json"
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               tokens_path=tokens_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)

    def test_tied_and_biased_variants_accepted(self):
        program, bank = _output_fixture(tied=True)
        profile = cone_v13.make_connected_profile(
            program, "logits.last", {"B": 1, "S": 1})
        self.assertNotIn(HEAD_WEIGHT, profile["parameter_commitments"])
        self.assertIn(EMBED_WEIGHT, profile["parameter_commitments"])

        for index, case in enumerate((
                _output_fixture(tied=True),
                _output_fixture(head_bias=True))):
            program, bank = case
            program_path = self._write(f"var_prog_{index}.json",
                                       program)
            profile = cone_v13.make_connected_profile(
                program, "logits.last", {"B": 1, "S": 1})
            if index == 1:
                self.assertIn(HEAD_BIAS,
                              profile["parameter_commitments"])
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"var_prof_{index}.json",
                                       profile)
            parameters_path = self._write(f"var_params_{index}.json",
                                          parameters)
            expected = cone_v13.execute_connected(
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
        wrong_dtype = copy.deepcopy(self.parameters_v13)
        wrong_dtype[FINAL_WEIGHT] = dict(
            wrong_dtype[FINAL_WEIGHT], dtype="torch.float32")
        cases.append(wrong_dtype)
        for name in (FINAL_WEIGHT, HEAD_WEIGHT):
            original = self.parameters_v13[name]
            bits = original["bits"]
            if isinstance(bits[0], list):
                bits = [[value ^ 0x0001 for value in row]
                        for row in bits]
            else:
                bits = [value ^ 0x0001 for value in bits]
            resealed = copy.deepcopy(self.parameters_v13)
            resealed[name] = make_bfloat16_snapshot(
                bits, original["shape"])
            cases.append(resealed)
        missing = {name: value for name, value in
                   self.parameters_v13.items() if name != FINAL_WEIGHT}
        cases.append(missing)
        filler = self.parameters_v13[FINAL_WEIGHT]
        for activation in ("hidden.final", "hidden.last",
                           "logits.last"):
            cases.append({**self.parameters_v13, activation: filler})
        program, bank = _output_fixture(head_bias=True)
        biased_profile = cone_v13.make_connected_profile(
            program, "logits.last", {"B": 1, "S": 1})
        biased_parameters = {
            name: bank[name]
            for name in biased_profile["parameter_commitments"]}
        original = biased_parameters[HEAD_BIAS]
        wrong_bias = copy.deepcopy(biased_parameters)
        wrong_bias[HEAD_BIAS] = make_bfloat16_snapshot(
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
                    cone_v13.v12, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v13_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())
        parameters_path = self._write("params_bias.json", wrong_bias)
        output = self.tmp / "bad_out_bias.json"
        with mock.patch.object(
                cone_v13.v12, "execute_connected") as prefix:
            code, _, err = self._run(
                self._execute_argv(biased_profile_path,
                                   parameters_path, program_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        prefix.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_rehashed_tampered_reports_rejected(self):
        tampered = copy.deepcopy(self.report_v13)
        tampered["target_snapshot"]["bits"][0][0][0] ^= 0x0001
        _rehash(tampered, "execution_sha256")
        bits_path = self._write("tampered_bits.json", tampered)
        code, out, _ = self._run(
            self._verify_argv(self.profile_v13_path,
                              self.parameters_v13_path, bits_path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out),
                         {"valid": False,
                          "global_exactness_activation_allowed": False})

        for field in ("full_logits_qualified",
                      "all_model_layers_executed"):
            tampered = copy.deepcopy(self.report_v13)
            tampered[field] = not tampered[field]
            _rehash(tampered, "execution_sha256")
            flag_path = self._write(f"tampered_{field}.json", tampered)
            code, out, _ = self._run(
                self._verify_argv(self.profile_v13_path,
                                  self.parameters_v13_path,
                                  flag_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_softcap_and_blocked_targets(self):
        program, bank = _output_fixture(softcap=True)
        program_path = self._write("softcap_prog.json", program)
        profile = cone_v13.make_connected_profile(
            program, "logits.last", {"B": 1, "S": 1})
        parameters = {name: bank[name]
                      for name in profile["parameter_commitments"]}
        profile_path = self._write("softcap_prof.json", profile)
        parameters_path = self._write("softcap_params.json",
                                      parameters)
        expected = cone_v13.execute_connected(
            program, profile, self.tokens, parameters)
        output = self.tmp / "softcap_out.json"
        code, out, _ = self._run(
            self._execute_argv(profile_path, parameters_path,
                               program_path)
            + ["--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertTrue(
            expected["raw_last_logits_generated_in_this_run"])

        blocked = self.tmp / "softcap_blocked.json"
        for target in ("hidden.2", "logits.final",
                       "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v13",
                "--output", str(blocked)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(blocked.exists())

    def test_targets_and_duplicate_keys_rejected(self):
        output = self.tmp / "blocked_out.json"
        for target in ("hidden.2", "logits.final",
                       "selected_token_id"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "1",
                "--profile-version", "v13", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        code, _, err = self._run([
            "cone-execute", "--program", str(self.program_path),
            "--profile", str(self.profile_v13_path),
            "--tokens", str(duplicate),
            "--parameters", str(self.parameters_v13_path),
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
            "--target", "hidden.2",
            "--batch-size", "1", "--sequence-length", "1",
            "--profile-version", "v12"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v12.PROFILE_ID)

        profile_v12 = cone_v12.make_connected_profile(
            self.program, "hidden.2", {"B": 1, "S": 1})
        forged = copy.deepcopy(profile_v12)
        forged["profile_id"] = cone_v13.PROFILE_ID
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

    def test_output_guards_run_before_v13_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v13") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v13_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v13") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v13_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
