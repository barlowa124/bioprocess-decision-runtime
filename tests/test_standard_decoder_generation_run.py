import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v14 as cone_v14
from bioprocess_runtime import standard_decoder_cone_v15 as cone_v15
from bioprocess_runtime import standard_decoder_generation as gen
from bioprocess_runtime import standard_decoder_primitives as linear
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v14 import _selection_fixture
from tests.test_standard_decoder_cone_v15 import _softcap_fixture
from tests.test_standard_decoder_execution import _rehash

TARGET = "selected_token_id"
HEAD_WEIGHT = "lm_head.weight"
FINAL_WEIGHT = "model.norm.weight"


class StandardDecoderGenerationRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _selection_fixture()
        self.tokens = [[0], [1]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile = gen.make_generation_profile(
            self.program, {"B": 2, "S": 1}, 3)
        self.profile_path = self._write("profile.json", self.profile)
        self.parameters = {
            name: self.bank[name]
            for name in self.profile["parameter_commitments"]}
        self.parameters_path = self._write("parameters.json",
                                           self.parameters)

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

    def _execute_argv(self, profile_path=None, parameters_path=None,
                      program_path=None, tokens_path=None):
        return ["generation-execute", "--program",
                str(program_path or self.program_path),
                "--profile", str(profile_path or self.profile_path),
                "--tokens", str(tokens_path or self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_path)]

    def _verify_argv(self, report_path, profile_path=None,
                     parameters_path=None):
        return ["generation-verify", "--program", str(self.program_path),
                "--profile", str(profile_path or self.profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_path),
                "--report", str(report_path)]

    def test_raw_profile_execute_verify_roundtrip(self):
        profile_out = self.tmp / "profile_out.json"
        code, out, _ = self._run([
            "generation-profile", "--program", str(self.program_path),
            "--batch-size", "2", "--sequence-length", "1",
            "--steps", "3", "--output", str(profile_out)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(profile_out.read_text()),
                         self.profile)
        self.assertEqual(json.loads(out), self.profile)

        expected = gen.execute_generation(
            self.program, self.profile, self.tokens, self.parameters,
            retain_steps=True)
        self.assertEqual(expected["generated_token_ids"],
                         [[1, 2, 1], [2, 1, 2]])
        self.assertEqual(expected["final_token_ids"],
                         [[0, 1, 2, 1], [1, 2, 1, 2]])
        output = self.tmp / "exec.json"
        code, out, _ = self._run(
            self._execute_argv() + ["--output", str(output),
                                    "--retain-steps"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)

        quiet = gen.execute_generation(
            self.program, self.profile, self.tokens, self.parameters)
        self.assertFalse(quiet["trace_retained"])
        quiet_path = self._write("quiet.json", quiet)
        code, out, _ = self._run(self._execute_argv())
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), quiet)

        report_path = self._write("report.json", expected)
        for path in (report_path, quiet_path):
            code, out, _ = self._run(self._verify_argv(path))
            self.assertEqual(code, 0, path)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_capped_and_saturated_roundtrips(self):
        for index, fixture in enumerate(
                (_softcap_fixture(),
                 _softcap_fixture(cap=1, saturated=True))):
            program, bank = fixture
            batch = 2 if index == 0 else 1
            tokens = [[0], [1]] if index == 0 else [[0]]
            program_path = self._write(f"cap_prog_{index}.json", program)
            tokens_path = self._write(f"cap_tok_{index}.json", tokens)
            profile = gen.make_generation_profile(
                program, {"B": batch, "S": 1}, 3)
            self.assertEqual(profile["backend_profile_id"],
                             cone_v15.PROFILE_ID)
            parameters = {name: bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"cap_prof_{index}.json", profile)
            parameters_path = self._write(f"cap_params_{index}.json",
                                          parameters)
            expected = gen.execute_generation(
                program, profile, tokens, parameters, retain_steps=True)
            if index == 0:
                self.assertEqual(expected["generated_token_ids"],
                                 [[1, 2, 1], [2, 1, 2]])
            else:
                self.assertEqual(expected["generated_token_ids"],
                                 [[0, 0, 0]])
                self.assertEqual(expected["final_token_ids"],
                                 [[0, 0, 0, 0]])
            output = self.tmp / f"cap_out_{index}.json"
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path,
                                   program_path, tokens_path)
                + ["--output", str(output), "--retain-steps"])
            self.assertEqual(code, 0, index)
            self.assertEqual(json.loads(out), expected)
            self.assertEqual(json.loads(output.read_text()), expected)
            report_path = self._write(f"cap_rep_{index}.json", expected)
            code, out, _ = self._run([
                "generation-verify", "--program", str(program_path),
                "--profile", str(profile_path),
                "--tokens", str(tokens_path),
                "--parameters", str(parameters_path),
                "--report", str(report_path)])
            self.assertEqual(code, 0, index)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_bad_bank_and_cached_states_rejected_before_children(self):
        cases = []
        wrong_dtype = copy.deepcopy(self.parameters)
        wrong_dtype[FINAL_WEIGHT] = dict(wrong_dtype[FINAL_WEIGHT],
                                       dtype="torch.float32")
        cases.append(wrong_dtype)
        for name in (FINAL_WEIGHT, HEAD_WEIGHT):
            original = self.parameters[name]
            bits = original["bits"]
            if isinstance(bits[0], list):
                bits = [[value ^ 0x0001 for value in row]
                        for row in bits]
            else:
                bits = [value ^ 0x0001 for value in bits]
            resealed = copy.deepcopy(self.parameters)
            resealed[name] = make_bfloat16_snapshot(bits,
                                                    original["shape"])
            cases.append(resealed)
        cases.append({name: value for name, value in
                      self.parameters.items() if name != HEAD_WEIGHT})
        filler = self.parameters[FINAL_WEIGHT]
        for activation in ("logits.last", "logits.final", TARGET,
                           "token_history"):
            cases.append({**self.parameters, activation: filler})
        for index, parameters in enumerate(cases):
            parameters_path = self._write(f"params_{index}.json",
                                          parameters)
            output = self.tmp / f"bad_out_{index}.json"
            with mock.patch.object(
                    gen.v14, "execute_connected") as backend:
                code, _, err = self._run(
                    self._execute_argv(
                        parameters_path=parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            backend.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_forged_cone_profiles_rejected(self):
        for index, (backend, program) in enumerate(
                ((cone_v14, self.program),
                 (cone_v15, _softcap_fixture()[0]))):
            forged = copy.deepcopy(
                backend.make_connected_profile(
                    program, TARGET, {"B": 2, "S": 1}))
            forged["profile_id"] = gen.PROFILE_ID
            _rehash(forged, "profile_sha256")
            forged_path = self._write(f"forged_{index}.json", forged)
            output = self.tmp / f"forged_out_{index}.json"
            with mock.patch.object(
                    gen.v14, "execute_connected") as child:
                code, _, err = self._run(
                    self._execute_argv(profile_path=forged_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, index)
            child.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_tampered_profile_and_report_rejected(self):
        tampered = copy.deepcopy(self.profile)
        tampered["steps"] = 2
        _rehash(tampered, "profile_sha256")
        tampered_path = self._write("tampered_prof.json", tampered)
        output = self.tmp / "tampered_out.json"
        code, _, err = self._run(
            self._execute_argv(profile_path=tampered_path)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

        report = gen.execute_generation(
            self.program, self.profile, self.tokens, self.parameters)
        for field, value in (("generated_token_ids",
                              [[0, 0, 0], [0, 0, 0]]),
                             ("steps_completed", 2),
                             ("kv_cache_used", True),
                             ("full_generation_qualified", True)):
            changed = copy.deepcopy(report)
            changed[field] = value
            _rehash(changed, "execution_sha256")
            changed_path = self._write(f"changed_{field}.json", changed)
            code, out, _ = self._run(
                self._verify_argv(changed_path))
            self.assertEqual(code, 1, field)
            self.assertEqual(
                json.loads(out),
                {"valid": False,
                 "global_exactness_activation_allowed": False})

    def test_duplicate_keys_and_invalid_steps_rejected(self):
        duplicate = self.tmp / "dup_tokens.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        output = self.tmp / "dup_out.json"
        code, _, err = self._run(
            self._execute_argv(tokens_path=duplicate)
            + ["--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

        for steps in ("0", "9"):
            blocked = self.tmp / f"blocked_{steps}.json"
            code, _, err = self._run([
                "generation-profile", "--program",
                str(self.program_path), "--batch-size", "1",
                "--sequence-length", "1", "--steps", steps,
                "--output", str(blocked)])
            self.assertEqual(code, 1, steps)
            self._assert_diagnostic(err)
            self.assertFalse(blocked.exists())

    def test_later_step_failure_leaves_no_output(self):
        real = cone_v14.execute_connected
        calls = []

        def failing(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise linear.UnsupportedCandidateArithmetic(
                    "second step domain failure")
            return real(*args, **kwargs)

        output = self.tmp / "partial_out.json"
        with mock.patch.object(gen.v14, "execute_connected",
                               side_effect=failing):
            code, _, err = self._run(
                self._execute_argv() + ["--output", str(output)])
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())

    def test_output_guards_run_before_generation_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_generation") as core:
            code, _, err = self._run(
                self._execute_argv() + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        tokens_bytes = self.tokens_path.read_bytes()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_generation") as core:
            code, _, err = self._run(
                self._execute_argv()
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(self.tokens_path.read_bytes(), tokens_bytes)
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".make_generation_profile") as maker:
            code, _, err = self._run([
                "generation-profile", "--program",
                str(self.program_path), "--batch-size", "1",
                "--sequence-length", "1", "--steps", "1",
                "--output", str(output)])
        self.assertEqual(code, 1)
        maker.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)

    def test_existing_cone_dispatch_unchanged(self):
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat", "--batch-size", "1",
            "--sequence-length", "1"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)
        program, bank = _softcap_fixture()
        program_path = self._write("v15_prog.json", program)
        code, out, _ = self._run([
            "cone-profile", "--program", str(program_path),
            "--target", TARGET, "--batch-size", "1",
            "--sequence-length", "1", "--profile-version", "v15"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v15.PROFILE_ID)


if __name__ == "__main__":
    unittest.main()
