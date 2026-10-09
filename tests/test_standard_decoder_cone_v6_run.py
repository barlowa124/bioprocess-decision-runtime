import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import standard_decoder_cone as cone_v1
from bioprocess_runtime import standard_decoder_cone_v5 as cone_v5
from bioprocess_runtime import standard_decoder_cone_v6 as cone_v6
from bioprocess_runtime.standard_decoder_execution import (
    make_bfloat16_snapshot,
)
from bioprocess_runtime.standard_decoder_run import main
from tests.test_standard_decoder_cone_v3 import _rotary_fixture
from tests.test_standard_decoder_cone import ONE
from tests.test_standard_decoder_execution import _nested, _rehash

HEAD_TARGET = "layer.0.attention.head_output"
FLAT_TARGET = "layer.0.attention.concatenated"


class StandardDecoderConeV6RunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program, self.bank = _rotary_fixture()
        self.tokens = [[0, 1, 2]]
        self.program_path = self._write("program.json", self.program)
        self.tokens_path = self._write("tokens.json", self.tokens)
        self.profile_v6 = cone_v6.make_connected_profile(
            self.program, HEAD_TARGET, {"B": 1, "S": 3})
        self.profile_v6_path = self._write("profile_v6.json",
                                           self.profile_v6)
        self.parameters_v6 = {
            name: self.bank[name]
            for name in self.profile_v6["parameter_commitments"]}
        self.parameters_v6_path = self._write("parameters_v6.json",
                                              self.parameters_v6)
        self.report_v6 = cone_v6.execute_connected(
            self.program, self.profile_v6, self.tokens,
            self.parameters_v6, retain_steps=True)
        self.report_v6_path = self._write("report_v6.json",
                                          self.report_v6)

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

    def _execute_argv(self, profile_path, parameters_path=None):
        return ["cone-execute", "--program", str(self.program_path),
                "--profile", str(profile_path),
                "--tokens", str(self.tokens_path),
                "--parameters",
                str(parameters_path or self.parameters_v6_path)]

    def test_cone_profile_v6_roundtrips_both_targets(self):
        for index, target in enumerate((HEAD_TARGET, FLAT_TARGET)):
            output = self.tmp / f"cone_v6_profile_{index}.json"
            code, out, _ = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v6",
                "--output", str(output)])
            self.assertEqual(code, 0, target)
            profile = json.loads(out)
            self.assertEqual(profile, cone_v6.make_connected_profile(
                self.program, target, {"B": 1, "S": 3}))
            self.assertEqual(json.loads(output.read_text()), profile)
            self.assertEqual(profile["profile_id"], cone_v6.PROFILE_ID)
            self.assertNotEqual(
                profile["required_instruction_ids"],
                profile["canonical_required_instruction_ids"])
            self.assertIn(
                "model.layers.0.self_attn.v_proj.weight",
                profile["parameter_commitments"])
            self.assertIn(
                "model.layers.0.self_attn.v_proj.bias",
                profile["parameter_commitments"])

    def test_cone_execute_verify_autodispatch_v6(self):
        output = self.tmp / "connected_v6.json"
        code, out, _ = self._run(
            self._execute_argv(self.profile_v6_path)
            + ["--output", str(output), "--retain-steps"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report, self.report_v6)
        self.assertEqual(json.loads(output.read_text()), self.report_v6)
        self.assertTrue(report["trace_retained"])
        self.assertTrue(report["values_generated_in_this_run"])
        self.assertTrue(report["probabilities_generated_in_this_run"])
        self.assertTrue(
            report["attention_head_output_generated_in_this_run"])
        self.assertTrue(
            report["value_branch_evaluated_after_probability_prefix"])
        self.assertTrue(report["rotary_tables_generated_in_this_run"])
        self.assertFalse(report["global_exactness_activation_allowed"])
        self.assertFalse(report["full_attention_qualified"])

        for retained, path in ((True, self.report_v6_path),
                               (False, None)):
            report = (self.report_v6 if retained
                      else cone_v6.execute_connected(
                          self.program, self.profile_v6, self.tokens,
                          self.parameters_v6))
            path = path or self._write("report_quiet.json", report)
            code, out, _ = self._run([
                "cone-verify", "--program", str(self.program_path),
                "--profile", str(self.profile_v6_path),
                "--tokens", str(self.tokens_path),
                "--parameters", str(self.parameters_v6_path),
                "--report", str(path)])
            self.assertEqual(code, 0, retained)
            self.assertEqual(
                json.loads(out),
                {"valid": True,
                 "global_exactness_activation_allowed": False})

    def test_both_target_output_shapes(self):
        for target, shape in ((HEAD_TARGET, [1, 2, 3, 4]),
                              (FLAT_TARGET, [1, 3, 8])):
            profile = cone_v6.make_connected_profile(
                self.program, target, {"B": 1, "S": 3})
            parameters = {name: self.bank[name]
                          for name in profile["parameter_commitments"]}
            profile_path = self._write(f"shape_profile_{shape[-1]}.json",
                                       profile)
            parameters_path = self._write(
                f"shape_params_{shape[-1]}.json", parameters)
            code, out, _ = self._run(
                self._execute_argv(profile_path, parameters_path))
            self.assertEqual(code, 0, target)
            self.assertEqual(
                json.loads(out)["target_snapshot"]["shape"], shape)

    def test_bad_value_parameters_rejected_before_prefix(self):
        name = "model.layers.0.self_attn.v_proj.weight"
        for payload in ("dtype", "bits"):
            altered = copy.deepcopy(self.parameters_v6)
            if payload == "dtype":
                altered[name] = dict(altered[name],
                                     dtype="torch.float32")
            else:
                shape = altered[name]["shape"]
                altered[name] = make_bfloat16_snapshot(
                    _nested(shape, 0), shape)
            parameters_path = self._write(f"bad_v_{payload}.json",
                                          altered)
            output = self.tmp / f"bad_v_{payload}_out.json"
            with mock.patch.object(
                    cone_v6.v5, "execute_connected") as prefix:
                code, _, err = self._run(
                    self._execute_argv(self.profile_v6_path,
                                       parameters_path)
                    + ["--output", str(output)])
            self.assertEqual(code, 1, payload)
            prefix.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_external_value_and_probability_banks_rejected(self):
        for name in ("layer.0.value.heads",
                     "layer.0.attention.probability"):
            altered = copy.deepcopy(self.parameters_v6)
            altered[name] = make_bfloat16_snapshot(
                _nested([1, 2, 3, 4], ONE), [1, 2, 3, 4])
            parameters_path = self._write(
                f"extra_{name.split('.')[-1]}.json", altered)
            output = self.tmp / f"extra_{name.split('.')[-1]}_out.json"
            code, _, err = self._run(
                self._execute_argv(self.profile_v6_path, parameters_path)
                + ["--output", str(output)])
            self.assertEqual(code, 1, name)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_unsupported_targets_and_older_versions(self):
        output = self.tmp / "blocked.json"
        for target in ("selected_token_id", "hidden.1"):
            code, _, err = self._run([
                "cone-profile", "--program", str(self.program_path),
                "--target", target,
                "--batch-size", "1", "--sequence-length", "3",
                "--profile-version", "v6", "--output", str(output)])
            self.assertEqual(code, 1, target)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.query.flat",
            "--batch-size", "1", "--sequence-length", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v1.PROFILE_ID)
        code, out, _ = self._run([
            "cone-profile", "--program", str(self.program_path),
            "--target", "layer.0.attention.probability",
            "--batch-size", "1", "--sequence-length", "3",
            "--profile-version", "v5"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["profile_id"],
                         cone_v5.PROFILE_ID)

    def test_forged_v5_profile_relabeled_v6_rejected(self):
        profile_v5 = cone_v5.make_connected_profile(
            self.program, "layer.0.attention.probability",
            {"B": 1, "S": 3})
        forged = copy.deepcopy(profile_v5)
        forged["profile_id"] = cone_v6.PROFILE_ID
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

    def test_output_guards_run_before_v6_dispatch(self):
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v6") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v6_path)
                + ["--output", str(output)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self.assertEqual(output.read_text(), "KEEP")
        self._assert_diagnostic(err)
        output.unlink()
        with mock.patch(
                "bioprocess_runtime.standard_decoder_run"
                ".execute_connected_v6") as core:
            code, _, err = self._run(
                self._execute_argv(self.profile_v6_path)
                + ["--output", str(self.tokens_path)])
        self.assertEqual(code, 1)
        core.assert_not_called()
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(self.tokens_path.read_text()),
                         self.tokens)


if __name__ == "__main__":
    unittest.main()
