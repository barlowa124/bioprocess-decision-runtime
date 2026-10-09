import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import gemma_qualification as workflow
from bioprocess_runtime import gemma_qualification_run as run
from tests.test_gemma_qualification import _fixture, _reseal

ACQUIRE_TARGET = "bioprocess_runtime.gemma_qualification_acquire.acquire"


class GemmaQualificationRunTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.plan = workflow.prepare_plan()
        self.plan_path = self._write("plan.json", self.plan)
        self.model_dir = self.tmp / "model"
        self.model_dir.mkdir()

    def _write(self, name, value):
        path = self.tmp / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = run.main(argv)
        return code, out.getvalue(), err.getvalue()

    def _assert_diagnostic(self, err):
        diagnostic = json.loads(err)
        self.assertFalse(diagnostic["valid"])
        self.assertEqual(diagnostic["status"], "rejected")
        self.assertFalse(
            diagnostic["global_exactness_activation_allowed"])

    def _assess_argv(self, acquisition_path, output=None,
                     stage="development"):
        argv = ["assess", "--plan", str(self.plan_path),
                "--acquisition", str(acquisition_path),
                "--stage", stage]
        if output is not None:
            argv += ["--output", str(output)]
        return argv

    def _native_chain(self):
        development = _fixture(self.plan, "development",
                               mode="native_recorded")
        frozen = workflow.freeze_hypothesis(self.plan, development)
        heldout = _fixture(self.plan, "heldout", mode="native_recorded")
        heldout["freeze_sha256"] = frozen["freeze_sha256"]
        return development, frozen, _reseal(heldout)

    def test_prepare_stdout_saved_deterministic_and_no_overwrite(self):
        expected = workflow.prepare_plan()
        output = self.tmp / "plan_out.json"
        code, out, _ = self._run(
            ["prepare", "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)
        self.assertEqual(output.read_text(), json.dumps(
            expected, indent=2, sort_keys=True) + "\n")
        code, _, err = self._run(
            ["prepare", "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertEqual(json.loads(output.read_text()), expected)
        second = self.tmp / "plan_out2.json"
        code, out, _ = self._run(["prepare", "--output", str(second)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(second.read_text()),
                         json.loads(output.read_text()))

    def test_assess_pass_and_failure_persist_sealed_assessment(self):
        receipt = _fixture(self.plan, "development")
        receipt_path = self._write("dev_fixture.json", receipt)
        expected = workflow.seal(
            workflow.assess_acquisition(self.plan, receipt, "development"),
            "assessment_sha256")
        self.assertTrue(expected["all_declared_checks_pass"])
        self.assertFalse(expected["recorded_native_evidence_passes"])
        output = self.tmp / "assessment.json"
        code, out, _ = self._run(self._assess_argv(receipt_path, output))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)
        wrong = copy.deepcopy(receipt)
        wrong["cases"][0]["variants"][0]["output_text"] = "9"
        wrong_path = self._write("wrong_fixture.json", _reseal(wrong))
        failed_output = self.tmp / "failed_assessment.json"
        code, out, _ = self._run(
            self._assess_argv(wrong_path, failed_output))
        self.assertEqual(code, 1)
        result = json.loads(failed_output.read_text())
        self.assertEqual(json.loads(out), result)
        self.assertTrue(result["valid"])
        self.assertFalse(result["all_declared_checks_pass"])
        self.assertFalse(result["global_exactness_activation_allowed"])
        self.assertFalse(
            result["independent_primitive_semantics_qualified"])
        case = next(item for item in result["case_results"]
                    if item["case_id"] == wrong["cases"][0]["case_id"])
        self.assertFalse(case["behavior_passes"])

    def test_freeze_rejects_synthetic_and_schema_errors(self):
        synthetic = _fixture(self.plan, "development")
        synthetic_path = self._write("syn_dev.json", synthetic)
        output = self.tmp / "freeze.json"
        code, _, err = self._run(
            ["freeze", "--plan", str(self.plan_path), "--development",
             str(synthetic_path), "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())
        bad = _fixture(self.plan, "development", mode="native_recorded")
        bad["schema_version"] = 2
        bad_path = self._write("bad_dev.json", _reseal(bad))
        code, _, err = self._run(
            ["freeze", "--plan", str(self.plan_path), "--development",
             str(bad_path), "--output", str(output)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertFalse(output.exists())
        development, frozen, _ = self._native_chain()
        development_path = self._write("native_dev.json", development)
        code, out, _ = self._run(
            ["freeze", "--plan", str(self.plan_path), "--development",
             str(development_path), "--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), frozen)
        self.assertEqual(json.loads(output.read_text()), frozen)

    def test_heldout_verify_roundtrip_and_required_bindings(self):
        development, frozen, heldout = self._native_chain()
        development_path = self._write("dev.json", development)
        frozen_path = self._write("frozen.json", frozen)
        heldout_path = self._write("heldout.json", heldout)
        unbound = _fixture(self.plan, "heldout", mode="native_recorded")
        unbound_path = self._write("unbound_heldout.json", unbound)
        output = self.tmp / "qualification.json"
        argv = ["verify", "--plan", str(self.plan_path), "--development",
                str(development_path), "--freeze", str(frozen_path),
                "--heldout", str(heldout_path)]
        expected = workflow.qualification_report(
            self.plan, development, frozen, heldout)
        code, out, _ = self._run(argv + ["--output", str(output)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), expected)
        self.assertEqual(json.loads(output.read_text()), expected)
        self.assertTrue(
            expected["declared_case_evidence_supports_hypothesis"])
        self.assertFalse(expected["global_exactness_activation_allowed"])
        self.assertFalse(expected["existing_execution_contracts_changed"])
        self.assertFalse(
            expected["assessment"]
            ["independent_primitive_semantics_qualified"])
        code, _, err = self._run(
            argv[:argv.index(str(heldout_path))]
            + [str(unbound_path)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)

    def test_tampered_artifacts_rejected(self):
        development = _fixture(self.plan, "development")
        original = copy.deepcopy(development)
        cases = (
            lambda r: r["cases"].pop(),
            lambda r: r["runtime"].__setitem__("use_cache", 0),
            lambda r: r["source_sha256"].__setitem__(
                "gemma_qualification.py", "0" * 64),
            lambda r: r["cases"][0]["causal"]["directions"][0][
                "conditions"].pop("sham"),
            lambda r: r.__setitem__(
                "global_exactness_activation_allowed", True))
        for index, mutate in enumerate(cases):
            changed = copy.deepcopy(original)
            mutate(changed)
            changed_path = self._write(f"tampered_{index}.json",
                                       _reseal(changed))
            output = self.tmp / f"tampered_out_{index}.json"
            code, _, err = self._run(
                self._assess_argv(changed_path, output))
            self.assertEqual(code, 1, index)
            self._assert_diagnostic(err)
            self.assertFalse(output.exists())

    def test_acquire_argument_routing_and_stage_scope(self):
        development, frozen, heldout = self._native_chain()
        development_path = self._write("acq_dev.json", development)
        frozen_path = self._write("acq_frozen.json", frozen)
        output = self.tmp / "acquired.json"
        argv = ["acquire", "--plan", str(self.plan_path),
                "--model-path", str(self.model_dir),
                "--stage", "heldout", "--development",
                str(development_path), "--freeze", str(frozen_path),
                "--output", str(output)]
        with mock.patch(ACQUIRE_TARGET,
                        return_value={"status": "mocked"}) as acquire:
            code, out, _ = self._run(argv)
        self.assertEqual(code, 0)
        acquire.assert_called_once_with(
            self.plan, self.model_dir, "heldout",
            development=development, frozen=frozen)
        self.assertEqual(json.loads(output.read_text()),
                         {"status": "mocked"})
        self.assertEqual(json.loads(out), {"status": "mocked"})
        missing = self.tmp / "missing.json"
        with mock.patch(ACQUIRE_TARGET) as acquire:
            code, _, err = self._run(
                ["acquire", "--plan", str(self.plan_path),
                 "--model-path", str(self.model_dir),
                 "--stage", "heldout", "--development",
                 str(development_path), "--output", str(missing)])
        self.assertEqual(code, 1)
        acquire.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(missing.exists())
        for extra in ("--development", "--freeze"):
            with mock.patch(ACQUIRE_TARGET) as acquire:
                code, _, err = self._run(
                    ["acquire", "--plan", str(self.plan_path),
                     "--model-path", str(self.model_dir),
                     "--stage", "development", extra,
                     str(development_path), "--output", str(missing)])
            self.assertEqual(code, 1, extra)
            acquire.assert_not_called()
            self._assert_diagnostic(err)
            self.assertFalse(missing.exists())
        with mock.patch(ACQUIRE_TARGET) as acquire:
            with self.assertRaises(SystemExit):
                self._run(
                    ["acquire", "--plan", str(self.plan_path),
                     "--model-path", str(self.model_dir),
                     "--stage", "bogus", "--output", str(missing)])
        acquire.assert_not_called()

    def test_acquire_mac_guard_and_model_dir_output_rejected(self):
        inside = self.model_dir / "acquired.json"
        with mock.patch(ACQUIRE_TARGET) as acquire:
            code, _, err = self._run(
                ["acquire", "--plan", str(self.plan_path),
                 "--model-path", str(self.model_dir),
                 "--stage", "development", "--output", str(inside)])
        self.assertEqual(code, 1)
        acquire.assert_not_called()
        self._assert_diagnostic(err)
        self.assertFalse(inside.exists())
        outside = self.tmp / "native_acquired.json"
        code, _, err = self._run(
            ["acquire", "--plan", str(self.plan_path),
             "--model-path", str(self.model_dir),
             "--stage", "development", "--output", str(outside)])
        self.assertEqual(code, 1)
        self._assert_diagnostic(err)
        self.assertIn("disabled on the Mac", json.loads(err)["error"])
        self.assertFalse(outside.exists())

    def test_output_guards_before_dispatch(self):
        development = _fixture(self.plan, "development")
        development_path = self._write("guard_dev.json", development)
        frozen = self.tmp / "guard_freeze.json"
        frozen.write_text("{}", encoding="utf-8")
        heldout = self.tmp / "guard_heldout.json"
        heldout.write_text("{}", encoding="utf-8")
        output = self.tmp / "existing.json"
        output.write_text("KEEP", encoding="utf-8")
        commands = (
            (["prepare", "--output", str(output)], "prepare_plan"),
            (["acquire", "--plan", str(self.plan_path),
              "--model-path", str(self.model_dir),
              "--stage", "development", "--output", str(output)],
             ACQUIRE_TARGET),
            (["assess", "--plan", str(self.plan_path),
              "--acquisition", str(development_path),
              "--stage", "development", "--output", str(output)],
             "assess_acquisition"),
            (["freeze", "--plan", str(self.plan_path), "--development",
              str(development_path), "--output", str(output)],
             "freeze_hypothesis"),
            (["verify", "--plan", str(self.plan_path), "--development",
              str(development_path), "--freeze", str(frozen),
              "--heldout", str(heldout), "--output", str(output)],
             "qualification_report"))
        for index, (argv, target) in enumerate(commands):
            patcher = (mock.patch(target) if "." in target
                       else mock.patch.object(workflow, target))
            with patcher as dispatched:
                code, _, err = self._run(argv)
            self.assertEqual(code, 1, index)
            dispatched.assert_not_called()
            self._assert_diagnostic(err)
            self.assertEqual(output.read_text(), "KEEP")
        output.unlink()
        aliases = (
            (["prepare", "--output", str(self.plan_path)],
             "prepare_plan", self.plan_path),
            (["assess", "--plan", str(self.plan_path),
              "--acquisition", str(development_path),
              "--stage", "development", "--output",
              str(development_path)],
             "assess_acquisition", development_path),
            (["verify", "--plan", str(self.plan_path), "--development",
              str(development_path), "--freeze", str(frozen),
              "--heldout", str(heldout), "--output", str(heldout)],
             "qualification_report", heldout))
        for index, (argv, target, alias) in enumerate(aliases):
            original = alias.read_bytes()
            with mock.patch.object(workflow, target) as dispatched:
                code, _, err = self._run(argv)
            self.assertEqual(code, 1, index)
            dispatched.assert_not_called()
            self._assert_diagnostic(err)
            self.assertEqual(alias.read_bytes(), original)

    def test_duplicate_json_keys_rejected(self):
        duplicate = self.tmp / "dup_plan.json"
        duplicate.write_text('{"a": 1, "a": 2}', encoding="utf-8")
        development = _fixture(self.plan, "development")
        development_path = self._write("dup_dev.json", development)
        with mock.patch.object(
                workflow, "assess_acquisition") as assess:
            code, _, err = self._run(
                ["assess", "--plan", str(duplicate), "--acquisition",
                 str(development_path), "--stage", "development"])
        self.assertEqual(code, 1)
        assess.assert_not_called()
        self._assert_diagnostic(err)


if __name__ == "__main__":
    unittest.main()
