import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from bioprocess_runtime import deconstructor
from bioprocess_runtime.deconstructor import (
    deconstruct_manifest,
    independent_execution_coverage,
    main,
    verify_independent_execution_coverage,
)
from bioprocess_runtime.gemma_ir import compile_gemma_ir
from bioprocess_runtime.serialization import canonical_json
from tests.test_deconstructor import (
    QWEN_CONFIG,
    _manifest,
    _parameters,
)

ROOT = Path(__file__).resolve().parent.parent
CERT_PATH = ROOT / "results" / "gemma3_270m_ir_primitive_qualification.json"
SOURCE_FILES = (
    "gemma_independent.py",
    "gemma_first_layer.py",
    "gemma_ir_primitives.py",
)

QUALIFICATION_FLAGS = (
    "all_reached_primitive_semantics_qualified",
    "independent_primitive_execution_qualified",
    "bit_exact_numerical_execution_qualified",
    "deployed_backend_correspondence_established",
    "global_exactness_activation_allowed",
)


def _blocker_codes(report):
    return {blocker["code"] for blocker in report["blockers"]}


def _program_for(manifest=None):
    return compile_gemma_ir(_manifest() if manifest is None else manifest)


class CoverageReportTests(unittest.TestCase):

    def setUp(self):
        self.program = _program_for()

    def test_selected_token_coverage_inventory(self):
        program = self.program
        before = copy.deepcopy(program)
        coverage = independent_execution_coverage(program)
        self.assertEqual(coverage["status"], "blocked")
        self.assertEqual(coverage["target"], "selected_token_id")
        self.assertEqual(coverage["program_sha256"],
                         program["program_sha256"])
        reached = {}
        for instruction in program["instructions"]:
            reached.setdefault(instruction["opcode"],
                               []).append(instruction["id"])
        self.assertEqual(len(coverage["required_instruction_ids"]),
                         len(program["instructions"]))
        self.assertEqual(set(coverage["required_instruction_ids"]),
                         {instruction["id"]
                          for instruction in program["instructions"]})
        rows = {row["opcode"]: row for row in coverage["opcodes"]}
        self.assertEqual(set(rows), set(reached))
        for opcode, row in rows.items():
            self.assertEqual(row["instruction_ids"], reached[opcode])
            self.assertEqual(row["instruction_count"],
                             len(reached[opcode]))
            self.assertFalse(row["target_domain_applicability_established"])
            self.assertFalse(row["primitive_semantics_qualified"])
            self.assertFalse(
                row["historical_bounded_index_conformance_available"])
        self.assertEqual(sum(row["instruction_count"]
                             for row in rows.values()),
                         len(program["instructions"]))
        self.assertEqual(coverage["unresolved_qualification_opcodes"],
                         sorted(reached))
        self.assertEqual(coverage["missing_independent_opcodes"],
                         ["LINEAR_BIAS", "RMS_NORM_PLAIN", "SILU"])
        for opcode in coverage["missing_independent_opcodes"]:
            self.assertEqual(rows[opcode]["kind"], "floating_point")
            self.assertFalse(rows[opcode]["implementation_declared"])
        self.assertEqual(rows["EMBEDDING"]["kind"],
                         "index_or_data_movement")
        self.assertFalse(coverage["engine_program_binding_matches"])
        self.assertEqual(
            coverage["engine_program_sha256"],
            "a32274520915ed7dcbf48634499c9e434270b59116ea6c19fdee8ca8637e4712")
        self.assertEqual(
            set(coverage["source_sha256"]), set(SOURCE_FILES))
        for name in SOURCE_FILES:
            expected = hashlib.sha256(
                (ROOT / "bioprocess_runtime" / name)
                .read_bytes()).hexdigest()
            self.assertEqual(coverage["source_sha256"][name], expected)
        self.assertEqual(
            _blocker_codes(coverage),
            {"engine_program_binding_mismatch",
             "missing_independent_implementations",
             "execution_inputs_not_verified",
             "primitive_qualification_unresolved"})
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])
        self.assertEqual(coverage["bounded_index_certificate"]["status"],
                         "not_supplied")
        self.assertEqual(program, before)

    def test_target_cones(self):
        coverage = independent_execution_coverage(
            self.program, target="hidden.0")
        self.assertEqual(coverage["status"], "blocked")
        self.assertEqual(coverage["required_instruction_ids"], ["i0001"])
        self.assertEqual(
            [row["opcode"] for row in coverage["opcodes"]], ["EMBEDDING"])
        self.assertEqual(coverage["missing_independent_opcodes"], [])
        row = coverage["opcodes"][0]
        self.assertTrue(row["implementation_declared"])
        self.assertFalse(row["primitive_semantics_qualified"])
        self.assertFalse(row["target_domain_applicability_established"])
        codes = _blocker_codes(coverage)
        self.assertEqual(
            codes, {"engine_program_binding_mismatch",
                    "execution_inputs_not_verified",
                    "primitive_qualification_unresolved"})
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

        producers = {}
        for instruction in self.program["instructions"]:
            for output in instruction["outputs"]:
                producers[output] = instruction["id"]
        coverage = independent_execution_coverage(
            self.program, target="logits.last")
        reached = set(coverage["required_instruction_ids"])
        self.assertEqual(
            reached, {instruction["id"]
                      for instruction in self.program["instructions"]}
            - {producers["selected_token_id"]})
        self.assertNotIn("ARGMAX",
                         {row["opcode"] for row in coverage["opcodes"]})
        coverage = independent_execution_coverage(
            self.program, target="hidden.last")
        reached = set(coverage["required_instruction_ids"])
        self.assertEqual(
            reached, {instruction["id"]
                      for instruction in self.program["instructions"]}
            - {producers["selected_token_id"], producers["logits.last"]})
        self.assertIn(producers["hidden.last"], reached)

    def test_invalid_targets_and_programs_rejected(self):
        for target in ("not_a_tensor", "input_ids", 42, None):
            coverage = independent_execution_coverage(
                self.program, target=target)
            self.assertEqual(coverage["status"], "rejected")
            self.assertIn("invalid_target", _blocker_codes(coverage))
            for flag in QUALIFICATION_FLAGS:
                self.assertFalse(coverage[flag])
        for program in ({}, None, [], "text"):
            coverage = independent_execution_coverage(program)
            self.assertEqual(coverage["status"], "rejected")
            self.assertIn("invalid_program", _blocker_codes(coverage))
        mutated = copy.deepcopy(self.program)
        mutated["instructions"][0]["opcode"] = "NOT_AN_OPCODE"
        mutated["program_sha256"] = hashlib.sha256(
            canonical_json({key: value for key, value in mutated.items()
                            if key != "program_sha256"})
            .encode("utf-8")).hexdigest()
        coverage = independent_execution_coverage(mutated)
        self.assertEqual(coverage["status"], "rejected")
        self.assertIn("invalid_program", _blocker_codes(coverage))
        truncated = copy.deepcopy(self.program)
        truncated["instructions"] = truncated["instructions"][:-1]
        truncated["program_sha256"] = hashlib.sha256(
            canonical_json({key: value for key, value in truncated.items()
                            if key != "program_sha256"})
            .encode("utf-8")).hexdigest()
        coverage = independent_execution_coverage(truncated)
        self.assertEqual(coverage["status"], "rejected")
        self.assertIn("invalid_program", _blocker_codes(coverage))

    def test_coverage_verifier(self):
        coverage = independent_execution_coverage(self.program)
        self.assertEqual(
            verify_independent_execution_coverage(self.program, coverage),
            {"valid": True,
             "global_exactness_activation_allowed": False})
        self.assertEqual(coverage["status"], "blocked")

        mutated_program = copy.deepcopy(self.program)
        mutated_program["configuration"]["hidden_size"] = 16
        self.assertFalse(verify_independent_execution_coverage(
            mutated_program, coverage)["valid"])

        flipped = copy.deepcopy(coverage)
        flipped["all_reached_primitive_semantics_qualified"] = True
        flipped.pop("coverage_sha256")
        flipped["coverage_sha256"] = hashlib.sha256(
            canonical_json(flipped).encode("utf-8")).hexdigest()
        self.assertFalse(verify_independent_execution_coverage(
            self.program, flipped)["valid"])

        missing = copy.deepcopy(coverage)
        del missing["status"]
        self.assertFalse(verify_independent_execution_coverage(
            self.program, missing)["valid"])
        for report in (None, [], "text"):
            self.assertEqual(
                verify_independent_execution_coverage(
                    self.program, report)["valid"],
                False)

    def test_source_declaration_failures_reject(self):
        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=OSError("gone")):
            coverage = independent_execution_coverage(self.program)
        self.assertEqual(coverage["status"], "rejected")
        self.assertIn("unavailable_engine_declarations",
                      _blocker_codes(coverage))

        real = deconstructor._source_declaration

        def bad_supported(filename, name):
            if name == "SUPPORTED":
                return ["ARANGE"], "0" * 64
            return real(filename, name)

        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=bad_supported):
            coverage = independent_execution_coverage(self.program)
        self.assertEqual(coverage["status"], "rejected")
        self.assertIn("unavailable_engine_declarations",
                      _blocker_codes(coverage))

        def bad_binding(filename, name):
            if name == "PROGRAM_SHA256":
                return "not-a-hash", "0" * 64
            return real(filename, name)

        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=bad_binding):
            coverage = independent_execution_coverage(self.program)
        self.assertEqual(coverage["status"], "rejected")
        self.assertIn("unavailable_engine_declarations",
                      _blocker_codes(coverage))

    def test_source_declarations_are_not_executed(self):
        marker = Path(tempfile.gettempdir()) / "coverage_side_effect_marker"
        hostile = (b"SUPPORTED = __import__('os').system('touch "
                   + str(marker).encode() + b"')\n")
        original = Path.read_bytes

        def read_bytes(path):
            if path.name == "gemma_independent.py":
                return hostile
            return original(path)

        with mock.patch.object(Path, "read_bytes",
                               autospec=True,
                               side_effect=read_bytes):
            coverage = independent_execution_coverage(self.program)
        self.assertEqual(coverage["status"], "rejected")
        self.assertIn("unavailable_engine_declarations",
                      _blocker_codes(coverage))
        self.assertFalse(marker.exists())

    def test_invalid_index_certificates_rejected(self):
        for certificate in ({}, [], "x"):
            coverage = independent_execution_coverage(
                self.program, primitive_certificate=certificate)
            self.assertEqual(coverage["status"], "blocked")
            self.assertEqual(
                coverage["bounded_index_certificate"]["status"], "invalid")
            self.assertIn("invalid_index_certificate",
                          _blocker_codes(coverage))
            self.assertFalse(
                coverage["bounded_index_certificate"]
                ["reexecution_performed"])
            for row in coverage["opcodes"]:
                self.assertFalse(
                    row["historical_bounded_index_conformance_available"])
            for flag in QUALIFICATION_FLAGS:
                self.assertFalse(coverage[flag])
        certificate = json.loads(CERT_PATH.read_text())
        tampered = copy.deepcopy(certificate)
        tampered["all_cases_exact"] = False
        coverage = independent_execution_coverage(
            self.program, primitive_certificate=tampered)
        self.assertEqual(
            coverage["bounded_index_certificate"]["status"], "invalid")
        self.assertIn("invalid_index_certificate",
                      _blocker_codes(coverage))

    def test_committed_certificate_classification_matches_verifier(self):
        from bioprocess_runtime.gemma_ir_primitives import (
            verify_primitive_qualification_certificate,
        )
        certificate = json.loads(CERT_PATH.read_text())
        verdict = verify_primitive_qualification_certificate(
            certificate, reexecute=False)
        coverage = independent_execution_coverage(
            self.program, primitive_certificate=certificate)
        bound = coverage["bounded_index_certificate"]
        self.assertEqual(
            bound["status"],
            "valid_historical_bounded_conformance"
            if verdict.get("valid") else "invalid")
        self.assertEqual(bound["verification"], verdict)
        self.assertFalse(bound["reexecution_performed"])
        self.assertFalse(bound["target_domain_applicability_established"])
        codes = _blocker_codes(coverage)
        if verdict.get("valid"):
            tested = set(certificate["independently_tested_opcodes"])
            self.assertEqual(
                {row["opcode"] for row in coverage["opcodes"]
                 if row["historical_bounded_index_conformance_available"]},
                tested & set(coverage["unresolved_qualification_opcodes"]))
            self.assertNotIn("invalid_index_certificate", codes)
        else:
            self.assertIn("invalid_index_certificate", codes)
        self.assertEqual(coverage["status"], "blocked")
        for row in coverage["opcodes"]:
            self.assertFalse(row["primitive_semantics_qualified"])
            self.assertFalse(row["target_domain_applicability_established"])
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

    def test_valid_certificate_marks_only_tested_opcodes(self):
        certificate = {"certificate_sha256": "0" * 64,
                       "independently_tested_opcodes": ["EMBEDDING"]}
        with mock.patch(
                "bioprocess_runtime.gemma_ir_primitives"
                ".verify_primitive_qualification_certificate",
                return_value={"valid": True,
                              "reexecution_performed": False}) as verifier:
            coverage = independent_execution_coverage(
                self.program, primitive_certificate=certificate)
        verifier.assert_called_once_with(certificate, reexecute=False)
        bound = coverage["bounded_index_certificate"]
        self.assertEqual(bound["status"],
                         "valid_historical_bounded_conformance")
        self.assertEqual(bound["certificate_sha256"], "0" * 64)
        self.assertFalse(bound["reexecution_performed"])
        self.assertFalse(bound["target_domain_applicability_established"])
        historical = {row["opcode"] for row in coverage["opcodes"]
                      if row["historical_bounded_index_conformance_available"]}
        self.assertEqual(historical, {"EMBEDDING"})
        for row in coverage["opcodes"]:
            self.assertFalse(row["primitive_semantics_qualified"])
            self.assertFalse(row["target_domain_applicability_established"])
        self.assertEqual(coverage["status"], "blocked")
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

    def test_engine_binding_match_does_not_authorize(self):
        real = deconstructor._source_declaration

        def matching(filename, name):
            value, digest = real(filename, name)
            if filename == "gemma_first_layer.py":
                return self.program["program_sha256"], digest
            return value, digest

        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=matching):
            coverage = independent_execution_coverage(self.program)
        self.assertTrue(coverage["engine_program_binding_matches"])
        self.assertEqual(coverage["engine_program_sha256"],
                         self.program["program_sha256"])
        codes = _blocker_codes(coverage)
        self.assertNotIn("engine_program_binding_mismatch", codes)
        self.assertEqual(
            codes, {"missing_independent_implementations",
                    "execution_inputs_not_verified",
                    "primitive_qualification_unresolved"})
        self.assertEqual(coverage["status"], "blocked")
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

    def test_standalone_candidate_inventory(self):
        coverage = independent_execution_coverage(_program_for(
            _manifest(config={**QWEN_CONFIG,
                              "final_logit_softcapping": 30})))
        candidates = coverage["standalone_arithmetic_candidates"]
        self.assertEqual(len(candidates), 11)
        expected = (
            ("standard_decoder_primitives.py",
             "standard-decoder-linear-bias-sequential-f32-v1",
             ["LINEAR_BIAS"]),
            ("standard_decoder_norm.py",
             "standard-decoder-rms-norm-plain-sequential-f32-v1",
             ["RMS_NORM_PLAIN"]),
            ("standard_decoder_silu.py",
             "standard-decoder-silu-bounded-sigmoid-f32-v1",
             ["SILU"]),
            ("standard_decoder_rotary.py",
             "standard-decoder-bounded-rotary-v1",
             ["ROTARY_APPLY_PAIR", "ROTARY_TABLE"]),
            ("standard_decoder_attention.py",
             "standard-decoder-attention-matmul-sequential-f32-v1",
             ["MATMUL_AV", "MATMUL_QK"]),
            ("standard_decoder_softmax.py",
             "standard-decoder-score-softmax-sequential-f32-v1",
             ["SOFTMAX"]),
            ("standard_decoder_linear.py",
             "standard-decoder-linear-sequential-f32-v1",
             ["LINEAR"]),
            ("standard_decoder_residual.py",
             "standard-decoder-residual-add-bf16-rne-v1",
             ["ADD"]),
            ("standard_decoder_product.py",
             "standard-decoder-gated-product-bf16-rne-v1",
             ["MUL"]),
            ("standard_decoder_selection.py",
             "standard-decoder-finite-bf16-lowest-index-argmax-v1",
             ["ARGMAX"]),
            ("standard_decoder_softcap.py",
             "standard-decoder-softcap-bf16-intermediates-bounded-"
             "tanh-v1",
             ["SOFTCAP"]),
        )
        for (filename, profile_id, opcodes), candidate in zip(
                expected, candidates):
            self.assertEqual(candidate["source_file"], filename)
            self.assertEqual(candidate["profile_id"], profile_id)
            self.assertEqual(candidate["opcodes"], opcodes)
            self.assertEqual(
                candidate["source_sha256"],
                hashlib.sha256((ROOT / "bioprocess_runtime" / filename)
                               .read_bytes()).hexdigest())
            self.assertFalse(candidate["primitive_semantics_qualified"])
        rows = {row["opcode"]: row for row in coverage["opcodes"]}
        profile_by_opcode = {opcode: profile_id
                             for _, profile_id, opcodes in expected
                             for opcode in opcodes}
        for opcode in ("LINEAR_BIAS", "RMS_NORM_PLAIN", "SILU",
                       "ROTARY_TABLE", "ROTARY_APPLY_PAIR",
                       "MATMUL_QK", "MATMUL_AV", "SOFTMAX", "LINEAR",
                       "ADD", "MUL", "ARGMAX", "SOFTCAP"):
            self.assertEqual(
                rows[opcode]["standalone_candidate_profile_ids"],
                [profile_by_opcode[opcode]])
            self.assertFalse(rows[opcode]["primitive_semantics_qualified"])
        for opcode in ("LINEAR_BIAS", "RMS_NORM_PLAIN", "SILU",
                       "SOFTCAP"):
            self.assertFalse(rows[opcode]["implementation_declared"])
        for opcode, row in rows.items():
            if opcode not in profile_by_opcode:
                self.assertEqual(row["standalone_candidate_profile_ids"], [])
        self.assertEqual(coverage["missing_independent_opcodes"],
                         ["LINEAR_BIAS", "RMS_NORM_PLAIN", "SILU",
                          "SOFTCAP"])
        self.assertEqual(coverage["status"], "blocked")
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

    def test_embedding_cone_keeps_candidate_inventory_scoped(self):
        coverage = independent_execution_coverage(
            self.program, target="hidden.0")
        self.assertEqual(
            [row["opcode"] for row in coverage["opcodes"]], ["EMBEDDING"])
        for row in coverage["opcodes"]:
            self.assertEqual(row["standalone_candidate_profile_ids"], [])
        candidates = coverage["standalone_arithmetic_candidates"]
        self.assertEqual(len(candidates), 11)
        self.assertEqual(
            {candidate["profile_id"] for candidate in candidates},
            {"standard-decoder-linear-bias-sequential-f32-v1",
             "standard-decoder-rms-norm-plain-sequential-f32-v1",
             "standard-decoder-silu-bounded-sigmoid-f32-v1",
             "standard-decoder-bounded-rotary-v1",
             "standard-decoder-attention-matmul-sequential-f32-v1",
             "standard-decoder-score-softmax-sequential-f32-v1",
             "standard-decoder-linear-sequential-f32-v1",
             "standard-decoder-residual-add-bf16-rne-v1",
             "standard-decoder-gated-product-bf16-rne-v1",
             "standard-decoder-finite-bf16-lowest-index-argmax-v1",
             "standard-decoder-softcap-bf16-intermediates-bounded-"
             "tanh-v1"})
        self.assertEqual(coverage["status"], "blocked")
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

    def test_unavailable_candidate_declarations(self):
        real = deconstructor._source_declaration

        def absent(filename, name):
            if name in ("CANDIDATE_OPCODES", "PROFILE_ID"):
                raise OSError("declaration absent")
            return real(filename, name)

        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=absent):
            coverage = independent_execution_coverage(self.program)
        self.assertEqual(coverage["status"], "blocked")
        self.assertIn("unavailable_candidate_declarations",
                      _blocker_codes(coverage))
        self.assertEqual(coverage["standalone_arithmetic_candidates"], [])
        for row in coverage["opcodes"]:
            self.assertEqual(row["standalone_candidate_profile_ids"], [])
        self.assertNotIn("unavailable_engine_declarations",
                         _blocker_codes(coverage))
        self.assertEqual(
            set(coverage["source_sha256"]),
            {"gemma_independent.py", "gemma_first_layer.py",
             "gemma_ir_primitives.py"})

        def malformed(filename, name):
            if name == "CANDIDATE_OPCODES":
                return ["LINEAR_BIAS"], "0" * 64
            return real(filename, name)

        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=malformed):
            coverage = independent_execution_coverage(self.program)
        self.assertIn("unavailable_candidate_declarations",
                      _blocker_codes(coverage))
        self.assertEqual(coverage["standalone_arithmetic_candidates"], [])

        def drifted(filename, name):
            value, digest = real(filename, name)
            if name == "PROFILE_ID":
                return value, "1" * 64
            return value, digest

        with mock.patch.object(deconstructor, "_source_declaration",
                               side_effect=drifted):
            coverage = independent_execution_coverage(self.program)
        self.assertIn("unavailable_candidate_declarations",
                      _blocker_codes(coverage))
        self.assertEqual(coverage["standalone_arithmetic_candidates"], [])
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(coverage[flag])

    def test_failed_declaration_excludes_only_that_file(self):
        real = deconstructor._source_declaration
        declarations = [
            ("standard_decoder_primitives.py",
             "standard-decoder-linear-bias-sequential-f32-v1",
             ["LINEAR_BIAS"]),
            ("standard_decoder_norm.py",
             "standard-decoder-rms-norm-plain-sequential-f32-v1",
             ["RMS_NORM_PLAIN"]),
            ("standard_decoder_silu.py",
             "standard-decoder-silu-bounded-sigmoid-f32-v1",
             ["SILU"]),
            ("standard_decoder_rotary.py",
             "standard-decoder-bounded-rotary-v1",
             ["ROTARY_APPLY_PAIR", "ROTARY_TABLE"]),
            ("standard_decoder_attention.py",
             "standard-decoder-attention-matmul-sequential-f32-v1",
             ["MATMUL_AV", "MATMUL_QK"]),
            ("standard_decoder_softmax.py",
             "standard-decoder-score-softmax-sequential-f32-v1",
             ["SOFTMAX"]),
            ("standard_decoder_linear.py",
             "standard-decoder-linear-sequential-f32-v1",
             ["LINEAR"]),
            ("standard_decoder_residual.py",
             "standard-decoder-residual-add-bf16-rne-v1",
             ["ADD"]),
            ("standard_decoder_product.py",
             "standard-decoder-gated-product-bf16-rne-v1",
             ["MUL"]),
            ("standard_decoder_selection.py",
             "standard-decoder-finite-bf16-lowest-index-argmax-v1",
             ["ARGMAX"]),
            ("standard_decoder_softcap.py",
             "standard-decoder-softcap-bf16-intermediates-bounded-"
             "tanh-v1",
             ["SOFTCAP"]),
        ]
        for failed, _, failed_opcodes in declarations:
            kept = [(filename, profile_id, opcodes)
                    for filename, profile_id, opcodes in declarations
                    if filename != failed]

            def flaky(filename, name, failed=failed):
                if filename == failed and name in (
                        "CANDIDATE_OPCODES", "PROFILE_ID"):
                    raise OSError("declaration absent")
                return real(filename, name)

            with mock.patch.object(deconstructor, "_source_declaration",
                                   side_effect=flaky):
                coverage = independent_execution_coverage(_program_for(
                    _manifest(config={**QWEN_CONFIG,
                                      "final_logit_softcapping": 30})))
            self.assertEqual(coverage["status"], "blocked")
            self.assertIn("unavailable_candidate_declarations",
                          _blocker_codes(coverage))
            details = " ".join(
                blocker["detail"] for blocker in coverage["blockers"]
                if blocker["code"] == "unavailable_candidate_declarations")
            self.assertIn(failed, details)
            candidates = coverage["standalone_arithmetic_candidates"]
            self.assertEqual(
                [candidate["profile_id"] for candidate in candidates],
                [profile_id for _, profile_id, _ in kept])
            self.assertEqual(
                [candidate["source_file"] for candidate in candidates],
                [filename for filename, _, _ in kept])
            rows = {row["opcode"]: row for row in coverage["opcodes"]}
            expected = {opcode: [profile_id]
                        for _, profile_id, opcodes in kept
                        for opcode in opcodes}
            for opcode, row in rows.items():
                self.assertEqual(row["standalone_candidate_profile_ids"],
                                 expected.get(opcode, []))
            for opcode in failed_opcodes:
                self.assertEqual(
                    rows[opcode]["standalone_candidate_profile_ids"], [])
            for row in rows.values():
                self.assertFalse(row["primitive_semantics_qualified"])
                self.assertFalse(
                    row["target_domain_applicability_established"])
            for flag in QUALIFICATION_FLAGS:
                self.assertFalse(coverage[flag])

    def test_verifier_detects_candidate_tampering(self):
        coverage = independent_execution_coverage(self.program)
        self.assertTrue(verify_independent_execution_coverage(
            self.program, coverage)["valid"])

        def rehashed(report):
            report.pop("coverage_sha256")
            report["coverage_sha256"] = hashlib.sha256(
                canonical_json(report).encode("utf-8")).hexdigest()
            return report

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][0][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][1][
            "profile_id"] = "standard-decoder-rms-norm-plain-sequential-f32-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][1][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][2][
            "profile_id"] = "standard-decoder-silu-bounded-sigmoid-f32-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][2][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][3][
            "profile_id"] = "standard-decoder-bounded-rotary-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][3][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][4][
            "profile_id"] = "standard-decoder-attention-matmul-sequential-f32-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][4][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][5][
            "profile_id"] = "standard-decoder-score-softmax-sequential-f32-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][5][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][6][
            "profile_id"] = "standard-decoder-linear-sequential-f32-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][6][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][7][
            "profile_id"] = "standard-decoder-residual-add-bf16-rne-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][7][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][8][
            "profile_id"] = "standard-decoder-gated-product-bf16-rne-v2"
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][8][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][9][
            "profile_id"] = (
                "standard-decoder-finite-bf16-lowest-index-argmax-v2")
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][9][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][10][
            "profile_id"] = (
                "standard-decoder-softcap-bf16-intermediates-"
                "bounded-tanh-v2")
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        tampered["standalone_arithmetic_candidates"][10][
            "source_sha256"] = "1" * 64
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

        tampered = copy.deepcopy(coverage)
        for row in tampered["opcodes"]:
            if row["opcode"] == "EMBEDDING":
                row["standalone_candidate_profile_ids"] = [
                    "standard-decoder-linear-bias-sequential-f32-v1"]
        self.assertFalse(verify_independent_execution_coverage(
            self.program, rehashed(tampered))["valid"])

    def test_manifest_report_embeds_coverage(self):
        manifest = _manifest()
        result = deconstruct_manifest(manifest)
        self.assertEqual(result["report"]["status"], "compiled")
        self.assertEqual(
            result["report"]["independent_execution_coverage"],
            independent_execution_coverage(result["program"]))
        self.assertEqual(result["program"], compile_gemma_ir(manifest))
        rejected = deconstruct_manifest(
            _manifest(config=dict(QWEN_CONFIG, model_type="phi3"),
                      model_class="Phi3ForCausalLM"))
        self.assertIsNone(
            rejected["report"]["independent_execution_coverage"])


class CoverageCliTests(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.program = _program_for()
        self.program_path = self.tmp / "program.json"
        self.program_path.write_text(json.dumps(self.program),
                                     encoding="utf-8")
        self.manifest_path = self.tmp / "manifest.json"
        self.manifest_path.write_text(json.dumps(_manifest()),
                                      encoding="utf-8")

    def _run(self, argv):
        stream = io.StringIO()
        with redirect_stdout(stream):
            code = main(argv)
        return code, stream.getvalue()

    def test_coverage_report_roundtrip(self):
        report_path = self.tmp / "coverage.json"
        code, out = self._run([
            "--coverage", str(self.program_path),
            "--report", str(report_path)])
        self.assertEqual(code, 0)
        expected = independent_execution_coverage(self.program)
        self.assertEqual(expected["status"], "blocked")
        self.assertEqual(json.loads(report_path.read_text()), expected)
        self.assertEqual(json.loads(out), expected)
        for flag in QUALIFICATION_FLAGS:
            self.assertFalse(expected[flag])

    def test_coverage_target(self):
        code, out = self._run([
            "--coverage", str(self.program_path),
            "--target", "hidden.0"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["target"], "hidden.0")
        self.assertEqual(report["required_instruction_ids"], ["i0001"])
        self.assertEqual(report["status"], "blocked")

    def test_invalid_program_exits_one(self):
        bad_path = self.tmp / "bad.json"
        bad_path.write_text("{}", encoding="utf-8")
        report_path = self.tmp / "coverage.json"
        code, out = self._run([
            "--coverage", str(bad_path),
            "--report", str(report_path)])
        self.assertEqual(code, 1)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["status"], "rejected")
        self.assertIn("invalid_program", _blocker_codes(report))
        self.assertEqual(json.loads(out), report)

    def test_option_combinations_rejected(self):
        cases = [
            ["--manifest", str(self.manifest_path),
             "--coverage", str(self.program_path)],
            ["--catalog", "--coverage", str(self.program_path)],
            ["--coverage", str(self.program_path),
             "--program", str(self.tmp / "out.json")],
            ["--manifest", str(self.manifest_path),
             "--target", "hidden.0"],
            ["--manifest", str(self.manifest_path),
             "--primitive-certificate", str(CERT_PATH)],
            ["--target", "hidden.0"],
        ]
        for argv in cases:
            with self.assertRaises(SystemExit) as raised:
                self._run(argv)
            self.assertEqual(raised.exception.code, 2, argv)

    def test_output_paths_must_be_new_and_distinct(self):
        report_path = self.tmp / "coverage.json"
        report_path.write_text("KEEP", encoding="utf-8")
        with self.assertRaises(SystemExit) as raised:
            self._run(["--coverage", str(self.program_path),
                       "--report", str(report_path)])
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(report_path.read_text(), "KEEP")
        with self.assertRaises(SystemExit) as raised:
            self._run(["--coverage", str(self.program_path),
                       "--report", str(self.program_path)])
        self.assertEqual(raised.exception.code, 2)
        with self.assertRaises(SystemExit) as raised:
            self._run(["--coverage", str(self.program_path),
                       "--primitive-certificate", str(CERT_PATH),
                       "--report", str(CERT_PATH)])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
