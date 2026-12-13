# --- tests/assistant/test_answer_quality_retrieval.py ---
"""Contract tests for experiments.answer_quality.retrieval.

They run without a catalogue: selection, legacy audit, gate and CLI semantics
are exercised with synthesised cases, and the report writer is checked against
a temporary directory.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from itertools import count
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from app.evaluation.evidence import passage_rank
from experiments.answer_quality import retrieval as module


def _case(case_id: str, *, locale: str = "ru", evidence: list[list[str]] | None = None) -> dict[str, Any]:
    return {
        "id": case_id,
        "locale": locale,
        "question": f"вопрос {case_id}",
        "requested_mode": "auto",
        "evidence": evidence if evidence is not None else [["article:a#s1"]],
    }


def _row(record_id: str, section: str = "s1", text: str = "текст") -> dict[str, Any]:
    return {
        "id": f"{record_id}#{section}",
        "record_id": record_id,
        "section_id": section,
        "chunk_id": None,
        "url": f"/{record_id}",
        "text": text,
    }


class LegacyAuditTest(unittest.TestCase):
    def test_missing_selector_fails_case(self) -> None:
        case = _case("c1", evidence=[["article:a#s1"]])
        self.assertFalse(module.legacy_pass(case, [_row("article:b")]))

    def test_incomplete_source_group_fails_case(self) -> None:
        case = _case("c2", evidence=[["article:a#s1", "article:b#s2"]])
        # One alternative is satisfied, the group is closed.
        self.assertTrue(module.legacy_pass(case, [_row("article:b", "s2")]))
        # Neither alternative is present.
        self.assertFalse(module.legacy_pass(case, [_row("article:c")]))

    def test_duplicate_groups_collapse(self) -> None:
        case = _case("c3", evidence=[["article:a#s1"], ["article:a#s1"]])
        missing = module.legacy_missing(case, [])
        self.assertEqual(len(module.source_groups(case)), 1)
        self.assertEqual(missing["sources"], [["article:a#s1"]])

    def test_rubric_uses_first_rank(self) -> None:
        case = {
            "id": "v1",
            "locale": "ru",
            "question": "q",
            "rubric": {
                "category": "definition",
                "facts": [{"id": "f1", "sources": [{"source": "article:a#s1"}]}],
            },
        }
        self.assertTrue(module.legacy_pass(case, [_row("article:a")]))
        self.assertFalse(module.legacy_pass(case, [_row("article:b")]))
        self.assertEqual(module.legacy_missing(case, [_row("article:a")]), {"ranks": {"f1": 1}})

    def test_case_without_evidence_is_not_a_pass(self) -> None:
        case = {"id": "empty", "locale": "ru", "question": "q"}
        self.assertFalse(module.legacy_pass(case, [_row("article:a")]))


class IdentityTest(unittest.TestCase):
    def test_oae_and_auto_share_the_question_field(self) -> None:
        case = _case("oae-01-en", locale="en", evidence=[["article:a#s1"]])
        oae = module.Case("oae-01-en", "oae", case)
        auto = module.Case("oae-01-en", "auto", {**case, "requested_mode": "auto"})
        self.assertEqual(oae.question, auto.question)
        self.assertNotEqual(module.case_hash(oae), module.case_hash(auto))

    def test_rewritten_question_changes_the_hash(self) -> None:
        original = module.Case("q1", "v1", _case("q1"))
        rewritten = module.Case("q1", "v1", {**_case("q1"), "question": "другой вопрос"})
        self.assertNotEqual(module.case_hash(original), module.case_hash(rewritten))

    def test_mode_context_and_groups_are_hashed(self) -> None:
        base = _case("q1", evidence=[["article:a#s1"]])
        reference = module.case_hash(module.Case("q1", "full", base))
        self.assertNotEqual(
            reference, module.case_hash(module.Case("q1", "full", {**base, "requested_mode": "article"}))
        )
        self.assertNotEqual(
            reference, module.case_hash(module.Case("q1", "full", {**base, "context_record_id": "term:1"}))
        )
        self.assertNotEqual(
            reference, module.case_hash(module.Case("q1", "full", {**base, "evidence": [["article:b#s1"]]}))
        )

    def test_hash_is_stable_across_rebuilds(self) -> None:
        self.assertEqual(
            module.case_hash(module.Case("q1", "full", _case("q1"))),
            module.case_hash(module.Case("q1", "full", _case("q1"))),
        )

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaises(module.CaptureError):
            module._assert_identity([module.Case("x", "dense", _case("x"))], 1, "oae")

    def test_duplicate_kind_and_id_is_rejected(self) -> None:
        cases = [module.Case("x", "oae", _case("x")), module.Case("x", "oae", _case("x"))]
        with self.assertRaises(module.CaptureError):
            module._assert_identity(cases, 48, "oae")

    def test_same_id_in_two_suites_is_allowed(self) -> None:
        cases = [module.Case("x", "oae", _case("x")), module.Case("x", "auto", _case("x"))]
        # The collection key is (kind, id): two suites may share an ID, so both
        # rows survive the key check. The size check is a separate concern and
        # deliberately left unsatisfied here.
        keys = [(case.kind, case.id) for case in cases]
        self.assertEqual(len(keys), len(set(keys)))
        with self.assertRaises(module.CaptureError) as caught:
            module._assert_identity(cases, 48, "auto")
        self.assertIn("expected 48 cases, got 2", str(caught.exception))

    def test_same_id_in_one_suite_is_rejected(self) -> None:
        cases = [module.Case("x", "auto", _case("x")), module.Case("x", "auto", _case("x"))]
        with self.assertRaises(module.CaptureError) as caught:
            module._assert_identity(cases, 2, "auto")
        self.assertIn("duplicate case keys", str(caught.exception))

    def test_wrong_denominator_rejected(self) -> None:
        with self.assertRaises(module.CaptureError):
            module._assert_identity([module.Case("x", "oae", _case("x"))], 47, "oae")

    def test_total_must_be_the_gate_sum(self) -> None:
        # The gate fixes one total per suite; v1 sub-categories are views over the
        # same 79 rows, never extra rows. Summing twice would give 323.
        suites = {"oae", "auto", "full", "scoped", "v1", "template_a", "template_b"}
        self.assertTrue(suites <= set(module.GATE))
        self.assertEqual(sum(module.GATE[name] for name in sorted(suites)), 48 + 48 + 34 + 4 + 79 + 40 + 40)
        self.assertEqual(sum(module.GATE.values()), 48 + 48 + 34 + 4 + 79 + 40 + 40 + 14 + 16)

    def test_unknown_row_kind_is_rejected(self) -> None:
        with self.assertRaises(module.CaptureError):
            module.assert_unique_rows([{"kind": "dense", "id": "x"}])

    def test_duplicate_rows_are_rejected(self) -> None:
        with self.assertRaises(module.CaptureError):
            module.assert_unique_rows([{"kind": "oae", "id": "x"}, {"kind": "oae", "id": "x"}])

    def test_incomplete_template_variant_is_rejected(self) -> None:
        rows = [
            {"kind": "template_a", "id": "a", "pair": "p1"},
            {"kind": "template_a", "id": "b", "pair": "p2"},
        ]
        with self.assertRaises(module.CaptureError):
            module.assert_variants(rows)

    def test_complete_pair_of_variants_is_accepted(self) -> None:
        rows = [
            {"kind": "template_a", "id": "a", "pair": "p1"},
            {"kind": "template_b", "id": "b", "pair": "p1"},
        ]
        module.assert_variants(rows)

    def test_compare_identity_reports_each_difference(self) -> None:
        before = {"identity": {"rows": {"oae:x": "1", "full:y": "2"}}}
        after = {"identity": {"rows": {"oae:x": "9", "v1:z": "3"}}}
        self.assertEqual(
            module.compare_identity(before, after),
            {"missing": ["full:y"], "added": ["v1:z"], "changed": ["oae:x"]},
        )

    def test_compare_identity_is_empty_for_identical_rows(self) -> None:
        report = {"identity": {"rows": {"oae:x": "1"}}}
        self.assertEqual(module.compare_identity(report, report), {"missing": [], "added": [], "changed": []})


class SelectionTest(unittest.TestCase):
    def test_question_includes_scope(self) -> None:
        case = module.Case("id", "scoped", _case("id"), ("article:a", "article:b"))
        self.assertTrue(case.question.endswith("article:a article:b"))

    def test_rubric_category_read_from_case(self) -> None:
        case = module.Case(
            "v1",
            "v1",
            {"id": "v1", "locale": "ru", "question": "q", "rubric": {"category": "cross_source"}},
            group="cross_source",
        )
        self.assertEqual(case.category, "cross_source")
        self.assertEqual(case.group, "cross_source")


class GateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sequence = count()

    def _row(self, kind: str, passed: bool, group: str | None = None) -> dict[str, Any]:
        return {
            "id": f"{kind}-{next(self.sequence)}",
            "kind": kind,
            "group": group,
            "locale": "ru",
            "passed": passed,
            "retrieval_ms": 1.0,
            "stages": {stage: {"first_rank": 1 if passed else None} for stage in module.STAGES},
        }

    def test_gate_reports_shortfall(self) -> None:
        rows = [self._row("oae", position < 42) for position in range(48)]
        rows += [self._row("full", True) for _ in range(34)]
        report = module.gate_report(rows)
        self.assertFalse(report["ok"])
        self.assertTrue(report["checks"]["oae"]["ok"])
        self.assertFalse(report["checks"]["scoped"]["ok"])
        self.assertEqual(report["totals"]["full"], 34)

    def test_gate_uses_cross_source_and_definition_categories(self) -> None:
        rows: list[dict[str, Any]] = []
        rows += [self._row("oae", True) for _ in range(48)]
        rows += [self._row("auto", True) for _ in range(48)]
        rows += [self._row("full", True) for _ in range(34)]
        rows += [self._row("scoped", True) for _ in range(4)]
        rows += [self._row("v1", True, "cross_source") for _ in range(14)]
        rows += [self._row("v1", True, "definition") for _ in range(16)]
        rows += [self._row("v1", True, "glossary") for _ in range(49)]
        rows += [self._row("template_a", True) for _ in range(40)]
        rows += [self._row("template_b", True) for _ in range(40)]
        report = module.gate_report(rows)
        self.assertTrue(report["ok"])
        self.assertEqual(report["totals"]["v1_comparison"], 14)
        self.assertEqual(report["totals"]["v1_definitions"], 16)
        summary = module.summarize_v1(rows)
        self.assertEqual(summary["comparison"], {"passed": 14, "total": 14})
        self.assertEqual(summary["definitions"], {"passed": 16, "total": 16})

    def test_percentile_interpolates_like_nearest_rank(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(module._percentile(values, 0.5), 51)
        self.assertEqual(module._percentile(values, 0.95), 95)
        self.assertIsNone(module._percentile([], 0.5))


class FingerprintTest(unittest.TestCase):
    def test_artifact_or_corpus_drift_prevents_capture(self) -> None:
        snapshot = {"manifest_corpus_sha256": "a", "corpus_sha256": "a"}
        module._validate_snapshot(snapshot)
        for invalid in (
            {"index_files_absent": ["vector-map.json"]},
            {"index_files_mismatched": ["index.faiss"]},
            {"corpus_sha256": "b"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(module.CaptureError):
                module._validate_snapshot(snapshot | invalid)

    def test_pycache_is_not_hashed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.py").write_bytes(b"print('a')\n")
            before, _ = module._tree_sha256(root)
            cache = root / "__pycache__"
            cache.mkdir()
            (cache / "a.cpython-312.pyc").write_bytes(b"junk")
            after, count = module._tree_sha256(root)
            self.assertEqual(before, after)
            self.assertEqual(count, 1)

    def test_drift_is_reported(self) -> None:
        before = {"app_sources_sha256": "x", "index_catalog_sha256": "y"}
        after = {"app_sources_sha256": "z", "index_catalog_sha256": "y"}
        self.assertEqual(len(module.compare_fingerprints(before, after)), 1)
        self.assertEqual(module.compare_fingerprints(before, dict(before)), [])

    def test_index_files_are_hashed_by_manifest_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chunks.jsonl").write_bytes(b"chunks")
            (root / "index.faiss").write_bytes(b"faiss")
            (root / "vector-map.json").write_bytes(b"map")
            (root / "index-manifest.json").write_text(
                json.dumps(
                    {
                        "chunks_sha256": "0",
                        "index_sha256": "0",
                        "vector_map_sha256": "0",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(module, "INDEX_DIR", root),
                patch.object(module.storage, "corpus_version", return_value="c"),
            ):
                snapshot = module.snapshot_fingerprints()
        self.assertEqual(sorted(snapshot["index_files"]), ["chunks.jsonl", "index.faiss", "vector-map.json"])
        # A wrong manifest value must surface, never be echoed back as the hash.
        self.assertEqual(
            sorted(snapshot["index_files_mismatched"]), ["chunks.jsonl", "index.faiss", "vector-map.json"]
        )
        self.assertNotEqual(snapshot["index_files"]["chunks.jsonl"], "0")

    def test_missing_artifact_is_not_imputed_from_the_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chunks.jsonl").write_bytes(b"chunks")
            (root / "index-manifest.json").write_text(
                json.dumps({"chunks_sha256": "deadbeef", "index_sha256": "deadbeef"}),
                encoding="utf-8",
            )
            with (
                patch.object(module, "INDEX_DIR", root),
                patch.object(module.storage, "corpus_version", return_value="c"),
            ):
                snapshot = module.snapshot_fingerprints()
        self.assertIsNone(snapshot["index_files"]["index.faiss"])
        self.assertEqual(snapshot["index_files_absent"], ["index.faiss"])

    def test_missing_manifest_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(module, "INDEX_DIR", Path(directory)):
                with self.assertRaises(module.CaptureError):
                    module.snapshot_fingerprints()


class TraceTest(unittest.TestCase):
    def test_every_call_keeps_its_order_and_rows(self) -> None:
        collector = module.Collector()
        collector.reset(module.Case("oae-01-en", "oae", _case("oae-01-en")))
        first = collector.begin("rank")
        collector.finish(first, 0.01)
        collector.rows(first, [{"record_id": "article:a", "rank": 1, "score": 0.9, "evidence_text": "a"}])
        second = collector.begin("rank")
        collector.finish(second, 0.02)
        collector.rows(second, [{"record_id": "article:b", "rank": 1, "evidence_text": "b"}])
        report = collector.report([])
        ranks = [call for call in report["calls"] if call["key"] == "rank"]
        self.assertEqual([call["order"] for call in ranks], [1, 2])
        self.assertEqual([call["items"][0]["record_id"] for call in ranks], ["article:a", "article:b"])
        self.assertEqual([call["items"][0]["position"] for call in ranks], [1, 1])

    def test_dense_cutoffs_do_not_merge_independent_article_searches(self) -> None:
        def example(*ranks: int | None) -> dict[str, Any]:
            return {"calls": [{"key": "rank", "first_rank": rank} for rank in ranks]}

        rows = [example(), example(1, 1), example(20), example(21), example(40), example(None)]
        self.assertEqual(
            module._dense_cutoffs(rows), {"single_searches": 4, "passed_at_20": 1, "passed_at_40": 3}
        )

    def test_timing_is_not_doubled_by_the_report(self) -> None:
        collector = module.Collector()
        collector.reset(module.Case("q", "full", _case("q")))
        lex = collector.begin("fts")
        collector.finish(lex, 0.5)
        report = collector.report([])
        # One call, one elapsed time: it lands in timings once and in its stage once.
        self.assertEqual(report["timings_ms"]["fts"], 500.0)
        self.assertEqual(report["stages"]["fts"]["ms"], 500.0)
        self.assertEqual(sum(call["ms"] for call in report["calls"] if call["key"] == "fts"), 500.0)

    def test_final_call_is_appended_last(self) -> None:
        passage = {"source": "article:a#s1", "quote": "текст"}
        case = module.Case("q", "full", _case("q", evidence=[["article:a#s1"]]) | {"passages": [passage]})
        collector = module.Collector()
        collector.reset(case)
        collector.begin("rank")
        rows = [_row("article:a", "s1", "текст")]
        report = collector.report(rows)
        self.assertEqual(report["calls"][-1]["key"], "final")
        self.assertEqual(report["stages"]["final"]["first_rank"], 1)
        # Same verdict as the shared evaluator the pipeline scores against.
        self.assertEqual(passage_rank(passage, rows), 1)
        self.assertIsNone(passage_rank(passage, [_row("article:a", "s2", "текст")]))

    def test_final_rank_is_none_for_a_foreign_section(self) -> None:
        case = module.Case(
            "q",
            "full",
            _case("q", evidence=[["article:a#s1"]])
            | {"passages": [{"source": "article:a#s1", "quote": "текст"}]},
        )
        collector = module.Collector()
        collector.reset(case)
        report = collector.report([_row("article:a", "s2", "текст")])
        self.assertIsNone(report["stages"]["final"]["first_rank"])


class InstallHooksTest(unittest.TestCase):
    def test_packed_rows_are_captured_before_one_timed_final_stage(self) -> None:
        collector = module.Collector()
        collector.reset(module.Case("packing", "full", _case("packing")))
        item = Mock(text="kept", url="/article", title="title", heading="section")
        item.reference.return_value = {"record_id": "article:a", "section_id": "s1", "chunk_id": "c1"}
        with patch.object(module, "COLLECTOR", collector):
            restore = module._install_hooks()
            try:
                packed = module.retrieval_module._pack_context([item])
            finally:
                restore()
        report = collector.report(module.evidence_rows(packed), elapsed=0.25)
        self.assertEqual([call["key"] for call in report["calls"]], ["payload", "final"])
        self.assertEqual(report["stages"]["payload"]["first_rank"], 1)
        self.assertEqual(report["calls"][0]["items"][0]["text"], "kept")
        self.assertEqual(report["stages"]["final"]["ms"], 250.0)

    def test_fts_hits_recorded_separately_and_restored(self) -> None:
        case = module.Case("fts", "full", _case("fts", evidence=[["article:a#s1"]]))
        collector = module.Collector()
        collector.reset(case)
        first = ([{"record_id": "article:a", "section_id": "s1", "excerpt": "a" * 400}], "v1")
        second = ([{"record_id": "article:b", "section_id": "s2", "excerpt": "b"}], "v1")
        with (
            patch.object(module, "COLLECTOR", collector),
            patch.object(module.storage, "lexical_search_snapshot", side_effect=[first, second]) as mock,
        ):
            restore = module._install_hooks()
            try:
                self.assertIs(module.storage.lexical_search_snapshot("one", "en", 5), first)
                self.assertIs(module.storage.lexical_search_snapshot("two", "en", 5), second)
            finally:
                restore()
            self.assertIs(module.storage.lexical_search_snapshot, mock)

        calls = [call for call in collector.report([])["calls"] if call["key"] == "fts"]
        self.assertEqual([call["order"] for call in calls], [1, 2])
        self.assertEqual([call["items"][0]["text"] for call in calls], ["a" * 400, "b"])
        self.assertEqual([call["first_rank"] for call in calls], [1, None])


class TemplateTest(unittest.TestCase):
    def test_shortfall_rejected_by_capture_validation(self) -> None:
        with patch("app.catalog.storage.snapshot") as snapshot:
            catalogue = snapshot.return_value.__enter__.return_value
            catalogue.article_titles.return_value = [("article:a", "A", "А")]
            templates = module.build_templates()
        with self.assertRaises(module.CaptureError):
            module._assert_identity(templates["template_a"], 40, "template_a")


class CaptureTest(unittest.TestCase):
    SUITES = ("oae", "auto", "full", "scoped", "v1", "template_a", "template_b")

    def _cases(self, name: str) -> list[module.Case]:
        cases = []
        for index in range(module.GATE[name]):
            case_id = f"{name}-{index:02d}"
            body = _case(case_id, evidence=[["article:a#s1"]])
            if name.startswith("template_"):
                body["pair"] = f"pair-{index:02d}"
            cases.append(module.Case(case_id, name, body))
        return cases

    def test_capture_orders_the_seven_suites_and_counts_293_rows(self) -> None:
        suites = {name: self._cases(name) for name in self.SUITES}
        measured: list[str] = []

        async def fake_measure(case: module.Case) -> dict[str, Any]:
            measured.append(case.id)
            return {
                "kind": case.kind,
                "id": case.id,
                "hash": "0",
                "group": None,
                "locale": "ru",
                "mode": case.requested_mode,
                "passed": True,
                "retrieval_ms": 1.0,
                "stages": {},
            }

        built = {"template_a": suites["template_a"], "template_b": suites["template_b"]}
        snapshot = {"manifest_corpus_sha256": "a", "corpus_sha256": "a"}
        with (
            patch.object(module, "load_public_cases", return_value=dict(suites)),
            patch.object(module, "build_templates", return_value=built),
            patch.object(module, "measure", AsyncMock(side_effect=fake_measure)),
            patch.object(module, "_install_hooks", return_value=lambda: None),
            patch.object(module, "snapshot_fingerprints", return_value=snapshot),
        ):
            report = asyncio.run(module.capture("ci"))

        # Warmup re-measures the first case but is not recorded.
        self.assertEqual(measured[0], measured[1])
        self.assertEqual(measured[1:], [case.id for name in self.SUITES for case in suites[name]])
        self.assertEqual(report["cases"], 293)
        self.assertEqual(report["cases"], sum(module.GATE[name] for name in self.SUITES))
        self.assertEqual([row["kind"] for row in report["rows"]][-1], "template_b")

    def test_v1_subsets_are_views_not_rows(self) -> None:
        self.assertEqual(module.GATE["v1_comparison"] + module.GATE["v1_definitions"], 30)
        self.assertEqual(sum(module.GATE[name] for name in CaptureTest.SUITES), 293)
        self.assertEqual(sum(module.GATE.values()), 293 + 14 + 16)


class CliTest(unittest.TestCase):
    def test_missing_output_is_a_usage_error(self) -> None:
        with self.assertRaises(SystemExit):
            module.main(["--label", "before"])

    def test_output_is_written_atomically(self) -> None:
        payload = {"label": "before", "cases": 1}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "nested" / "report.json"
            module.write_atomic(target, payload)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
            leftovers = [p.name for p in target.parent.iterdir() if p.name != target.name]
            self.assertEqual(leftovers, [])

    def test_check_fails_on_shortfall(self) -> None:
        shortfall = {
            "label": "after",
            "cases": 0,
            "speed": {"p50_ms": 1.0, "p95_ms": 2.0},
            "suites": {name: {"passed": 0, "total": module.GATE[name]} for name in module.GATE},
            "v1": {"passed": 0, "comparison": {"passed": 0}, "definitions": {"passed": 0}},
            "gate": {"ok": False, "checks": {"oae": {"ok": False}}, "totals": {}},
        }
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.json"
            with patch.object(module, "capture", return_value=shortfall):
                code = module.main(["--label", "after", "--output", str(target), "--check"])
            self.assertEqual(code, 1)
            self.assertTrue(target.is_file())


if __name__ == "__main__":
    unittest.main()
