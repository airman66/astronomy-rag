"""EVAL-02: ``--check`` needs a graded criterion; a bare run stays diagnostic."""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.evaluation import retrieval


def write_suite(directory: Path, cases: list[dict]) -> Path:
    """Write a minimal suite and return its path."""
    path = directory / "questions.json"
    path.write_text(json.dumps({"questions": cases}, ensure_ascii=False), encoding="utf-8")
    return path


def run_main(argv: list[str]) -> None:
    """Run the evaluation command once with a patched argv and offline retrieval."""
    with (
        patch.object(sys, "argv", ["evaluate", *argv]),
        patch.object(retrieval, "load_env"),
        patch.object(retrieval, "evidence_for", return_value={}),
        patch("builtins.print"),
    ):
        asyncio.run(retrieval.main())


class RetrievalCheckTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.work / "report.json"
        self.enterContext(patch.object(retrieval, "EVALUATION", self.work))

    def test_check_without_graded_criteria_fails_the_run(self):
        """A suite with 50 cases and no evidence expectations cannot pass --check."""
        suite = write_suite(
            self.work, [{"id": f"q{n}", "question": "Sun", "locale": "en"} for n in range(50)]
        )
        with self.assertRaisesRegex(SystemExit, "no graded criteria in 50 selected cases"):
            run_main(["--retrieval-only", "--check", "--suite", str(suite), "--output", str(self.output)])
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["metrics"]["cases"], 50)
        self.assertEqual(report["metrics"]["evidence_cases"], 0)

    def test_without_check_the_diagnostic_report_is_written_and_accepted(self):
        """The same suite is a diagnostic run when --check is absent."""
        suite = write_suite(self.work, [{"id": "q", "question": "Sun", "locale": "en"}])
        run_main(["--retrieval-only", "--suite", str(suite), "--output", str(self.output)])
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["metrics"]["evidence_cases"], 0)
        self.assertEqual([row["id"] for row in report["results"]], ["q"])

    def test_check_still_passes_with_the_ci_threshold(self):
        """One graded case that is covered keeps the CI command green."""
        suite = write_suite(
            self.work,
            [
                {"id": "sun", "question": "Sun", "locale": "en", "evidence": [["term:1#definition"]]},
            ],
        )

        class Row:
            record_id = "term:1"
            section_id = "definition"
            chunk_id = None
            url = "/api/v1/terms/1"
            text = "The Sun is a star."

            def reference(self) -> dict:
                return {"record_id": self.record_id, "section_id": self.section_id, "chunk_id": self.chunk_id}

        with (
            patch.object(retrieval, "evidence_for", return_value={"e1": Row()}),
            patch.object(
                sys,
                "argv",
                [
                    "evaluate",
                    "--retrieval-only",
                    "--check",
                    "--require-search-mode",
                    "hybrid",
                    "--suite",
                    str(suite),
                    "--output",
                    str(self.output),
                ],
            ),
            patch.object(retrieval, "load_env"),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(SystemExit, "Required hybrid search"):
                asyncio.run(retrieval.main())
        report = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(report["metrics"]["with_all_evidence"], 1)
        self.assertEqual(report["metrics"]["evidence_cases"], 1)

    def test_failing_graded_case_names_its_id(self):
        """A covered-too-late case is reported by ID so the failure is actionable."""
        suite = write_suite(
            self.work,
            [
                {"id": "sun", "question": "Sun", "locale": "en", "evidence": [["term:1#definition"]]},
            ],
        )
        with self.assertRaisesRegex(SystemExit, "sun"):
            run_main(["--retrieval-only", "--check", "--suite", str(suite), "--output", str(self.output)])
