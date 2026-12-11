"""CFG-01 (evaluation CLI): settings are read before local paths are computed."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.evaluation import retrieval
from tests.support.catalog import make_term, write_term


class EvalConfigTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.suite = self.root / "questions.json"
        self.suite.write_text(
            json.dumps(
                {
                    "questions": [
                        {"id": "q", "question": "Sun", "locale": "en", "requested_mode": "general"},
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.enterContext(patch.object(retrieval, "evidence_for", return_value={}))
        self.enterContext(patch("builtins.print"))

    def run_command(self, argv: list[str], env: dict[str, str]) -> Path:
        """Run the command from another cwd with a controlled environment."""
        with (
            patch.object(sys, "argv", ["evaluate", "--retrieval-only", *argv]),
            patch.dict(os.environ, env, clear=True),
            patch.object(Path, "cwd", return_value=self.root),
        ):
            asyncio.run(retrieval.main())
        return self.root

    def test_env_file_from_another_cwd_directs_output_and_index_hash(self):
        """The .env given to the CLI sets DATA_DIR before any path is built."""
        data = self.root / "data"
        (data / "index").mkdir(parents=True)
        (data / "index" / "index-manifest.json").write_text('{"corpus": "x"}')
        env_file = self.root / "custom.env"
        env_file.write_text(f"DATA_DIR={data}\n")
        with patch("os.getcwd", return_value=str(self.root)):
            with (
                patch.object(
                    sys,
                    "argv",
                    ["evaluate", "--retrieval-only", "--env-file", str(env_file), "--suite", str(self.suite)],
                ),
                patch.dict(os.environ, {}, clear=True),
            ):
                asyncio.run(retrieval.main())
        report = json.loads((data / "eval/assistant/full_retrieval_report.json").read_text())
        self.assertIsNotNone(report["index_sha256"])

    def test_explicit_output_argument_wins_over_env_file(self):
        """``--output`` and process variables beat ``.env`` values."""
        cwd_data = self.root / "from-env"
        override = self.root / "explicit.json"
        env_file = self.root / "custom.env"
        env_file.write_text(f"DATA_DIR={cwd_data}\n")
        with (
            patch.object(
                sys,
                "argv",
                [
                    "evaluate",
                    "--retrieval-only",
                    "--env-file",
                    str(env_file),
                    "--suite",
                    str(self.suite),
                    "--output",
                    str(override),
                ],
            ),
            patch.dict(os.environ, {}, clear=True),
        ):
            asyncio.run(retrieval.main())
        self.assertTrue(override.is_file())
        self.assertFalse((cwd_data / "eval").exists())

    def test_process_data_dir_beats_env_file(self):
        """A variable already in the process is not replaced by ``.env``."""
        process_data = self.root / "process"
        env_file = self.root / "custom.env"
        env_file.write_text(f"DATA_DIR={self.root / 'file'}\n")
        with (
            patch.object(
                sys,
                "argv",
                ["evaluate", "--retrieval-only", "--env-file", str(env_file), "--suite", str(self.suite)],
            ),
            patch.dict(os.environ, {"DATA_DIR": str(process_data)}, clear=True),
        ):
            asyncio.run(retrieval.main())
        self.assertTrue((process_data / "eval/assistant/full_retrieval_report.json").is_file())

    def test_env_file_selects_the_corpus_used_for_search(self):
        data = self.root / "corpus"
        write_term(data, make_term(9001, "Unusual Star", "Звезда", "A particular star.", "Звезда."))
        self.suite.write_text(
            json.dumps(
                {
                    "questions": [
                        {
                            "id": "local",
                            "question": "Unusual Star",
                            "locale": "en",
                            "evidence": [["term:9001#definition"]],
                        }
                    ]
                }
            )
        )
        env_file = self.root / "custom.env"
        env_file.write_text(f"DATA_DIR={data}\n")
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate",
                "--retrieval-only",
                "--check",
                "--require-search-mode",
                "lexical",
                "--env-file",
                str(env_file),
                "--suite",
                str(self.suite),
            ],
            cwd=self.root,
            env={"PYTHONPATH": str(root)},
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((data / "glossary.db").is_file())


if __name__ == "__main__":
    unittest.main()
