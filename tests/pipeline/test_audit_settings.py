"""Translation audit uses explicit CLI options, process environment, then .env."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

from app.infra.config import ROOT


class AuditConfigTests(TestCase):
    def test_isolated_cli_from_other_cwd_respects_env_and_cli_precedence(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        env_data, process_data, cli_data = (base / name for name in ("env", "process", "cli"))
        env_file = base / ".env"
        env_file.write_text(
            f"DATA_DIR={env_data}\nAUDIT_CORPUS=reviews\nAUDIT_REVIEW_MODEL=file-reviewer\n",
            encoding="utf-8",
        )
        environment = {key: value for key, value in os.environ.items() if not key.startswith("AUDIT_")}
        environment.pop("DATA_DIR", None)
        environment["PYTHONPATH"] = str(ROOT)
        command = [sys.executable, "-m", "scripts.translation_audit", "report", "--env-file", str(env_file)]
        for extra, overrides, data, corpus, model in (
            ([], {}, env_data, "review_translation_audit", "file-reviewer"),
            (
                [],
                {"DATA_DIR": str(process_data), "AUDIT_REVIEW_MODEL": "process-reviewer"},
                process_data,
                "review_translation_audit",
                "process-reviewer",
            ),
            (
                ["--data-dir", str(cli_data), "--corpus", "terms", "--review-model", "cli-reviewer"],
                {"DATA_DIR": str(process_data)},
                cli_data,
                "translation_audit",
                "cli-reviewer",
            ),
        ):
            with self.subTest(data=data):
                subprocess.run(
                    command + extra, cwd=base, env=environment | overrides, check=True, capture_output=True
                )
                output = data / "eval" / corpus / "report.json"
                self.assertEqual(json.loads(output.read_text())["models"]["review"], model)
