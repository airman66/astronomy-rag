"""Verify canonical writes across translation batches and workspace isolation."""

import json
import subprocess
import sys
import threading
import unittest
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tests.support.catalog import make_term, temporary_dir, write_term

ROOT = Path(__file__).resolve().parents[2]


class TranslationCliTests(unittest.TestCase):
    def setUp(self):
        self.root = temporary_dir(self)
        self.data = self.root / "corpus"
        self.requests = []
        requests = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["Content-Length"])
                request = json.loads(self.rfile.read(length))
                items = json.loads(request["messages"][1]["content"])["items"]
                requests.append(request)
                translations = {
                    item["id"]: {"Star": "Звезда", "A star.": "Светило."}[item["text"]] for item in items
                }
                payload = json.dumps(
                    {"choices": [{"message": {"content": json.dumps(translations)}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.env_file = self.root / "custom.env"
        self.env_file.write_text(
            f"DATA_DIR={self.data}\n"
            "ASSISTANT_PROVIDER=deepseek\nCUSTOM_API_TYPE=openai_chat\n"
            f"CUSTOM_ENDPOINT=http://127.0.0.1:{server.server_port}/v1/chat/completions\n"
            "CUSTOM_MODEL=test-translator\nCUSTOM_AUTH_TYPE=none\n"
        )

    def translate(self, *args):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "app.translate",
                "--env-file",
                str(self.env_file),
                "--provider",
                "custom",
                "--batch-size",
                "1",
                "--workers",
                "2",
                *args,
            ],
            cwd=self.root,
            env={"PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_multiple_http_batches_are_written_once_and_cache_is_local(self):
        term = make_term(1, "Star", "", "A star.", "")
        write_term(self.data, term)
        path = self.data / "processed/terms/1.json"
        result = self.translate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        updated = json.loads(path.read_text())
        self.assertEqual(updated["locales"]["ru"]["title"], "Звезда")
        self.assertEqual(updated["locales"]["ru"]["blocks"]["definition"]["body"], "Светило.")
        self.assertEqual(updated["sections"][0]["body_ru"], "Светило.")
        self.assertEqual(updated["locales"]["en"], term["locales"]["en"])
        self.assertEqual([request["model"] for request in self.requests], ["test-translator"] * 3)
        self.assertEqual(len(json.loads((self.data / "processed/.translation-cache.json").read_text())), 3)
        self.assertFalse((self.data / ".canonical-intent.json").exists())
        before = path.read_bytes()
        result = self.translate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(self.requests), 3)

    def test_invalid_parity_leaves_original_bytes_with_explicit_workspace(self):
        explicit = self.root / "explicit"
        term = make_term(1, "Star", "", "A star.", "")
        term["locales"]["ru"]["blocks"]["extra"] = {"heading": "", "body": ""}
        term["locales"]["en"]["aliases"] = ["Stellar object"]
        write_term(explicit, term)
        path = explicit / "processed/terms/1.json"
        before = path.read_bytes()
        result = self.translate("--data-dir", str(explicit))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Locale block ID mismatch", result.stdout)
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(self.data.exists())
        self.assertEqual(self.requests, [])

    def test_resumes_pending_record_before_planning_batches(self):
        term = make_term(1, "Star", "", "A star.", "")
        write_term(self.data, term)
        recovered = deepcopy(term)
        recovered["locales"]["ru"]["title"] = "Ручной перевод"
        intent = self.data / ".canonical-intent.json"
        intent.write_text(
            json.dumps(
                {
                    "version": 1,
                    "id": "interrupted",
                    "entries": [
                        {
                            "path": "processed/terms/1.json",
                            "record_id": "term:1",
                            "old": term,
                            "new": recovered,
                            "indent": 2,
                        }
                    ],
                }
            )
        )

        result = self.translate()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(intent.exists())
        updated = json.loads((self.data / "processed/terms/1.json").read_text())
        self.assertEqual(updated["locales"]["ru"]["title"], "Ручной перевод")
        self.assertEqual(updated["sections"][0]["body_ru"], "Светило.")
        requested = [
            item["text"]
            for request in self.requests
            for item in json.loads(request["messages"][1]["content"])["items"]
        ]
        self.assertEqual(requested, ["A star.", "A star."])
