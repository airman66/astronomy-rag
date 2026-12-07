import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.infra.files import checksum, write_json
from experiments.gigachat4.run import digest
from experiments.qwen4.diagnostics import (
    deepseek,
    manifest_path,
    run_verified,
    verify_checkpoint,
)
from experiments.qwen4.run import Candidate


def request_of(frozen: dict):
    return lambda rid: digest(
        [frozen["system"], frozen["requests"][rid]["payload"]]
    )


class DiagnosticsProvenanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        write_json(self.out / "inputs.json", {"cases": []})
        self.frozen = {
            "system": "sys",
            "requests": {"q": {"id": "q", "payload": {"question": "q"}}},
        }
        self.sample = ["q"]
        self.path = self.out / "qwen-json-recipe-test.jsonl"
        self.candidate = Candidate("qwen-off", 8192, "alibaba", "fake-key")

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, candidate: Candidate | None = None, path: Path | None = None):
        return verify_checkpoint(
            self.out,
            path or self.path,
            candidate or self.candidate,
            self.sample,
            request_of(self.frozen),
        )

    async def test_valid_generate_row_resumes(self):
        calls = []

        async def worker(key):
            calls.append(key)
            return {
                "id": key,
                "request_sha256": request_of(self.frozen)(key),
                "value": len(calls),
            }

        first = await run_verified(
            self.out,
            self.candidate,
            self.path,
            self.sample,
            lambda row: row["id"],
            request_of(self.frozen),
            worker,
            1,
        )
        self.assertEqual(calls, ["q"])
        self.assertEqual(first["q"]["value"], 1)
        self.assertTrue(manifest_path(self.path).exists())

        async def never(key):
            raise AssertionError("verified checkpoint row must be reused")

        resumed = await run_verified(
            self.out,
            self.candidate,
            self.path,
            self.sample,
            lambda row: row["id"],
            request_of(self.frozen),
            never,
            1,
        )
        self.assertEqual(resumed["q"]["value"], 1)

    async def test_interrupted_tail_is_truncated_on_resume(self):
        async def worker(key):
            return {
                "id": key,
                "request_sha256": request_of(self.frozen)(key),
                "value": 1,
            }

        await run_verified(
            self.out,
            self.candidate,
            self.path,
            self.sample,
            lambda row: row["id"],
            request_of(self.frozen),
            worker,
            1,
        )
        with self.path.open("ab") as handle:
            handle.write(b'{"id": "q", "value"')

        async def never(key):
            raise AssertionError("complete row must be reused")

        results = await run_verified(
            self.out,
            self.candidate,
            self.path,
            self.sample,
            lambda row: row["id"],
            request_of(self.frozen),
            never,
            1,
        )
        self.assertEqual(results["q"]["value"], 1)
        self.assertTrue(self.path.read_bytes().endswith(b"\n"))

    def test_checkpoint_without_manifest_is_rejected(self):
        content = (
            json.dumps({"id": "q", "request_sha256": request_of(self.frozen)("q")})
            + "\n"
            + '{"id": "q", "value"'
        ).encode()
        self.path.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "without a manifest"):
            self.verify()
        self.assertEqual(self.path.read_bytes(), content)

    def test_changed_configuration_is_rejected(self):
        self.verify()
        self.path.write_text(
            json.dumps({"id": "q", "request_sha256": request_of(self.frozen)("q")})
            + "\n"
        )

        other = Candidate("qwen-off", 4096, "alibaba", "fake-key")

        with self.assertRaisesRegex(ValueError, "provenance changed"):
            self.verify(candidate=other)

    def test_stale_request_hash_is_rejected(self):
        self.verify()
        self.path.write_text(
            json.dumps({"id": "q", "request_sha256": "deadbeef"}) + "\n"
        )
        with self.assertRaisesRegex(ValueError, "different request hash"):
            self.verify()


class DeepSeekBaseResumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_base_8192_allows_32768_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            frozen = {
                "system": "sys",
                "cases": [{"id": "case-1", "request": "q", "replicate": 0}],
                "requests": {"q": {"id": "q", "payload": {"question": "q"}}},
            }
            write_json(out / "inputs.json", frozen)
            base = Candidate("deepseek-max", 8192, "alibaba", "test-key")
            write_json(
                out / "deepseek-max-configuration.json",
                {
                    "configuration": {
                        "request": base.configuration(),
                        "inputs_sha256": checksum(out / "inputs.json"),
                        "provider": "deepseek-max",
                        "timeout_s": 300,
                    }
                },
            )
            base_row = {
                "id": "q",
                "replicate": 0,
                "request_sha256": digest(
                    [frozen["system"], frozen["requests"]["q"]["payload"]]
                ),
                "finish_reason": "length",
            }
            (out / "deepseek-max-answers.jsonl").write_text(
                json.dumps(base_row) + "\n"
            )

            calls = []

            async def fake_generate(system, snapshot, candidate, http, timeout):
                calls.append((system, snapshot["id"], candidate.max_tokens, timeout))
                return {
                    "id": snapshot["id"],
                    "request_sha256": digest([system, snapshot["payload"]]),
                    "finish_reason": "stop",
                    "usage": {"completion_tokens": 5},
                }

            async with httpx.AsyncClient() as http:
                with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), patch(
                    "experiments.qwen4.diagnostics.generate", fake_generate
                ):
                    await deepseek(out, frozen, http)

            self.assertEqual(calls, [("sys", "q", 32768, 300)])
            self.assertTrue((out / "deepseek-max-32768-answers.jsonl").exists())
