import json
import ssl
import tempfile
import unittest
from pathlib import Path

import httpx

from experiments.qwen4.audit import (
    paired,
    passes,
    repeat_stability,
    with_retries,
)
from experiments.qwen4.run import Candidate
from experiments.qwen4.suite import cases_for, request_key


class ModelMatrixTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_tls_read_failure_is_a_recorded_attempt(self):
        def respond(_request: httpx.Request) -> httpx.Response:
            raise ssl.SSLError("TLS read failure")

        candidate = Candidate("deepseek-high", 8192, "alibaba", "fake-test-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            result = await candidate.call(http, "JSON", {"question": "Q?"})
        self.assertEqual(result, {"error": "SSLError", "attempts": []})

    async def test_qwen_uses_pinned_route_and_records_reasoning_without_its_text(self):
        def respond(request: httpx.Request) -> httpx.Response:
            data = json.loads(request.content)
            self.assertEqual(data["model"], "qwen/qwen4-35b-a3b")
            self.assertEqual(data["reasoning"], {"enabled": False})
            self.assertEqual(
                data["provider"],
                {
                    "only": ["alibaba"],
                    "require_parameters": True,
                    "allow_fallbacks": False,
                },
            )
            self.assertEqual(
                json.loads(data["messages"][1]["content"]), {"question": "Q?"}
            )
            return httpx.Response(
                200,
                json={
                    "model": data["model"],
                    "provider": "Alibaba",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"answer":4}',
                                "reasoning": "provider returned reasoning",
                            },
                        }
                    ],
                },
            )

        candidate = Candidate("qwen-off", 8192, "alibaba", "fake-test-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            outcome = await candidate.call(http, "JSON", {"question": "Q?"})
        self.assertTrue(outcome["reasoning_observed"])
        self.assertGreater(outcome["reasoning_chars"], 0)
        self.assertNotIn("provider returned reasoning", repr(outcome))
        self.assertNotIn("fake-test-key", repr(candidate))

    def test_freeze_discards_rubric_fields_and_deduplicates_only_same_request(self):
        row = {
            "id": 1,
            "locale": "ru",
            "question": "Q?",
            "expected_mode": "term",
            "facts": ["secret rubric"],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "questions.json"
            path.write_text(json.dumps({"questions": [row]}))
            case = cases_for("legacy", path)[0]
        self.assertEqual(set(case), {"id", "locale", "question", "requested_mode"})
        self.assertEqual(request_key(case), request_key({**case, "id": "article/same"}))
        self.assertNotEqual(
            request_key(case), request_key({**case, "requested_mode": "article"})
        )

    def test_paired_statistics_exclude_unmatched_attempts(self):
        self.assertEqual(
            paired({"b": True, "a": True, "extra": False}, {"a": False, "b": True}),
            {
                "pairs": 2,
                "before_wins": 1,
                "after_wins": 0,
                "ties": 1,
                "mcnemar_exact_p": 1.0,
            },
        )

    def test_diagnostic_modes_do_not_fail_a_holdout_case(self):
        first = {
            "id": "holdout/1",
            "checks": {"diagnostic_mode": False, "allowed_sources": True},
        }
        self.assertTrue(passes(first))
        self.assertFalse(passes({**first, "checks": {}}))
        self.assertEqual(
            repeat_stability([first, first, {**first, "checks": {}}], {"holdout/1"}),
            {
                "complete_triplets": 1,
                "passed_3_of_3": 0,
                "passed_0_of_3": 0,
                "unstable": 1,
            },
        )

    def test_connection_retry_keeps_first_attempt_latency_and_rejects_mismatched_hash(
        self,
    ):
        first = {
            "id": "request",
            "replicate": 0,
            "request_sha256": "expected",
            "error": "ConnectTimeout",
            "llm_ms": 52,
            "attempts": ["ConnectTimeout"],
        }
        replay = {
            "id": "request",
            "replicate": 0,
            "request_sha256": "expected",
            "llm_ms": 8,
            "attempts": [],
        }
        by_key = {("request", 0): first}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "retries.jsonl"
            path.write_text(json.dumps(replay) + "\n")
            recovered = with_retries(by_key.copy(), path, partial=False)
            path.write_text(json.dumps({**replay, "request_sha256": "mismatch"}) + "\n")
            with self.assertRaises(ValueError):
                with_retries(by_key.copy(), path, partial=False)
        self.assertEqual(recovered["request", 0]["llm_ms"], 60)
        self.assertEqual(recovered["request", 0]["attempts"], ["ConnectTimeout"])
        self.assertEqual(by_key["request", 0]["error"], "ConnectTimeout")
