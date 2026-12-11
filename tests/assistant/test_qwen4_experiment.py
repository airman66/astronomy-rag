import asyncio
import json
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from app.assistant.prompts import ANSWER_PROMPT
from experiments.qwen4.audit import (
    ASTRONOMY_RUBRIC_SHA256,
    HISTORICAL_V1,
    load_rules,
    paired,
    passes,
    repeat_stability,
    verify_inputs,
    with_retries,
)
from experiments.qwen4.run import Candidate
from experiments.qwen4.suite import (
    SCHEMA_VERSION,
    cases_for,
    request_key,
    reuse_astronomy,
)


class ModelMatrixTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_freeze_is_rejected_by_the_lock(self):
        import experiments.qwen4.suite as suite_module

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            entered = asyncio.Event()
            release = asyncio.Event()

            async def hold(out_, holdout, previous, concurrency):
                entered.set()
                await release.wait()

            with mock.patch.object(suite_module, "_freeze", hold):
                first = asyncio.create_task(suite_module.freeze(out, None, None, 1))
                await entered.wait()
                with self.assertRaises(RuntimeError):
                    await suite_module.freeze(out, None, None, 1)
                release.set()
                await first
            self.assertTrue((out / ".freeze.lock").exists())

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
            self.assertEqual(json.loads(data["messages"][1]["content"]), {"question": "Q?"})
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
        self.assertNotEqual(request_key(case), request_key({**case, "requested_mode": "article"}))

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

    def test_load_rules_compares_question_hash_while_summary_keeps_rubric_hash(self):
        from app.infra.files import checksum
        from experiments.gigachat4.run import EVAL
        from experiments.qwen4.suite import SUITES

        rubric_sha = checksum(EVAL / "astronomy_v1_rubric.json")
        question_sha = checksum(SUITES["astronomy"])
        self.assertNotEqual(rubric_sha, question_sha)
        provenance = {"questions": {suite: checksum(path) for suite, path in SUITES.items()}}
        rules, hashes = load_rules(provenance, None, rubric_sha, None)
        self.assertEqual(hashes["astronomy"], rubric_sha)
        self.assertEqual(hashes["astronomy"], ASTRONOMY_RUBRIC_SHA256)
        self.assertTrue(any(key.startswith("astronomy/") for key in rules))

    def test_current_holdout_coverage_is_mechanical_but_mode_stays_diagnostic(self):
        insufficient = {
            "checks": {
                "citation_integrity": True,
                "retrieved_ids": True,
                "diagnostic_mode": False,
                "allowed_sources": True,
                "coverage": False,
            }
        }
        self.assertFalse(passes(insufficient))
        self.assertTrue(passes({**insufficient, "checks": {**insufficient["checks"], "coverage": True}}))
        self.assertFalse(passes({"checks": {"diagnostic_mode": True, "diagnostic_coverage": False}}))

    def test_legacy_v1_requires_exact_frozen_inputs_and_holdout_rubric(self):
        good = HISTORICAL_V1
        verify_inputs(
            "legacy-v1",
            {},
            str(good["frozen_inputs_sha256"]),
            ASTRONOMY_RUBRIC_SHA256,
            str(good["holdout_rubric_sha256"]),
        )
        with self.assertRaises(ValueError):
            verify_inputs(
                "legacy-v1",
                {},
                "other-inputs",
                ASTRONOMY_RUBRIC_SHA256,
                str(good["holdout_rubric_sha256"]),
            )
        with self.assertRaises(ValueError):
            verify_inputs(
                "legacy-v1",
                {},
                str(good["frozen_inputs_sha256"]),
                ASTRONOMY_RUBRIC_SHA256,
                "other-rubric",
            )
        with self.assertRaises(ValueError):
            verify_inputs(
                "current",
                {"production": {"mechanical_schema_version": SCHEMA_VERSION}},
                str(good["frozen_inputs_sha256"]),
                ASTRONOMY_RUBRIC_SHA256,
                str(good["holdout_rubric_sha256"]),
            )
        fresh = {
            "production": {"mechanical_schema_version": SCHEMA_VERSION},
            "rubrics": {"astronomy": ASTRONOMY_RUBRIC_SHA256},
        }
        verify_inputs("current", fresh, "fresh", ASTRONOMY_RUBRIC_SHA256, None)
        with self.assertRaises(ValueError):
            verify_inputs("current", fresh, "fresh", "drifted-rubric", None)
        with self.assertRaises(ValueError):
            verify_inputs(
                "current",
                {"production": {"mechanical_schema_version": 1}},
                "fresh",
                ASTRONOMY_RUBRIC_SHA256,
                None,
            )

    def test_reuse_astronomy_reads_qwen4_v2_inputs_and_rejects_drift(self):
        production = {
            "mechanical_schema_version": SCHEMA_VERSION,
            "index_sha256": "index",
        }
        question_sha = "astronomy-questions"
        case = {
            "id": "astronomy/1",
            "question": "Q?",
            "locale": "ru",
            "requested_mode": "auto",
        }
        base = [case]
        key = request_key(case)
        snapshot = {"id": key, "payload": {"question": "Q?"}}
        old = {
            "configuration": {
                "production": production,
                "questions": {"astronomy": question_sha},
            },
            "system": ANSWER_PROMPT,
            "cases": [{"id": "astronomy/1", "request": key, "replicate": 0}],
            "requests": {key: snapshot},
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inputs.json"
            path.write_text(json.dumps(old))
            reused = reuse_astronomy(path, production, question_sha, base)
            self.assertEqual(reused, {key: snapshot})
            for broken in (
                {
                    **old,
                    "configuration": {
                        "production": {**production, "index_sha256": "x"},
                        "questions": {"astronomy": question_sha},
                    },
                },
                {
                    **old,
                    "configuration": {
                        "production": {"mechanical_schema_version": SCHEMA_VERSION},
                        "questions": {"astronomy": question_sha},
                    },
                },
                {**old, "configuration": {"production": production, "questions": {"astronomy": "other"}}},
                {**old, "system": "different"},
                {**old, "cases": [], "requests": {}},
            ):
                path.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    reuse_astronomy(path, production, question_sha, base)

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


class RetryTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_after_is_honoured_and_http_status_is_recorded(self):
        calls = []

        def respond(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            if len(calls) == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(
                200,
                json={
                    "model": "qwen/qwen4-35b-a3b",
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"answer": 4}'}}],
                },
            )

        candidate = Candidate("qwen-off", 8192, "alibaba", "fake-test-key")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            outcome = await candidate.call(http, "JSON", {"question": "Q?"})

        self.assertEqual(len(calls), 2)
        self.assertEqual(outcome["attempts"], ["HTTP 429"])
        self.assertEqual(outcome["finish_reason"], "stop")
        self.assertEqual(outcome["content"], '{"answer": 4}')
