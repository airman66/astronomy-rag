import asyncio
import hashlib
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import ValidationError

from app.assistant.client import AssistantUnavailable, Completion
from app.assistant.prompts import ANSWER_PROMPT
from app.assistant.retrieval import PACKING_VERSION
from app.assistant.service import ModelReply
from app.infra.files import write_json
from app.llm.gigachat import GigaChatOAuth
from app.llm.legacy import LLMSettings
from app.llm.transport import LLMTransport
from experiments.rag_ab import baseline, live, providers, report
from experiments.rag_ab.gigachat import GigaChatClient
from experiments.rag_ab.live import run_batches, trial
from experiments.rag_ab.retrieval import PackedContext
from tests.support.catalog import temporary_dir


class ExperimentTests(unittest.IsolatedAsyncioTestCase):
    def test_production_reply_accepts_eight_passages(self) -> None:
        reply = {
            "mode": "explain",
            "coverage": "complete",
            "definition_id": None,
            "blocks": [{"text": "Answer", "evidence_ids": [f"e{i}" for i in range(1, 9)]}],
        }
        with self.assertRaises(ValidationError):
            baseline.ModelReply.model_validate(reply)
        self.assertEqual(
            ModelReply.model_validate({**reply, "article_fallback": "default", "article_reference": None})
            .blocks[0]
            .evidence_ids[-1],
            "e8",
        )

    async def test_provider_comparison_scores_complete_checkpoint_without_oauth(self) -> None:
        out = temporary_dir(self)
        case = {"id": "star", "question": "What is a star?", "locale": "en", "expected_modes": ["term"]}
        snapshot = {
            "suite_sha256": {"legacy": "suite"},
            "index": {"corpus_sha256": "corpus"},
            "index_manifest_sha256": "index",
            "results": [
                {
                    "id": "star",
                    "configs": {"6x8500": {"evidence": []}},
                }
            ],
        }
        write_json(out / "legacy-retrieval.json", {**snapshot, "packing_version": PACKING_VERSION})
        rows = [
            {"id": "star", "variant": provider, "error": "timeout", "latency_ms": 1, "calls": [], "usage": {}}
            for provider in ("deepseek", "gigachat")
        ]
        (out / "providers-responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        with (
            patch.object(providers, "OUT", out),
            patch.object(providers, "open_checkpoint"),
            patch.dict("os.environ", {"GIGACHAT_API_KEY": "fake", "GIGACHAT_CA_FILE": ""}),
            patch.object(LLMSettings, "from_env", return_value=LLMSettings("deepseek", "flash", "fake")),
            patch.object(providers, "questions_with_sha", return_value=([case], "suite")),
            patch.object(providers, "checksum", return_value="index"),
            patch.object(providers.storage, "corpus_version", return_value="corpus"),
            patch.object(
                providers.GigaChatClient, "access_token", side_effect=AssertionError("Unexpected OAuth")
            ),
            patch("builtins.print"),
        ):
            await providers.compare("A")
            for stale in (snapshot, {**snapshot, "packing_version": "old"}):
                write_json(out / "legacy-retrieval.json", stale)
                with self.assertRaisesRegex(SystemExit, "current packing"):
                    await providers.compare("A")
        scored = json.loads((out / "providers-scored.json").read_text())
        self.assertEqual([row["error"] for row in scored["results"]], ["timeout", "timeout"])

    async def test_invalid_plan_uses_the_single_call_prompt(self) -> None:
        case = {"id": "planet", "question": "Why do planets orbit stars?", "locale": "en"}
        snapshot: PackedContext = {"evidence": [], "ranks": [], "retrieval_ms": 0.0, "chars": 0}
        plan = {
            "intent": "explanation",
            "source_requirement": "none",
            "source_phrase": None,
            "fallback": "default",
            "parts": [{"request_span": case["question"], "evidence_ids": ["e1"]}],
        }
        response = {
            "mode": "general",
            "coverage": "complete",
            "article_fallback": "default",
            "article_reference": None,
            "definition_id": None,
            "blocks": [{"text": "Gravity keeps planets in orbit.", "evidence_ids": []}],
        }
        planner = AsyncMock()
        planner.complete.return_value = Completion(plan, "planner", {"prompt_tokens": 10})
        writer = AsyncMock()
        writer.complete.return_value = Completion(response, "writer", {"prompt_tokens": 20})

        result = await trial(case, snapshot, "C", writer, planner, version="C")

        self.assertEqual(result["plan_error"], "unknown evidence ID in plan")
        self.assertEqual(result["result"]["answer"], "Gravity keeps planets in orbit.")
        self.assertEqual(result["usage"], {"prompt_tokens": 30})
        system, payload = writer.complete.call_args.args
        self.assertEqual(system, ANSWER_PROMPT)
        self.assertNotIn("validated_plan", payload)

    async def test_trial_passes_the_answer_locale_to_evidence_hydration(self) -> None:
        snapshot: PackedContext = {"evidence": [], "ranks": [], "retrieval_ms": 0.0, "chars": 0}
        case = {"id": "star", "question": "Что такое звезда?", "locale": "ru"}
        with patch.object(live, "hydrate", return_value={}) as hydrate:
            await trial(case, snapshot, "direct", AsyncMock(), AsyncMock(), version="direct")
        hydrate.assert_called_once_with(snapshot["evidence"], locale="ru")

    async def test_resume_only_runs_missing_keys(self) -> None:
        checkpoint = temporary_dir(self) / "responses.jsonl"
        first = {"id": "a", "answer": "saved"}
        second = {"id": "b", "answer": "new"}
        checkpoint.write_text(json.dumps(first) + "\n", encoding="utf-8")
        worker = AsyncMock(return_value=second)

        rows = await run_batches(["a", "b"], worker, checkpoint, lambda row: row["id"], 2)

        worker.assert_awaited_once_with("b")
        self.assertEqual(rows, {"a": first, "b": second})
        self.assertEqual([json.loads(line) for line in checkpoint.read_text().splitlines()], [first, second])

    async def test_resume_recovers_a_final_write(self) -> None:
        checkpoint = temporary_dir(self) / "responses.jsonl"
        first = b'{"id":"a"}'
        second = {"id": "b"}
        for content in (first, first + b'\n{"id":"b","answer":"\xd0'):
            with self.subTest(content=content):
                checkpoint.write_bytes(content)
                worker = AsyncMock(return_value=second)

                rows = await run_batches(["a", "b"], worker, checkpoint, lambda row: row["id"], 2)

                worker.assert_awaited_once_with("b")
                self.assertEqual(list(rows), ["a", "b"])
                self.assertEqual(
                    [json.loads(line) for line in checkpoint.read_bytes().splitlines()], list(rows.values())
                )

    async def test_resume_rejects_corrupt_complete_lines(self) -> None:
        checkpoint = temporary_dir(self) / "grades.jsonl"
        content = b'{"id":"a"}\n{"id":\n'
        checkpoint.write_bytes(content)
        worker = AsyncMock()

        with self.assertRaises(json.JSONDecodeError):
            await run_batches(["a", "b"], worker, checkpoint, lambda row: row["id"], 2)

        self.assertEqual(checkpoint.read_bytes(), content)
        worker.assert_not_awaited()

    async def test_phase_rejects_stale_responses_and_grades(self) -> None:
        root = temporary_dir(self)
        self.enterContext(patch.multiple(live, ROOT=root, OUT=root))
        self.enterContext(patch.object(live.storage, "corpus_version", return_value="corpus"))
        case = {"id": "a", "question": "First question?", "locale": "en", "expected_modes": ["general"]}
        suite_path = root / "questions.json"
        snapshot_path = root / "retrieval.json"
        schedule_path = root / "repeat-cases.json"
        write_json(suite_path, {"questions": [case]})
        snapshot = {"evidence": [], "ranks": [], "retrieval_ms": 1.0, "chars": 0}
        retrieval = {
            "index": {"corpus_sha256": "corpus"},
            "index_manifest_sha256": "same-index",
            "packing_version": PACKING_VERSION,
            "suite_sha256": {"new": hashlib.sha256(suite_path.read_bytes()).hexdigest()},
            "results": [{"id": "a", "configs": {"8x11000": snapshot}}],
        }
        write_json(schedule_path, {"a": ["A"]})
        trial_mock = self.enterContext(
            patch.object(
                live,
                "trial",
                return_value={
                    "id": "a",
                    "variant": "A",
                    "result": {
                        "answer": "First answer",
                        "mode": "general",
                        "coverage": "complete",
                        "grounding": "model",
                        "sources": [],
                        "images": [],
                        "blocks": [],
                        "primary_url": None,
                    },
                },
            )
        )
        label = live.blind_label("a", "A", "repeat")
        grade_mock = self.enterContext(
            patch.object(
                live,
                "grade",
                return_value={
                    label: {"request_met": True, "correct": True, "grounded": True},
                },
            )
        )
        settings = LLMSettings("deepseek", "deepseek-flash", "unused")

        write_json(snapshot_path, {**retrieval, "packing_version": "old"})
        with self.assertRaisesRegex(SystemExit, "snapshot packing differs"):
            await live.run_phase("repeat", "8x11000", 1, settings)
        write_json(snapshot_path, retrieval)
        await live.run_phase("repeat", "8x11000", 1, settings)
        await live.run_phase("repeat", "8x11000", 1, settings)

        for path, data in (
            (suite_path, {"questions": [{**case, "question": "Updated question?"}]}),
            (
                snapshot_path,
                {**retrieval, "results": [{"id": "a", "configs": {"8x11000": {**snapshot, "chars": 1}}}]},
            ),
            (schedule_path, {"a": ["B"]}),
        ):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                write_json(path, data)
                with self.assertRaisesRegex(SystemExit, "snapshot suite differs|Checkpoint inputs differ"):
                    await live.run_phase("repeat", "8x11000", 1, settings)
                path.write_bytes(original)

        (root / "repeat-run.json").unlink()
        with self.assertRaisesRegex(SystemExit, "Checkpoint manifest missing"):
            await live.run_phase("repeat", "8x11000", 1, settings)
        trial_mock.assert_awaited_once()
        grade_mock.assert_awaited_once()

    def test_report_uses_recorded_context_for_passage_fate(self) -> None:
        root = temporary_dir(self)
        self.enterContext(patch.multiple(report, ROOT=root, OLD=root, OUT=root))
        case = {"id": "a", "question": "Question?", "locale": "en"}
        write_json(root / "questions.json", {"questions": [case]})
        for name in ("oae_passage_questions", "full_questions"):
            write_json(root / f"{name}.json", {"questions": []})
        write_json(root / "manual-review.json", {})
        write_json(root / "legacy-live.json", {"results": []})
        write_json(
            root / "retrieval.json",
            {
                "metrics": {},
                "results": [
                    {
                        "id": "a",
                        "candidates": {"lexical_sections": [1], "semantic_40": [1]},
                        "configs": {"8x8500": {"ranks": [None]}, "8x11000": {"ranks": [7]}},
                    }
                ],
            },
        )
        row = {
            "id": "a",
            "label": "blind",
            "variant": "A",
            "usage": {},
            "latency_ms": 1,
            "calls": [],
            "result": {"mode": "explain", "coverage": "complete", "answer": "Answer", "sources": []},
            "passed": True,
            "quality": True,
            "mode_correct": True,
            "coverage_correct": True,
            "source_valid": True,
            "grade": {"used_facts": [False]},
        }
        for phase in report.PHASES:
            context = {"packing": "factorial", "llm": "8x11000"}.get(phase, "8x8500")
            write_json(root / f"{phase}-run.json", {"phase": phase, "context": context})
            write_json(root / f"{phase}-scored.json", [row] if phase in {"llm", "repeat"} else [])

        report.build(include_repeats=True)

        phases = report.read("per-question.json")["new"]["a"]["phases"]
        self.assertEqual(phases["llm"][0]["parts"], ["передан, в ответе не подтверждён"])
        self.assertEqual(phases["repeat"][0]["parts"], ["найден и отсеян"])


class GigaChatTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_oauth_is_lazy_cached_and_single_flight(self) -> None:
        calls = []

        async def respond(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                200,
                json={"access_token": "token", "expires_at": 4_000_000_000_000},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = LLMTransport(provider="gigachat", async_client=client)
            oauth = GigaChatOAuth(transport, "basic-key")
            self.assertEqual(calls, [])
            tokens = await asyncio.gather(oauth.access_token(), oauth.access_token())

        self.assertEqual(tokens, ["token", "token"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].headers["Authorization"], "Basic basic-key")
        self.assertTrue(calls[0].headers["RqUID"])
        self.assertIn("scope=GIGACHAT_API_PERS", calls[0].content.decode())

    async def test_completion_keeps_schema_and_strict_stop(self) -> None:
        chat_requests = []
        finish_reason = "stop"

        async def respond(request: httpx.Request) -> httpx.Response:
            if request.url.host == "ngw.devices.sberbank.ru":
                return httpx.Response(
                    200,
                    json={"access_token": "token", "expires_at": 4_000_000_000_000},
                )
            chat_requests.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "model": "GigaChat-3-Ultra",
                    "usage": {"prompt_tokens": 3},
                    "choices": [
                        {
                            "finish_reason": finish_reason,
                            "message": {"content": '{"answer": 1}'},
                        }
                    ],
                },
            )

        schema = {"type": "json_schema", "schema": {"type": "object"}, "strict": True}
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            transport = LLMTransport(provider="gigachat", async_client=client)
            chat = GigaChatClient(transport, "basic-key", 768, response_format=schema)
            completion = await chat.complete("system", {"question": "Q?"})
            finish_reason = "length"
            with self.assertRaises(AssistantUnavailable):
                await chat.complete("system", {"question": "Q?"})

        self.assertEqual(completion.data, {"answer": 1})
        self.assertEqual(completion.model, "GigaChat-3-Ultra")
        self.assertEqual(completion.usage, {"prompt_tokens": 3})
        self.assertEqual(chat_requests[0]["model"], "GigaChat-3-Ultra")
        self.assertEqual(chat_requests[0]["response_format"], schema)
        self.assertEqual(chat_requests[0]["max_tokens"], 768)
        self.assertFalse(chat_requests[0]["stream"])
