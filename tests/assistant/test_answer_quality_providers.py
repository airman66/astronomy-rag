"""Opens-only provider launcher: frozen inputs, JSON rows, no network."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import AsyncMock, patch

from app.assistant.prompts import ANSWER_PROMPT, FACT_PROMPT
from app.assistant.retrieval import Evidence
from app.llm.client import Completion
from app.llm.errors import LLMNotConfigured, LLMUnavailable
from app.llm.profiles import local_profile
from experiments.answer_quality import providers as launcher

ROUTE = {"only": ["pinned"], "allow_fallbacks": False, "require_parameters": True}
REPLY = {
    "mode": "term",
    "coverage": "complete",
    "article_fallback": "default",
    "article_reference": None,
    "definition_id": "e1",
    "blocks": [{"text": "Горячая звезда.", "evidence_ids": ["e1"]}],
}


def evidence() -> dict[str, Evidence]:
    """One reviewed term passage carrying a canonical definition."""
    record = {
        "id": "term:1",
        "review": {"status": "reviewed"},
        "sections": [{"id": "definition", "type": "definition"}],
        "locales": {"ru": {"title": "Звезда", "blocks": {}}, "en": {"title": "Star", "blocks": {}}},
    }
    section = {"id": "definition", "type": "definition", "heading": ""}
    return {
        "e1": Evidence(
            record,
            section,
            "term",
            "Звезда",
            "",
            "Горячая звезда.",
            "Горячая звезда.",
            "/api/v1/terms/1?locale=ru",
            "reviewed",
            "c1",
        )
    }


class StubClient:
    """Local client stub: one canned answer, no transport, counts calls."""

    def __init__(self, data: Any, usage: dict[str, Any] | None = None) -> None:
        self.data = data
        self.usage = usage if usage is not None else {"prompt_tokens": 10, "completion_tokens": 5}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = 0

    def validate(self) -> object:
        return object()

    async def aclose(self) -> None:
        self.closed += 1

    async def complete(self, system: str, payload: Mapping[str, Any], **_kwargs: object) -> Completion:
        self.calls.append((system, dict(payload)))
        return Completion(self.data, "stub-model", dict(self.usage), provider="stub", api_type="openai_chat")


class FailingClient:
    """Local client stub: records the call and raises a provider error."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    def validate(self) -> object:
        return object()

    async def aclose(self) -> None:
        return None

    async def complete(self, system: str, payload: Mapping[str, Any], **_kwargs: object) -> Completion:
        self.calls += 1
        raise self.error


def profile(provider: str = "deepseek", **overrides: Any) -> Any:
    """A profile with a fixed transport and fixture credentials."""
    base = {
        "provider": provider,
        "api_type": "openai_responses" if provider == "deepseek" else "openai_chat",
        "endpoint": "https://example.test/v1",
        "model": "deepseek-flash" if provider == "deepseek" else "some/public-model",
        "api_key": "fake-test-key",
        "max_tokens": 768,
        "params": {"provider": dict(ROUTE)} if provider == "openrouter" else {},
    }
    return local_profile(**{**base, **overrides})


class LauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.questions = [
            {"id": "term_star", "question": "Что такое звезда?", "locale": "ru", "requested_mode": "auto"},
            {
                "id": "general_why_night",
                "question": "Почему ночью темно?",
                "locale": "ru",
                "requested_mode": "general",
            },
            {"id": "term_other", "question": "Что такое комета?", "locale": "ru"},
        ]
        self.cases = launcher.known_cases(["term_star", "general_why_night"], self.questions)
        self.frozen = self.freeze(self.cases)

    def freeze(self, cases):
        frozen = []
        for case in cases:
            payload = {"question": case.question, "locale": case.locale, "requested_mode": case.mode}
            # A non-empty ArticleScope means "article required", which drops a term
            # answer. Only the general case has no evidence; a term case is unconstrained.
            has_evidence = case.mode != "general"
            frozen.append(launcher.freeze(case, payload, evidence() if has_evidence else {}, None))
        return frozen

    def out_for(self, name: str) -> Path:
        """Each profile owns its own checkpoint directory and manifest."""
        return self.tmp / name

    def test_prepare_preserves_the_page_hint_with_hybrid_required(self) -> None:
        question = {**self.questions[0], "evidence": [["term:99#definition"]]}
        cases = launcher.known_cases(["term_star"], [{**question, "context_record_id": "term:1"}])
        self.assertIsNone(launcher.known_cases(["term_star"], [question])[0].context_record_id)
        prepare = AsyncMock(return_value=({"question": cases[0].question}, evidence(), None))
        with patch.object(launcher, "prepare_answer", prepare):
            asyncio.run(launcher.prepare(cases))
        prepare.assert_awaited_once_with(
            cases[0].question, "auto", "ru", {"record_id": "term:1"}, require_semantic=True
        )

    def test_default_ids_are_twelve_diverse_public_cases(self) -> None:
        self.assertEqual(len(launcher.KNOWN_IDS), 12)
        self.assertEqual(len(set(launcher.KNOWN_IDS)), 12)
        for prefix in ("term-", "explain-", "article-", "general-"):
            self.assertTrue(any(case.startswith(prefix) for case in launcher.KNOWN_IDS), prefix)
        rows = [{"id": case_id, "question": "Q?", "locale": "ru"} for case_id in launcher.KNOWN_IDS]
        self.assertEqual([case.id for case in launcher.known_cases(None, rows)], list(launcher.KNOWN_IDS))
        self.assertEqual(
            [case.id for case in launcher.known_cases(["general_why_night"], self.questions)],
            ["general_why_night"],
        )

    def test_unknown_duplicate_or_empty_id_lists_are_rejected(self) -> None:
        for known, message in (
            (["missing"], "Unknown known IDs"),
            (["term_star", "term_star"], "duplicates"),
        ):
            with self.subTest(known=known), self.assertRaisesRegex(ValueError, message):
                launcher.known_cases(known, self.questions)
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            launcher.known_cases([""], self.questions)

    def test_frozen_input_is_identical_for_both_profiles(self) -> None:
        first = launcher.run_one(StubClient(REPLY), self.cases[0], self.frozen[0])
        second = launcher.run_one(StubClient(REPLY), self.cases[0], self.frozen[0])
        self.assertEqual((first["status"], second["status"]), ("ok", "ok"))
        self.assertEqual(first["payload_sha256"], second["payload_sha256"])
        shared = {item.id: item for item in self.frozen}
        launcher.check_frozen(self.frozen, shared, inputs_sha256=launcher.manifest_sha256(self.frozen))
        drifted = [launcher.freeze(self.cases[0], {"question": "Другой?"}, {}, None), self.frozen[1]]
        with self.assertRaisesRegex(launcher.FrozenInputError, "drifted"):
            launcher.check_frozen(drifted, shared, inputs_sha256=None)
        with self.assertRaisesRegex(launcher.FrozenInputError, "--inputs-sha256"):
            launcher.check_frozen(self.frozen, shared, inputs_sha256="other")

    def test_manifest_binds_each_prompt_but_preserves_the_single_prompt_digest(self):
        baseline = self.frozen[0]
        self.assertEqual(
            launcher.manifest_sha256([baseline]),
            launcher.digest(
                {
                    "system_sha256": launcher.digest(ANSWER_PROMPT),
                    "requests": {baseline.id: baseline.prepared_sha256},
                }
            ),
        )
        payload = {**baseline.payload, "question_parts": ["Why?", "Where?"]}
        multipart = launcher.freeze(self.cases[0], payload, {}, None)
        legacy = launcher.freeze(self.cases[0], payload, {}, None, system=ANSWER_PROMPT)
        self.assertEqual(multipart.system_sha256, launcher.digest(FACT_PROMPT))
        self.assertNotEqual(launcher.manifest_sha256([multipart]), launcher.manifest_sha256([legacy]))

    def test_one_frozen_call_reaches_the_client(self) -> None:
        # Case mode is auto; the stub replies term over e1, which is a term
        # passage with a canonical definition, so complete is the honest result.
        self.assertEqual(self.cases[0].mode, "auto")
        passage = self.frozen[0].evidence["e1"]
        self.assertEqual(passage.kind, "term")
        self.assertTrue(passage.canonical_definition)
        client = StubClient(
            REPLY, {"prompt_tokens": 100, "completion_tokens": 20, "prompt_cache_hit_tokens": 40}
        )
        row = launcher.run_one(client, self.cases[0], self.frozen[0])
        self.assertEqual(len(client.calls), 1)
        system, payload = client.calls[0]
        self.assertEqual(system, ANSWER_PROMPT)
        self.assertEqual(payload, self.frozen[0].payload)
        self.assertEqual(payload["requested_mode"], "auto")
        self.assertEqual((row["status"], row["answer_mode"], row["coverage"]), ("ok", "term", "complete"))
        self.assertEqual((row["citations"], row["recording"], row["attempts"]), (["term:1"], "answered", 1))
        self.assertEqual(row["provider"], "stub")

    def test_explain_reply_cites_the_same_term_passage(self) -> None:
        # Without an article scope the renderer keeps the term passage; an explain
        # reply cites e1 as well, so the row records explain, not a silent term.
        explain = {
            **REPLY,
            "mode": "explain",
            "definition_id": None,
            "blocks": [{"text": "Звезда.", "evidence_ids": ["e1"]}],
        }
        row = launcher.run_one(StubClient(explain), self.cases[0], self.frozen[0])
        self.assertEqual(self.frozen[0].scope, None)
        self.assertEqual((row["status"], row["answer_mode"]), ("ok", "explain"))
        self.assertEqual(row["citations"], ["term:1"])

    def test_public_row_has_volumes_but_no_text_or_secret(self) -> None:
        row = launcher.run_one(StubClient(REPLY), self.cases[0], self.frozen[0])
        text = json.dumps(row, ensure_ascii=False)
        self.assertNotIn("Горячая", text)
        self.assertNotIn("fake-test-key", text)
        self.assertEqual(row["payload_sha256"], self.frozen[0].payload_sha256)

    def test_schema_reply_is_recorded_once(self) -> None:
        client = StubClient({"mode": "term"})
        row = launcher.run_one(client, self.cases[0], self.frozen[0])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual((row["status"], row["error_class"]), ("schema", "SchemaError"))
        self.assertEqual((row["recording"], row["usage"]["prompt_tokens"]), ("answered", 10))

    def test_provider_error_keeps_a_safe_class(self) -> None:
        client = FailingClient(
            LLMUnavailable("LLM request failed: HTTP 500", usage={"prompt_tokens": 4}, status=500)
        )
        row = launcher.run_one(client, self.cases[0], self.frozen[0])
        self.assertEqual(client.calls, 1)
        self.assertEqual((row["status"], row["error"]), ("error", "HTTP 500"))
        self.assertEqual((row["error_class"], row["recording"]), ("LLMUnavailable", "answered"))
        self.assertNotIn("LLM request failed", json.dumps(row))

    def test_missing_key_does_not_count_as_answered(self) -> None:
        client = FailingClient(LLMNotConfigured("DEEPSEEK_API_KEY is required"))
        row = launcher.run_one(client, self.cases[0], self.frozen[0])
        self.assertEqual((row["status"], row["recording"]), ("not_configured", "failed"))
        self.assertNotIn("DEEPSEEK_API_KEY", json.dumps(row))

    def test_reasoning_tokens_are_observed_without_their_text(self) -> None:
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 15,
            "completion_tokens_details": {"reasoning_tokens": 7},
        }
        row = launcher.run_one(StubClient(REPLY, usage), self.cases[0], self.frozen[0])
        self.assertTrue(row["reasoning_observed"])
        self.assertNotIn("reasoning_text", row)

    def test_summary_counts_every_call_including_a_429_without_usage(self) -> None:
        # profile() is openai_responses, so the priced good row must report
        # input_tokens/output_tokens, not the Chat Completions counters.
        usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        good = launcher.run_one(StubClient(REPLY, usage), self.cases[0], self.frozen[0])
        bad = launcher.run_one(
            FailingClient(LLMUnavailable("boom", status=429)), self.cases[1], self.frozen[1]
        )
        self.assertEqual((good["recording"], bad["recording"]), ("answered", "attempted"))
        summary = launcher.summarize([good, bad], profile(), priced=launcher.Priced(1.0, 2.0, 0.1))
        self.assertEqual((summary["cases"], summary["answered"], summary["failed"]), (2, 1, 1))
        self.assertEqual((summary["attempt_denominator"], summary["attempts"]), (2, 2))
        self.assertEqual(summary["statuses"], {"error": 1, "ok": 1})
        self.assertEqual(summary["cost_usd"]["reported"], 0.00014)
        self.assertFalse(summary["cost_usd"]["complete"])
        self.assertEqual((summary["cost_usd"]["rows_priced"], summary["cost_usd"]["unknown_rows"]), (1, 1))

    def test_missing_key_is_the_only_call_left_out_of_attempts(self) -> None:
        refused = launcher.run_one(
            FailingClient(LLMNotConfigured("DEEPSEEK_API_KEY is required")), self.cases[0], self.frozen[0]
        )
        summary = launcher.summarize([refused], profile(), priced=launcher.Priced(1.0, 2.0, 0.1))
        self.assertEqual((summary["attempts"], summary["attempt_denominator"]), (0, 1))
        self.assertIsNone(summary["cost_usd"]["reported"])

    def test_unpriced_summary_reports_no_cost(self) -> None:
        summary = launcher.summarize(
            [launcher.run_one(StubClient(REPLY), self.cases[0], self.frozen[0])], profile()
        )
        self.assertIsNone(summary["cost_usd"]["reported"])
        self.assertFalse(summary["cost_usd"]["complete"])
        self.assertEqual(summary["cost_usd"]["unknown_rows"], 1)

    def test_run_profile_writes_json_rows_with_the_case_id_key(self) -> None:
        client = StubClient(REPLY)
        out = self.out_for("deepseek")
        document = asyncio.run(
            launcher.run_profile(
                profile(),
                self.cases,
                self.frozen,
                suite_digest="suite",
                out=out,
                concurrency=1,
                client=client,
            )
        )
        self.assertEqual(document["summary"]["cases"], 2)
        self.assertEqual(len(client.calls), 2)
        for key in ("prompt", "system", "endpoint", "headers", "proxy", "reasoning"):
            self.assertNotIn(key, document["settings"])
        lines = (out / "deepseek-responses.jsonl").read_text().splitlines()
        written = [json.loads(line) for line in lines]
        self.assertEqual([row["id"] for row in written], ["term_star", "general_why_night"])
        self.assertEqual(
            json.loads((out / "deepseek-summary.json").read_bytes())["summary"], document["summary"]
        )
        text = json.dumps(document, ensure_ascii=False)
        self.assertNotIn("fake-test-key", text)
        self.assertNotIn("https://example.test", text)

    def test_resume_rejects_replaced_rows_and_orphan_provider_files(self) -> None:
        client = StubClient(REPLY)
        out = self.out_for("replaced")

        def run() -> None:
            asyncio.run(
                launcher.run_profile(
                    profile(),
                    self.cases,
                    self.frozen,
                    suite_digest="same",
                    out=out,
                    concurrency=1,
                    client=client,
                )
            )

        run()
        run()
        self.assertEqual(len(client.calls), 2)
        responses = out / "deepseek-responses.jsonl"
        rows = [json.loads(line) for line in responses.read_text().splitlines()]
        for field in ("payload_sha256", "system_sha256", "profile_sha256"):
            damaged = [dict(rows[0], **{field: "different"}), rows[1]]
            responses.write_text("".join(json.dumps(row) + "\n" for row in damaged))
            with self.assertRaises(launcher.FrozenInputError):
                run()
        (out / "run.json").unlink()
        with self.assertRaisesRegex(SystemExit, "manifest missing"):
            run()
        self.assertEqual(len(client.calls), 2)

    def test_a_changed_checkpoint_is_refused(self) -> None:
        client = StubClient(REPLY)
        out = self.out_for("changed")
        asyncio.run(
            launcher.run_profile(
                profile(),
                self.cases,
                self.frozen,
                suite_digest="suite",
                out=out,
                concurrency=1,
                client=client,
            )
        )
        with self.assertRaisesRegex(SystemExit, "Checkpoint inputs differ"):
            asyncio.run(
                launcher.run_profile(
                    profile(),
                    self.cases,
                    self.frozen,
                    suite_digest="other",
                    out=out,
                    concurrency=1,
                    client=client,
                )
            )

    def test_frozen_inputs_must_cover_the_selected_cases(self) -> None:
        with self.assertRaisesRegex(launcher.FrozenInputError, "do not cover"):
            asyncio.run(
                launcher.run_profile(
                    profile(),
                    self.cases,
                    self.frozen[:1],
                    suite_digest="suite",
                    out=self.out_for("partial"),
                    concurrency=1,
                    client=StubClient(REPLY),
                )
            )

    def test_guard_rejects_another_transport_or_an_unpinned_route(self) -> None:
        launcher.guard_profile(profile())
        launcher.guard_profile(profile("openrouter"))
        launcher.guard_profile(profile("ollama", api_type="ollama_chat"))
        with self.assertRaisesRegex(launcher.ProfileGuardError, "openai_responses"):
            launcher.guard_profile(profile(api_type="openai_chat"))
        with self.assertRaisesRegex(launcher.ProfileGuardError, "OPENROUTER_ROUTE"):
            launcher.guard_profile(profile("openrouter", params={}))
        with self.assertRaisesRegex(launcher.ProfileGuardError, "OPENROUTER_ROUTE"):
            launcher.guard_profile(
                profile("openrouter", params={"provider": {**ROUTE, "allow_fallbacks": True}})
            )

    def test_route_and_reasoning_are_reported_as_configured(self) -> None:
        view = launcher.profile_view(
            profile("openrouter", params={"provider": dict(ROUTE), "reasoning": {"effort": "high"}})
        )
        self.assertEqual(view["route"], ROUTE)
        self.assertEqual(view["reasoning_effort"], "high")
        self.assertEqual(
            launcher.profile_view(profile(params={"reasoning": {"effort": "none"}}))["reasoning_effort"],
            "none",
        )
        self.assertEqual(launcher.profile_view(profile())["thinking"], "default")
        text = json.dumps(view)
        self.assertNotIn("fake-test-key", text)
        self.assertNotIn("https://openrouter.ai", text)

    def test_cli_selects_one_profile_from_the_environment(self) -> None:
        client = StubClient(REPLY)
        suite = self.tmp / "suite.json"
        suite.write_text(json.dumps({"questions": self.questions}), encoding="utf-8")
        argv = [
            "providers",
            "--provider",
            "openrouter",
            "--suite",
            str(suite),
            "--known",
            "term_star",
            "--known",
            "general_why_night",
            "--out",
            str(self.tmp / "out"),
        ]
        environment = {
            "OPENROUTER_API_KEY": "fake-test-key",
            "OPENROUTER_MODEL": "some/public-model",
            "OPENROUTER_ROUTE": "pinned",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("sys.argv", argv),
            patch.object(launcher, "load_env"),
            patch.object(launcher, "prepare", return_value=self.frozen),
            patch.object(launcher, "LLMClient", return_value=client) as factory,
            patch.object(launcher, "build_transport") as transport,
            patch("builtins.print") as printed,
        ):
            transport.return_value.aclose = AsyncMock()
            launcher.entry_point()
            self.assertEqual(os.environ["ASSISTANT_PROVIDER"], "openrouter")
        chosen = factory.call_args.args[0]
        self.assertEqual((chosen.provider, chosen.api_type), ("openrouter", "openai_chat"))
        self.assertEqual((chosen.model, chosen.params["provider"]), ("some/public-model", ROUTE))
        self.assertEqual(len(client.calls), 2)
        transport.assert_called_once_with(chosen)
        transport.return_value.aclose.assert_awaited_once()
        written = json.loads((self.tmp / "out" / "openrouter-summary.json").read_bytes())
        self.assertEqual(written["summary"]["cases"], 2)
        self.assertEqual(json.loads(printed.call_args.args[0])["summary"]["answered"], 2)


class ComparisonTests(unittest.TestCase):
    def test_two_local_clients_compare_on_the_same_frozen_input(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        case = launcher.Case("term_star", "Что такое звезда?", "ru", "auto")
        payload = {"question": case.question, "locale": "ru", "requested_mode": "auto"}
        frozen = [launcher.freeze(case, payload, evidence(), None)]
        requests: list[dict[str, Any]] = []

        class Recorder(StubClient):
            async def complete(self, system: str, payload: Mapping[str, Any], **kwargs: Any) -> Completion:
                requests.append(dict(payload))
                return await super().complete(system, payload, **kwargs)

        documents = []
        for provider, api_type, model, client in (
            ("deepseek", "openai_responses", "deepseek-flash", Recorder(REPLY)),
            ("openrouter", "openai_chat", "some/public-model", Recorder(REPLY)),
        ):
            documents.append(
                asyncio.run(
                    launcher.run_profile(
                        profile(provider, api_type=api_type, model=model),
                        [case],
                        frozen,
                        suite_digest="suite",
                        out=tmp / provider,
                        concurrency=1,
                        client=client,
                    )
                )
            )
        self.assertEqual(requests, [payload, payload])
        self.assertEqual(documents[0]["inputs_sha256"], documents[1]["inputs_sha256"])
        self.assertEqual(documents[0]["settings"]["api_type"], "openai_responses")
        self.assertEqual(documents[1]["settings"]["api_type"], "openai_chat")
        self.assertTrue((tmp / "deepseek" / "run.json").exists())
        self.assertTrue((tmp / "openrouter" / "run.json").exists())
        for document in documents:
            text = json.dumps(document, ensure_ascii=False)
            for secret in ("Горячая звезда", "fake-test-key", "https://example.test"):
                self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main()
