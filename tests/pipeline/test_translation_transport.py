"""Translation and review calls keep their wire parameters and retry policy.

The translation runs on the shared :mod:`app.llm` client; these tests use a
local mock transport, never a provider or a credential.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.llm.errors import LLMNotConfigured, LLMUnavailable, ResponseFormatError
from app.llm.transport import LLMTransport
from app.pipeline import translate
from scripts.translation_review import review
from scripts.translation_review.settings import AuditSettings


class TranslationTransportTests(unittest.TestCase):
    def setUp(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory())) / "cache.json"
        self.enterContext(patch.object(translate, "TRANSLATION_CACHE", cache))
        self.enterContext(patch.object(translate, "CACHE", {}))
        self.enterContext(patch.object(translate, "write_json"))
        self.attempts: list[float] = []
        self.enterContext(patch("app.llm.client.time.sleep", side_effect=self.attempts.append))
        self.enterContext(patch.object(translate, "TRANSLATION_SPEC", translate.TranslationSettings()))
        self.calls: list[httpx.Request] = []

    def patched_transport(self, handler) -> LLMTransport:
        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))
        return LLMTransport(provider="deepseek", api_type="openai_chat", sync_client=http)

    def test_auth_failure_is_not_retried_and_body_is_not_leaked(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return httpx.Response(401, json={"error": {"message": "secret account detail"}})

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            with self.assertRaises(LLMNotConfigured) as raised:
                translate.translate_batch([{"id": "a", "text": "Star", "context": "term:star"}], "bad-key")

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(raised.exception.status, 401)
        self.assertNotIn("secret account detail", str(raised.exception))

    def test_bad_request_preserves_status_and_is_not_retried(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return httpx.Response(400, json={"error": "invalid options", "usage": {"prompt_tokens": 10}})

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            with self.assertRaises(LLMUnavailable) as raised:
                translate.translate_batch([{"id": "a", "text": "Star", "context": "term:star"}], "key")

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.attempts, [])
        self.assertEqual(raised.exception.status, 400)
        self.assertEqual(raised.exception.usage, {"prompt_tokens": 10})
        self.assertNotIn("invalid options", str(raised.exception))

    def test_rate_limit_is_retried(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            if len(self.calls) == 1:
                return httpx.Response(429)
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"u0": "Звезда"}'}}]})

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            result = translate.translate_batch([{"id": "a", "text": "Star", "context": "term:star"}], "key")

        self.assertEqual(result, {"a": "Звезда"})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.attempts, [1.0])

    def test_server_error_retries_five_times(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return httpx.Response(500, text="provider secret")

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            with self.assertRaises(LLMUnavailable) as raised:
                translate.translate_batch(
                    [{"id": "a", "text": "Star", "context": "term:star"}], "unit-test-key"
                )

        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.attempts, [1.0, 2.0, 4.0, 8.0])
        self.assertEqual(raised.exception.status, 500)
        self.assertEqual(str(raised.exception), "LLM request failed: HTTP 500")
        self.assertNotIn("provider secret", str(raised.exception))

    def test_protected_numbers_and_units_are_masked_in_every_mode(self):
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.append(body)
            rows = _items(body)
            # Echo the masked text so the protected markers are kept, as a model should.
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {row["id"]: "Звезда " + row["text"] for row in rows},
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            result = translate.translate_batch(
                [{"id": "a", "text": "Star 7400 K and 10 km", "context": "term:star"}], "key"
            )

        # The markers are restored to the original numbers after the answer.
        self.assertEqual(result, {"a": "Звезда Star 7400 K and 10 km"})
        sent = item_text(seen[0])
        self.assertNotIn("7400", sent)
        self.assertNotIn("10 km", sent)

    def test_changed_numbers_are_rejected(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"u0": "Звезда ⟦Q0⟧ и 11 km"},
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            with self.assertRaises(ResponseFormatError):
                translate.translate_batch(
                    [{"id": "a", "text": "Star 7400 K and 10 km", "context": "term:star"}], "key"
                )
        self.assertEqual(self.attempts, [1.0, 2.0, 4.0, 8.0])

    def test_legacy_payload_is_unchanged(self):
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.append(body)
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"u0": "Звезда"}'}}]})

        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            translate.translate_batch([{"id": "a", "text": "Star", "context": "term:star"}], "key")

        body = seen[0]
        self.assertEqual(item_text(body), "Star")
        self.assertEqual(body["model"], translate.MODEL)
        self.assertEqual(body["temperature"], 0.1)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["max_tokens"], 8192)
        self.assertFalse(body["stream"])
        self.assertTrue(body["messages"][0]["content"].startswith("Translate every provided English"))

    def test_scenario_settings_can_be_overridden(self):
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"u0": "Звезда"}'}}]})

        settings = translate.TranslationSettings(max_tokens=512, model="other-model")
        with patch.object(translate, "build_transport", return_value=self.patched_transport(handler)):
            translate.translate_batch(
                [{"id": "a", "text": "Star", "context": "term:star"}],
                "key",
                settings=settings,
            )
        self.assertEqual(seen[0]["max_tokens"], 512)
        self.assertEqual(seen[0]["model"], "other-model")


def _items(body: dict) -> list[dict]:
    return json.loads(body["messages"][1]["content"])


def item_text(body: dict) -> str:
    return _items(body)[0]["text"]


def _review_handler(api_type: str):
    def handler(request: httpx.Request) -> httpx.Response:
        content = {"ok": True} if api_type == "ollama_chat" else {"items": []}
        # Native Ollama reports a final answer with ``done: true``.
        envelope = (
            {"message": {"content": json.dumps(content)}, "done": True, "done_reason": "stop"}
            if api_type == "ollama_chat"
            else {"choices": [{"message": {"content": json.dumps(content)}}]}
        )
        return httpx.Response(200, json=envelope)

    return handler


class ReviewTransportTests(unittest.TestCase):
    """The review CLI keeps its own payloads; only the transport is shared."""

    def setUp(self):
        self.calls: list[httpx.Request] = []

    def patched_transport(self, provider: str, api_type: str) -> LLMTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return _review_handler(api_type)(request)

        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))
        return LLMTransport(provider=provider, api_type=api_type, sync_client=http)

    def test_permanent_failure_stops_review_without_splitting_batch(self):
        settings = AuditSettings(Path(self.enterContext(tempfile.TemporaryDirectory())))
        records = {
            "term:1": {
                "locales": {"en": {"title": "Star"}, "ru": {"title": "Звезда"}},
                "sections": [],
            }
        }
        units = {
            str(index): {
                "id": f"unit-{index}",
                "context_record": "term:1",
                "kinds": ["title"],
                "en": "Star",
                "ru": "Звезда",
            }
            for index in range(2)
        }
        with (
            patch.object(review, "complete", side_effect=LLMUnavailable("HTTP 400", status=400)) as request,
            patch.object(review.time, "sleep") as sleep,
            self.assertRaisesRegex(review.AuditIncomplete, "HTTP 400"),
        ):
            review.run_review(units, records, "unused", 1, 9000, settings=settings)
        request.assert_called_once()
        sleep.assert_not_called()
        self.assertFalse(settings.journal("review.jsonl").exists())

    def test_deepseek_review_keeps_thinking_enabled(self):
        with patch.object(
            review, "LLMTransport", return_value=self.patched_transport("deepseek", "openai_chat")
        ):
            self.assertEqual(
                review.deepseek("system", {"x": 1}, "deepseek-v4-pro", "unit-test-key", 16000),
                {"items": []},
            )

        body = json.loads(self.calls[0].content)
        self.assertEqual(body["model"], "deepseek-v4-pro")
        self.assertEqual(body["thinking"], {"type": "enabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["max_tokens"], 16000)
        self.assertFalse(body["stream"])
        self.assertNotIn("temperature", body)

    def test_ollama_review_keeps_native_options(self):
        with patch.object(
            review, "LLMTransport", return_value=self.patched_transport("ollama", "ollama_chat")
        ):
            self.assertEqual(
                review.complete("system", {"x": 1}, "qwen", "key", "ollama", 12000),
                {"ok": True},
            )

        body = json.loads(self.calls[0].content)
        self.assertEqual(body["model"], "qwen")
        self.assertEqual(body["format"], "json")
        self.assertIs(body["think"], False)
        self.assertFalse(body["stream"])
        self.assertEqual(body["options"], {"num_ctx": 16384, "temperature": 0, "num_predict": 12000})
