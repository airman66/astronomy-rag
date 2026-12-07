"""Translation and review calls keep their wire parameters and retry policy."""

import json
import unittest
from unittest.mock import call, patch

import httpx

from app.llm.transport import LLMTransport
from app.pipeline import translate
from scripts.translation_review import review


class TranslationTransportTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(translate, "CACHE", {}))
        self.enterContext(patch.object(translate, "write_json"))
        self.sleep = self.enterContext(patch.object(translate.time, "sleep"))
        self.calls: list[httpx.Request] = []

    def patched_transport(self, handler) -> LLMTransport:
        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))
        return LLMTransport(provider="deepseek", api_type="openai_chat", sync_client=http)

    def test_auth_failure_is_not_retried_and_body_is_not_leaked(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return httpx.Response(401, json={"error": {"message": "secret account detail"}})

        with patch.object(translate, "LLMTransport", return_value=self.patched_transport(handler)):
            with self.assertRaises(translate.AssistantNotConfigured) as raised:
                translate.translate_batch(
                    [{"id": "a", "text": "Star", "context": "term:star"}], "bad-key"
                )

        self.assertEqual(len(self.calls), 1)
        self.assertEqual(raised.exception.status, 401)
        self.assertNotIn("secret account detail", str(raised.exception))

    def test_server_error_retries_five_times(self):
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            return httpx.Response(500, text="provider secret")

        with patch.object(translate, "LLMTransport", return_value=self.patched_transport(handler)):
            with self.assertRaises(RuntimeError) as raised:
                translate.translate_batch(
                    [{"id": "a", "text": "Star", "context": "term:star"}], "unit-test-key"
                )

        self.assertEqual(len(self.calls), 5)
        self.assertEqual(str(raised.exception), "Batch failed after retries: HTTP 500")
        self.assertEqual(self.sleep.call_args_list, [call(1), call(2), call(4), call(8), call(16)])


class ReviewTransportTests(unittest.TestCase):
    def setUp(self):
        self.calls: list[httpx.Request] = []

    def patched_transport(self, provider: str, api_type: str) -> LLMTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.calls.append(request)
            content = {"ok": True} if api_type == "ollama_chat" else {"items": []}
            envelope = (
                {"message": {"content": json.dumps(content)}}
                if api_type == "ollama_chat"
                else {"choices": [{"message": {"content": json.dumps(content)}}]}
            )
            return httpx.Response(200, json=envelope)

        http = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))
        return LLMTransport(provider=provider, api_type=api_type, sync_client=http)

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
        self.assertEqual(
            body["options"], {"num_ctx": 16384, "temperature": 0, "num_predict": 12000}
        )
