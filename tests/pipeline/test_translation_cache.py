"""Translation cache must not conflate identical strings in different contexts."""

import json
import unittest
from typing import Any
from unittest.mock import patch

import httpx

from app.llm.transport import LLMTransport
from app.pipeline import translate


class ScopedTranslationCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache: dict[str, str] = {}
        self.enterContext(patch.object(translate, "CACHE", self.cache))
        self.enterContext(patch.object(translate, "write_json"))
        self.sleeps: list[float] = []
        self.enterContext(
            patch.object(
                translate,
                "TRANSLATION_SPEC",
                translate.TranslationSettings(
                    base_delay=0.0,
                    max_delay=0.0,
                ),
            )
        )

    def test_same_source_in_different_fields_is_translated_separately(self):
        calls: list[httpx.Request] = []
        requests_seen: list[dict[str, Any]] = []
        bodies: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            body: dict[str, Any] = json.loads(request.content)
            bodies.append(body)
            rows: list[dict[str, Any]] = json.loads(body["messages"][1]["content"])["items"]
            requests_seen.extend(rows)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        row["id"]: "Светило" if "stars" in row["context"] else "Звезда"
                                        for row in rows
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as http:
            transport = LLMTransport(provider="deepseek", api_type="openai_chat", sync_client=http)
            with patch.object(translate, "build_transport", return_value=transport):
                items = [
                    {"id": "a", "text": "Star", "context": "article:stars | heading"},
                    {"id": "b", "text": "Star", "context": "term:star | title"},
                ]
                result: dict[str, str] = translate.translate_batch(items, "unit-test-key")
                self.assertEqual(result, {"a": "Светило", "b": "Звезда"})
                again = translate.translate_batch(items, "unit-test-key")
        self.assertEqual(result, again)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(requests_seen), 2)
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(calls[0].headers["authorization"], "Bearer unit-test-key")
        self.assertEqual(bodies[0]["model"], "deepseek-flash")
        self.assertEqual(bodies[0]["temperature"], 0.1)
        self.assertEqual(bodies[0]["thinking"], {"type": "disabled"})
        self.assertEqual(bodies[0]["response_format"], {"type": "json_object"})

    def test_legacy_text_only_cache_entries_are_not_trusted(self):
        translate.CACHE["Star"] = "Устаревший перевод"
        self.assertNotIn(translate.translation_cache_key("Star", "term:star"), translate.CACHE)
        self.assertNotEqual(
            translate.translation_cache_key("Star", "term:1"),
            translate.translation_cache_key("Star", "term:2"),
        )
