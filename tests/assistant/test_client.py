import asyncio
import json
import unittest
from typing import cast
from unittest.mock import AsyncMock, Mock, patch

import httpx

from app.llm.client import Completion, LLMClient
from app.llm.errors import LLMNotConfigured, LLMUnavailable
from app.llm.legacy import LLMSettings
from app.llm.profiles import LLMProfile
from app.llm.transport import LLMConfigurationError, LLMTransport
from tests.support.api import ANSWER_PATH, AssistantApiCase
from tests.support.catalog import seed_star


class CompletionTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_qwen_has_independent_thinking_and_token_settings(self):
        def handle(request: httpx.Request) -> httpx.Response:
            self.assertTrue(request.url.path.endswith("/qwen3-32b-awq/openai/v1/chat/completions"))
            payload = json.loads(request.content)
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(payload["max_tokens"], 768)
            self.assertNotIn("reasoning_effort", payload)
            self.assertNotIn("evidence", payload["messages"][0]["content"])
            self.assertIn("evidence", payload["messages"][1]["content"])
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"mode":"term"}'}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12},
                },
            )

        settings = LLMSettings("runpod", "Qwen/Qwen3-32B-AWQ", "test", "qwen3-32b-awq", thinking="disabled")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            model = LLMClient.from_defaults(http, settings)
            completion = await model.complete("system", {"evidence": []})
            self.assertEqual(completion.data, {"mode": "term"})
            self.assertEqual(completion.model, settings.model)
            self.assertEqual(completion.usage["completion_tokens"], 12)

    async def test_truncated_completion_is_not_published(self):
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "length", "message": {"content": "{}"}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 1536},
                },
            )
        )
        settings = LLMSettings("runpod", "glm-5.3", "test", "test-endpoint")
        async with httpx.AsyncClient(transport=transport) as http:
            with self.assertRaises(LLMUnavailable) as raised:
                await LLMClient.from_defaults(http, settings).complete("system", {})
        self.assertEqual(raised.exception.usage["completion_tokens"], 1536)

    async def test_deepseek_request_disables_thinking(self):
        def handle(request: httpx.Request) -> httpx.Response:
            self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
            payload = json.loads(request.content)
            self.assertEqual(payload["thinking"], {"type": "disabled"})
            self.assertEqual(payload["max_tokens"], 768)
            self.assertNotIn("chat_template_kwargs", payload)
            return httpx.Response(
                200,
                json={
                    "model": "deepseek-test",
                    "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
                },
            )

        settings = LLMSettings("deepseek", "deepseek-flash", "test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            completion = await LLMClient.from_defaults(http, settings).complete("system", {})
        self.assertEqual(completion.model, "deepseek-test")
        self.assertEqual(completion.usage, {})

    async def test_glm_uses_its_own_generation_defaults(self):
        def handle(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            self.assertEqual(payload["max_tokens"], 1536)
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertEqual(payload["temperature"], 1.0)
            self.assertEqual(payload["top_p"], 0.95)
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
                },
            )

        settings = LLMSettings("runpod", "glm-5.3", "test", "test-endpoint")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            completion = await LLMClient.from_defaults(http, settings).complete("system", {})
        self.assertEqual(completion.model, "glm-5.3")


def _profile(
    api_type: str = "openai_chat",
    *,
    provider: str = "custom",
    retry_json: bool = False,
    oauth_key: str = "",
    headers: dict[str, str] | None = None,
) -> LLMProfile:
    endpoints = {
        "openai_chat": "https://llm.example/v1/chat/completions",
        "openai_responses": "https://llm.example/v1/responses",
        "anthropic_messages": "https://llm.example/v1/messages",
        "ollama_chat": "https://llm.example/api/chat",
    }
    return LLMProfile(
        provider=provider,
        api_type=api_type,
        endpoint=endpoints[api_type],
        model="test-model",
        max_tokens=128,
        headers={"Authorization": "Bearer test"} if headers is None else headers,
        retry_json=retry_json,
        oauth_key=oauth_key,
    )


def _chat_response(content: str = '{"mode":"term"}', finish_reason: str | None = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "reported-model",
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


class ProviderClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_builds_and_decodes_openai_chat(self):
        seen: dict[str, object] = {}

        def handle(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["authorization"] = request.headers["authorization"]
            seen["body"] = json.loads(request.content)
            return _chat_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="custom", api_type="openai_chat", async_client=http)
            completion = await LLMClient(_profile(), transport=transport).complete(
                "system",
                {"question": "q"},
            )

        self.assertEqual(seen["url"], "https://llm.example/v1/chat/completions")
        self.assertEqual(seen["authorization"], "Bearer test")
        self.assertEqual(
            seen["body"],
            {
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": '{"question":"q"}'},
                ],
                "max_tokens": 128,
                "stream": False,
            },
        )
        self.assertEqual(completion.data, {"mode": "term"})
        self.assertEqual(completion.model, "reported-model")
        self.assertEqual(completion.usage, {"prompt_tokens": 10, "completion_tokens": 5})
        self.assertEqual(completion.provider, "custom")
        self.assertEqual(completion.api_type, "openai_chat")

    async def test_provider_preserves_status_and_usage(self):
        for status in (401, 402):
            with self.subTest(status=status):

                def handle(request: httpx.Request, status: int = status) -> httpx.Response:
                    return httpx.Response(status, json={"usage": {"prompt_tokens": 4}})

                async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
                    transport = LLMTransport(provider="custom", api_type="openai_chat", async_client=http)
                    with self.assertRaises(LLMNotConfigured) as raised:
                        await LLMClient(_profile(), transport=transport).complete("system", {})
                self.assertEqual(raised.exception.status, status)
                self.assertEqual(raised.exception.usage["prompt_tokens"], 4)

    async def test_provider_rejects_redirect_without_retry(self):
        calls = 0

        def handle(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(302, headers={"Location": "https://llm.example/other"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="ollama", api_type="ollama_chat", async_client=http)
            with self.assertRaises(LLMUnavailable):
                await LLMClient(
                    _profile("ollama_chat", provider="ollama", retry_json=True),
                    transport=transport,
                ).complete("system", {})
        self.assertEqual(calls, 1)

    async def test_protocol_final_finish_reasons_are_required(self):
        cases = (
            ("openai_chat", {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}),
            ("openai_responses", {"status": "incomplete", "output": []}),
            ("anthropic_messages", {"content": [], "stop_reason": "max_tokens"}),
            ("ollama_chat", {"message": {"content": ""}, "done_reason": "length"}),
        )
        for api_type, wire in cases:
            with self.subTest(api_type=api_type):
                calls = 0

                def handle(request: httpx.Request, wire: dict = wire) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    return httpx.Response(200, json=wire)

                async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
                    transport = LLMTransport(provider="custom", api_type=api_type, async_client=http)
                    with self.assertRaises(LLMUnavailable):
                        await LLMClient(
                            _profile(api_type, retry_json=True),
                            transport=transport,
                        ).complete("system", {})
                self.assertEqual(calls, 1)

    async def test_ollama_retries_empty_json_with_fixed_instruction(self):
        requests: list[dict] = []

        def handle(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                return httpx.Response(
                    200,
                    json={
                        "message": {"content": ""},
                        "done_reason": "stop",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "message": {"content": '```json\n{"mode":"term"}\n```'},
                    "done_reason": "stop",
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="ollama", api_type="ollama_chat", async_client=http)
            completion = await LLMClient(
                _profile("ollama_chat", provider="ollama", retry_json=True),
                transport=transport,
            ).complete("system", {"question": "q"})

        self.assertEqual(completion.data, {"mode": "term"})
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["messages"][1], requests[1]["messages"][1])
        self.assertEqual(requests[0]["messages"][1]["content"], '{"question":"q"}')
        self.assertIn("Return only one valid JSON object", requests[1]["messages"][0]["content"])

    async def test_ollama_does_not_retry_valid_json_with_wrong_schema(self):
        calls = 0

        def handle(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                json={
                    "message": {"content": '{"unexpected":true}'},
                    "done_reason": "stop",
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="ollama", api_type="ollama_chat", async_client=http)
            completion = await LLMClient(
                _profile("ollama_chat", provider="ollama", retry_json=True),
                transport=transport,
            ).complete("system", {})
        self.assertEqual(completion.data, {"unexpected": True})
        self.assertEqual(calls, 1)

    async def test_ollama_does_not_retry_http_error(self):
        calls = 0

        def handle(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(500, json={"error": "boom"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="ollama", api_type="ollama_chat", async_client=http)
            with self.assertRaises(LLMUnavailable):
                await LLMClient(
                    _profile("ollama_chat", provider="ollama", retry_json=True),
                    transport=transport,
                ).complete("system", {})
        self.assertEqual(calls, 1)

    async def test_profile_without_transport_builds_transport(self):
        def handle(request: httpx.Request) -> httpx.Response:
            return _chat_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="custom", api_type="openai_chat", async_client=http)
            client = LLMClient(_profile())
            with patch("app.llm.client.build_transport", return_value=transport):
                completion = await client.complete("system", {})
        self.assertEqual(completion.data, {"mode": "term"})

    async def test_gigachat_uses_oauth_bearer_on_shared_transport(self):
        seen: dict[str, object] = {}

        def handle(request: httpx.Request) -> httpx.Response:
            seen["authorization"] = request.headers["authorization"]
            return _chat_response()

        class OAuth:
            def __init__(self, transport, key):
                seen["transport"] = transport
                seen["key"] = key

            async def access_token(self) -> str:
                return "bearer-token"

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="gigachat", api_type="openai_chat", async_client=http)
            client = LLMClient(
                _profile(provider="gigachat", oauth_key="basic-key", headers={"Accept": "application/json"}),
                transport=transport,
            )
            with patch("app.llm.wire.GigaChatOAuth", OAuth):
                await client.complete("system", {})

        self.assertEqual(seen["authorization"], "Bearer bearer-token")
        self.assertIs(seen["transport"], transport)
        self.assertEqual(seen["key"], "basic-key")

    async def test_ollama_does_not_retry_invalid_wire_envelope(self):
        calls = 0

        def handle(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={"message": "not-an-object", "done_reason": "stop"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="ollama", api_type="ollama_chat", async_client=http)
            with self.assertRaises(LLMUnavailable):
                await LLMClient(
                    _profile("ollama_chat", provider="ollama", retry_json=True),
                    transport=transport,
                ).complete("system", {})
        self.assertEqual(calls, 1)

    async def test_direct_deadline_exhaustion_skips_the_provider(self):
        calls = 0

        def handle(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _chat_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="custom", api_type="openai_chat", async_client=http)
            client = LLMClient(_profile(), transport=transport)
            with self.assertRaises(TimeoutError):
                await client.complete("system", {}, deadline=asyncio.get_running_loop().time() - 1)
        self.assertEqual(calls, 0)

    async def test_legacy_client_accepts_injected_transport(self):
        def handle(request: httpx.Request) -> httpx.Response:
            self.assertEqual(json.loads(request.content)["response_format"], {"type": "json_object"})
            return _chat_response()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            transport = LLMTransport(provider="deepseek", api_type="openai_chat", async_client=http)
            profile = LLMProfile(
                provider="deepseek",
                api_type="openai_chat",
                endpoint="https://api.deepseek.com/chat/completions",
                model="deepseek-flash",
                max_tokens=768,
                params={"response_format": {"type": "json_object"}, "thinking": {"type": "disabled"}},
                headers={"Authorization": "Bearer test"},
            )
            completion = await LLMClient(profile, transport=transport).complete("system", {})
        self.assertEqual(completion.data, {"mode": "term"})
        self.assertEqual(completion.provider, "deepseek")
        self.assertEqual(completion.api_type, "openai_chat")

    async def test_non_finite_json_text_is_rejected(self):
        for content in ("NaN", "Infinity", '{"mode":"term","coverage":NaN}'):
            with self.subTest(content=content):

                def handle(request: httpx.Request, content: str = content) -> httpx.Response:
                    return _chat_response(content)

                async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
                    transport = LLMTransport(provider="custom", api_type="openai_chat", async_client=http)
                    with self.assertRaises(LLMUnavailable):
                        await LLMClient(_profile(), transport=transport).complete("system", {})

    async def test_internal_read_budget_maps_to_unavailable(self):
        profile = LLMProfile(
            provider="custom",
            api_type="openai_chat",
            endpoint="https://llm.example/v1/chat/completions",
            model="test-model",
            max_tokens=128,
            read_timeout=0.01,
        )
        client = LLMClient(profile, transport=cast(LLMTransport, SlowTransport()))
        with self.assertRaises(LLMUnavailable) as raised:
            await client.complete("system", {})
        self.assertEqual(str(raised.exception), "LLM request failed: Timeout")

    async def test_lazy_transport_configuration_maps_to_not_configured(self):
        client = LLMClient(_profile(), transport=cast(LLMTransport, BrokenTransport()))
        with self.assertRaises(LLMNotConfigured) as raised:
            await client.complete("system", {})
        self.assertIn("proxy", str(raised.exception))


class SlowTransport:
    async def post(self, *args, **kwargs):
        await asyncio.sleep(1)

    async def aclose(self) -> None:
        pass


class BrokenTransport:
    async def post(self, *args, **kwargs):
        raise LLMConfigurationError("Invalid LLM proxy URL")

    async def aclose(self) -> None:
        pass


class ProviderDiagnosticsTests(AssistantApiCase):
    def setUp(self) -> None:
        super().setUp()
        seed_star(self.root)

    def _reply(self, **metadata) -> Completion:
        return Completion(
            {
                "mode": "general",
                "coverage": "complete",
                "article_fallback": "default",
                "article_reference": None,
                "definition_id": None,
                "blocks": [{"text": "Гравитация удерживает планету на орбите.", "evidence_ids": []}],
            },
            "test-model",
            **metadata,
        )

    def _ask_general(self):
        return self.client.post(
            ANSWER_PATH,
            json={"question": "Почему у планет есть орбиты?", "mode": "general"},
        )

    def test_diagnostics_include_provider_after_completion(self):
        self.app.state.llm_client = Mock(
            complete=AsyncMock(
                return_value=self._reply(provider="custom", api_type="openai_chat"),
            )
        )
        body = self._ask_general().json()
        self.assertEqual(body["diagnostics"]["provider"], "custom")
        self.assertEqual(body["diagnostics"]["api_type"], "openai_chat")

    def test_diagnostics_omit_provider_without_completion_metadata(self):
        self.app.state.llm_client = Mock(complete=AsyncMock(return_value=self._reply()))
        body = self._ask_general().json()
        self.assertNotIn("provider", body["diagnostics"])
        self.assertNotIn("api_type", body["diagnostics"])
