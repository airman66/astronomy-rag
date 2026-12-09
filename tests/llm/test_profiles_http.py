"""Exercise the seven configured profiles and four protocols over loopback HTTP."""

import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import time
from unittest import IsolatedAsyncioTestCase

from app.llm.client import LLMClient
from app.llm.errors import LLMNotConfigured
from app.llm.profiles import profile_from_env

ANSWER = '{"mode":"general"}'


class ProviderFixture(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        status = 200
        match self.path:
            case "/oauth":
                status = 200 if self.headers.get("Authorization") == "Basic fixture-key" else 401
                body = {"access_token": "fixture-token", "expires_at": int((time() + 120) * 1000)}
            case "/gigachat":
                status = 200 if self.headers.get("Authorization") == "Bearer fixture-token" else 401
                body = {"choices": [{"message": {"content": ANSWER}, "finish_reason": "stop"}]}
            case "/openai_responses":
                body = {
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": ANSWER}]}],
                    "usage": {"input_tokens": 2, "output_tokens": 3},
                }
            case "/anthropic_messages":
                body = {
                    "content": [{"type": "text", "text": ANSWER}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 2, "output_tokens": 3},
                }
            case "/ollama_chat":
                body = {
                    "message": {"content": ANSWER},
                    "done_reason": "stop",
                    "prompt_eval_count": 2,
                    "eval_count": 3,
                }
            case "/openai_chat":
                body = {
                    "choices": [{"message": {"content": ANSWER}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                }
            case "/401" | "/402" | "/403":
                status = int(self.path[1:])
                body = {"error": "fixture upstream body", "usage": {"completion_tokens": 3}}
            case _:
                status, body = 404, {}
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        pass


class ProviderProfilesHTTPTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), ProviderFixture)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_address[1]}"

    async def test_all_profiles_and_protocols_decode_a_live_local_response(self):
        for provider, settings in (
            ("deepseek", {"DEEPSEEK_API_KEY": "fixture-key"}),
            ("runpod", {"RUNPOD_API_KEY": "fixture-key", "RUNPOD_ENDPOINT_ID": "fixture"}),
            ("cloud_ru", {"CLOUD_RU_API_KEY": "fixture-key", "CLOUD_RU_MODEL": "fixture"}),
            ("openrouter", {"OPENROUTER_API_KEY": "fixture-key", "OPENROUTER_MODEL": "fixture"}),
            ("gigachat", {"GIGACHAT_API_KEY": "fixture-key", "GIGACHAT_MODEL": "fixture"}),
            ("ollama", {"OLLAMA_API_KEY": "fixture-key", "OLLAMA_API_TYPE": "ollama_chat"}),
            (
                "custom",
                {
                    "CUSTOM_MODEL": "fixture",
                    "CUSTOM_API_TYPE": "anthropic_messages",
                    "CUSTOM_ENDPOINT": self.base,
                    "CUSTOM_AUTH_TYPE": "none",
                },
            ),
        ):
            with self.subTest(provider=provider):
                profile = profile_from_env({"ASSISTANT_PROVIDER": provider, **settings})
                path = "gigachat" if provider == "gigachat" else profile.api_type
                client = LLMClient(
                    replace(profile, endpoint=f"{self.base}/{path}", oauth_url=f"{self.base}/oauth")
                )
                try:
                    completion = await client.complete("Fixture system", {"question": "Fixture question"})
                finally:
                    await client.aclose()
                self.assertEqual(completion.data, {"mode": "general"})
                self.assertEqual((completion.provider, completion.api_type), (provider, profile.api_type))

    async def test_auth_and_balance_errors_keep_status_without_upstream_body(self):
        profile = profile_from_env({"DEEPSEEK_API_KEY": "fixture-key"})
        for status in (401, 402, 403):
            with self.subTest(status=status):
                client = LLMClient(replace(profile, endpoint=f"{self.base}/{status}"))
                try:
                    with self.assertRaises(LLMNotConfigured) as raised:
                        await client.complete("Fixture system", {})
                finally:
                    await client.aclose()
                self.assertEqual(raised.exception.status, status)
                self.assertEqual(raised.exception.usage, {"completion_tokens": 3})
                self.assertNotIn("fixture upstream body", str(raised.exception))
