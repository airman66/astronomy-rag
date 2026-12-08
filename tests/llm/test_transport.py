"""Unit and local-proxy tests for the shared LLM transport."""

from __future__ import annotations

import asyncio
import json
import os
import ssl
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from unittest.mock import patch

import httpx

from app.llm.transport import (
    LLMConfigurationError,
    LLMSSLError,
    LLMTransport,
    LLMTransportError,
    ProxySelection,
    is_loopback_url,
    select_proxy,
)


class ProxySelectionTests(unittest.TestCase):
    def test_empty_environment_keeps_httpx_defaults(self):
        self.assertEqual(select_proxy("deepseek", environ={}), ProxySelection("env"))

    def test_global_proxy_is_used(self):
        selection = select_proxy("deepseek", environ={"LLM_PROXY_URL": " http://proxy:8080 "})
        self.assertEqual(selection, ProxySelection("proxy", "http://proxy:8080"))

    def test_provider_override_wins_over_global(self):
        selection = select_proxy(
            "deepseek",
            environ={
                "LLM_PROXY_URL": "http://global:8080",
                "DEEPSEEK_PROXY_URL": "socks5://user:pass@proxy:1080",
            },
        )
        self.assertEqual(selection, ProxySelection("proxy", "socks5://user:pass@proxy:1080"))

    def test_empty_provider_override_falls_back_to_global(self):
        selection = select_proxy(
            "deepseek",
            environ={"LLM_PROXY_URL": "http://global:8080", "DEEPSEEK_PROXY_URL": "  "},
        )
        self.assertEqual(selection, ProxySelection("proxy", "http://global:8080"))

    def test_direct_is_case_insensitive(self):
        for value in ("direct", "DIRECT", " Direct "):
            with self.subTest(value=value):
                self.assertEqual(
                    select_proxy("deepseek", environ={"LLM_PROXY_URL": value}),
                    ProxySelection("direct"),
                )

    def test_explicit_argument_wins_over_environment(self):
        selection = select_proxy(
            "deepseek",
            proxy="http://explicit:8080",
            environ={"DEEPSEEK_PROXY_URL": "http://env:8080"},
        )
        self.assertEqual(selection, ProxySelection("proxy", "http://explicit:8080"))

    def test_blank_explicit_argument_uses_environment(self):
        selection = select_proxy(
            "deepseek", proxy=" ", environ={"DEEPSEEK_PROXY_URL": "socks5://env:1080"}
        )
        self.assertEqual(selection, ProxySelection("proxy", "socks5://env:1080"))

    def test_https_and_socks5_proxies_are_accepted(self):
        for proxy in ("https://proxy:8443", "socks5://proxy:1080", "socks5h://proxy:1080"):
            with self.subTest(proxy=proxy):
                self.assertEqual(
                    select_proxy("custom", proxy=proxy),
                    ProxySelection("proxy", proxy),
                )

    def test_invalid_proxy_scheme_is_rejected(self):
        with self.assertRaises(LLMConfigurationError):
            select_proxy("deepseek", proxy="ftp://proxy:21")

    def test_proxy_without_host_is_rejected(self):
        with self.assertRaises(LLMConfigurationError):
            select_proxy("deepseek", proxy="http:///missing-host")

    def test_invalid_proxy_url_does_not_expose_credentials(self):
        for proxy in (
            "http://proxy-user:proxy-secret@",
            "http://proxy-user:proxy-secret@proxy:not-a-port",
            "http://[::1",
        ):
            with self.subTest(proxy=proxy):
                with self.assertRaises(LLMConfigurationError) as raised:
                    select_proxy("deepseek", proxy=proxy)
                self.assertIsNone(raised.exception.__cause__)
                self.assertNotIn("proxy-secret", str(raised.exception))
                self.assertNotIn("proxy-user", str(raised.exception))

    def test_repr_hides_proxy_credentials(self):
        selection = select_proxy("deepseek", proxy="http://user:secret@proxy:8080")
        self.assertNotIn("secret", repr(selection))
        self.assertNotIn("user", repr(selection))


class LoopbackTests(unittest.TestCase):
    def test_loopback_destinations(self):
        for url in (
            "http://localhost:8080/v1",
            "http://LOCALHOST/v1",
            "http://localhost./v1",
            "http://app.localhost/v1",
            "http://127.0.0.1/v1",
            "http://127.1.2.3/v1",
            "http://[::1]:8080/v1",
            "http://[::ffff:127.0.0.1]/v1",
        ):
            with self.subTest(url=url):
                self.assertTrue(is_loopback_url(url))

    def test_non_loopback_destinations(self):
        for url in (
            "http://example.com/v1",
            "https://8.8.8.8/v1",
            "http://0.0.0.0:8080/v1",
            "http://localhost.evil/v1",
            "not a url",
        ):
            with self.subTest(url=url):
                self.assertFalse(is_loopback_url(url))


class TLSConfigurationTests(unittest.TestCase):
    def test_environment_ca_survives_direct_and_explicit_proxy_routing(self):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        env = {"SSL_CERT_FILE": "/fixture/root.pem", "SSL_CERT_DIR": "/fixture/roots"}
        cases = (
            (None, "http://localhost:9000", "direct"),
            ("direct", "https://llm.example", "direct"),
            ("http://proxy.example:8080", "https://llm.example", "proxy"),
            ("https://proxy.example:8443", "https://llm.example", "proxy"),
        )
        for proxy, endpoint, route in cases:
            with (
                self.subTest(proxy=proxy, endpoint=endpoint),
                patch.dict(os.environ, env, clear=True),
                patch("app.llm.transport.ssl.create_default_context", return_value=context) as make_context,
                patch("app.llm.transport.httpx.Client") as http,
            ):
                http.return_value.post.return_value = httpx.Response(200)
                with LLMTransport(provider="test", proxy=proxy) as transport:
                    self.assertEqual(transport._client_key(endpoint), route)
                    transport.post_sync(endpoint)
                make_context.assert_called_once_with(cafile=env["SSL_CERT_FILE"], capath=None)
                kwargs = http.call_args.kwargs
                self.assertIs(kwargs["verify"], context)
                self.assertFalse(kwargs["trust_env"])
                if isinstance(proxy, str) and proxy.startswith("https:"):
                    self.assertIs(kwargs["proxy"].ssl_context, context)

    def test_ca_dir_is_used_without_file_and_explicit_destination_ca_wins(self):
        env = {"SSL_CERT_DIR": "/fixture/roots"}
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with (
            patch.dict(os.environ, env, clear=True),
            patch("app.llm.transport.ssl.create_default_context", return_value=context) as make_context,
        ):
            self.assertIs(LLMTransport(provider="test", proxy="direct").verify, context)
            make_context.assert_called_once_with(cafile=None, capath=env["SSL_CERT_DIR"])
            make_context.reset_mock()
            self.assertIs(LLMTransport(provider="test", proxy="direct", verify=context).verify, context)
            make_context.assert_not_called()

    def test_bad_ca_configuration_hides_file_path(self):
        with (
            patch.dict(os.environ, {"SSL_CERT_FILE": "/fixture/internal.pem"}, clear=True),
            patch("app.llm.transport.ssl.create_default_context", side_effect=OSError("/fixture/internal.pem")),
            self.assertRaisesRegex(LLMConfigurationError, r"^Invalid SSL_CERT_FILE for LLM transport$"),
        ):
            LLMTransport(provider="test")


class InjectedAsyncClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_json_post_uses_injected_client(self):
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["method"] = request.method
            seen["url"] = str(request.url)
            seen["authorization"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"ok": True})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="test-provider", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            response = await transport.post(
                "http://llm.invalid/v1/chat/completions",
                headers={"Authorization": "Bearer test-token"},
                json={"message": "hello"},
            )
        finally:
            await transport.aclose()

        self.assertEqual(response.json(), {"ok": True})
        self.assertEqual(seen["method"], "POST")
        self.assertEqual(seen["url"], "http://llm.invalid/v1/chat/completions")
        self.assertEqual(seen["authorization"], "Bearer test-token")
        self.assertEqual(seen["body"], {"message": "hello"})
        self.assertFalse(client.is_closed)
        await client.aclose()

    async def test_network_error_keeps_class_without_leaking_details(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                "http://proxy-user:proxy-secret@llm.invalid/v1?prompt=hidden"
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="test-provider",
            api_type="openai_chat",
            async_client=client,
            environ={},
        )
        try:
            with self.assertRaises(LLMTransportError) as raised:
                await transport.post(
                    "http://llm.invalid/v1",
                    headers={"Authorization": "Bearer header-secret"},
                    json={"prompt": "hidden"},
                )
        finally:
            await transport.aclose()
            await client.aclose()

        error = raised.exception
        self.assertNotIsInstance(error, LLMSSLError)
        self.assertEqual(error.error_class, "ConnectError")
        self.assertEqual(error.provider, "test-provider")
        self.assertEqual(error.api_type, "openai_chat")
        for secret in ("proxy-secret", "proxy-user", "header-secret", "hidden", "llm.invalid"):
            self.assertNotIn(secret, str(error))

    async def test_ssl_error_is_distinct_from_other_network_errors(self):
        def handler(request: httpx.Request) -> httpx.Response:
            error = httpx.ConnectError("connection failed")
            error.__cause__ = ssl.SSLCertVerificationError(
                "certificate verify failed: https://secret.invalid"
            )
            raise error

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="qwen", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            with self.assertRaises(LLMSSLError) as raised:
                await transport.post("https://llm.invalid/v1", json={})
        finally:
            await transport.aclose()
            await client.aclose()

        self.assertEqual(raised.exception.error_class, "SSLError")
        self.assertNotIn("secret", str(raised.exception))

    async def test_raw_ssl_error_is_wrapped(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise ssl.SSLError("tls failed at https://secret.invalid")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="qwen", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            with self.assertRaises(LLMSSLError) as raised:
                await transport.post("https://llm.invalid/v1", json={})
        finally:
            await transport.aclose()
            await client.aclose()

        self.assertEqual(raised.exception.error_class, "SSLError")
        self.assertNotIn("secret", str(raised.exception))

    async def test_http_status_and_retry_after_are_left_to_the_caller(self):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    429, headers={"Retry-After": "7"}, json={"error": "rate limited"}
                )
            )
        )
        transport = LLMTransport(
            provider="test-provider", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            response = await transport.post("http://llm.invalid/v1", json={})
        finally:
            await transport.aclose()
            await client.aclose()

        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], "7")

    async def test_non_positive_timeout_does_not_call_the_client(self):
        called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="test-provider", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            with self.assertRaises(LLMTransportError) as raised:
                await transport.post("http://llm.invalid/v1", timeout=0)
        finally:
            await transport.aclose()
            await client.aclose()

        self.assertEqual(raised.exception.error_class, "Timeout")
        self.assertFalse(called)
        self.assertNotIn("llm.invalid", str(raised.exception))

    async def test_accepts_httpx_timeout_override(self):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        )
        transport = LLMTransport(
            provider="test-provider", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            response = await transport.post(
                "http://llm.invalid/v1", json={}, timeout=httpx.Timeout(2.0)
            )
        finally:
            await transport.aclose()
            await client.aclose()
        self.assertEqual(response.status_code, 200)

    async def test_legacy_post_without_data_keyword_is_supported(self):
        class LegacyPost:
            seen: tuple[str, Any, Any, Any] | None = None

            async def post(self, url: str, *, headers: Any, json: Any, timeout: Any) -> httpx.Response:
                self.seen = (url, headers, json, timeout)
                return httpx.Response(200, json={"ok": True})

        legacy = LegacyPost()
        transport = LLMTransport(
            provider="legacy",
            api_type="openai_chat",
            async_client=cast(httpx.AsyncClient, legacy),
            environ={},
        )
        try:
            response = await transport.post(
                "http://llm.invalid/v1", headers={"X-Test": "1"}, json={"x": 1}
            )
        finally:
            await transport.aclose()
        self.assertEqual(response.status_code, 200)
        self.assertIsNotNone(legacy.seen)
        assert legacy.seen is not None
        self.assertEqual(legacy.seen[:3], ("http://llm.invalid/v1", {"X-Test": "1"}, {"x": 1}))
        self.assertIsInstance(legacy.seen[3], httpx.Timeout)

    async def test_client_constructor_error_is_sanitized(self):
        for error in (
            ValueError("http://proxy-user:proxy-secret@proxy:8080"),
            RuntimeError("SOCKS support is unavailable for http://proxy-user:proxy-secret@proxy:1080"),
        ):
            with self.subTest(error=type(error).__name__):
                transport = LLMTransport(provider="gigachat", environ={})
                try:
                    with patch("app.llm.transport.httpx.AsyncClient", side_effect=error):
                        with self.assertRaises(LLMConfigurationError) as raised:
                            await transport.post("http://llm.invalid/v1", json={})
                finally:
                    await transport.aclose()
                self.assertIsNone(raised.exception.__cause__)
                self.assertNotIn("proxy-secret", str(raised.exception))
                self.assertNotIn("proxy-user", str(raised.exception))

    async def test_cancellation_is_not_wrapped_and_is_logged(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(1)
            return httpx.Response(200, json={})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="test-provider", api_type="openai_chat", async_client=client, environ={}
        )
        try:
            with self.assertLogs("app.llm.transport", level="INFO") as captured:
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        transport.post("http://llm.invalid/v1", json={}), timeout=0.01
                    )
        finally:
            await transport.aclose()
            await client.aclose()
        self.assertTrue(any("error=CancelledError" in line for line in captured.output))

    async def test_log_contains_only_operational_fields(self):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        )
        transport = LLMTransport(
            provider="test-provider",
            api_type="openai_chat",
            async_client=client,
            environ={},
        )
        try:
            with self.assertLogs("app.llm.transport", level="INFO") as captured:
                await transport.post(
                    "http://llm.invalid/v1",
                    headers={"Authorization": "Bearer log-secret"},
                    json={"prompt": "hidden"},
                )
        finally:
            await transport.aclose()
            await client.aclose()

        self.assertEqual(len(captured.output), 1)
        line = captured.output[0]
        self.assertIn("provider=test-provider", line)
        self.assertIn("api_type=openai_chat", line)
        self.assertIn("duration_ms=", line)
        self.assertIn("status=200", line)
        for secret in ("log-secret", "hidden", "llm.invalid", "Authorization"):
            self.assertNotIn(secret, line)

    async def test_error_log_contains_only_operational_fields(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("http://proxy-user:proxy-secret@llm.invalid")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="test-provider",
            api_type="openai_chat",
            async_client=client,
            environ={},
        )
        try:
            with self.assertLogs("app.llm.transport", level="INFO") as captured:
                with self.assertRaises(LLMTransportError):
                    await transport.post(
                        "http://llm.invalid/v1",
                        headers={"Authorization": "Bearer log-secret"},
                        json={"prompt": "hidden"},
                    )
        finally:
            await transport.aclose()
            await client.aclose()

        self.assertEqual(len(captured.output), 1)
        line = captured.output[0]
        self.assertIn("provider=test-provider", line)
        self.assertIn("api_type=openai_chat", line)
        self.assertIn("status=-", line)
        self.assertIn("error=ConnectError", line)
        for secret in ("proxy-secret", "proxy-user", "log-secret", "hidden", "llm.invalid"):
            self.assertNotIn(secret, line)


class InjectedSyncClientTests(unittest.TestCase):
    def test_form_post_uses_injected_client(self):
        seen: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["body"] = request.content.decode()
            seen["rquid"] = request.headers.get("rquid")
            return httpx.Response(200, json={"access_token": "token"})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="gigachat", api_type="oauth", sync_client=client, environ={}
        )
        try:
            response = transport.post_sync(
                "https://oauth.invalid/api/v2/oauth",
                headers={"RqUID": "request-id"},
                data={"scope": "GIGACHAT_API_PERS"},
            )
        finally:
            transport.close()

        self.assertEqual(response.json(), {"access_token": "token"})
        self.assertIn("scope=GIGACHAT_API_PERS", seen["body"])
        self.assertEqual(seen["rquid"], "request-id")
        self.assertFalse(client.is_closed)
        client.close()

    def test_sync_network_error_is_wrapped(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("http://user:secret@llm.invalid")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        transport = LLMTransport(
            provider="test-provider", api_type="openai_chat", sync_client=client, environ={}
        )
        try:
            with self.assertRaises(LLMTransportError) as raised:
                transport.post_sync("http://llm.invalid/v1", json={})
        finally:
            transport.close()
            client.close()

        self.assertEqual(raised.exception.error_class, "ConnectError")
        self.assertNotIn("secret", str(raised.exception))


class _RecordingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    records: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        type(self).records.append(
            {"path": self.path, "body": body, "headers": dict(self.headers)}
        )
        if self.path.endswith("/redirect"):
            self.send_response(307)
            self.send_header("Location", "/final")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        payload = json.dumps({"ok": True, "path": self.path}).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass


class LocalHTTPProxyTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
        cls.server.daemon_threads = True
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self) -> None:
        _RecordingHandler.records.clear()

    async def test_explicit_proxy_receives_absolute_target(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            proxy=f"http://127.0.0.1:{self.port}",
            environ={},
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post(
                "http://llm-proxy.invalid/v1/chat/completions", json={"x": 1}
            )
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            _RecordingHandler.records[0]["path"],
            "http://llm-proxy.invalid/v1/chat/completions",
        )

    async def test_provider_override_wins_over_global_proxy(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={
                "DEEPSEEK_PROXY_URL": f"http://127.0.0.1:{self.port}",
                "LLM_PROXY_URL": "http://127.0.0.1:1",
            },
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post("http://llm-priority.invalid/v1", json={})
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            _RecordingHandler.records[0]["path"], "http://llm-priority.invalid/v1"
        )

    async def test_loopback_bypasses_explicit_proxy(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            proxy="http://127.0.0.1:1",
            environ={},
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post(
                f"http://127.0.0.1:{self.port}/direct", json={"x": 1}
            )
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(_RecordingHandler.records[0]["path"], "/direct")

    async def test_direct_ignores_standard_environment_proxy(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={"LLM_PROXY_URL": "direct"},
            read_timeout=3,
            connect_timeout=3,
        )
        env = {
            "HTTP_PROXY": f"http://127.0.0.1:{self.port}",
            "http_proxy": f"http://127.0.0.1:{self.port}",
            "HTTPS_PROXY": "",
            "https_proxy": "",
            "ALL_PROXY": "",
            "all_proxy": "",
            "NO_PROXY": "",
            "no_proxy": "",
        }
        try:
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(LLMTransportError):
                    await transport.post("http://llm-direct.invalid/v1", json={})
        finally:
            await transport.aclose()

        self.assertEqual(_RecordingHandler.records, [])

    async def test_trust_env_false_disables_standard_environment_proxy(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={},
            trust_env=False,
            read_timeout=3,
            connect_timeout=3,
        )
        env = {
            "HTTP_PROXY": f"http://127.0.0.1:{self.port}",
            "http_proxy": f"http://127.0.0.1:{self.port}",
            "HTTPS_PROXY": "",
            "https_proxy": "",
            "ALL_PROXY": "",
            "all_proxy": "",
            "NO_PROXY": "",
            "no_proxy": "",
        }
        try:
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(LLMTransportError):
                    await transport.post("http://llm-trust-env.invalid/v1", json={})
        finally:
            await transport.aclose()

        self.assertEqual(_RecordingHandler.records, [])

    async def test_explicit_proxy_wins_over_trust_env_false(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            proxy=f"http://127.0.0.1:{self.port}",
            environ={},
            trust_env=False,
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post("http://llm-explicit.invalid/v1", json={})
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            _RecordingHandler.records[0]["path"], "http://llm-explicit.invalid/v1"
        )

    async def test_standard_environment_proxy_is_used_when_llm_proxy_is_empty(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={"LLM_PROXY_URL": "", "DEEPSEEK_PROXY_URL": ""},
            read_timeout=5,
            connect_timeout=5,
        )
        env = {
            "HTTP_PROXY": f"http://127.0.0.1:{self.port}",
            "http_proxy": f"http://127.0.0.1:{self.port}",
            "HTTPS_PROXY": "",
            "https_proxy": "",
            "ALL_PROXY": "",
            "all_proxy": "",
            "NO_PROXY": "",
            "no_proxy": "",
        }
        try:
            with patch.dict(os.environ, env, clear=False):
                response = await transport.post(
                    "http://llm-env.invalid/v1/chat/completions", json={"x": 1}
                )
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            _RecordingHandler.records[0]["path"],
            "http://llm-env.invalid/v1/chat/completions",
        )

    async def test_no_proxy_bypasses_standard_environment_proxy(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={},
            read_timeout=3,
            connect_timeout=3,
        )
        env = {
            "HTTP_PROXY": f"http://127.0.0.1:{self.port}",
            "http_proxy": f"http://127.0.0.1:{self.port}",
            "HTTPS_PROXY": "",
            "https_proxy": "",
            "ALL_PROXY": "",
            "all_proxy": "",
            "NO_PROXY": "llm-noproxy.invalid",
            "no_proxy": "llm-noproxy.invalid",
        }
        try:
            with patch.dict(os.environ, env, clear=False):
                with self.assertRaises(LLMTransportError):
                    await transport.post("http://llm-noproxy.invalid/v1", json={})
        finally:
            await transport.aclose()

        self.assertEqual(_RecordingHandler.records, [])

    async def test_follow_redirects_parameter(self):
        target = f"http://127.0.0.1:{self.port}/redirect"
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={},
            follow_redirects=True,
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post(target, json={"x": 1})
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [record["path"] for record in _RecordingHandler.records],
            ["/redirect", "/final"],
        )

    async def test_follow_redirects_is_disabled_by_default(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={},
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post(
                f"http://127.0.0.1:{self.port}/redirect", json={"x": 1}
            )
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 307)
        self.assertEqual(
            [record["path"] for record in _RecordingHandler.records], ["/redirect"]
        )

    async def test_limits_are_passed_to_the_client(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            environ={},
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
            read_timeout=5,
            connect_timeout=5,
        )
        try:
            response = await transport.post(
                f"http://127.0.0.1:{self.port}/limited", json={"x": 1}
            )
        finally:
            await transport.aclose()

        self.assertEqual(response.status_code, 200)

    async def test_proxy_failure_does_not_leak_credentials(self):
        transport = LLMTransport(
            provider="deepseek",
            api_type="openai_chat",
            proxy="http://proxy-user:proxy-secret@127.0.0.1:1",
            environ={},
            read_timeout=2,
            connect_timeout=2,
        )
        try:
            with self.assertLogs("app.llm.transport", level="INFO") as captured:
                with self.assertRaises(LLMTransportError) as raised:
                    await transport.post(
                        "http://llm-fail.invalid/v1",
                        headers={"Authorization": "Bearer header-secret"},
                        json={"prompt": "hidden"},
                    )
        finally:
            await transport.aclose()

        message = str(raised.exception)
        for secret in (
            "proxy-user",
            "proxy-secret",
            "header-secret",
            "hidden",
            "llm-fail.invalid",
        ):
            self.assertNotIn(secret, message)
            for line in captured.output:
                self.assertNotIn(secret, line)


if __name__ == "__main__":
    unittest.main()
