"""Reusable HTTP transport for LLM providers.

The transport owns connection pools, proxy selection and timeout defaults.  It
returns HTTP responses unchanged so callers keep control over status handling,
``Retry-After`` and response parsing.  Network failures are wrapped in
:class:`LLMTransportError` with the original httpx class name preserved for
retry policies; raw exceptions are never chained because their messages can
contain request URLs, proxy credentials and headers.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import os
import ssl
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NoReturn
from urllib.parse import urlsplit

import httpx

log = logging.getLogger(__name__)

ProxyMode = Literal["env", "direct", "proxy"]
_PROXY_SCHEMES = frozenset({"http", "https", "socks5", "socks5h"})


class LLMConfigurationError(Exception):
    """Invalid local transport configuration."""


class LLMTransportError(Exception):
    """Network failure with a retry-safe class name and optional HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        api_type: str,
        error_class: str,
        status: int | None = None,
        retry_after: str | None = None,
    ) -> None:
        """Initialize the llmtransport error with its configured dependencies."""
        super().__init__(message)
        self.provider = provider
        self.api_type = api_type
        self.error_class = error_class
        self.status = status
        self.retry_after = retry_after


class LLMSSLError(LLMTransportError):
    """TLS failure, kept separate for callers that must not retry it."""


@dataclass(frozen=True)
class ProxySelection:
    """The proxy routing decision for one configured provider."""
    mode: ProxyMode
    url: str | None = field(default=None, repr=False)


def select_proxy(
    provider: str,
    *,
    proxy: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> ProxySelection:
    """Resolve an explicit proxy, a provider override, ``LLM_PROXY_URL`` or env.

    Empty variables are ignored.  ``direct`` disables both explicit and
    environment routing.  When nothing is configured the standard httpx
    environment variables (``HTTP_PROXY``, ``HTTPS_PROXY``, ``NO_PROXY``, ...)
    remain in effect.
    """
    if proxy is not None and proxy.strip():
        return _explicit_proxy(proxy)

    env = os.environ if environ is None else environ
    suffix = "".join(ch if ch.isalnum() else "_" for ch in provider).upper()
    candidates = [f"{suffix}_PROXY_URL"] if suffix else []
    candidates.append("LLM_PROXY_URL")
    for name in candidates:
        value = env.get(name, "").strip()
        if value:
            return _explicit_proxy(value)
    return ProxySelection("env")


def _explicit_proxy(value: str) -> ProxySelection:
    value = value.strip()
    if value.casefold() == "direct":
        return ProxySelection("direct")
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        parsed.port
        httpx.URL(value)
    except (ValueError, httpx.InvalidURL):
        raise LLMConfigurationError("Invalid LLM proxy URL") from None
    if parsed.scheme.casefold() not in _PROXY_SCHEMES or not host:
        raise LLMConfigurationError("Invalid LLM proxy URL") from None
    return ProxySelection("proxy", value)


def is_loopback_url(url: str) -> bool:
    """Return True for localhost and loopback IPv4/IPv6 destinations."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    host = host.rstrip(".").casefold()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    return isinstance(address, ipaddress.IPv6Address) and bool(
        address.ipv4_mapped and address.ipv4_mapped.is_loopback
    )


def _is_ssl_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ssl.SSLError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def _environment_ssl_context() -> ssl.SSLContext | None:
    # Match HTTPX's CA precedence independently of environment proxy routing.
    cafile = os.getenv("SSL_CERT_FILE")
    capath = os.getenv("SSL_CERT_DIR") if not cafile else None
    if not cafile and not capath:
        return None
    try:
        return ssl.create_default_context(cafile=cafile or None, capath=capath)
    except (OSError, ValueError):
        variable = "SSL_CERT_FILE" if cafile else "SSL_CERT_DIR"
        raise LLMConfigurationError(f"Invalid {variable} for LLM transport") from None


class LLMTransport:
    """Async and sync HTTP client pool scoped to one LLM provider."""

    def __init__(
        self,
        *,
        provider: str,
        api_type: str = "",
        proxy: str | None = None,
        verify: bool | ssl.SSLContext | str = True,
        read_timeout: float = 60.0,
        connect_timeout: float = 5.0,
        trust_env: bool = True,
        limits: httpx.Limits | None = None,
        follow_redirects: bool = False,
        async_client: httpx.AsyncClient | None = None,
        sync_client: httpx.Client | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the llmtransport with its configured dependencies."""
        if not math.isfinite(read_timeout) or read_timeout <= 0:
            raise LLMConfigurationError("LLM read timeout must be positive")
        if not math.isfinite(connect_timeout) or connect_timeout <= 0:
            raise LLMConfigurationError("LLM connect timeout must be positive")
        self.provider = provider
        self.api_type = api_type
        self.proxy = select_proxy(provider, proxy=proxy, environ=environ)
        proxy_url = self.proxy.url
        https_proxy = proxy_url is not None and urlsplit(proxy_url).scheme.casefold() == "https"
        environment_ca = _environment_ssl_context() if verify is True or https_proxy else None
        self.verify = environment_ca if verify is True and environment_ca is not None else verify
        self._proxy_ssl_context = environment_ca if https_proxy else None
        self.read_timeout = read_timeout
        self.connect_timeout = connect_timeout
        self.trust_env = trust_env
        self.limits = limits
        self.follow_redirects = follow_redirects
        self._default_timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self._async_injected = async_client
        self._sync_injected = sync_client
        # The pool key follows the injected client's own routing. An injected client
        # or a disabled environment ignores HTTP(S)_PROXY/NO_PROXY while building.
        self._trust_env = trust_env and async_client is None and sync_client is None
        self._async_clients: dict[str, httpx.AsyncClient] = {}
        self._sync_clients: dict[str, httpx.Client] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        """Describe the transport without exposing proxy or provider credentials."""
        return (
            f"LLMTransport(provider={self.provider!r}, api_type={self.api_type!r}, "
            f"proxy={self.proxy.mode!r})"
        )

    async def __aenter__(self) -> "LLMTransport":
        """Enter the managed llmtransport scope."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Release the llmtransport resources when the scope exits."""
        await self.aclose()

    def __enter__(self) -> "LLMTransport":
        """Enter the managed llmtransport scope."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the llmtransport resources when the scope exits."""
        self.close()

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        data: Mapping[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        """POST JSON or form data, returning the response without status checks."""
        request_timeout = self._timeout(timeout)
        client = self._async_client_for(url)
        started = time.perf_counter()
        try:
            if data is None:
                response = await client.post(
                    url, headers=headers, json=json, timeout=request_timeout
                )
            else:
                response = await client.post(
                    url, headers=headers, json=json, data=data, timeout=request_timeout
                )
        except asyncio.CancelledError as exc:
            self._log(started, None, type(exc).__name__)
            raise
        except (httpx.HTTPError, ssl.SSLError) as exc:
            self._raise_network_error(exc, started)
        self._log(started, response.status_code, None)
        return response

    def post_sync(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        data: Mapping[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> httpx.Response:
        """Synchronous twin of :meth:`post` for CLIs and batch tools."""
        request_timeout = self._timeout(timeout)
        client = self._sync_client_for(url)
        started = time.perf_counter()
        try:
            if data is None:
                response = client.post(
                    url, headers=headers, json=json, timeout=request_timeout
                )
            else:
                response = client.post(
                    url, headers=headers, json=json, data=data, timeout=request_timeout
                )
        except (httpx.HTTPError, ssl.SSLError) as exc:
            self._raise_network_error(exc, started)
        self._log(started, response.status_code, None)
        return response

    async def aclose(self) -> None:
        """Return the aclose for the current llmtransport operation."""
        with self._lock:
            clients = list(self._async_clients.values())
            self._async_clients.clear()
        for client in clients:
            await client.aclose()

    def close(self) -> None:
        """Close any open resources owned by the llmtransport."""
        with self._lock:
            clients = list(self._sync_clients.values())
            self._sync_clients.clear()
        for client in clients:
            client.close()

    def close_sync_clients(self) -> None:
        """Close pooled synchronous clients, leaving an injected one open."""
        with self._lock:
            clients = list(self._sync_clients.values())
            self._sync_clients.clear()
        for client in clients:
            client.close()

    def _timeout(self, override: float | httpx.Timeout | None) -> httpx.Timeout:
        if override is None:
            return self._default_timeout
        if isinstance(override, httpx.Timeout):
            return override
        if not math.isfinite(override) or override <= 0:
            self._log(time.perf_counter(), None, "Timeout")
            raise LLMTransportError(
                "LLM request deadline exceeded",
                provider=self.provider,
                api_type=self.api_type,
                error_class="Timeout",
            )
        return httpx.Timeout(override, connect=min(self.connect_timeout, override))

    def _client_key(self, url: str) -> str:
        if is_loopback_url(url):
            return "direct"
        if self.proxy.mode == "proxy":
            return "proxy"
        if self.proxy.mode == "direct" or not self._trust_env:
            return "direct"
        return "env"

    def _async_client_for(self, url: str) -> httpx.AsyncClient:
        if self._async_injected is not None:
            return self._async_injected
        key = self._client_key(url)
        with self._lock:
            client = self._async_clients.get(key)
            if client is None:
                client = self._new_async_client(key)
                self._async_clients[key] = client
            return client

    def _sync_client_for(self, url: str) -> httpx.Client:
        if self._sync_injected is not None:
            return self._sync_injected
        key = self._client_key(url)
        with self._lock:
            client = self._sync_clients.get(key)
            if client is None:
                client = self._new_sync_client(key)
                self._sync_clients[key] = client
            return client

    def _client_kwargs(self, key: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "timeout": self._default_timeout,
            "verify": self.verify,
            "trust_env": key == "env",
            "follow_redirects": self.follow_redirects,
        }
        if self.limits is not None:
            kwargs["limits"] = self.limits
        if key == "proxy" and self.proxy.url is not None:
            kwargs["proxy"] = (
                httpx.Proxy(self.proxy.url, ssl_context=self._proxy_ssl_context)
                if self._proxy_ssl_context is not None else self.proxy.url
            )
        return kwargs

    def _new_async_client(self, key: str) -> httpx.AsyncClient:
        try:
            return httpx.AsyncClient(**self._client_kwargs(key))
        except (httpx.InvalidURL, ValueError, ImportError, OSError, RuntimeError):
            raise LLMConfigurationError("Invalid LLM transport configuration") from None

    def _new_sync_client(self, key: str) -> httpx.Client:
        try:
            return httpx.Client(**self._client_kwargs(key))
        except (httpx.InvalidURL, ValueError, ImportError, OSError, RuntimeError):
            raise LLMConfigurationError("Invalid LLM transport configuration") from None

    def _raise_network_error(self, exc: BaseException, started: float) -> NoReturn:
        error_class = "SSLError" if _is_ssl_error(exc) else type(exc).__name__
        status: int | None = None
        retry_after: str | None = None
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            retry_after = exc.response.headers.get("Retry-After")
        self._log(started, status, error_class)
        error_type = LLMSSLError if error_class == "SSLError" else LLMTransportError
        message = f"LLM request failed: HTTP {status}" if status is not None else f"LLM request failed: {error_class}"
        raise error_type(
            message,
            provider=self.provider,
            api_type=self.api_type,
            error_class=error_class,
            status=status,
            retry_after=retry_after,
        ) from None

    def _log(self, started: float, status: int | None, error_class: str | None) -> None:
        duration_ms = (time.perf_counter() - started) * 1000
        level = logging.WARNING if error_class or (status is not None and status >= 400) else logging.INFO
        log.log(
            level,
            "llm request provider=%s api_type=%s duration_ms=%.1f status=%s error=%s",
            self.provider or "-",
            self.api_type or "-",
            duration_ms,
            status if status is not None else "-",
            error_class or "-",
        )
