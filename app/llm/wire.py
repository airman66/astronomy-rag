"""One transport and one protocol adapter shared by every LLM scenario.

:class:`WireProvider` owns request construction, authorization (including
GigaChat OAuth), status mapping and response decoding for a single profile.
Scenarios build on it and keep their own prompts, budgets and retry policies.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine
from typing import Any

import httpx

from app.llm.errors import (
    LLMNotConfigured,
    LLMUnavailable,
    WireDiagnostics,
    body_usage,
    raise_status,
)
from app.llm.gigachat import GigaChatOAuth
from app.llm.profiles import GIGACHAT_OAUTH_URL, GIGACHAT_SCOPE, LLMProfile
from app.llm.protocols import LLMProvider, LLMResponseError, LLMResult, build_payload, decode_response
from app.llm.transport import LLMConfigurationError, LLMTransport, LLMTransportError

FINAL_FINISH_REASONS: dict[str, frozenset[str | None]] = {
    "openai_chat": frozenset({None, "stop"}),
    "openai_responses": frozenset({"completed"}),
    "anthropic_messages": frozenset({"end_turn", "stop_sequence"}),
    "ollama_chat": frozenset({"stop"}),
}
UNFINISHED_MESSAGE = "Модель не завершила ответ"


def build_transport(profile: LLMProfile, *, connect_timeout: float = 5.0) -> LLMTransport:
    """Transport configured from the profile, including proxy and TLS settings."""
    try:
        explicit = profile.proxy_mode is not None and profile.proxy is not None
        return LLMTransport(
            provider=profile.provider,
            api_type=profile.api_type,
            proxy=profile.proxy if explicit else None,
            verify=profile.ssl_context or True,
            read_timeout=profile.read_timeout,
            connect_timeout=connect_timeout,
        )
    except LLMConfigurationError as exc:
        raise LLMNotConfigured(str(exc)) from None


def _request(
    profile: LLMProfile,
    system: str,
    user: str,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    """The endpoint, body and non-OAuth headers shared by both call styles."""
    body = build_payload(
        profile.api_type,
        profile.model,
        system,
        user,
        profile.max_tokens,
        params=profile.params,
    )
    return profile.endpoint, body, dict(profile.headers)


def _decode(
    profile: LLMProfile,
    response: httpx.Response,
    *,
    allow_missing_finish: bool = False,
) -> LLMResult:
    """Status mapping and response decoding shared by both call styles."""
    if not 200 <= response.status_code < 300:
        raise_status(response, usage=body_usage(response))
    try:
        wire = response.json()
    except ValueError:
        raise LLMUnavailable("LLM request failed: invalid JSON body") from None
    try:
        result = decode_response(profile.api_type, wire, profile.model)
    except LLMResponseError as exc:
        raise LLMUnavailable("Модель вернула некорректный ответ", usage=exc.usage) from None
    except ValueError:
        raise LLMUnavailable("LLM request failed: unsupported API type") from None
    finished = result.finish_reason in FINAL_FINISH_REASONS.get(profile.api_type, frozenset())
    if not finished and not (allow_missing_finish and result.finish_reason is None):
        raise LLMUnavailable(UNFINISHED_MESSAGE, usage=result.usage)
    return result


def _oauth_client(profile: LLMProfile, transport: LLMTransport) -> GigaChatOAuth:
    if not profile.oauth_url and not profile.oauth_scope:
        return GigaChatOAuth(transport, profile.oauth_key)
    return GigaChatOAuth(
        transport,
        profile.oauth_key,
        url=profile.oauth_url or GIGACHAT_OAUTH_URL,
        scope=profile.oauth_scope or GIGACHAT_SCOPE,
    )


def _oauth_failure(exc: BaseException) -> LLMUnavailable:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            raise_status(exc.response, usage=body_usage(exc.response))
        except LLMUnavailable as mapped:
            return mapped
    if isinstance(exc, LLMTransportError):
        return LLMUnavailable(f"LLM request failed: {exc.error_class}")
    return LLMUnavailable("LLM request failed: invalid OAuth response")


class WireProvider(LLMProvider):
    """One HTTP protocol adapter: payload, authorization, status and decoding."""

    def __init__(self, profile: LLMProfile, transport: LLMTransport) -> None:
        """Initialize the wire provider with its configured dependencies."""
        self.profile = profile
        self.transport = transport
        self._oauth: GigaChatOAuth | None = None
        self._oauth_lock = threading.Lock()

    def with_profile(self, profile: LLMProfile) -> WireProvider:
        """The same transport bound to another profile (used for scenario overrides)."""
        return WireProvider(profile, self.transport)

    async def complete(
        self,
        system: str,
        user: str,
        *,
        timeout: float | None = None,
    ) -> LLMResult:
        """Send one protocol request and return the decoded result."""
        endpoint, body, headers = _request(self.profile, system, user)
        try:
            headers = await self._headers(headers)
            response = await self.transport.post(endpoint, headers=headers, json=body, timeout=timeout)
        except LLMConfigurationError as exc:
            raise LLMNotConfigured(str(exc)) from None
        except LLMTransportError as exc:
            raise LLMUnavailable(f"LLM request failed: {exc.error_class}") from None
        return _decode(self.profile, response)

    def _oauth_client(self) -> GigaChatOAuth:
        with self._oauth_lock:
            if self._oauth is None:
                self._oauth = _oauth_client(self.profile, self.transport)
            return self._oauth

    async def _headers(self, headers: dict[str, str]) -> dict[str, str]:
        if not self.profile.oauth_key:
            return headers
        try:
            token = await self._oauth_client().access_token()
        except BaseException as exc:  # mapped below; never echoes the response body
            raise _oauth_failure(exc) from None
        headers["Authorization"] = f"Bearer {token}"
        return headers


class SyncWireProvider:
    """Synchronous twin of :class:`WireProvider` for batch tools.

    The request body comes from the same payload builder and the response goes
    through the same decoder, so both call styles share one protocol contract.
    A profile without OAuth needs no event loop at all.
    """

    def __init__(
        self,
        profile: LLMProfile,
        *,
        transport: LLMTransport | None = None,
    ) -> None:
        """Initialize the sync wire provider with its configured dependencies."""
        self.profile = profile
        self.transport = transport if transport is not None else build_transport(profile)
        self._owns_transport = transport is None
        self._oauth: GigaChatOAuth | None = None
        self._oauth_lock = threading.Lock()

    def with_profile(self, profile: LLMProfile) -> SyncWireProvider:
        """The same transport bound to another profile (used for scenario overrides)."""
        return SyncWireProvider(profile, transport=self.transport)

    def complete(self, system: str, user: str, *, allow_missing_finish: bool = False) -> LLMResult:
        """Send one protocol request and return the decoded result."""
        endpoint, body, headers = _request(self.profile, system, user)
        try:
            headers = self._headers(headers)
            response = self.transport.post_sync(endpoint, headers=headers, json=body)
        except LLMConfigurationError as exc:
            raise LLMNotConfigured(str(exc)) from None
        except LLMTransportError as exc:
            raise LLMUnavailable(f"LLM request failed: {exc.error_class}") from None
        return _decode(self.profile, response, allow_missing_finish=allow_missing_finish)

    def _oauth_client(self) -> GigaChatOAuth:
        with self._oauth_lock:
            if self._oauth is None:
                self._oauth = _oauth_client(self.profile, self.transport)
            return self._oauth

    def _headers(self, headers: dict[str, str]) -> dict[str, str]:
        if not self.profile.oauth_key:
            return headers
        try:
            token = run_coroutine(self._oauth_client().access_token)
        except BaseException as exc:
            raise _oauth_failure(exc) from None
        headers["Authorization"] = f"Bearer {token}"
        return headers

    def close(self) -> None:
        """Close the transport built here; an injected one belongs to its caller."""
        if self._owns_transport:
            self.transport.close()
        else:
            self.transport.close_sync_clients()


def run_coroutine(coroutine_factory: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    """Await one short coroutine from synchronous code.

    Only the OAuth token refresh of the GigaChat profile needs this; a running
    loop in the calling thread is refused instead of being replaced. The
    coroutine is created and closed inside this function, so nothing leaks when
    it fails.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        coroutine = coroutine_factory()
        try:
            return asyncio.run(coroutine)
        finally:
            coroutine.close()
    raise RuntimeError("Synchronous LLM call is not allowed inside a running event loop")


def run_sync(factory: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    """Await a coroutine from synchronous code outside a running event loop."""
    return run_coroutine(factory)


def diagnostics_for(provider: str, api_type: str, error: BaseException) -> WireDiagnostics:
    """Stable identifiers for a provider failure raised by this package.

    Only attributes set here are read; any other exception is reported by its
    type, which never carries request data.
    """
    status = getattr(error, "status", None)
    error_class = getattr(error, "error_class", None)
    retry_after = getattr(error, "retry_after", None)
    return WireDiagnostics(
        provider=provider,
        api_type=api_type,
        error_class=str(error_class) if error_class else None,
        status=status if isinstance(status, int) else None,
        retry_after=str(retry_after) if retry_after else None,
    )
