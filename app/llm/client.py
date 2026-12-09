"""JSON completions over the shared wire layer, for every LLM scenario.

A *profile* names the endpoint; a *scene* (see ``CallSpec``) adds the prompt,
output budget, protocol fields, expected JSON shape and retry policy. The client
builds the profile lazily, so a missing key only fails the first call and never
sends a request.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NoReturn, Protocol, runtime_checkable

from app.llm.errors import (
    LLMNotConfigured,
    LLMUnavailable,
    ResponseFormatError,
    WireDiagnostics,
)
from app.llm.legacy import LLMSettings
from app.llm.profiles import LLMProfile, ProviderSettingsError, profile_from_env, with_profile
from app.llm.transport import LLMConfigurationError, LLMTransport
from app.llm.wire import SyncWireProvider, WireProvider, build_transport

JSON_RETRY_INSTRUCTION = (
    "Return only one valid JSON object. Do not use Markdown, explanations, or any additional text."
)
_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class Completion:
    """A decoded JSON answer with the metadata each scenario reports."""

    data: Any
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    provider: str | None = None
    api_type: str | None = None
    previous_usage: dict[str, Any] | None = None


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant: {value}")


def decode_json(text: str, *, fenced: bool) -> Any:
    """Strict JSON from model text; ``fenced`` strips one Markdown code fence."""
    value = text.strip()
    if not value:
        raise ValueError("empty JSON")
    if fenced and value.startswith("```"):
        match = _FENCED_JSON.fullmatch(value)
        if match is None:
            raise ValueError("invalid fenced JSON")
        value = match.group(1).strip()
    return json.loads(value, parse_constant=_reject_constant)


def encode_json(payload: Any) -> str:
    """Compact UTF-8 JSON for a request body."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@runtime_checkable
class CompletionClient(Protocol):
    """What the assistant service needs from a client."""

    async def complete(self, system: str, payload: dict[str, Any]) -> Completion:
        """Return the complete for the current completion client operation."""
        ...
        """Return the complete for the current completion client operation."""


@dataclass(frozen=True)
class RetryPolicy:
    """Scenario retry policy for transient failures.

    ``attempts`` counts the first call. ``base_delay`` doubles per attempt and
    ``max_delay`` caps it; ``attempts=1`` never retries. Authentication and
    other 4xx responses are never retried.
    """

    attempts: int = 1
    base_delay: float = 1.0
    max_delay: float = 16.0

    def delay(self, attempt: int) -> float:
        """Sleep before retry ``attempt`` (0-based), capped at ``max_delay``."""
        return min(self.base_delay * 2**attempt, self.max_delay)


def retryable(error: BaseException) -> bool:
    """Transient problems only: network failures, timeouts and 5xx/429."""
    if isinstance(error, LLMNotConfigured):
        return False
    if isinstance(error, ResponseFormatError):
        return True
    status = getattr(error, "status", None)
    if isinstance(status, int):
        return status >= 500 or status == 429
    return True


@dataclass(frozen=True)
class CallSpec:
    """Scenario settings layered on a profile: budget, fields and expectations.

    ``params`` replace the profile fields for this request (``None`` keeps
    them); ``retry_json`` repeats an unparsable body once with the fixed
    instruction. ``visitor`` validates the decoded answer; a rejected answer is
    a :class:`ResponseFormatError` and follows the retry policy.
    """

    max_tokens: int | None = None
    model: str | None = None
    params: Mapping[str, Any] | None = None
    retry_json: bool | None = None
    visitor: Callable[[Any], Any] | None = None
    retry: RetryPolicy | None = None


def spec_profile(profile: LLMProfile, spec: CallSpec | None) -> LLMProfile:
    """The profile as seen by one scenario."""
    if spec is None:
        return profile
    return with_profile(
        profile,
        model=spec.model,
        max_tokens=spec.max_tokens,
        params=spec.params,
        retry_json=spec.retry_json,
    )


class LLMClient:
    """Client shared by the service, translation, review and benchmarks.

    It is constructed eagerly from a profile or, by default, from the
    environment on the first call. ``LLMClient.from_defaults`` keeps the
    historical positional signature (optional HTTP transport, legacy settings,
    read timeout) for benchmarks and experiments.
    """

    def __init__(
        self,
        profile: LLMProfile | None = None,
        *,
        transport: LLMTransport | None = None,
        read_timeout: float | None = None,
        sleep: Callable[[float], None] | None = None,
        async_sleep: Callable[[float], Any] | None = None,
    ) -> None:
        """Initialize the llmclient with its configured dependencies."""
        self._profile = profile
        self._transport = transport
        self._read_timeout = read_timeout
        self._sleep = sleep or time.sleep
        self._async_sleep = async_sleep or asyncio.sleep
        self._provider: WireProvider | None = None
        self._error: str | None = None
        self._spec: CallSpec | None = None

    @classmethod
    def from_defaults(
        cls,
        http: Any = None,
        settings: LLMSettings | None = None,
        read_timeout: float | None = None,
    ) -> LLMClient:
        """Client for benchmarks: legacy settings become a profile, ``http`` is injected."""
        profile = convert_settings(settings) if settings is not None else None
        transport = None
        if http is not None:
            if profile is None:
                raise LLMNotConfigured("Профиль LLM не задан для встроенного транспорта")
            transport = (
                http
                if isinstance(http, LLMTransport)
                else LLMTransport(
                    provider=profile.provider,
                    api_type=profile.api_type,
                    async_client=http,
                )
            )
        return cls(profile, transport=transport, read_timeout=read_timeout)

    def prepare(self) -> None:
        """Resolve the profile and transport once; record configuration errors."""
        if self._provider is not None or self._error is not None:
            return
        try:
            profile = self._profile or profile_from_env()
            transport = self._transport
            if transport is None:
                transport = build_transport(profile)
        except (ProviderSettingsError, LLMConfigurationError, LLMNotConfigured) as exc:
            self._error = str(exc)
            return
        self._profile = profile
        self._transport = transport
        self._provider = WireProvider(profile, transport)

    def validate(self) -> LLMProfile:
        """Return the resolved profile or raise :class:`LLMNotConfigured`."""
        self.prepare()
        if self._error is not None:
            raise LLMNotConfigured(self._error)
        assert self._profile is not None
        return self._profile

    def configured_settings(self) -> LLMProfile:
        """Alias of :meth:`validate` kept for older callers."""
        return self.validate()

    def scene(self, spec: CallSpec) -> LLMClient:
        """A client for one scenario on the same transport and profile.

        The scenario's model, budget and protocol fields apply to both call
        styles; the endpoint, protocol and authentication stay the profile's.
        """
        profile = None if self._profile is None else spec_profile(self._profile, spec)
        scene = LLMClient(
            profile,
            transport=self._transport,
            read_timeout=self._read_timeout,
            sleep=self._sleep,
            async_sleep=self._async_sleep,
        )
        scene._spec = spec  # noqa: SLF001 - same class, explicit share
        if profile is not None:
            assert self._transport is not None
            scene._provider = WireProvider(profile, self._transport)  # noqa: SLF001
        return scene

    async def aclose(self) -> None:
        """Close the transport pooled here; an injected one belongs to its caller."""
        if self._transport is not None:
            await self._transport.aclose()

    async def complete(
        self,
        system: str,
        payload: dict[str, Any],
        *,
        deadline: float | None = None,
        spec: CallSpec | None = None,
    ) -> Completion:
        """Complete one JSON payload; ``deadline`` is an absolute loop timestamp."""
        scene = self.scene(spec) if spec is not None else self
        provider = scene._provider_or_raise()
        user = encode_json(payload)
        loop = asyncio.get_running_loop()
        limit = deadline if deadline is not None else loop.time() + scene._budget()
        retry = scene._spec.retry if scene._spec and scene._spec.retry else RetryPolicy()
        try:
            async with asyncio.timeout_at(limit):
                for attempt in range(retry.attempts):
                    try:
                        return await scene._complete_once(provider, system, user, limit)
                    except (LLMUnavailable, ResponseFormatError) as exc:
                        if attempt + 1 == retry.attempts or not retryable(exc):
                            if isinstance(exc, ResponseFormatError):
                                raise LLMUnavailable(str(exc), usage=exc.usage) from None
                            raise
                        await scene._async_sleep(retry.delay(attempt))
        except TimeoutError:
            if deadline is not None:
                raise
            raise LLMUnavailable("LLM request failed: Timeout") from None
        raise ValueError("LLM retry policy requires at least one attempt")

    def complete_sync(
        self,
        system: str,
        payload: dict[str, Any],
        *,
        spec: CallSpec | None = None,
    ) -> Completion:
        """Synchronous JSON completion for CLIs on the sync wire adapter.

        The request goes through the same payload builder and decoder as the
        async call and never starts an event loop. The scenario's
        :class:`RetryPolicy` uses the blocking sleep; authentication errors are
        raised and other 4xx responses are not retried, exactly like the async path.
        """
        scene = self.scene(spec) if spec is not None else self
        provider = scene._sync_provider_or_raise()  # noqa: SLF001
        user = encode_json(payload)
        retry = scene._spec.retry if scene._spec and scene._spec.retry else RetryPolicy()  # noqa: SLF001
        last: BaseException | None = None
        for attempt in range(max(retry.attempts, 1)):
            try:
                return scene._complete_sync_once(provider, system, user)  # noqa: SLF001
            except ResponseFormatError as exc:
                last = exc
            except LLMUnavailable as exc:
                if isinstance(exc, LLMNotConfigured) or not retryable(exc):
                    raise
                last = exc
            if attempt + 1 < max(retry.attempts, 1):
                self._sleep(retry.delay(attempt))
        error = LLMUnavailable(f"LLM request failed: {_describe(last)}")
        if isinstance(last, ResponseFormatError):
            error.usage = last.usage
            error.diagnostics = last.diagnostics
        raise error from None

    def _complete_sync_once(self, provider: SyncWireProvider, system: str, user: str) -> Completion:
        result = provider.complete(system, user)
        previous: dict[str, Any] | None = None
        allow_fenced = provider.profile.retry_json
        try:
            data = decode_json(result.text, fenced=allow_fenced)
        except ValueError:
            if not allow_fenced:
                raise ResponseFormatError(
                    "Модель вернула не JSON",
                    usage=result.usage,
                    diagnostics=_diag(provider),
                ) from None
            previous = result.usage
            try:
                retry = provider.complete(f"{system}\n\n{JSON_RETRY_INSTRUCTION}", user)
            except LLMUnavailable as exc:
                exc.previous_usage = previous
                raise
            try:
                data = decode_json(retry.text, fenced=True)
            except ValueError:
                raise ResponseFormatError(
                    "Модель вернула не JSON",
                    usage=retry.usage,
                    diagnostics=_replace(_diag(provider), json_retried=True),
                ) from None
            result = retry
        if self._spec is not None and self._spec.visitor is not None:
            try:
                data = self._spec.visitor(data)
            except ValueError as exc:
                raise ResponseFormatError(str(exc), usage=result.usage, diagnostics=_diag(provider)) from None
        return Completion(
            data,
            result.model,
            result.usage,
            provider=provider.profile.provider,
            api_type=provider.profile.api_type,
            previous_usage=previous,
        )

    def _budget(self) -> float:
        if self._read_timeout is not None:
            return self._read_timeout
        return self.validate().read_timeout

    def _provider_or_raise(self) -> WireProvider:
        self.validate()
        if self._provider is None:
            raise LLMNotConfigured("Помощник LLM не настроен")
        return self._provider

    def _sync_provider_or_raise(self) -> SyncWireProvider:
        profile = self.validate()
        if isinstance(self._provider, SyncWireProvider):
            return self._provider
        return SyncWireProvider(profile, transport=self._transport)

    async def _complete_once(
        self,
        provider: WireProvider,
        system: str,
        user: str,
        limit: float,
    ) -> Completion:
        result = await provider.complete(system, user, timeout=_remaining(limit))
        allow_fenced = provider.profile.retry_json
        previous: dict[str, Any] | None = None
        try:
            data = decode_json(result.text, fenced=allow_fenced)
        except ValueError:
            if not allow_fenced:
                raise ResponseFormatError(
                    "Модель вернула не JSON",
                    usage=result.usage,
                    diagnostics=_diag(provider),
                ) from None
            previous = result.usage
            try:
                retry = await provider.complete(
                    f"{system}\n\n{JSON_RETRY_INSTRUCTION}",
                    user,
                    timeout=_remaining(limit),
                )
            except LLMUnavailable as exc:
                exc.previous_usage = previous
                raise
            try:
                data = decode_json(retry.text, fenced=True)
            except ValueError:
                raise ResponseFormatError(
                    "Модель вернула не JSON",
                    usage=retry.usage,
                    diagnostics=_replace(_diag(provider), json_retried=True),
                ) from None
            result = retry
        if self._spec is not None and self._spec.visitor is not None:
            try:
                data = self._spec.visitor(data)
            except ValueError as exc:
                raise ResponseFormatError(str(exc), usage=result.usage, diagnostics=_diag(provider)) from None
        return Completion(
            data,
            result.model,
            result.usage,
            provider=provider.profile.provider,
            api_type=provider.profile.api_type,
            previous_usage=previous,
        )


def _replace(diagnostics: WireDiagnostics, **changes: Any) -> WireDiagnostics:
    values = diagnostics.__dict__ | changes
    return WireDiagnostics(**values)


def _diag(provider: WireProvider | SyncWireProvider) -> WireDiagnostics:
    return WireDiagnostics(provider=provider.profile.provider, api_type=provider.profile.api_type)


def _describe(error: BaseException | None) -> str:
    if error is None:
        return "UnknownError"
    text = str(error)
    return text.split(": ", 1)[-1] if text else type(error).__name__


def _remaining(deadline: float) -> float:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def convert_settings(settings: LLMSettings) -> LLMProfile:
    """Profile from the legacy ``LLMSettings`` (DeepSeek or RunPod only)."""
    provider = settings.provider.lower()
    model = settings.model
    api_key = settings.api_key
    endpoint_id = settings.endpoint_id
    max_tokens = settings.max_tokens
    thinking = settings.thinking
    effort = settings.reasoning_effort
    if provider not in ("deepseek", "runpod"):
        raise LLMNotConfigured("Неизвестный провайдер LLM")
    if not api_key:
        raise LLMNotConfigured("Ключ LLM не настроен")
    if provider == "deepseek":
        return LLMProfile(
            provider="deepseek",
            api_type="openai_chat",
            endpoint="https://api.deepseek.com/chat/completions",
            model=model,
            max_tokens=max_tokens or 768,
            read_timeout=35.0,
            params={"response_format": {"type": "json_object"}, "thinking": {"type": "disabled"}},
            headers={"Authorization": f"Bearer {api_key}"},
        )
    if not endpoint_id:
        raise LLMNotConfigured("RunPod endpoint не настроен")
    is_glm = "glm" in model.casefold()
    params: dict[str, Any] = {"response_format": {"type": "json_object"}}
    if is_glm:
        params.update(temperature=1.0, top_p=0.95, reasoning_effort=effort or "low")
    if thinking != "default":
        params["chat_template_kwargs"] = {"enable_thinking": thinking == "enabled"}
    return LLMProfile(
        provider="runpod",
        api_type="openai_chat",
        endpoint=f"https://api.runpod.ai/v2/{endpoint_id}/openai/v1/chat/completions",
        model=model,
        max_tokens=max_tokens or (1536 if is_glm else 768),
        read_timeout=90.0,
        params=params,
        headers={"Authorization": f"Bearer {api_key}"},
    )
