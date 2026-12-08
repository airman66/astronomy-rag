"""JSON completions via the configured model provider."""

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, NoReturn, Protocol

import httpx

from app.assistant.provider_settings import AssistantProfile, ProviderSettingsError, profile_from_env
from app.infra.config import LLMSettings
from app.llm.protocols import LLMProvider, LLMResponseError, LLMResult, build_payload, decode_response
from app.llm.transport import LLMConfigurationError, LLMTransport, LLMTransportError

JSON_RETRY_INSTRUCTION = (
    "Return only one valid JSON object. Do not use Markdown, explanations, or any additional text."
)
_FENCED_JSON = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_FINAL_FINISH_REASONS: dict[str, frozenset[str | None]] = {
    "openai_chat": frozenset({None, "stop"}),
    "openai_responses": frozenset({"completed"}),
    "anthropic_messages": frozenset({"end_turn", "stop_sequence"}),
    "ollama_chat": frozenset({"stop"}),
}
_UNFINISHED_MESSAGE = "Модель не завершила ответ"


class ChatTransport(Protocol):
    async def post(
        self, url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: httpx.Timeout,
    ) -> httpx.Response: ...


@dataclass(frozen=True)
class Completion:
    data: Any
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    provider: str | None = None
    api_type: str | None = None
    previous_usage: dict[str, Any] | None = None


class CompletionClient(Protocol):
    async def complete(self, system: str, payload: dict[str, Any]) -> Completion: ...


class AssistantUnavailable(Exception):
    def __init__(self, message: str, *, usage: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.usage = usage or {}
        self.previous_usage: dict[str, Any] | None = None


class AssistantNotConfigured(AssistantUnavailable):
    """Missing local configuration or a rejected provider account."""

    def __init__(
        self, message: str, status: int | None = None, *, usage: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, usage=usage)
        self.status = status


def _body_usage(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    if not isinstance(body, dict):
        return {}
    usage = body.get("usage")
    return dict(usage) if isinstance(usage, dict) else {}


def _raise_status(response: httpx.Response, *, usage: dict[str, Any] | None = None) -> NoReturn:
    status = response.status_code
    if status == 402:
        raise AssistantNotConfigured(
            "На аккаунте провайдера LLM закончился баланс", status, usage=usage,
        ) from None
    if status in (401, 403):
        raise AssistantNotConfigured("Провайдер LLM отклонил ключ API", status, usage=usage) from None
    raise AssistantUnavailable(f"LLM request failed: HTTP {status}", usage=usage) from None


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-finite JSON constant: {value}")


def _decode_json(text: str, *, fenced: bool) -> Any:
    value = text.strip()
    if not value:
        raise ValueError("empty JSON")
    if fenced and value.startswith("```"):
        match = _FENCED_JSON.fullmatch(value)
        if match is None:
            raise ValueError("invalid fenced JSON")
        value = match.group(1).strip()
    return json.loads(value, parse_constant=_reject_constant)


class LLMClient:
    """Legacy direct client for CLIs and benchmarks; production uses ProviderClient."""

    def __init__(
        self,
        http: ChatTransport | None = None,
        settings: LLMSettings | None = None,
        read_timeout: float | None = None,
        *,
        transport: LLMTransport | None = None,
    ) -> None:
        self.http = http
        self.settings = settings
        self.read_timeout = read_timeout
        self.transport = transport

    def configured_settings(self) -> LLMSettings:
        try:
            settings = self.settings or LLMSettings.from_env()
        except ValueError:
            raise AssistantNotConfigured("Некорректный бюджет токенов помощника") from None
        if settings.provider not in ("deepseek", "runpod"):
            raise AssistantNotConfigured("Неизвестный провайдер LLM")
        if not settings.api_key:
            raise AssistantNotConfigured("Ключ LLM не настроен")
        if settings.provider == "runpod" and not settings.endpoint_id:
            raise AssistantNotConfigured("RunPod endpoint не настроен")
        return settings

    def validate(self) -> None:
        self.configured_settings()

    async def complete(self, system: str, payload: dict[str, Any]) -> Completion:
        settings = self.configured_settings()
        is_runpod = settings.provider == "runpod"
        is_glm = is_runpod and "glm" in settings.model.casefold()
        max_tokens = settings.max_tokens or (1536 if is_glm else 768)
        params: dict[str, Any] = {
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
        }
        if is_glm:
            params.update(temperature=1.0, top_p=0.95, reasoning_effort=settings.reasoning_effort or "low")
        if is_runpod and settings.thinking != "default":
            params["chat_template_kwargs"] = {"enable_thinking": settings.thinking == "enabled"}
        if is_runpod:
            params.pop("thinking")
        if is_runpod:
            url = f"https://api.runpod.ai/v2/{settings.endpoint_id}/openai/v1/chat/completions"
        else:
            url = "https://api.deepseek.com/chat/completions"
        timeout = self.read_timeout or (90.0 if is_runpod else 35.0)
        user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        body = build_payload("openai_chat", settings.model, system, user, max_tokens, params=params)
        headers = {"Authorization": f"Bearer {settings.api_key}"}
        usage: dict[str, Any] = {}
        try:
            response = await self._post(url, headers, body, timeout, settings.provider)
            if not 200 <= response.status_code < 300:
                _raise_status(response, usage=_body_usage(response))
            result = decode_response("openai_chat", response.json(), settings.model)
            usage = result.usage
            if result.finish_reason not in (None, "stop"):
                raise AssistantUnavailable("Модель не завершила ответ в заданном бюджете", usage=usage)
            return Completion(_decode_json(result.text, fenced=False), result.model, usage)
        except AssistantUnavailable:
            raise
        except httpx.HTTPStatusError as exc:
            _raise_status(exc.response, usage=_body_usage(exc.response))
        except LLMResponseError as exc:
            raise AssistantUnavailable("Модель вернула некорректный ответ", usage=exc.usage) from None
        except LLMTransportError as exc:
            raise AssistantUnavailable(f"LLM request failed: {exc.error_class}", usage=usage) from None
        except httpx.HTTPError as exc:
            raise AssistantUnavailable(f"LLM request failed: {type(exc).__name__}", usage=usage) from None
        except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise AssistantUnavailable(f"LLM request failed: {type(exc).__name__}", usage=usage) from None

    async def _post(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float, provider: str,
    ) -> httpx.Response:
        try:
            if self.http is not None:
                return await self.http.post(
                    url, headers=headers, json=body, timeout=httpx.Timeout(timeout, connect=5.0),
                )
            if self.transport is not None:
                return await self.transport.post(url, headers=headers, json=body, timeout=timeout)
            transport = LLMTransport(
                provider=provider, api_type="openai_chat", read_timeout=timeout,
            )
            async with transport:
                return await transport.post(url, headers=headers, json=body, timeout=timeout)
        except LLMConfigurationError as exc:
            raise AssistantNotConfigured(str(exc)) from None


class WireProvider(LLMProvider):
    """One HTTP protocol adapter shared by the production completion client."""

    def __init__(self, profile: AssistantProfile, transport: LLMTransport) -> None:
        self.profile = profile
        self.transport = transport
        self._oauth: Any = None

    async def complete(
        self, system: str, user: str, *, timeout: float | None = None,
    ) -> LLMResult:
        body = build_payload(
            self.profile.api_type, self.profile.model, system, user, self.profile.max_tokens,
            params=self.profile.params,
        )
        try:
            headers = await self._headers()
            response = await self.transport.post(
                self.profile.endpoint, headers=headers, json=body, timeout=timeout,
            )
        except LLMConfigurationError as exc:
            raise AssistantNotConfigured(str(exc)) from None
        except LLMTransportError as exc:
            raise AssistantUnavailable(f"LLM request failed: {exc.error_class}") from None
        if not 200 <= response.status_code < 300:
            _raise_status(response, usage=_body_usage(response))
        try:
            wire = response.json()
        except ValueError:
            raise AssistantUnavailable("LLM request failed: invalid JSON body") from None
        try:
            result = decode_response(self.profile.api_type, wire, self.profile.model)
        except LLMResponseError as exc:
            raise AssistantUnavailable("Модель вернула некорректный ответ", usage=exc.usage) from None
        except ValueError:
            raise AssistantUnavailable("LLM request failed: unsupported API type") from None
        if result.finish_reason not in _FINAL_FINISH_REASONS.get(self.profile.api_type, frozenset()):
            raise AssistantUnavailable(_UNFINISHED_MESSAGE, usage=result.usage)
        return result

    async def _headers(self) -> dict[str, str]:
        headers = dict(self.profile.headers)
        if not self.profile.oauth_key:
            return headers
        if self._oauth is None:
            from app.llm.gigachat import GigaChatOAuth

            self._oauth = GigaChatOAuth(self.transport, self.profile.oauth_key)
        try:
            token = await self._oauth.access_token()
        except httpx.HTTPStatusError as exc:
            _raise_status(exc.response, usage=_body_usage(exc.response))
        except LLMTransportError as exc:
            raise AssistantUnavailable(f"LLM request failed: {exc.error_class}") from None
        except (KeyError, TypeError, ValueError):
            raise AssistantUnavailable("LLM request failed: invalid OAuth response") from None
        headers["Authorization"] = f"Bearer {token}"
        return headers


class ProviderClient:
    """CompletionClient backed by the shared HTTP provider layer."""

    def __init__(
        self, profile: AssistantProfile | None = None, *, transport: LLMTransport | None = None,
    ) -> None:
        self._profile = profile
        self._transport = transport
        self._provider: WireProvider | None = None
        self._error: str | None = None
        if profile is not None and transport is not None:
            self._provider = WireProvider(profile, transport)

    def prepare(self) -> None:
        if self._provider is not None or self._error is not None:
            return
        try:
            profile = self._profile or profile_from_env()
            transport = self._transport
            if transport is None:
                transport = LLMTransport(
                    provider=profile.provider,
                    api_type=profile.api_type,
                    verify=profile.ssl_context or True,
                    read_timeout=profile.read_timeout,
                )
        except (ProviderSettingsError, LLMConfigurationError) as exc:
            self._error = str(exc)
            return
        self._profile = profile
        self._transport = transport
        self._provider = WireProvider(profile, transport)

    def validate(self) -> AssistantProfile:
        self.prepare()
        if self._error is not None:
            raise AssistantNotConfigured(self._error)
        assert self._profile is not None
        return self._profile

    async def aclose(self) -> None:
        if self._transport is not None:
            await self._transport.aclose()

    async def complete(
        self, system: str, payload: dict[str, Any], *, deadline: float | None = None,
    ) -> Completion:
        """Complete one JSON payload; deadline is an absolute event-loop timestamp."""
        self.validate()
        provider = self._provider
        if provider is None:
            raise AssistantNotConfigured("Помощник LLM не настроен")
        user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        explicit_deadline = deadline is not None
        limit = deadline
        if limit is None:
            limit = asyncio.get_running_loop().time() + provider.profile.read_timeout
        previous_usage = None
        try:
            async with asyncio.timeout_at(limit):
                result = await provider.complete(system, user, timeout=_remaining(limit))
                try:
                    data = _decode_json(result.text, fenced=provider.profile.retry_json)
                except ValueError:
                    if not provider.profile.retry_json:
                        raise AssistantUnavailable("Модель вернула не JSON", usage=result.usage) from None
                    previous_usage = result.usage
                    retry = await provider.complete(
                        f"{system}\n\n{JSON_RETRY_INSTRUCTION}", user, timeout=_remaining(limit),
                    )
                    try:
                        data = _decode_json(retry.text, fenced=True)
                    except ValueError:
                        raise AssistantUnavailable("Модель вернула не JSON", usage=retry.usage) from None
                    result = retry
        except AssistantUnavailable as exc:
            exc.previous_usage = previous_usage
            raise
        except TimeoutError:
            if explicit_deadline:
                raise
            error = AssistantUnavailable("LLM request failed: Timeout")
            error.previous_usage = previous_usage
            raise error from None
        return Completion(
            data, result.model, result.usage, provider=provider.profile.provider,
            api_type=provider.profile.api_type, previous_usage=previous_usage,
        )


def _remaining(deadline: float) -> float:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise TimeoutError
    return remaining
