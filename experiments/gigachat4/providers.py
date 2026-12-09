"""OpenAI-compatible requests for the two benchmark candidates."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.llm.protocols import LLMResponseError, build_payload, decode_response
from app.llm.transport import LLMTransport, LLMTransportError

DEEPSEEK = "deepseek"
GIGACHAT = "gigachat"
MODELS = {
    DEEPSEEK: "deepseek-flash",
    GIGACHAT: "GigaChat/GigaChat-4-708B-A41",
}
URLS = {
    DEEPSEEK: "https://api.deepseek.com/chat/completions",
    GIGACHAT: "https://foundation-models.api.cloud.ru/v1/chat/completions",
}
KEYS = {DEEPSEEK: "DEEPSEEK_API_KEY", GIGACHAT: "CLOUD_RU_API_KEY"}
PROVIDERS = {DEEPSEEK: "deepseek", GIGACHAT: "cloud_ru"}


def make_transport(name: str, **kwargs: Any) -> LLMTransport:
    """Make the transport."""
    return LLMTransport(provider=PROVIDERS[name], api_type="openai_chat", **kwargs)


@dataclass(frozen=True)
class Candidate:
    """Configuration and state for the candidate."""
    name: str
    max_tokens: int
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls, name: str, max_tokens: int) -> "Candidate":
        """Resolve the candidate settings from the current environment."""
        if not (key := os.getenv(KEYS[name])):
            raise SystemExit(f"Missing {KEYS[name]}")
        return cls(name, max_tokens, key)

    def configuration(self) -> dict[str, Any]:
        """Return the configuration for the current candidate operation."""
        options = (
            {
                "thinking": {"type": "enabled"},
                "reasoning_effort": "max",
            }
            if self.name == DEEPSEEK
            else {
                "reasoning_effort": "high",
                "provider": {"sort": "price"},
            }
        )
        return {
            "model": MODELS[self.name],
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "stream": False,
            **options,
        }

    async def call(
        self,
        http: httpx.AsyncClient | LLMTransport,
        system: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Call the configured candidate and preserve its reported diagnostics."""
        if isinstance(http, LLMTransport):
            transport = http
            timeout = None
        else:
            transport = make_transport(self.name, async_client=http)
            timeout = http.timeout
        request = build_payload(
            "openai_chat",
            MODELS[self.name],
            system,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            self.max_tokens,
            params=self.configuration(),
        )
        try:
            response = await transport.post(
                URLS[self.name],
                json=request,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            return {
                "error": f"HTTP {exc.response.status_code}",
                "http_status": exc.response.status_code,
            }
        except LLMTransportError as exc:
            if exc.status is not None:
                return {"error": f"HTTP {exc.status}", "http_status": exc.status}
            return {"error": exc.error_class}
        try:
            body: dict[str, Any] = response.json()
            result = decode_response("openai_chat", body, MODELS[self.name])
            message: Mapping[str, Any] = body["choices"][0]["message"]
            usage = result.usage
            details: dict[str, Any] = (
                usage.get("completion_tokens_details") or {}
            )
            reasoning_visible = any(
                isinstance(message.get(key), str) and bool(message[key])
                for key in ("reasoning_content", "reasoning")
            )
            return {
                "reported_model": body.get("model"),
                "reported_provider": result.reported_provider,
                "finish_reason": result.finish_reason,
                "usage": usage,
                "reasoning_observed": reasoning_visible
                or (
                    isinstance(details.get("reasoning_tokens"), int)
                    and details["reasoning_tokens"] > 0
                ),
                "content": message.get("content"),
            }
        except (LLMResponseError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            return {"error": "completion envelope"}
