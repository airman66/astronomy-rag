"""GigaChat 3 Ultra adapter for the assistant provider experiment."""

import json
import ssl
from typing import Any

import httpx

from app.assistant.client import AssistantNotConfigured, AssistantUnavailable, Completion
from app.llm.gigachat import GigaChatOAuth
from app.llm.protocols import LLMResponseError, build_payload, decode_response
from app.llm.transport import LLMTransport, LLMTransportError
from experiments.rag_ab.baseline import ModelReply

MODEL = "GigaChat-3-Ultra"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"
RESPONSE_FORMAT = {"type": "json_schema", "schema": ModelReply.model_json_schema(), "strict": True}


def tls_context(ca_file: str) -> ssl.SSLContext:
    context = ssl.create_default_context()
    if ca_file:
        context.load_verify_locations(cafile=ca_file)
    return context


class GigaChatClient:
    def __init__(
        self, transport: LLMTransport, key: str, max_tokens: int, *, response_format: dict[str, Any],
    ) -> None:
        self.transport = transport
        self.oauth = GigaChatOAuth(transport, key)
        self.max_tokens = max_tokens
        self.response_format = response_format

    async def access_token(self) -> str:
        return await self.oauth.access_token()

    async def complete(self, system: str, payload: dict[str, Any]) -> Completion:
        usage: dict[str, Any] = {}
        try:
            token = await self.access_token()
            request = build_payload(
                "openai_chat",
                MODEL,
                system,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                self.max_tokens,
                params={"response_format": self.response_format},
            )
            response = await self.transport.post(
                CHAT_URL,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                json=request,
            )
            response.raise_for_status()
            body = response.json()
            result = decode_response("openai_chat", body, MODEL)
            usage = result.usage
            if result.finish_reason != "stop":
                raise AssistantUnavailable(f"GigaChat finish_reason: {result.finish_reason}", usage=usage)
            return Completion(json.loads(result.text), result.model, usage)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in (401, 402, 403):
                raise AssistantNotConfigured(f"GigaChat: HTTP {status}", status) from exc
            raise AssistantUnavailable(f"GigaChat: HTTP {status}") from exc
        except LLMTransportError as exc:
            raise AssistantUnavailable(f"GigaChat: {exc.error_class}", usage=usage) from exc
        except LLMResponseError as exc:
            raise AssistantUnavailable(f"GigaChat: {type(exc).__name__}", usage=exc.usage) from exc
        except (httpx.HTTPError, AttributeError, KeyError, IndexError, ValueError, TypeError) as exc:
            raise AssistantUnavailable(f"GigaChat: {type(exc).__name__}", usage=usage) from exc
