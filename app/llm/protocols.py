"""Pure request and response adapters for the supported LLM wire protocols."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast, runtime_checkable


@dataclass(frozen=True)
class LLMResult:
    """Normalized model response with usage and protocol diagnostics."""

    text: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    reasoning_observed: bool = False
    reported_provider: str | None = None
    reasoning_chars: int = 0


class LLMResponseError(Exception):
    """A response that cannot be decoded; it never carries the raw body."""

    def __init__(self, message: str, *, usage: dict[str, Any] | None = None) -> None:
        """Initialize the llmresponse error with its configured dependencies."""
        super().__init__(message)
        self.usage = usage or {}


@runtime_checkable
class LLMProvider(Protocol):
    """The common request interface for a single wire provider."""

    async def complete(self, system: str, user: str) -> LLMResult:
        """Return the complete for the current llmprovider operation."""
        ...
        """Return the complete for the current llmprovider operation."""


# Profile parameters extend requests; protocol identity and budgets stay under adapter control.
_PROTECTED_FIELDS = frozenset(
    {
        "model",
        "system",
        "instructions",
        "input",
        "messages",
        "max_tokens",
        "max_output_tokens",
        "stream",
    }
)

PayloadBuilder = Callable[[str, str, str, int, Mapping[str, Any]], dict[str, Any]]
ResponseDecoder = Callable[[object, str], LLMResult]


def _chat_messages(system: str, user: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _profile_fields(params: Mapping[str, Any] | None) -> dict[str, Any]:
    return {key: value for key, value in (params or {}).items() if key not in _PROTECTED_FIELDS}


def _openai_chat_payload(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **_profile_fields(params),
        "model": model,
        "messages": _chat_messages(system, user),
        "max_tokens": max_tokens,
        "stream": False,
    }


def _openai_responses_payload(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **_profile_fields(params),
        "model": model,
        "instructions": system,
        "input": user,
        "max_output_tokens": max_tokens,
        "stream": False,
    }


def _anthropic_payload(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **_profile_fields(params),
        "model": model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "stream": False,
    }


def _ollama_payload(
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    fields = _profile_fields(params)
    raw_options = fields.pop("options", None)
    # Native Ollama keeps generation settings under options; num_predict is the budget.
    options: dict[str, Any] = (
        dict(cast("dict[str, Any]", raw_options)) if isinstance(raw_options, dict) else {}
    )
    options["num_predict"] = max_tokens
    return {
        **fields,
        "model": model,
        "messages": _chat_messages(system, user),
        "stream": False,
        "options": options,
    }


_PAYLOAD_BUILDERS: dict[str, PayloadBuilder] = {
    "openai_chat": _openai_chat_payload,
    "openai_responses": _openai_responses_payload,
    "anthropic_messages": _anthropic_payload,
    "ollama_chat": _ollama_payload,
}


def build_payload(
    api_type: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    *,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the request envelope for the selected wire protocol."""
    builder = _PAYLOAD_BUILDERS.get(api_type)
    if builder is None:
        raise ValueError(f"Unsupported API type: {api_type}")
    return builder(model, system, user, max_tokens, params or {})


def _obj(value: object) -> dict[str, Any] | None:
    """Narrow an external JSON value to an object, dropping unknown member types."""
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in cast("dict[object, object]", value).items()}


def _objects(value: object) -> list[dict[str, Any]] | None:
    """Narrow external JSON to a list of objects; ``None`` if any item is not one."""
    if not isinstance(value, list):
        return None
    items: list[dict[str, Any]] = []
    for entry in cast("list[object]", value):
        obj = _obj(entry)
        if obj is None:
            return None
        items.append(obj)
    return items


def _response_object(body: object) -> dict[str, Any]:
    data = _obj(body)
    if data is None:
        raise LLMResponseError("LLM response is not a JSON object")
    if data.get("error"):
        raise LLMResponseError("LLM provider returned an error", usage=_usage(data))
    return data


def _usage(data: Mapping[str, Any]) -> dict[str, Any]:
    return _obj(data.get("usage")) or {}


def _text(value: object, usage: dict[str, Any]) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    raise LLMResponseError("LLM response envelope is invalid", usage=usage)


def _optional_str(data: Mapping[str, Any], key: str, usage: dict[str, Any]) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    return value


def _reported_model(data: Mapping[str, Any], fallback: str) -> str:
    model = data.get("model")
    return model if isinstance(model, str) and model else fallback


def _reported_provider(data: Mapping[str, Any]) -> str | None:
    provider = data.get("provider")
    return provider if isinstance(provider, str) and provider else None


def _chat_reasoning(message: Mapping[str, Any], usage: Mapping[str, Any]) -> tuple[bool, int]:
    raw_reasoning = message.get("reasoning")
    raw_content = message.get("reasoning_content")
    reasoning = raw_reasoning if isinstance(raw_reasoning, str) else ""
    if not reasoning and isinstance(raw_content, str):
        reasoning = raw_content
    details = _obj(usage.get("completion_tokens_details"))
    tokens = details.get("reasoning_tokens") if details is not None else None
    observed = bool(
        reasoning
        or raw_reasoning
        or raw_content
        or message.get("reasoning_details")
        or (isinstance(tokens, int) and tokens > 0)
    )
    return observed, len(reasoning)


def _decode_openai_chat(body: object, model: str) -> LLMResult:
    data = _response_object(body)
    usage = _usage(data)
    choices = _objects(data.get("choices"))
    if not choices:
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    choice = choices[0]
    message = _obj(choice.get("message"))
    if message is None:
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    reasoning_observed, reasoning_chars = _chat_reasoning(message, usage)
    return LLMResult(
        text=_text(message.get("content"), usage),
        model=_reported_model(data, model),
        usage=usage,
        finish_reason=_optional_str(choice, "finish_reason", usage),
        reasoning_observed=reasoning_observed,
        reported_provider=_reported_provider(data),
        reasoning_chars=reasoning_chars,
    )


def _reasoning_chars(item: Mapping[str, Any]) -> int:
    chars = 0
    for key in ("summary", "content"):
        for part in _objects(item.get(key)) or []:
            text = part.get("text")
            if isinstance(text, str):
                chars += len(text)
    return chars


def _decode_openai_responses(body: object, model: str) -> LLMResult:
    data = _response_object(body)
    usage = _usage(data)
    status = _optional_str(data, "status", usage)
    if status == "failed":
        raise LLMResponseError("LLM provider returned an error", usage=usage)
    output = _objects(data.get("output"))
    if output is None:
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    texts: list[str] = []
    reasoning_observed = False
    reasoning_chars = 0
    for item in output:
        item_type = item.get("type")
        if item_type == "message":
            content = _objects(item.get("content"))
            if content is None:
                raise LLMResponseError("LLM response envelope is invalid", usage=usage)
            for part in content:
                if part.get("type") == "output_text":
                    texts.append(_text(part.get("text"), usage))
        elif item_type == "output_text":
            texts.append(_text(item.get("text"), usage))
        elif item_type == "reasoning":
            reasoning_observed = True
            reasoning_chars += _reasoning_chars(item)
    return LLMResult(
        text="".join(texts),
        model=_reported_model(data, model),
        usage=usage,
        finish_reason=status,
        reasoning_observed=reasoning_observed,
        reported_provider=_reported_provider(data),
        reasoning_chars=reasoning_chars,
    )


def _decode_anthropic(body: object, model: str) -> LLMResult:
    data = _response_object(body)
    usage = _usage(data)
    content = _objects(data.get("content"))
    if content is None:
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    texts: list[str] = []
    reasoning_observed = False
    reasoning_chars = 0
    for block in content:
        block_type = block.get("type")
        if block_type == "text":
            texts.append(_text(block.get("text"), usage))
        elif block_type == "thinking":
            thinking = block.get("thinking")
            if thinking is not None and not isinstance(thinking, str):
                raise LLMResponseError("LLM response envelope is invalid", usage=usage)
            if thinking:
                reasoning_observed = True
                reasoning_chars += len(thinking)
        elif block_type == "redacted_thinking":
            reasoning_observed = True
    return LLMResult(
        text="".join(texts),
        model=_reported_model(data, model),
        usage=usage,
        finish_reason=_optional_str(data, "stop_reason", usage),
        reasoning_observed=reasoning_observed,
        reasoning_chars=reasoning_chars,
    )


def _decode_ollama(body: object, model: str) -> LLMResult:
    data = _response_object(body)
    usage = {
        key: data[key]
        for key in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count")
        if key in data
    }
    message = _obj(data.get("message"))
    if message is None:
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    thinking = message.get("thinking")
    if thinking is not None and not isinstance(thinking, str):
        raise LLMResponseError("LLM response envelope is invalid", usage=usage)
    return LLMResult(
        text=_text(message.get("content"), usage),
        model=_reported_model(data, model),
        usage=usage,
        finish_reason=_optional_str(data, "done_reason", usage),
        reasoning_observed=bool(thinking),
        reasoning_chars=len(thinking) if isinstance(thinking, str) else 0,
    )


_RESPONSE_DECODERS: dict[str, ResponseDecoder] = {
    "openai_chat": _decode_openai_chat,
    "openai_responses": _decode_openai_responses,
    "anthropic_messages": _decode_anthropic,
    "ollama_chat": _decode_ollama,
}


def decode_response(api_type: str, body: object, model: str) -> LLMResult:
    """Decode the model text and metadata from a wire response."""
    decoder = _RESPONSE_DECODERS.get(api_type)
    if decoder is None:
        raise ValueError(f"Unsupported API type: {api_type}")
    return decoder(body, model)
