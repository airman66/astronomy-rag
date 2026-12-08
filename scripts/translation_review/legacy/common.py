"""Shared files, batching and model request for the original translation-cache review."""

import json

import requests

from app.llm.protocols import LLMResponseError, build_payload, decode_response
from app.llm.transport import LLMConfigurationError, LLMTransport, LLMTransportError
from scripts.translation_review.common import DATA, legacy_translation_path

CACHE = DATA / "processed/.translation-cache.json"
REVIEW_REPORT = legacy_translation_path(DATA, "translation_review.json")
RESOLUTIONS = legacy_translation_path(DATA, "translation_resolutions.json")
DECISIONS = legacy_translation_path(DATA, "translation_applied.json")


def batches(rows: list[dict], max_chars: int) -> list[list[dict]]:
    out: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for row in rows:
        length = len(row["en"]) + len(row["ru"])
        if current and size + length > max_chars:
            out.append(current)
            current = []
            size = 0
        current.append(row)
        size += length
    if current:
        out.append(current)
    return out


def request_json(system: str, payload: list[dict], key: str) -> dict:
    # Legacy callers retry requests.RequestException and ValueError; keep both types.
    try:
        with LLMTransport(
            provider="deepseek", api_type="openai_chat", read_timeout=120, connect_timeout=120
        ) as transport:
            response = transport.post_sync(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json=build_payload(
                    "openai_chat",
                    "deepseek-flash",
                    system,
                    json.dumps(payload, ensure_ascii=False),
                    8192,
                    params={
                        "thinking": {"type": "disabled"},
                        "response_format": {"type": "json_object"},
                        "temperature": 0,
                    },
                ),
            )
    except LLMConfigurationError as exc:
        raise requests.RequestException(f"LLM request failed: {exc}") from None
    except LLMTransportError as exc:
        raise requests.RequestException(f"LLM request failed: {exc.error_class}") from None
    if response.status_code >= 400:
        raise requests.RequestException(f"HTTP {response.status_code}")
    try:
        return json.loads(decode_response("openai_chat", response.json(), "deepseek-flash").text)
    except LLMResponseError as exc:
        raise ValueError(str(exc)) from None
