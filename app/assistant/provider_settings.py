"""Validated assistant provider profiles built from the environment."""

import json
import math
import os
import re
import ssl
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx


class ProviderSettingsError(ValueError):
    """The selected provider profile is invalid; messages name variables only."""


@dataclass(frozen=True)
class AssistantProfile:
    provider: str
    api_type: str
    endpoint: str = field(repr=False)
    model: str
    max_tokens: int
    read_timeout: float = 90.0
    params: dict[str, Any] = field(default_factory=dict, repr=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    ca_file: str = ""
    ssl_context: ssl.SSLContext | None = field(default=None, repr=False)
    oauth_key: str = field(default="", repr=False)
    retry_json: bool = False


_PROTOCOL_PATHS = {
    "openai_responses": "/v1/responses",
    "openai_chat": "/v1/chat/completions",
    "anthropic_messages": "/v1/messages",
    "ollama_chat": "/api/chat",
}
_CUSTOM_API_TYPES = frozenset(_PROTOCOL_PATHS)
_RESERVED_HEADERS = frozenset(
    {"authorization", "x-api-key", "proxy-authorization", "cookie", "host", "content-length", "transfer-encoding"}
)
_RESERVED_PARAMS = frozenset(
    {
        "model",
        "messages",
        "input",
        "instructions",
        "system",
        "stream",
        "max_tokens",
        "max_output_tokens",
        "max_completion_tokens",
        "authorization",
    }
)
_ANTHROPIC_VERSION = "2023-06-01"
_HTTP_TOKEN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def _text(env: Mapping[str, str], name: str, default: str = "") -> str:
    return (env.get(name) or "").strip() or default


def _required(env: Mapping[str, str], name: str) -> str:
    value = _text(env, name)
    if not value:
        raise ProviderSettingsError(f"{name} is required")
    return value


def _required_secret(env: Mapping[str, str], name: str) -> str:
    value = _required(env, name)
    if not _valid_header_value(value):
        raise ProviderSettingsError(f"{name} must be a valid HTTP header value")
    return value


def _protocol(env: Mapping[str, str], name: str, default: str, allowed: frozenset[str]) -> str:
    value = _text(env, name, default).lower()
    if value not in allowed:
        raise ProviderSettingsError(f"{name} is not supported")
    return value


def _budget(env: Mapping[str, str], name: str) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        raise ProviderSettingsError(f"{name} must be 0 or 256–4096") from None
    if value and not 256 <= value <= 4096:
        raise ProviderSettingsError(f"{name} must be 0 or 256–4096")
    return value


def _timeout(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ProviderSettingsError(f"{name} must be a positive number") from None
    if not math.isfinite(value) or value <= 0:
        raise ProviderSettingsError(f"{name} must be a positive number")
    return value


def _temperature(env: Mapping[str, str]) -> float | None:
    raw = (env.get("CUSTOM_TEMPERATURE") or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ProviderSettingsError("CUSTOM_TEMPERATURE must be between 0 and 2") from None
    if not math.isfinite(value) or not 0 <= value <= 2:
        raise ProviderSettingsError("CUSTOM_TEMPERATURE must be between 0 and 2")
    return value


def _reject_json_constant(value: str) -> Any:
    raise ValueError(value)


def _json_object(env: Mapping[str, str], name: str) -> dict[str, Any]:
    raw = (env.get(name) or "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw, parse_constant=_reject_json_constant)
        if not isinstance(value, dict):
            raise ValueError
        # Match the JSON encoding used for provider requests, including nested values.
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError):
        raise ProviderSettingsError(f"{name} must be a valid UTF-8 JSON object") from None
    return value


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _validate_url(value: str, name: str, *, allow_query: bool) -> None:
    try:
        parsed = urlsplit(value)
        username, password, host, port = parsed.username, parsed.password, parsed.hostname, parsed.port
        httpx.URL(value)
    except (ValueError, httpx.InvalidURL):
        raise ProviderSettingsError(f"{name} must be an absolute HTTP(S) URL") from None
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not host:
        raise ProviderSettingsError(f"{name} must be an absolute HTTP(S) URL")
    if any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F for char in value):
        raise ProviderSettingsError(f"{name} must be an absolute HTTP(S) URL")
    if "{" in host or "}" in host:
        raise ProviderSettingsError(f"{name} has an invalid host")
    if port is not None and not 0 <= port <= 65535:
        raise ProviderSettingsError(f"{name} has an invalid port")
    if username is not None or password is not None:
        raise ProviderSettingsError(f"{name} must not include user information")
    if "#" in value:
        raise ProviderSettingsError(f"{name} must not include a fragment")
    if "?" in value and not allow_query:
        raise ProviderSettingsError(f"{name} must not include a query")


def _join_base(base: str, api_type: str) -> str:
    parsed = urlsplit(base)
    path = parsed.path.rstrip("/")
    protocol = _PROTOCOL_PATHS[api_type]
    if path.endswith(("/v1", "/api")):
        version = "/v1" if path.endswith("/v1") else "/api"
        if protocol.startswith(version + "/"):
            protocol = protocol[len(version):]
    return urlunsplit((parsed.scheme, parsed.netloc, path + protocol, "", ""))


def _custom_auth_type(env: Mapping[str, str], api_type: str, key: str) -> str:
    value = _text(env, "CUSTOM_AUTH_TYPE").lower()
    if value and value not in {"bearer", "x-api-key", "none"}:
        raise ProviderSettingsError("CUSTOM_AUTH_TYPE is not supported")
    if value == "none":
        return value
    if value:
        if not key:
            raise ProviderSettingsError("CUSTOM_API_KEY is required for explicit authentication")
        return value
    if not key:
        return "none"
    return "x-api-key" if api_type == "anthropic_messages" else "bearer"


def _valid_header_value(value: str) -> bool:
    if value != value.strip(" \t") or "\x7f" in value:
        return False
    if any(ord(char) < 0x20 and char != "\t" for char in value):
        return False
    try:
        value.encode("ascii")
    except UnicodeEncodeError:
        return False
    return True


def _custom_headers(env: Mapping[str, str], api_type: str, key: str, auth_type: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    has_version = False
    for name, value in _json_object(env, "CUSTOM_HEADERS_JSON").items():
        if not _HTTP_TOKEN.fullmatch(name) or not isinstance(value, str) or not _valid_header_value(value):
            raise ProviderSettingsError("CUSTOM_HEADERS_JSON must contain valid HTTP headers")
        folded = name.casefold()
        if folded in _RESERVED_HEADERS:
            raise ProviderSettingsError("CUSTOM_HEADERS_JSON must not override reserved headers")
        if folded == "anthropic-version":
            if api_type != "anthropic_messages":
                raise ProviderSettingsError("CUSTOM_HEADERS_JSON must not override reserved headers")
            has_version = True
        headers[name] = value
    if api_type == "anthropic_messages" and not has_version:
        headers["anthropic-version"] = _ANTHROPIC_VERSION
    if auth_type == "bearer":
        headers["Authorization"] = f"Bearer {key}"
    elif auth_type == "x-api-key":
        headers["x-api-key"] = key
    return headers


def _custom_params(env: Mapping[str, str], api_type: str) -> dict[str, Any]:
    params = _json_object(env, "CUSTOM_PARAMS_JSON")
    if any(name in _RESERVED_PARAMS for name in params):
        raise ProviderSettingsError("CUSTOM_PARAMS_JSON must not override reserved request fields")
    if api_type == "ollama_chat" and "options" in params:
        options = params["options"]
        if not isinstance(options, dict):
            raise ProviderSettingsError("CUSTOM_PARAMS_JSON must contain an object for options")
        if "num_predict" in options:
            raise ProviderSettingsError("CUSTOM_PARAMS_JSON must not override the output budget")
    return params


def _custom_budget(env: Mapping[str, str]) -> int:
    raw = (env.get("CUSTOM_MAX_OUTPUT_TOKENS") or "").strip()
    if not raw:
        return _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or 768
    try:
        value = int(raw)
    except ValueError:
        raise ProviderSettingsError("CUSTOM_MAX_OUTPUT_TOKENS must be a positive integer") from None
    if value <= 0:
        raise ProviderSettingsError("CUSTOM_MAX_OUTPUT_TOKENS must be a positive integer")
    return value


def _custom_endpoint(env: Mapping[str, str], api_type: str) -> str:
    endpoint = _text(env, "CUSTOM_ENDPOINT")
    base = _text(env, "CUSTOM_BASE_URL")
    if bool(endpoint) == bool(base):
        raise ProviderSettingsError("Set exactly one of CUSTOM_ENDPOINT or CUSTOM_BASE_URL")
    if endpoint:
        _validate_url(endpoint, "CUSTOM_ENDPOINT", allow_query=True)
        return endpoint
    _validate_url(base, "CUSTOM_BASE_URL", allow_query=False)
    return _join_base(base, api_type)


def _deepseek(env: Mapping[str, str]) -> AssistantProfile:
    api_type = _protocol(
        env, "DEEPSEEK_API_TYPE", "openai_responses", frozenset({"openai_responses", "openai_chat"})
    )
    key = _required_secret(env, "DEEPSEEK_API_KEY")
    model = _text(env, "DEEPSEEK_MODEL", "deepseek-flash")
    max_tokens = _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or 768
    if api_type == "openai_responses":
        endpoint = "https://api.deepseek.com/responses"
        params: dict[str, Any] = {
            "reasoning": {"effort": "none"},
            "text": {"format": {"type": "json_object"}},
        }
    else:
        endpoint = "https://api.deepseek.com/chat/completions"
        params = {"thinking": {"type": "disabled"}, "response_format": {"type": "json_object"}}
    return AssistantProfile(
        provider="deepseek",
        api_type=api_type,
        endpoint=endpoint,
        model=model,
        max_tokens=max_tokens,
        read_timeout=35.0,
        params=params,
        headers=_bearer(key),
    )


def _runpod(env: Mapping[str, str]) -> AssistantProfile:
    key = _required_secret(env, "RUNPOD_API_KEY")
    endpoint_id = _required(env, "RUNPOD_ENDPOINT_ID")
    model = _text(env, "RUNPOD_MODEL", "glm-5.3")
    is_glm = "glm" in model.casefold()
    max_tokens = _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or (1536 if is_glm else 768)
    params: dict[str, Any] = {"response_format": {"type": "json_object"}}
    if is_glm:
        params.update(
            temperature=1.0,
            top_p=0.95,
            reasoning_effort=_text(env, "RUNPOD_REASONING_EFFORT", "low"),
        )
    thinking = _text(env, "RUNPOD_THINKING", "default")
    if thinking != "default":
        params["chat_template_kwargs"] = {"enable_thinking": thinking == "enabled"}
    return AssistantProfile(
        provider="runpod",
        api_type="openai_chat",
        endpoint=f"https://api.runpod.ai/v2/{endpoint_id}/openai/v1/chat/completions",
        model=model,
        max_tokens=max_tokens,
        read_timeout=90.0,
        params=params,
        headers=_bearer(key),
    )


def _ollama(env: Mapping[str, str]) -> AssistantProfile:
    api_type = _protocol(
        env,
        "OLLAMA_API_TYPE",
        "openai_responses",
        frozenset({"openai_responses", "openai_chat", "ollama_chat"}),
    )
    key = _required_secret(env, "OLLAMA_API_KEY")
    model = _text(env, "OLLAMA_MODEL", "glm-5.3-flash")
    effort = _text(env, "OLLAMA_REASONING_EFFORT", "low")
    max_tokens = _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or 4096
    endpoints = {
        "openai_responses": "https://ollama.com/v1/responses",
        "openai_chat": "https://ollama.com/v1/chat/completions",
        "ollama_chat": "https://ollama.com/api/chat",
    }
    params: dict[str, Any] = {
        "openai_responses": {"reasoning": {"effort": effort}},
        "openai_chat": {"reasoning_effort": effort},
        "ollama_chat": {"think": effort},
    }[api_type]
    return AssistantProfile(
        provider="ollama",
        api_type=api_type,
        endpoint=endpoints[api_type],
        model=model,
        max_tokens=max_tokens,
        read_timeout=90.0,
        params=params,
        headers=_bearer(key),
        retry_json=True,
    )


def _cloud_ru(env: Mapping[str, str]) -> AssistantProfile:
    key = _required_secret(env, "CLOUD_RU_API_KEY")
    model = _required(env, "CLOUD_RU_MODEL")
    max_tokens = _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or 768
    return AssistantProfile(
        provider="cloud_ru",
        api_type="openai_chat",
        endpoint="https://foundation-models.api.cloud.ru/v1/chat/completions",
        model=model,
        max_tokens=max_tokens,
        read_timeout=90.0,
        headers=_bearer(key),
    )


def _gigachat(env: Mapping[str, str]) -> AssistantProfile:
    key = _required_secret(env, "GIGACHAT_API_KEY")
    model = _required(env, "GIGACHAT_MODEL")
    max_tokens = _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or 768
    ca_file = _text(env, "GIGACHAT_CA_FILE")
    ssl_context = None
    if ca_file:
        try:
            ssl_context = ssl.create_default_context()
            ssl_context.load_verify_locations(cafile=ca_file)
        except (OSError, ValueError):
            raise ProviderSettingsError("GIGACHAT_CA_FILE is not a valid CA file") from None
    return AssistantProfile(
        provider="gigachat",
        api_type="openai_chat",
        endpoint="https://api.giga.chat/v1/chat/completions",
        model=model,
        max_tokens=max_tokens,
        read_timeout=90.0,
        headers={"Accept": "application/json"},
        ca_file=ca_file,
        ssl_context=ssl_context,
        oauth_key=key,
    )


def _openrouter(env: Mapping[str, str]) -> AssistantProfile:
    key = _required_secret(env, "OPENROUTER_API_KEY")
    model = _required(env, "OPENROUTER_MODEL")
    max_tokens = _budget(env, "ASSISTANT_MAX_OUTPUT_TOKENS") or 768
    route = _text(env, "OPENROUTER_ROUTE")
    params: dict[str, Any] = {}
    if route:
        params["provider"] = {
            "only": [route],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    return AssistantProfile(
        provider="openrouter",
        api_type="openai_chat",
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        model=model,
        max_tokens=max_tokens,
        read_timeout=90.0,
        params=params,
        headers=_bearer(key),
    )


def _custom(env: Mapping[str, str]) -> AssistantProfile:
    model = _required(env, "CUSTOM_MODEL")
    api_type = _text(env, "CUSTOM_API_TYPE").lower()
    if not api_type:
        raise ProviderSettingsError("CUSTOM_API_TYPE is required")
    if api_type not in _CUSTOM_API_TYPES:
        raise ProviderSettingsError("CUSTOM_API_TYPE is not supported")
    endpoint = _custom_endpoint(env, api_type)
    key = _text(env, "CUSTOM_API_KEY")
    auth_type = _custom_auth_type(env, api_type, key)
    if auth_type != "none" and not _valid_header_value(key):
        raise ProviderSettingsError("CUSTOM_API_KEY must be a valid HTTP header value")
    params = _custom_params(env, api_type)
    temperature = _temperature(env)
    if temperature is not None:
        if api_type == "ollama_chat":
            options = dict(params.get("options") or {})
            options["temperature"] = temperature
            params["options"] = options
        else:
            params["temperature"] = temperature
    headers = _custom_headers(env, api_type, key, auth_type)
    max_tokens = _custom_budget(env)
    return AssistantProfile(
        provider="custom",
        api_type=api_type,
        endpoint=endpoint,
        model=model,
        max_tokens=max_tokens,
        read_timeout=_timeout(env, "CUSTOM_READ_TIMEOUT", 90.0),
        params=params,
        headers=headers,
    )


ProfileFactory = Callable[[Mapping[str, str]], AssistantProfile]

PROFILE_FACTORIES: dict[str, ProfileFactory] = {
    "deepseek": _deepseek,
    "runpod": _runpod,
    "ollama": _ollama,
    "cloud_ru": _cloud_ru,
    "gigachat": _gigachat,
    "openrouter": _openrouter,
    "custom": _custom,
}


def profile_from_env(environ: Mapping[str, str] | None = None) -> AssistantProfile:
    env = os.environ if environ is None else environ
    provider = _text(env, "ASSISTANT_PROVIDER", "deepseek").lower()
    factory = PROFILE_FACTORIES.get(provider)
    if factory is None:
        raise ProviderSettingsError("ASSISTANT_PROVIDER is not supported")
    return factory(env)
