"""Provider-neutral LLM layer: profiles, wire protocols, OAuth, errors and client.

``app.llm`` never imports the assistant, the API, the catalogue, pipelines or
command-line tools. Scenarios depend on it in one direction only.
"""

from app.llm.client import (
    JSON_RETRY_INSTRUCTION,
    CallSpec,
    Completion,
    CompletionClient,
    LLMClient,
    RetryPolicy,
    decode_json,
    encode_json,
    retryable,
    spec_profile,
)
from app.llm.errors import (
    LLMNotConfigured,
    LLMUnavailable,
    ResponseFormatError,
    WireDiagnostics,
    body_usage,
    raise_status,
)
from app.llm.gigachat import GigaChatOAuth
from app.llm.profiles import (
    GIGACHAT_OAUTH_URL,
    GIGACHAT_SCOPE,
    PROFILE_FACTORIES,
    LLMProfile,
    ProviderSettingsError,
    local_profile,
    profile_from_env,
    with_profile,
)
from app.llm.protocols import LLMProvider, LLMResponseError, LLMResult, build_payload, decode_response
from app.llm.transport import (
    LLMConfigurationError,
    LLMSSLError,
    LLMTransport,
    LLMTransportError,
    ProxySelection,
    select_proxy,
)
from app.llm.wire import (
    FINAL_FINISH_REASONS,
    SyncWireProvider,
    WireProvider,
    build_transport,
    diagnostics_for,
    run_coroutine,
    run_sync,
)

__all__ = [
    "FINAL_FINISH_REASONS",
    "GIGACHAT_OAUTH_URL",
    "GIGACHAT_SCOPE",
    "JSON_RETRY_INSTRUCTION",
    "PROFILE_FACTORIES",
    "CallSpec",
    "Completion",
    "CompletionClient",
    "GigaChatOAuth",
    "LLMClient",
    "LLMConfigurationError",
    "LLMNotConfigured",
    "LLMProfile",
    "LLMProvider",
    "LLMResponseError",
    "LLMResult",
    "LLMSSLError",
    "LLMTransport",
    "LLMTransportError",
    "LLMUnavailable",
    "ProxySelection",
    "ProviderSettingsError",
    "ResponseFormatError",
    "RetryPolicy",
    "SyncWireProvider",
    "WireDiagnostics",
    "WireProvider",
    "body_usage",
    "build_payload",
    "build_transport",
    "decode_json",
    "decode_response",
    "diagnostics_for",
    "encode_json",
    "local_profile",
    "profile_from_env",
    "raise_status",
    "retryable",
    "run_coroutine",
    "run_sync",
    "select_proxy",
    "spec_profile",
    "with_profile",
]
