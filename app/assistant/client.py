"""Compatibility aliases for the assistant LLM client.

The client, profiles, wire adapter, OAuth and errors live in :mod:`app.llm`.
This module keeps the historical imports of the assistant and experiments
working for one release; new code imports ``app.llm`` directly.
"""

from app.llm.client import (
    JSON_RETRY_INSTRUCTION,
    CallSpec,
    Completion,
    CompletionClient,
    LLMClient,
    RetryPolicy,
)
from app.llm.errors import LLMNotConfigured, LLMUnavailable
from app.llm.profiles import LLMProfile, ProviderSettingsError, profile_from_env
from app.llm.wire import FINAL_FINISH_REASONS, WireProvider

ProviderClient = LLMClient
AssistantNotConfigured = LLMNotConfigured
AssistantUnavailable = LLMUnavailable
AssistantProfile = LLMProfile

__all__ = [
    "FINAL_FINISH_REASONS",
    "JSON_RETRY_INSTRUCTION",
    "AssistantNotConfigured",
    "AssistantProfile",
    "AssistantUnavailable",
    "CallSpec",
    "Completion",
    "CompletionClient",
    "LLMClient",
    "LLMProfile",
    "ProviderClient",
    "ProviderSettingsError",
    "RetryPolicy",
    "WireProvider",
    "profile_from_env",
]
