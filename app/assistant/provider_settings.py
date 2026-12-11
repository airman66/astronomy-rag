"""Compatibility aliases for the assistant provider profiles.

The registry lives in :mod:`app.llm.profiles`. This module exists so older
imports keep working for one release; new code imports ``app.llm`` directly.
"""

from app.llm.profiles import (
    PROFILE_FACTORIES,
    LLMProfile,
    ProviderSettingsError,
    profile_from_env,
)

AssistantProfile = LLMProfile

__all__ = [
    "PROFILE_FACTORIES",
    "AssistantProfile",
    "LLMProfile",
    "ProviderSettingsError",
    "profile_from_env",
]
