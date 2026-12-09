"""Narrow untrusted JSON containers before interpreting their fields."""

from typing import cast


def object_mapping(value: object) -> dict[str, object]:
    """Require a decoded JSON object with string keys."""
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    mapping = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in mapping):
        raise ValueError("Expected string keys in JSON object")
    return cast(dict[str, object], mapping)


def object_list(value: object) -> list[object]:
    """Require a decoded JSON array."""
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array")
    return cast(list[object], value)
