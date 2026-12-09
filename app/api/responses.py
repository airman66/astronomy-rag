"""Shared documentation for rate limits and cacheable media."""

from typing import Any

from app.api.schemas.common import ErrorResponse

RETRY_HEADER = {"Retry-After": {"description": "Секунды до повторной попытки", "schema": {"type": "integer"}}}
RATE_LIMITED: dict[int | str, dict[str, Any]] = {
    429: {"model": ErrorResponse, "description": "Лимит запросов превышен", "headers": RETRY_HEADER},
}
IMAGE_TYPES: dict[str, dict[str, Any]] = {
    "image/png": {},
    "image/jpeg": {},
    "image/webp": {},
    "image/gif": {},
    "image/svg+xml": {},
}
