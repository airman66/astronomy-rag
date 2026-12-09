"""Shared envelopes for health checks and error responses."""

from typing import Any, Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness payload returned when the process can answer at all."""

    status: str
    service: str


class ReadyResponse(BaseModel):
    """Readiness payload covering the catalogue and semantic subsystems."""

    status: Literal["ready", "unavailable"]
    catalogue: Literal["ready", "unavailable"]
    semantic: Literal["ready", "unavailable"]
    hybrid_required: bool


class ErrorResponse(BaseModel):
    """Machine-readable error body with a stable code and human-readable message."""

    code: str
    message: str
    details: Any = None
