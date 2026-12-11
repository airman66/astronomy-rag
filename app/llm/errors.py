"""Provider-neutral errors raised by the shared LLM wire layer.

The errors never carry request URLs, proxy credentials, headers or response
bodies: a caller maps them onto its own contract (HTTP status codes for the
service, retry policies for batch tools) using ``status``, ``error_class`` and
``retry_after``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NoReturn, cast

import httpx


class LLMUnavailable(Exception):
    """A request failed after it was made; usage is what the provider reported."""

    def __init__(
        self, message: str, *, usage: dict[str, Any] | None = None, status: int | None = None
    ) -> None:
        """Keep the upstream status and usage with the public error message."""
        super().__init__(message)
        self.status = status
        self.usage: dict[str, Any] = usage or {}
        self.previous_usage: dict[str, Any] | None = None
        self.diagnostics: WireDiagnostics | None = None


class LLMNotConfigured(LLMUnavailable):
    """Missing local configuration or a provider account that rejected the request."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        *,
        usage: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the llmnot configured with its configured dependencies."""
        super().__init__(message, usage=usage, status=status)


def body_usage(response: httpx.Response) -> dict[str, Any]:
    """Usage reported in an error body, when the provider includes one."""
    try:
        body = response.json()
    except ValueError:
        return {}
    if not isinstance(body, dict):
        return {}
    data = cast("dict[object, object]", body)
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return {}
    return {str(key): value for key, value in cast("dict[object, object]", usage).items()}


def raise_status(response: httpx.Response, *, usage: dict[str, Any] | None = None) -> NoReturn:
    """Map a non-success HTTP status onto a configuration or availability error."""
    status = response.status_code
    if status == 402:
        raise LLMNotConfigured("На аккаунте провайдера LLM закончился баланс", status, usage=usage) from None
    if status in (401, 403):
        raise LLMNotConfigured("Провайдер LLM отклонил ключ API", status, usage=usage) from None
    raise LLMUnavailable(f"LLM request failed: HTTP {status}", usage=usage, status=status) from None


@dataclass(frozen=True)
class WireDiagnostics:
    """Stable identifiers for a failed specific wire request.

    ``provider`` and ``api_type`` come from the profile, ``error_class`` from
    the transport (a retry-safe exception name or ``"Timeout"``). ``status`` and
    ``retry_after`` describe an HTTP error response, ``json_retried`` says the
    scenario retried an unparsable body once, and ``no_provider_request`` marks
    a deadline that expired before a second call was sent.
    """

    provider: str | None = None
    api_type: str | None = None
    error_class: str | None = None
    status: int | None = None
    retry_after: str | None = None
    json_retried: bool = False
    no_provider_request: bool = False

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready diagnostics without empty fields."""
        values = {
            "provider": self.provider,
            "api_type": self.api_type,
            "error_class": self.error_class,
            "status": self.status,
            "retry_after": self.retry_after,
            "json_retried": self.json_retried,
            "no_provider_request": self.no_provider_request,
        }
        return {key: value for key, value in values.items() if value not in (None, False)}


@dataclass
class ResponseFormatError(Exception):
    """The model answered, but the body is not the JSON object the scenario requested."""

    message: str
    usage: dict[str, Any] = field(default_factory=dict)
    diagnostics: WireDiagnostics = field(default_factory=WireDiagnostics)
