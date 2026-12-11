"""Map internal failures to the public error envelope."""

from typing import Any, Mapping

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.api.schemas.common import ErrorResponse


def error(
    status: int,
    code: str,
    message: str,
    details: Any = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON error response with the specified status and headers."""
    body = ErrorResponse(code=code, message=message, details=details)
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)


async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Convert request validation issues to the documented error shape."""
    return error(422, "validation_error", "Некорректный запрос", exc.errors())


async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
    """Preserve the status and headers of a framework HTTP error."""
    code = "not_found" if exc.status_code == 404 else "http_error"
    return error(exc.status_code, code, str(exc.detail), headers=exc.headers)
