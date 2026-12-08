import logging
import mimetypes
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException

from app.api.errors import http_error, validation_error
from app.api.paths import API_PREFIX
from app.api.routes import articles, assistant, health, media, search, terms
from app.api.schemas.common import ErrorResponse
from app.assistant.client import CompletionClient, ProviderClient
from app.catalog import storage
from app.catalog.release import verify_release
from app.infra.config import RELEASE_DIR, cors_origins
from app.infra.redis_limits import RateLimiter, RedisLimiter
from app.middleware.body_limit import AssistantBodyLimitMiddleware
from app.middleware.request_limits import request_limits


def _method(instance: object, name: str) -> Callable[..., Any] | None:
    # Type lookup keeps Mock autoattributes from faking lifecycle hooks.
    method = getattr(type(instance), name, None)
    return method if callable(method) else None


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    index_allowed = True
    if RELEASE_DIR is not None:
        index_allowed = await run_in_threadpool(verify_release, RELEASE_DIR, allow_unavailable_index=True)
        if not index_allowed:
            logging.getLogger("uvicorn.error").warning("Published index is unavailable; catalogue reads remain enabled")
    cold_start = not storage.DB.exists()
    catalog_started = time.perf_counter()
    await run_in_threadpool(storage.ensure_database, True)
    action = "verification" if storage.READ_ONLY else "initial build" if cold_start else "check/rebuild"
    logging.getLogger("uvicorn.error").info(
        "Catalogue %s completed in %.2f seconds",
        action,
        time.perf_counter() - catalog_started,
    )
    readiness = health.SemanticReadiness(index_allowed=index_allowed)
    application.state.semantic_readiness = readiness
    with readiness.monitor():
        client = application.state.llm_client
        prepare = _method(client, "prepare")
        if prepare is not None:
            prepare(client)
        try:
            yield
        finally:
            aclose = _method(client, "aclose")
            if aclose is not None:
                await aclose(client)


def create_app(
    *, rate_limiter: RateLimiter | None = None, llm_client: CompletionClient | None = None,
) -> FastAPI:
    application = FastAPI(
        title="Astronomy Glossary and RAG",
        version="1.1.0",
        responses={422: {"model": ErrorResponse}},
        lifespan=lifespan,
        exception_handlers={RequestValidationError: validation_error, HTTPException: http_error},
    )
    application.state.rate_limiter = RedisLimiter() if rate_limiter is None else rate_limiter
    application.state.llm_client = ProviderClient() if llm_client is None else llm_client

    origins = cors_origins()
    if origins:
        application.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"], allow_credentials=True,
        )
    application.middleware("http")(request_limits)
    application.add_middleware(AssistantBodyLimitMiddleware)

    application.include_router(health.router)
    for routes in (terms, articles, media, search, assistant):
        application.include_router(routes.router, prefix=API_PREFIX)
    return application


mimetypes.add_type("image/webp", ".webp")
app = create_app()
