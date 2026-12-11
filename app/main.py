"""Build the public Astronomy Glossary FastAPI application."""

import mimetypes
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException

from app.api.errors import http_error, validation_error
from app.api.paths import API_PREFIX
from app.api.routes import articles, assistant, health, media, search, terms
from app.api.schemas.common import ErrorResponse
from app.catalog import bge, storage
from app.infra.config import cors_origins, release_directory
from app.infra.redis_limits import RateLimiter, RedisLimiter
from app.llm.client import CompletionClient, LLMClient
from app.middleware.body_limit import AssistantBodyLimitMiddleware
from app.middleware.request_limits import request_limits
from app.runtime import SemanticReadiness
from app.runtime.service import service_lifetime


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Bind the started service to the application for its FastAPI lifespan."""
    config: storage.CatalogueConfig | None = application.state.catalogue
    if config is None:
        config = storage.CatalogueConfig.from_environment(release_directory())
    async with service_lifetime(
        config, application.state.llm_client, encoder=application.state.bge_client
    ) as readiness:
        application.state.semantic_readiness = readiness
        try:
            yield
        finally:
            application.state.semantic_readiness = None


def create_app(
    *,
    rate_limiter: RateLimiter | None = None,
    llm_client: CompletionClient | None = None,
    catalogue: storage.CatalogueConfig | None = None,
    bge_client: bge.Client | None = None,
) -> FastAPI:
    """Construct an ASGI application with its own catalogue, providers and limiter."""
    application = FastAPI(
        title="Astronomy Glossary and RAG",
        version="1.1.0",
        responses={422: {"model": ErrorResponse}},
        lifespan=lifespan,
        exception_handlers={RequestValidationError: validation_error, HTTPException: http_error},
    )
    application.state.rate_limiter = RedisLimiter() if rate_limiter is None else rate_limiter
    application.state.llm_client = LLMClient() if llm_client is None else llm_client
    application.state.catalogue = catalogue
    application.state.bge_client = bge_client

    origins = cors_origins()
    if origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
            allow_credentials=True,
        )

    @application.middleware("http")
    async def scoped_limits(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        runtime: SemanticReadiness | None = getattr(request.app.state, "semantic_readiness", None)
        if runtime is None:
            return await request_limits(request, call_next)
        with runtime.request():
            return await request_limits(request, call_next)

    application.add_middleware(AssistantBodyLimitMiddleware)

    application.include_router(health.router)
    for routes in (terms, articles, media, search, assistant):
        application.include_router(routes.router, prefix=API_PREFIX)
    return application


mimetypes.add_type("image/webp", ".webp")
app = create_app()
