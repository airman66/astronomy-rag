"""Liveness, readiness and metrics endpoints.

Semantic readiness is owned by the service runtime (``app.runtime``); the
route only reads the state attached to the application instance.
"""

import sqlite3

from fastapi import APIRouter, Request, Response
from fastapi.responses import PlainTextResponse

from app.api.schemas.common import HealthResponse, ReadyResponse
from app.catalog import storage
from app.infra import metrics
from app.runtime import SemanticReadiness

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report process liveness independently of BGE and the catalogue."""
    return HealthResponse(status="ok", service="glossary-rag")


@router.get("/ready", response_model=ReadyResponse, responses={503: {"model": ReadyResponse}})
def readiness(request: Request, response: Response) -> ReadyResponse:
    """Report whether the catalogue and the confirmed semantic index are ready."""
    readiness_state: SemanticReadiness | None = getattr(request.app.state, "semantic_readiness", None)
    try:
        corpus = readiness_state.corpus() if readiness_state is not None else storage.corpus_version()
        semantic = bool(corpus and readiness_state and readiness_state.ready(corpus))
    except (sqlite3.Error, OSError, ValueError):
        corpus, semantic = None, False
    if not semantic:
        response.status_code = 503
    return ReadyResponse(
        status="ready" if semantic else "unavailable",
        catalogue="ready" if corpus else "unavailable",
        semantic="ready" if semantic else "unavailable",
        hybrid_required=True,
    )


@router.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    """Render process counters in Prometheus text format."""
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")
