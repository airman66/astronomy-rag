import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread

from fastapi import APIRouter, Request, Response
from fastapi.responses import PlainTextResponse

from app.api.schemas.common import HealthResponse, ReadyResponse
from app.catalog import bge, storage, vector
from app.infra import metrics

router = APIRouter()
PROBE_INTERVAL = 5.0


class SemanticReadiness:
    def __init__(self, *, index_allowed: bool = True) -> None:
        self._index_allowed = index_allowed
        self._result: tuple[float, str | None, tuple | None] = (float("-inf"), None, None)

    def ready(self, corpus: str) -> bool:
        checked, probed_corpus, generation = self._result
        current = vector.current()
        return (
            corpus == probed_corpus and current is not None and generation == current.generation
            and time.monotonic() - checked < PROBE_INTERVAL + bge.QUERY_TIMEOUT
        )

    @contextmanager
    def monitor(self) -> Iterator[None]:
        if not self._index_allowed:
            vector.invalidate_probe()
            yield
            return
        stop = Event()
        Thread(target=self._check, args=(stop,), name="semantic-readiness", daemon=True).start()
        try:
            yield
        finally:
            stop.set()

    def _check(self, stop: Event) -> None:
        while not stop.is_set():
            corpus, generation = None, None
            try:
                corpus = storage.corpus_version()
                generation = vector.probe(corpus)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error):
                vector.invalidate_probe()
            self._result = (time.monotonic(), corpus, generation)
            stop.wait(PROBE_INTERVAL)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="glossary-rag")


@router.get("/ready", response_model=ReadyResponse, responses={503: {"model": ReadyResponse}})
def readiness(request: Request, response: Response) -> ReadyResponse:
    try:
        corpus = storage.corpus_version()
        probe: SemanticReadiness | None = getattr(request.app.state, "semantic_readiness", None)
        semantic = bool(corpus and probe and probe.ready(corpus))
    except (sqlite3.Error, OSError, ValueError):
        corpus, semantic = None, False
    if not semantic:
        response.status_code = 503
    return ReadyResponse(
        status="ready" if semantic else "unavailable", catalogue="ready" if corpus else "unavailable",
        semantic="ready" if semantic else "unavailable", hybrid_required=True,
    )


@router.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")
