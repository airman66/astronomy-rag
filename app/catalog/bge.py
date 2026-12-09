"""Call the internal BGE service and validate its encoding contract."""

import math
import os
import threading
import time
from typing import Any

import httpx
import numpy as np
from numpy.typing import NDArray

from app.catalog.embedding import ENCODING, RERANKER, RERANKER_REVISION
from app.infra.metrics import count

POOL_SIZE = 8


def query_timeout() -> float:
    """Resolve the embedding deadline after the caller has loaded its environment."""
    return float(os.getenv("EMBEDDING_TIMEOUT") or "15")


def rerank_enabled() -> bool:
    """Read whether this run has enabled the optional reranker."""
    return os.getenv("BGE_RERANK") == "1"


class SemanticUnavailable(ValueError):
    """The BGE service or its compatible corpus is unavailable."""


class EmbeddingUnavailable(SemanticUnavailable):
    """The client was closed before it could send the request."""


class EmbeddingBusy(EmbeddingUnavailable):
    """The encoder is healthy, but its queue cannot accept this request."""


class Client:
    """HTTP client for the internal BGE service that keeps connections alive between calls."""

    def __init__(self, base_url: str | None = None) -> None:
        """Initialize the client with its configured dependencies."""
        self._lock = threading.Lock()
        self._base_url = base_url
        self._closed = False
        self._http: httpx.Client | None = None

    @property
    def closed(self) -> bool:
        """Whether the client was closed and has not been reopened since."""
        with self._lock:
            return self._closed

    def post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Send one JSON request, reusing the pooled connection when possible."""
        client = self._reusable()
        base_url = (self._base_url or os.getenv("BGE_URL") or "http://bge:8080").rstrip("/")
        try:
            response = client.post(f"{base_url}/{path}", json=payload, timeout=timeout)
        except RuntimeError as exc:
            if client.is_closed:
                raise EmbeddingUnavailable("BGE client is closing") from exc
            raise
        if path == "embeddings" and response.status_code == 429:
            raise EmbeddingBusy("BGE encoder is busy")
        response.raise_for_status()
        body: dict[str, Any] = response.json()
        return body

    def _reusable(self) -> httpx.Client:
        with self._lock:
            if self._closed:
                raise EmbeddingUnavailable("BGE client is closing")
            if self._http is None:
                self._http = httpx.Client(
                    trust_env=False,
                    follow_redirects=True,
                    limits=httpx.Limits(
                        max_connections=POOL_SIZE, max_keepalive_connections=POOL_SIZE, keepalive_expiry=30
                    ),
                )
            return self._http

    def close(self) -> None:
        """Close pooled connections and reject further calls until reopened."""
        with self._lock:
            self._closed = True
            client, self._http = self._http, None
        if client is not None:
            client.close()

    def __exit__(self, *_exc: object) -> None:
        """Release the client resources when the scope exits."""
        self.close()

    def reopen(self) -> None:
        """Allow calls again after ``close``."""
        with self._lock:
            self._closed = False

    def __enter__(self) -> "Client":
        """Enter the managed client scope."""
        return self


_pool_lock = threading.Lock()
_pool: Client | None = None


def client() -> Client:
    """Return the reusable process-wide client used by the module-level helpers."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = Client()
        _pool.reopen()
        return _pool


def close() -> None:
    """Close the process-wide client. Later calls reopen it on demand."""
    with _pool_lock:
        current = _pool
    if current is not None:
        current.close()


def _post(path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    return client().post(path, payload, timeout)


def _number(value: object) -> float:
    """Accept only a JSON number from the BGE response, rejecting bools and strings."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("BGE response is not a number")
    return float(value)


def encode(texts: list[str], *, timeout: float | None = None) -> NDArray[np.float32]:
    """Encode texts through the process-wide client and validate the pinned contract."""
    return encode_with(None, texts, timeout=timeout)


def encode_with(
    encoder: Client | None,
    texts: list[str],
    *,
    timeout: float | None = None,
) -> NDArray[np.float32]:
    """Encode texts through ``encoder`` or the process-wide client, validating the pinned contract."""
    started = time.perf_counter()
    count("astronomy_embedding_requests_total")
    try:
        timeout = query_timeout() if timeout is None else timeout
        payload = (
            encoder.post("embeddings", {"texts": texts}, timeout)
            if encoder is not None
            else _post("embeddings", {"texts": texts}, timeout)
        )
        if payload["encoding"] != ENCODING:
            raise SemanticUnavailable("BGE returned an incompatible encoding configuration")
        vectors = np.asarray(payload["vectors"], dtype=np.float32)
        if vectors.shape != (len(texts), ENCODING["dimension"]):
            raise SemanticUnavailable("BGE returned an invalid embedding shape")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
            raise SemanticUnavailable("BGE returned a non-unit embedding")
        return vectors
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        count("astronomy_embedding_errors_total")
        if isinstance(exc, SemanticUnavailable):
            raise
        raise SemanticUnavailable(str(exc)) from exc
    finally:
        count("astronomy_embedding_request_seconds_total", time.perf_counter() - started)


def rerank(query: str, passages: list[str]) -> list[float] | None:
    """Score passages through the process-wide client when reranking is enabled."""
    return rerank_with(None, query, passages)


def rerank_with(
    encoder: Client | None,
    query: str,
    passages: list[str],
) -> list[float] | None:
    """Score passages through ``encoder`` or the process-wide client, or return None if unavailable."""
    if not rerank_enabled() or len(passages) < 2:
        return None
    started = time.perf_counter()
    count("astronomy_rerank_requests_total")
    try:
        timeout = float(os.getenv("BGE_RERANK_TIMEOUT") or "8")
        payload = (
            encoder.post("rerank", {"query": query, "passages": passages}, timeout)
            if encoder is not None
            else _post("rerank", {"query": query, "passages": passages}, timeout)
        )
        scores = [_number(score) for score in payload["scores"]]
        if (
            payload["model"] != RERANKER
            or payload["revision"] != RERANKER_REVISION
            or len(scores) != len(passages)
            or not all(math.isfinite(score) for score in scores)
        ):
            raise ValueError("Invalid BGE reranker response")
        return scores
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        count("astronomy_rerank_errors_total")
        return None
    finally:
        count("astronomy_rerank_request_seconds_total", time.perf_counter() - started)
