"""Call the internal BGE service and validate its encoding contract."""

import math
import os
import threading
import time
from typing import Any

import numpy as np
import requests
from numpy.typing import NDArray
from requests.adapters import HTTPAdapter

from app.catalog.embedding import ENCODING, RERANKER, RERANKER_REVISION
from app.infra.metrics import count

QUERY_TIMEOUT = float(os.getenv("EMBEDDING_TIMEOUT") or "15")
RERANK_TIMEOUT = float(os.getenv("BGE_RERANK_TIMEOUT") or "8")
RERANK_ENABLED = os.getenv("BGE_RERANK") == "1"
POOL_SIZE = 8


class SemanticUnavailable(ValueError):
    """The BGE service or its compatible corpus is unavailable."""


class EmbeddingUnavailable(SemanticUnavailable):
    """The client was closed before it could send the request."""


class EmbeddingBusy(EmbeddingUnavailable):
    """The encoder is healthy, but its queue cannot accept this request."""


class Client:
    """HTTP client for the internal BGE service that keeps connections alive between calls."""

    def __init__(self) -> None:
        """Initialize the client with its configured dependencies."""
        self._lock = threading.Lock()
        self._closing = False
        self.session: requests.Session | None = None
        self._closed = threading.Event()

    @property
    def closed(self) -> bool:
        """Whether the client was closed and has not been reopened since."""
        return self._closed.is_set()

    def post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """Send one JSON request, reusing the pooled connection when possible."""
        session = self._reusable()
        base_url = (os.getenv("BGE_URL") or "http://bge:8080").rstrip("/")
        try:
            response = session.post(f"{base_url}/{path}", json=payload, timeout=timeout)
        except requests.ConnectionError:
            self._discard(session)
            raise
        if path == "embeddings" and response.status_code == 429:
            raise EmbeddingBusy("BGE encoder is busy")
        response.raise_for_status()
        body: dict[str, Any] = response.json()
        return body

    def _reusable(self) -> requests.Session:
        with self._lock:
            if self._closing:
                raise EmbeddingUnavailable("BGE client is closing")
            session = self.session
            if session is None:
                session = self.session = requests.Session()
                session.trust_env = False
                adapter = HTTPAdapter(pool_connections=1, pool_maxsize=POOL_SIZE)
                session.mount("http://", adapter)
                session.mount("https://", adapter)
            return session

    def _discard(self, session: requests.Session) -> None:
        # A stale pooled socket may be the cause; the next call dials a fresh connection.
        with self._lock:
            if self.session is session:
                self.session = None
        try:
            session.close()
        except OSError:
            pass

    def close(self) -> None:
        """Close pooled connections; calls that start afterwards open a new session."""
        with self._lock:
            self._closing = True
            session, self.session = self.session, None
        self._closed.set()
        if session is not None:
            session.close()

    def __exit__(self, *_exc: object) -> None:
        """Release the client resources when the scope exits."""
        self.close()

    def reopen(self) -> None:
        """Allow calls again after ``close``."""
        with self._lock:
            self._closing = False
        self._closed.clear()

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


def encode(texts: list[str], *, timeout: float = QUERY_TIMEOUT) -> NDArray[np.float32]:
    """Encode texts through the process-wide client and validate the pinned contract."""
    return encode_with(None, texts, timeout=timeout)


def encode_with(
    encoder: Client | None,
    texts: list[str],
    *,
    timeout: float = QUERY_TIMEOUT,
) -> NDArray[np.float32]:
    """Encode texts through ``encoder`` or the process-wide client, validating the pinned contract."""
    started = time.perf_counter()
    count("astronomy_embedding_requests_total")
    try:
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
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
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
    if not RERANK_ENABLED or len(passages) < 2:
        return None
    started = time.perf_counter()
    count("astronomy_rerank_requests_total")
    try:
        payload = (
            encoder.post("rerank", {"query": query, "passages": passages}, RERANK_TIMEOUT)
            if encoder is not None
            else _post("rerank", {"query": query, "passages": passages}, RERANK_TIMEOUT)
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
    except (requests.RequestException, ValueError, KeyError, TypeError):
        count("astronomy_rerank_errors_total")
        return None
    finally:
        count("astronomy_rerank_request_seconds_total", time.perf_counter() - started)
