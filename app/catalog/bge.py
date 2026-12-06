"""Call the internal BGE service and validate its encoding contract."""

import math
import os
import time

import numpy as np
import requests

from app.catalog.embedding import ENCODING, RERANKER, RERANKER_REVISION
from app.infra.metrics import count

QUERY_TIMEOUT = float(os.getenv("EMBEDDING_TIMEOUT") or "15")
RERANK_TIMEOUT = float(os.getenv("BGE_RERANK_TIMEOUT") or "8")
RERANK_ENABLED = os.getenv("BGE_RERANK") == "1"


class SemanticUnavailable(ValueError):
    """The BGE service or its compatible corpus is unavailable."""


class EmbeddingBusy(SemanticUnavailable):
    """The encoder is healthy, but its queue cannot accept this request."""


def _post(path: str, payload: dict, timeout: float) -> dict:
    with requests.Session() as session:
        session.trust_env = False
        base_url = (os.getenv("BGE_URL") or "http://bge:8080").rstrip("/")
        response = session.post(f"{base_url}/{path}", json=payload, timeout=timeout)
        if path == "embeddings" and response.status_code == 429:
            raise EmbeddingBusy("BGE encoder is busy")
        response.raise_for_status()
        return response.json()


def encode(texts: list[str], *, timeout: float = QUERY_TIMEOUT) -> np.ndarray:
    started = time.perf_counter()
    count("astronomy_embedding_requests_total")
    try:
        payload = _post("embeddings", {"texts": texts}, timeout)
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
    if not RERANK_ENABLED or len(passages) < 2:
        return None
    started = time.perf_counter()
    count("astronomy_rerank_requests_total")
    try:
        payload = _post("rerank", {"query": query, "passages": passages}, RERANK_TIMEOUT)
        scores = [float(score) for score in payload["scores"]]
        if (
            payload["model"] != RERANKER or payload["revision"] != RERANKER_REVISION
            or len(scores) != len(passages) or not all(math.isfinite(score) for score in scores)
        ):
            raise ValueError("Invalid BGE reranker response")
        return scores
    except (requests.RequestException, ValueError, KeyError, TypeError):
        count("astronomy_rerank_errors_total")
        return None
    finally:
        count("astronomy_rerank_request_seconds_total", time.perf_counter() - started)
