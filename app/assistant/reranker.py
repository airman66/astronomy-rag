"""Optional HTTP cross-encoder for reordering a bounded passage shortlist."""

import math
import os
from dataclasses import dataclass
from typing import Literal

import httpx

RERANKER_URL_ENV = "ASSISTANT_RERANKER_URL"
RERANKER_TIMEOUT_ENV = "ASSISTANT_RERANKER_TIMEOUT"
DEFAULT_TIMEOUT_SECONDS = 4.0

RerankStatus = Literal["applied", "bypassed", "fallback"]


@dataclass(frozen=True)
class RerankResult:
    status: RerankStatus
    scores: tuple[float, ...] = ()
    reason: str | None = None


def is_configured() -> bool:
    return bool(os.getenv(RERANKER_URL_ENV))


def score_documents(query: str, documents: list[str]) -> RerankResult:
    """Get one finite logit per document, failing open on all sidecar errors."""
    url = os.getenv(RERANKER_URL_ENV)
    if not url:
        return RerankResult("bypassed", reason="disabled")
    if len(documents) < 2:
        return RerankResult("bypassed", reason="insufficient_candidates")

    try:
        timeout = float(os.getenv(RERANKER_TIMEOUT_ENV, str(DEFAULT_TIMEOUT_SECONDS)))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
    except (TypeError, ValueError):
        return RerankResult("fallback", reason="invalid_timeout")

    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.post(
                url,
                json={"query": query, "documents": documents},
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, OSError, TypeError, ValueError):
        return RerankResult("fallback", reason="request_failed")

    if not isinstance(payload, dict):
        return RerankResult("fallback", reason="invalid_response")
    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(documents):
        return RerankResult("fallback", reason="invalid_response")

    scores: list[float] = []
    for value in raw_scores:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return RerankResult("fallback", reason="invalid_response")
        try:
            score = float(value)
        except (OverflowError, TypeError, ValueError):
            return RerankResult("fallback", reason="invalid_response")
        if not math.isfinite(score):
            return RerankResult("fallback", reason="invalid_response")
        scores.append(score)
    return RerankResult("applied", tuple(scores))
