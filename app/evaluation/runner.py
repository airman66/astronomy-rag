"""Render one frozen model comparison request with its original diagnostics."""

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from app.assistant.service import ModelReply, render
from app.assistant.source_policy import ArticleScope
from app.evaluation.artifacts import frozen_digest as digest
from app.evaluation.packed import PackedEvidence, hydrate
from app.llm.transport import LLMTransport


class CompletionCandidate(Protocol):
    """The named completion interface used by frozen benchmark requests."""

    @property
    def name(self) -> str:
        """Return the candidate's stable benchmark name."""
        ...

    async def call(
        self,
        http: httpx.AsyncClient | LLMTransport,
        system: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run this candidate and return its benchmark diagnostics."""
        ...


async def generate(
    system: str,
    snapshot: dict[str, Any],
    candidate: CompletionCandidate,
    http: httpx.AsyncClient | LLMTransport,
    timeout: int,
) -> dict[str, Any]:
    """Run and render one frozen request, keeping the benchmark response schema."""
    row: dict[str, Any] = {
        "id": snapshot["id"],
        "provider": candidate.name,
        "request_sha256": digest([system, snapshot["payload"]]),
    }
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            row.update(await candidate.call(http, system, snapshot["payload"]))
    except TimeoutError:
        row["error"] = "deadline"
        raise SystemExit(f"{candidate.name}: {snapshot['id']}: deadline ({timeout}s) exceeded") from None
    row["llm_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if row.get("http_status") in (401, 402, 403):
        raise SystemExit(f"{candidate.name}: {row['error']}")
    if "error" in row:
        return row
    if row["finish_reason"] != "stop":
        row["error"] = f"finish_reason={row['finish_reason']}"
        return row
    try:
        reply = ModelReply.model_validate_json(row.pop("content") or "")
    except ValidationError:
        row["error"] = "answer schema"
        return row
    known: Sequence[PackedEvidence] = snapshot["evidence"]
    scope = snapshot["scope"]
    payload = snapshot["payload"]
    row["proposed"] = reply.model_dump()
    row["result"] = render(
        reply,
        reply.blocks,
        payload["requested_mode"],
        payload["locale"],
        hydrate(known, locale=payload["locale"]),
        row["reported_model"],
        question=payload["question"],
        article_scope=ArticleScope(tuple(scope["record_ids"]), scope["unresolved"])
        if scope
        else None,
    )
    return row
