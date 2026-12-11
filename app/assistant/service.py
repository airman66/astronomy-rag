"""One model call for routing and grounded answers."""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from typing import Annotated, Any, Literal, Protocol, cast

import redis
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.assistant.prompts import (
    ANSWER_PROMPT,
    MISSING_EVIDENCE,
    MISSING_GENERAL_ANSWER,
    OUT_OF_SCOPE,
    PARTIAL_EVIDENCE,
    PROMPT_VERSION,
)
from app.assistant.retrieval import EVIDENCE_LIMIT, Evidence, evidence_for, image_for
from app.assistant.source_policy import (
    ArticleScope,
    allows_glossary,
    explicit_articles,
    proposed_article,
    requires_article,
)
from app.catalog import storage
from app.infra.config import assistant_deadline
from app.infra.redis_limits import RateLimiter
from app.llm.client import CompletionClient
from app.llm.errors import LLMNotConfigured, LLMUnavailable

EvidenceId = Annotated[str, StringConstraints(max_length=64)]
RequestMode = Literal["auto", "term", "article", "explain", "general"]
AnswerMode = Literal["term", "article", "explain", "general", "out_of_scope"]
Coverage = Literal["complete", "partial", "insufficient"]
ArticleFallback = Literal["default", "allow_glossary", "article_only"]
UNSAFE_TEXT = re.compile(r"://|www\.|<\s*/?[a-z][^>]*>|\]\s*[([]", re.IGNORECASE)
log = logging.getLogger(__name__)


class AssistantOverloaded(Exception):
    """An assistant call was rejected because no concurrency slot was available."""

    pass


class _ValidatedClient(Protocol):
    def validate(self) -> object: ...


def _declared_method(instance: object, name: str) -> object | None:
    # Type lookup keeps Mock autoattributes from faking lifecycle hooks.
    method = getattr(type(instance), name, None)
    return method if callable(method) else None


def _validate_client(client: CompletionClient) -> None:
    if _declared_method(client, "validate") is not None:
        cast(_ValidatedClient, client).validate()


class ModelBlock(BaseModel):
    """One model-written passage and the evidence IDs it cites."""

    model_config = ConfigDict(extra="forbid", strict=True)
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2400)]
    evidence_ids: list[EvidenceId] = Field(max_length=EVIDENCE_LIMIT)


class ReplyDecision(BaseModel):
    """The model's proposed mode, coverage, and article scope."""

    model_config = ConfigDict(extra="forbid", strict=True)
    mode: AnswerMode
    coverage: Coverage
    definition_id: EvidenceId | None


class ModelReply(ReplyDecision):
    """Structured model output validated before rendering."""

    article_fallback: ArticleFallback
    article_reference: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)] | None
    )
    blocks: list[ModelBlock] = Field(max_length=8)


def _select_blocks(
    reply: ReplyDecision,
    proposed: Sequence[ModelBlock],
    requested_mode: RequestMode,
    evidence: dict[str, Evidence],
    *,
    fallback: ArticleFallback | None,
    scope: ArticleScope | None,
) -> tuple[AnswerMode, Coverage, list[tuple[str, list[str]]]]:
    mode = reply.mode
    if mode == "out_of_scope":
        return mode, "complete", []
    article_first = fallback in {"article_only", "allow_glossary"} or bool(scope)
    if article_first and requested_mode == "explain" and mode == "article":
        mode = "explain"
    article_to_explain = requested_mode == "article" and mode == "explain"
    if requested_mode != "auto" and requested_mode != mode and not article_to_explain:
        return ("explain" if requested_mode == "article" else requested_mode), "insufficient", []
    if article_first and mode not in {"article", "explain"}:
        return ("explain" if requested_mode == "auto" else mode), "insufficient", []
    if reply.coverage == "insufficient":
        return ("explain" if mode == "article" else mode), "insufficient", []
    if mode == "term":
        key = reply.definition_id or ""
        item = evidence.get(key)
        if item and item.kind == "term" and item.canonical_definition and reply.coverage == "complete":
            return mode, "complete", [(item.canonical_definition, [key])]
        return mode, "insufficient", []

    grounded = mode != "general"
    blocks: list[tuple[str, list[str]]] = []
    for block in proposed:
        ids = block.evidence_ids
        if bool(ids) != grounded:
            continue
        if any(key not in evidence for key in ids):
            continue
        if UNSAFE_TEXT.search(block.text):
            continue
        blocks.append((block.text, list(dict.fromkeys(ids))))

    if article_first:
        article_blocks = [
            (text, keys)
            for text, keys in blocks
            if all(
                evidence[key].record["id"].startswith("article:")
                and (not scope or evidence[key].record["id"] in scope.record_ids)
                for key in keys
            )
        ]
        cited_articles = {
            evidence[key].record["id"]
            for _, keys in article_blocks
            for key in keys
            if evidence[key].kind == "article"
        }
        if cited_articles:
            missing_sources = bool(
                scope and (scope.unresolved or not cited_articles.issuperset(scope.record_ids))
            )
            coverage = "partial" if len(article_blocks) < len(proposed) or missing_sources else reply.coverage
            return ("article" if requested_mode == "article" else mode), coverage, article_blocks
        if fallback != "allow_glossary":
            return "explain", "insufficient", []

    missing_article = mode == "article" and (
        article_first or not any(evidence[key].kind == "article" for _, keys in blocks for key in keys)
    )
    if missing_article:
        mode = "explain"
    glossary_fallback = (
        article_to_explain or missing_article or (mode == "explain" and fallback == "allow_glossary")
    )
    if fallback is not None and glossary_fallback:
        blocks = [
            (text, keys)
            for text, keys in blocks
            if all(evidence[key].record["id"].startswith("term:") for key in keys)
        ]
    if not blocks:
        return mode, "insufficient", []
    if len(blocks) < len(proposed) or (
        (missing_article or article_to_explain) and fallback != "allow_glossary"
    ):
        return mode, "partial", blocks
    return mode, reply.coverage, blocks


def render(
    reply: ReplyDecision,
    blocks: Sequence[ModelBlock],
    requested_mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    model: str,
    *,
    question: str = "",
    article_scope: ArticleScope | None = None,
    prompt_version: str = PROMPT_VERSION,
    provider: str | None = None,
    api_type: str | None = None,
) -> dict[str, Any]:
    """Assemble an answer from validated passages, citations, and frozen images."""
    fallback: ArticleFallback | None = None
    if isinstance(reply, ModelReply) and requested_mode != "general":
        if allows_glossary(question):
            fallback = "allow_glossary"
        elif reply.article_fallback == "article_only" or requires_article(
            question, requested_article=requested_mode == "article"
        ):
            fallback = "article_only"
        else:
            fallback = "default"
        if not article_scope and reply.article_reference:
            titles = [
                (item.record["id"], localized["title"])
                for item in evidence.values()
                if item.kind == "article"
                for localized in item.record["locales"].values()
            ]
            article_scope = proposed_article(
                question, reply.article_reference, titles, require_match=fallback != "default"
            )
    mode, coverage, passages = _select_blocks(
        reply,
        blocks,
        requested_mode,
        evidence,
        fallback=fallback,
        scope=article_scope,
    )
    source_ids = list(dict.fromkeys(key for _, keys in passages for key in keys))
    indices = {key: index for index, key in enumerate(source_ids)}
    used = [evidence[key] for key in source_ids]
    primary = next((item for item in used if item.kind == mode), used[0] if used else None)

    if mode == "out_of_scope":
        text = OUT_OF_SCOPE[locale]
    elif not passages:
        text = (MISSING_GENERAL_ANSWER if mode == "general" else MISSING_EVIDENCE)[locale]
    else:
        text = "\n\n".join(text for text, _ in passages)
        if coverage == "partial" and mode != "general":
            text += "\n\n" + PARTIAL_EVIDENCE[locale]

    images_by_url: dict[str, dict[str, Any]] = {}
    for item in used:
        image = item.image
        if image:
            images_by_url.setdefault(image["url"], {"record_id": item.record["id"], **image})

    review_status = None
    if used:
        review_status = "draft" if any(item.review_status == "draft" for item in used) else "reviewed"
    diagnostics = {"prompt_version": prompt_version, "model": model}
    if provider is not None:
        diagnostics["provider"] = provider
    if api_type is not None:
        diagnostics["api_type"] = api_type

    return {
        "mode": mode,
        "grounding": {"out_of_scope": "policy", "general": "model"}.get(mode, "knowledge_base"),
        "answer": text,
        "primary_url": primary.url if primary else None,
        "sources": [
            {**item.reference(), "url": item.url, "review_status": item.review_status} for item in used
        ],
        "images": list(images_by_url.values())[:3],
        "review_status": review_status,
        "coverage": coverage,
        "blocks": [
            {"text": text, "source_indices": [indices[key] for key in keys]} for text, keys in passages
        ],
        "diagnostics": diagnostics,
    }


def answer_payload(
    question: str,
    mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    hint: str | None,
    *,
    article_scope: ArticleScope | None = None,
) -> dict[str, object]:
    """Build the prompt input from the question and packed evidence."""
    payload: dict[str, object] = {
        "question": question,
        "locale": locale,
        "requested_mode": mode,
        "page_evidence_ids": [key for key, item in evidence.items() if item.record["id"] == hint],
        "evidence": [
            {
                "id": key,
                "kind": item.kind,
                "title": item.title,
                "heading": item.heading,
                "definition": item.canonical_definition is not None,
                "text": item.text,
            }
            for key, item in evidence.items()
        ],
    }
    if article_scope:
        payload["requested_articles"] = {
            record_id: [key for key, item in evidence.items() if item.record["id"] == record_id]
            for record_id in article_scope.record_ids
        }
        payload["unresolved_article_reference"] = article_scope.unresolved
    return payload


def _resolve_with_one_snapshot(
    question: str,
    locale: str,
    hint: str | None,
    mode: RequestMode,
    trace: dict[str, Any] | None,
    allow_index_load: bool,
    require_semantic: bool,
) -> tuple[ArticleScope, dict[str, Evidence]]:
    """Resolve the article scope and pack evidence from one catalogue snapshot."""
    with storage.snapshot() as catalogue:
        scope = explicit_articles(question, hint, catalogue)
        evidence = evidence_for(
            question,
            locale,
            prefer_article=mode == "article",
            context_record_id=hint,
            trace=trace,
            allow_index_load=allow_index_load,
            article_scope=scope,
            require_semantic=require_semantic,
            snapshot=catalogue,
        )
        evidence = {
            key: replace(item, image=image_for(item.record, item.section, locale, snapshot=catalogue))
            for key, item in evidence.items()
        }
    return scope, evidence


async def prepare_answer(
    question: str,
    mode: RequestMode,
    locale: str,
    context: dict[str, object] | None,
    *,
    trace: dict[str, Any] | None = None,
    allow_index_load: bool = True,
    require_semantic: bool = False,
) -> tuple[dict[str, object], dict[str, Evidence], ArticleScope | None]:
    """Resolve scope and collect evidence before the model call."""
    started = time.perf_counter()
    raw_hint = (context or {}).get("record_id")
    hint = raw_hint if isinstance(raw_hint, str) else None
    scope = None
    if mode == "general":
        evidence = {}
    else:
        scope, evidence = await asyncio.to_thread(
            _resolve_with_one_snapshot,
            question,
            locale,
            hint,
            mode,
            trace,
            allow_index_load,
            require_semantic,
        )
    payload = answer_payload(question, mode, locale, evidence, hint, article_scope=scope)
    if trace is not None:
        trace["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 3)
        trace["evidence"] = [
            {"id": key, **item.reference(), "url": item.url, "text": item.text}
            for key, item in evidence.items()
        ]
    return payload, evidence, scope


async def answer(
    question: str,
    mode: RequestMode,
    locale: str,
    context: dict[str, object] | None,
    client: CompletionClient,
    *,
    trace: dict[str, Any] | None = None,
    allow_index_load: bool = True,
    require_semantic: bool = False,
) -> dict[str, Any]:
    """Complete and validate one answer, recording timings when requested."""
    payload, evidence, scope = await prepare_answer(
        question,
        mode,
        locale,
        context,
        trace=trace,
        allow_index_load=allow_index_load,
        require_semantic=require_semantic,
    )
    started = time.perf_counter()
    try:
        completion = await client.complete(ANSWER_PROMPT, payload)
    except LLMUnavailable as exc:
        if trace is not None:
            trace["usage"] = exc.usage
            if exc.previous_usage is not None:
                trace["previous_usage"] = exc.previous_usage
        raise
    finally:
        if trace is not None:
            trace["llm_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if trace is not None:
        trace["usage"] = completion.usage
        if completion.previous_usage is not None:
            trace["previous_usage"] = completion.previous_usage
        if completion.provider is not None:
            trace["provider"] = completion.provider
        if completion.api_type is not None:
            trace["api_type"] = completion.api_type
    try:
        reply = ModelReply.model_validate(completion.data)
    except ValidationError:
        raise LLMUnavailable("Модель вернула ответ вне схемы", usage=completion.usage) from None
    return render(
        reply,
        reply.blocks,
        mode,
        locale,
        evidence,
        completion.model,
        question=question,
        article_scope=scope,
        provider=completion.provider,
        api_type=completion.api_type,
    )


async def run_answer(
    question: str,
    mode: RequestMode,
    locale: str,
    context: dict[str, object] | None,
    client: CompletionClient,
    limiter: RateLimiter,
) -> dict[str, Any]:
    """Enforce the deadline and shared Redis lease for an assistant request."""
    _validate_client(client)
    try:
        deadline = assistant_deadline()
    except ValueError:
        raise LLMNotConfigured("Некорректный таймаут помощника") from None

    token = str(uuid.uuid4())
    if not await run_in_threadpool(limiter.acquire_call, token):
        raise AssistantOverloaded("Помощник перегружен")
    try:
        return await asyncio.wait_for(
            answer(question, mode, locale, context, client, allow_index_load=False, require_semantic=True),
            timeout=deadline,
        )
    finally:
        try:
            await run_in_threadpool(limiter.release_call, token)
        except redis.RedisError:
            log.warning("Could not release the assistant slot; it will expire", exc_info=True)
