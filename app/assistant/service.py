"""One model call for routing and grounded answers."""

import asyncio
import hashlib
import inspect
import logging
import math
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Annotated, Any, Literal, Protocol, cast

import redis
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.assistant.prompts import (
    FACT_PROMPT_VERSION,
    MISSING_EVIDENCE,
    MISSING_GENERAL_ANSWER,
    OUT_OF_SCOPE,
    PARTIAL_EVIDENCE,
    PROMPT_PAYLOAD_SCHEMAS,
    PROMPT_TEXTS,
    PROMPT_VERSION,
    SCOPED_PROMPT_VERSION,
)
from app.assistant.retrieval import EVIDENCE_LIMIT, Evidence, evidence_for, image_for
from app.assistant.source_policy import (
    ArticleScope,
    allows_glossary,
    explicit_articles,
    forbids_glossary,
    glossary_only,
    ordered_pair,
    proposed_article,
    question_parts,
    requires_article,
)
from app.catalog import storage
from app.infra.config import assistant_deadline
from app.infra.redis_limits import RateLimiter
from app.llm.client import Completion, CompletionClient
from app.llm.errors import LLMNotConfigured, LLMUnavailable

EvidenceId = Annotated[str, StringConstraints(max_length=64)]
RequestMode = Literal["auto", "term", "article", "explain", "general"]
AnswerMode = Literal["term", "article", "explain", "general", "out_of_scope"]
Coverage = Literal["complete", "partial", "insufficient"]
ArticleFallback = Literal["default", "allow_glossary", "article_only"]
UNSAFE_TEXT = re.compile(r"://|www\.|<\s*/?[a-z][^>]*>|\]\s*[([]", re.IGNORECASE)
#: G2 is off for the served API until an experiment enables it explicitly.
NEW_ANSWER_RETRY_COMPLETENESS = False
#: Private key on a render result, removed before the answer leaves the service.
CITATION_MARKER = "_cited_record_ids"
#: The retry must finish this long before the outer deadline, so timer jitter cannot cancel it
#: after the request was already counted.
RETRY_DEADLINE_MARGIN = 0.25
#: A slice of the remaining budget; the retry never gets the whole tail of the request.
RETRY_MAX_SLICE_FRACTION = 0.5
RETRY_MIN_SLICE = 0.5
log = logging.getLogger(__name__)


class AssistantOverloaded(Exception):
    """An assistant call was rejected because no concurrency slot was available."""

    pass


class _ValidatedClient(Protocol):
    def validate(self) -> object: ...


class _DeadlineCompletionClient(Protocol):
    """A client whose ``complete`` accepts the shared absolute deadline.

    ``CompletionClient`` is deliberately the legacy two-key protocol; the retry
    needs this narrower shape and is cast only after the runtime check passes.
    """

    async def complete(
        self, system: str, payload: dict[str, Any], *, deadline: float | None = None
    ) -> Completion: ...


def _declared_method(instance: object, name: str) -> Callable[..., object] | None:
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
    part: int | None = None
    quote: Annotated[str, StringConstraints(max_length=2400)] | None = None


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
    excluded: set[str] = set(scope.excluded_ids) if scope is not None else set()
    # A forbidden source is never published, but an allowed one still answers: the
    # per-ID filter below drops forbidden citations and nothing else.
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
        # Checked on the record itself, so an excluded term record would be refused too.
        if item is not None and item.record["id"] in excluded:
            return mode, "insufficient", []
        if item and item.kind == "term" and item.canonical_definition and reply.coverage == "complete":
            return mode, "complete", [(item.canonical_definition, [key])]
        return mode, "insufficient", []

    grounded = mode != "general"
    blocks: list[tuple[str, list[str]]] = []
    for block in proposed:
        ids = block.evidence_ids
        if bool(ids) != grounded:
            continue
        # One unsupported block is dropped on its own and never masks the others.
        if any(key not in evidence for key in ids):
            continue
        if excluded and any(evidence[key].record["id"] in excluded for key in ids):
            continue
        if UNSAFE_TEXT.search(block.text):
            continue
        blocks.append((block.text, list(dict.fromkeys(ids))))

    # A complete article-only answer may be labelled explain. Recover it before
    # the glossary fallback discards every block, without changing scoped policy.
    if (
        article_to_explain
        and fallback == "default"
        and not scope
        and isinstance(reply, ModelReply)
        and not reply.article_reference
        and reply.coverage == "complete"
        and blocks
        and len(blocks) == len(proposed)
        and all(
            evidence[key].kind == "article" and evidence[key].record["id"].startswith("article:")
            for _, keys in blocks
            for key in keys
        )
    ):
        return "article", reply.coverage, blocks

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
        # A scope that names articles must cite all of them; an unresolved reference is
        # likewise not fully supported. Either lowers coverage once any article is cited.
        incomplete_scope = bool(
            scope and (scope.unresolved or not cited_articles.issuperset(scope.record_ids))
        )
        if cited_articles:
            coverage = (
                "partial" if incomplete_scope or len(article_blocks) < len(proposed) else reply.coverage
            )
            if requested_mode == "article" or (requested_mode == "auto" and scope and scope.record_ids):
                mode = "article"
            return mode, coverage, article_blocks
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


# Restrict absence cues to the provenance of the answer. Negative scientific
# claims (e.g. "the planet does not emit visible light") are not omissions.
_MISSING_REPORT = re.compile(
    r"\b(?:article|passages?|sources?|materials?|text|glossary|example|excerpt|review)"
    r"\b[^.!?\n]{0,80}?\b(?:(?:does|do|did) not (?:specify|provide|state|mention|report|give|list)"
    r"|(?:has|have) not (?:specified|stated|provided|reported)|contains? no (?:information|data|details)"
    r"|(?:is|are|was|were) not named)\b"
    r"|\b(?:is|are|was|were) not (?:specified|provided|stated|mentioned|reported|given|listed) "
    r"in (?:the |these )?(?:supplied |provided |available )?(?:article|passages?|sources?|materials?|text|glossary|excerpt|review)\b"
    r"|\bв (?:данн\w+ |доступн\w+ |предоставленн\w+ |приведённ\w+ |численном )?"
    r"(?:статье|примере|источник(?:е|ах)|материал(?:е|ах)|тексте|обзоре|справочнике|фрагмент(?:е|ах))\b[^.!?\n]{0,80}?"
    r"\b(?:не (?:указан\w*|сказано|привед[её]н\w*|сообща\w+|упомянут\w*|назван\w*)|нет (?:данных|сведений|информации))\b",
    re.IGNORECASE,
)
_ONLY_GAP = re.compile(
    r"(?:the (?:provided |available )?(?:article|passages?|sources?|text|glossary) "
    r"(?:does|do) not (?:specify|provide|state|mention|report|give|list)"
    r"|в (?:статье|справочнике|материалах|источнике|тексте) (?:нет (?:данных|информации|сведений)|не указано|не сказано))"
    r"(?!.*\b(?:but|however|although|yet|но|однако|зато|хотя|а)\b)[^.!?;\n]*[.!?]?",
    re.IGNORECASE,
)


def _verified_parts(
    question: str, blocks: Sequence[ModelBlock], evidence: dict[str, Evidence], scope: ArticleScope | None
) -> bool:
    """A complete multipart answer needs a local citation witness per question."""
    parts = question_parts(question)
    if not parts or len(blocks) != len(parts):
        return False
    seen: set[str] = set()
    assigned = scope.record_ids if scope and ordered_pair(question, scope) else ()
    for number, block in enumerate(blocks, 1):
        text = " ".join(block.text.casefold().split())
        quote = " ".join((block.quote or "").split())
        if block.part != number or text in seen or len(quote) < 12:
            return False
        if assigned and any(
            key not in evidence or evidence[key].record["id"] != assigned[number - 1]
            for key in block.evidence_ids
        ):
            return False
        if not any(
            key in evidence and quote in " ".join(evidence[key].text.split()) for key in block.evidence_ids
        ):
            return False
        seen.add(text)
    return True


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
    only_terms = False
    if requested_mode != "general":
        only_terms = _glossary_only(question, requested_mode, article_scope)
        no_terms = forbids_glossary(question)
        if only_terms or no_terms:
            evidence = {
                k: item
                for k, item in evidence.items()
                if (not only_terms or item.record["id"].startswith("term:"))
                and (not no_terms or not item.record["id"].startswith("term:"))
            }
        if only_terms and reply.mode == "general":
            reply = reply.model_copy(update={"mode": "explain", "coverage": "insufficient"})
            blocks = []
    if isinstance(reply, ModelReply) and requested_mode != "general":
        if allows_glossary(question):
            fallback = "allow_glossary"
        elif reply.article_fallback == "article_only" or requires_article(
            question, requested_article=requested_mode == "article"
        ):
            fallback = "article_only"
        else:
            fallback = "default"
        if not article_scope and reply.article_reference and not only_terms:
            excluded_titles: set[str] = (
                set(article_scope.excluded_ids) if article_scope is not None else set()
            )
            titles = [
                (item.record["id"], localized["title"])
                for item in evidence.values()
                if item.kind == "article"
                for localized in item.record["locales"].values()
            ]
            # A forbidden title must not be proposed as the scope either.
            titles = [entry for entry in titles if entry[0] not in excluded_titles]
            inherited = article_scope.excluded_ids if article_scope is not None else ()
            proposed = proposed_article(
                question, reply.article_reference, titles, require_match=fallback != "default"
            )
            if proposed is not None:
                # A forbidden title is not offered as a source, and existing exclusions survive.
                proposed = ArticleScope(
                    tuple(record_id for record_id in proposed.record_ids if record_id not in inherited),
                    proposed.unresolved,
                    excluded_ids=tuple(dict.fromkeys((*inherited, *proposed.excluded_ids))),
                )
            if proposed:
                # A truthy scope, including an unresolved reference, replaces the old one so a
                # named-but-unmatched article earlier in the question cannot leak other articles.
                article_scope = proposed
            # ``None`` changes nothing: an existing scope (exclusion-only included) stays.
    mode, coverage, passages = _select_blocks(
        reply,
        blocks,
        requested_mode,
        evidence,
        fallback=fallback,
        scope=article_scope,
    )
    if mode in {"article", "explain"} and coverage == "complete" and passages:
        if prompt_version == FACT_PROMPT_VERSION and not _verified_parts(
            question, blocks, evidence, article_scope
        ):
            coverage = "partial"
        # A permitted glossary response may correctly explain that an article
        # was unavailable. That notice does not make the fallback incomplete.
        fallback_used = fallback == "allow_glossary" and all(
            evidence[key].record["id"].startswith("term:") for _, keys in passages for key in keys
        )
        if not fallback_used and any(_MISSING_REPORT.search(text) for text, _ in passages):
            coverage = "partial"
            if len(passages) == 1 and _ONLY_GAP.fullmatch(passages[0][0]):
                mode, coverage, passages = "explain", "insufficient", []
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
        # Internal marker for the retry comparison: the records the blocks cite. It is
        # stripped before a response leaves render, so the public schema is unchanged.
        CITATION_MARKER: [sorted({evidence[key].record["id"] for key in keys}) for _, keys in passages],
    }


def scoped_answer_payload(
    question: str,
    mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    hint: str | None,
    *,
    article_scope: ArticleScope | None = None,
) -> dict[str, object]:
    """Reproduce the scoped experiment: the baseline JSON plus a version and a source scope."""
    payload = legacy_answer_payload(question, mode, locale, evidence, hint, article_scope=article_scope)
    payload["version"] = SCOPED_PROMPT_VERSION
    if mode != "general":
        # ``ArticleScope.__bool__`` is false for an exclusion-only scope, so test ``None``.
        scope = article_scope if article_scope is not None else ArticleScope()
        if "requested_articles" not in payload:
            # The current schema always tells the model which sources are required and absent.
            payload["requested_articles"] = {}
            payload["unresolved_article_reference"] = False
        groups = cast("dict[str, object]", payload["requested_articles"])
        payload["requested_sources"] = {
            "required": list(scope.record_ids),
            "missing": [record_id for record_id in scope.record_ids if not groups[record_id]],
            "excluded": list(scope.excluded_ids),
            "unresolved": scope.unresolved,
        }
        payload["source_policy"] = {"glossary_only": _glossary_only(question, mode, article_scope)}
    return payload


def legacy_answer_payload(
    question: str,
    mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    hint: str | None,
    *,
    article_scope: ArticleScope | None = None,
) -> dict[str, object]:
    """The frozen baseline JSON, kept callable so a saved run can be replayed as it was sent."""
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


def prompt_for(version: str) -> str:
    """Return the exact system text recorded under ``version`` or fail closed."""
    try:
        return PROMPT_TEXTS[version]
    except KeyError:
        raise ValueError(f"unknown prompt version: {version}") from None


def prompt_fingerprint(version: str) -> str:
    """SHA-256 of one version's exact text, for traces and offline reports only."""
    return hashlib.sha256(prompt_for(version).encode()).hexdigest()


def payload_for(
    version: str,
    question: str,
    mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    hint: str | None,
    *,
    article_scope: ArticleScope | None = None,
) -> dict[str, object]:
    """Rebuild the user JSON that a recorded prompt version was sent with."""
    if version not in PROMPT_TEXTS:
        raise ValueError(f"unknown prompt version: {version}")
    if version == FACT_PROMPT_VERSION:
        payload = legacy_answer_payload(question, mode, locale, evidence, hint, article_scope=article_scope)
        payload["question_parts"] = list(question_parts(question))
        return payload
    if PROMPT_PAYLOAD_SCHEMAS.get(version) == "replay":
        return legacy_answer_payload(question, mode, locale, evidence, hint, article_scope=article_scope)
    return scoped_answer_payload(question, mode, locale, evidence, hint, article_scope=article_scope)


def answer_payload(
    question: str,
    mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    hint: str | None,
    *,
    article_scope: ArticleScope | None = None,
) -> dict[str, object]:
    """Keep single questions and unscoped requests on the frozen baseline."""
    version = PROMPT_VERSION
    if (
        mode in {"auto", "article", "explain"}
        and article_scope
        and article_scope.record_ids
        and not allows_glossary(question)
        and question_parts(question)
    ):
        version = FACT_PROMPT_VERSION
    return payload_for(version, question, mode, locale, evidence, hint, article_scope=article_scope)


def prompt_version_for(payload: dict[str, object]) -> str:
    """Select the system text from server-owned payload fields."""
    return FACT_PROMPT_VERSION if "question_parts" in payload else PROMPT_VERSION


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
        trace["prompt_version"] = prompt_version_for(payload)
        trace["evidence"] = [
            {"id": key, **item.reference(), "url": item.url, "text": item.text}
            for key, item in evidence.items()
        ]
    return payload, evidence, scope


def retry_contract() -> str:
    """The exact condition under which a second content request is allowed.

    The service never re-runs retrieval or preprocessing for it: the same
    evidence, the same deadline and the same lease cover both calls.
    """
    return (
        "G2 runs only with retry_completeness=True, a non-general request, a first answer in "
        "article/explain with an unsupported required scope article that has unused real "
        "evidence, time left before the shared loop deadline, a client whose complete() "
        "accepts keyword-only deadline, and a profile with retry_json=False. It is blocked "
        "when the first call already used a JSON repair (previous_usage). The retry is "
        "accepted only if the whole re-render adds the missing article and raises coverage "
        "without dropping any source shown before."
    )


def _track_call(trace: dict[str, Any] | None, completion: Completion) -> None:
    """Record the first call's usage; ``previous_usage`` stays its own JSON repair."""
    if trace is None:
        return
    trace["usage"] = completion.usage
    if completion.previous_usage is not None and "previous_usage" not in trace:
        trace["previous_usage"] = completion.previous_usage
    trace["calls"] = [completion.usage]


def _accepts_deadline(client: CompletionClient) -> bool:
    """``LLMClient.complete`` takes ``deadline`` as a keyword; both calls share it."""
    complete = _declared_method(client, "complete")
    if complete is None:
        return False
    try:
        signature = inspect.signature(complete)
    except (TypeError, ValueError):
        # A builtin or an extension method has no introspectable signature.
        return False
    parameter = signature.parameters.get("deadline")
    return parameter is not None and parameter.kind is inspect.Parameter.KEYWORD_ONLY


def _json_repair_enabled(client: CompletionClient) -> bool:
    """True when the profile repairs an unparsable body itself, which the opt-in must not retry.

    A client that does not expose a resolved profile is assumed to have no repair,
    so a plain async stub with the real ``complete`` signature stays eligible.
    """
    if _declared_method(client, "validate") is None:
        return False
    try:
        profile = cast(_ValidatedClient, client).validate()
    except LLMUnavailable:
        return False
    return bool(getattr(profile, "retry_json", False))


def _glossary_only(question: str, mode: RequestMode, scope: ArticleScope | None = None) -> bool:
    """The canonical glossary-only rule; fallback permission stays a separate policy."""
    if mode == "general":
        return False
    return glossary_only(question, requested_article=mode == "article" or bool(scope))


def _answer_rules(question: str, mode: RequestMode) -> str:
    """The existing source policy, restated for the second request only."""
    if allows_glossary(question):
        return "source_policy: glossary fallback allowed if a required article cannot be used."
    return "source_policy: keep the stated article or glossary restriction."


def _held_out_sources(
    scope: ArticleScope | None,
    evidence: dict[str, Evidence],
    reply: ModelReply,
) -> tuple[list[str], list[str]]:
    """Required scope articles the first answer did not cite, and their unused real passages."""
    if scope is None or scope.unresolved:
        # An unresolved reference names nothing, so there is no concrete side to fill.
        return [], []
    cited = {key for block in reply.blocks for key in block.evidence_ids}
    cited_records = {evidence[key].record["id"] for key in cited if key in evidence}
    missing = [record_id for record_id in scope.record_ids if record_id not in cited_records]
    candidates = [
        key
        for record_id in missing
        for key, item in evidence.items()
        if item.record["id"] == record_id and item.kind == "article" and key not in cited
    ]
    return missing, candidates[:8]


def _render_for_validation(
    data: object,
    requested_mode: RequestMode,
    locale: str,
    evidence: dict[str, Evidence],
    model: str,
    question: str,
    scope: ArticleScope | None,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any] | None:
    """Validate a whole reply exactly as it would be served, or reject it."""
    try:
        reply = ModelReply.model_validate(data)
    except ValidationError:
        return None
    try:
        return render(
            reply,
            reply.blocks,
            requested_mode,
            locale,
            evidence,
            model,
            question=question,
            article_scope=scope,
            prompt_version=prompt_version,
        )
    except (KeyError, TypeError, ValueError):
        return None


def _cited_records(rendered: dict[str, Any]) -> set[str]:
    """Records cited by the blocks render actually showed."""
    return {str(record_id) for block in rendered[CITATION_MARKER] for record_id in block}


def _public(rendered: dict[str, Any]) -> dict[str, Any]:
    """A render result exactly as the public schema serves it."""
    return {key: value for key, value in rendered.items() if key != CITATION_MARKER}


def _shown_records(rendered: dict[str, Any]) -> set[str]:
    return {str(source["record_id"]) for source in cast("list[dict[str, Any]]", rendered["sources"])}


def _improves(
    first: dict[str, Any],
    candidate: dict[str, Any],
    missing: Sequence[str],
) -> bool:
    """The retry is accepted only for a proven gain with no loss of cited records."""
    order = {"insufficient": 0, "partial": 1, "complete": 2}
    if not set(missing).issubset(_shown_records(candidate)):
        return False
    # Preservation is checked on cited records: a source may be shown only because an
    # earlier block cited it, and the candidate must keep citing everything already cited.
    if not _cited_records(candidate).issuperset(_cited_records(first)):
        return False
    if order[candidate["coverage"]] <= order[first["coverage"]]:
        return False
    return candidate["coverage"] == "complete" or bool(_shown_records(candidate) - _shown_records(first))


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
    deadline: float | None = None,
    retry_completeness: bool = False,
) -> dict[str, Any]:
    """Complete and validate one answer; an optional opt-in retry fills one missing side.

    ``deadline`` is an absolute loop timestamp shared by both calls. The retry
    reuses the evidence collected once, the same lease and the first answer
    when the improvement fails, so a failed retry never loses a usable reply.
    """
    payload, evidence, scope = await prepare_answer(
        question,
        mode,
        locale,
        context,
        trace=trace,
        allow_index_load=allow_index_load,
        require_semantic=require_semantic,
    )
    # prepare_answer closed its snapshot before this point: no SQLite connection is
    # held across either LLM call, and the retry never re-enters retrieval.
    version = prompt_version_for(payload)
    system = prompt_for(version)
    started = time.perf_counter()
    try:
        completion = await client.complete(system, payload)
    except LLMUnavailable as exc:
        if trace is not None:
            trace["usage"] = exc.usage
            if exc.previous_usage is not None:
                trace["previous_usage"] = exc.previous_usage
        raise
    finally:
        if trace is not None:
            trace["llm_ms"] = round((time.perf_counter() - started) * 1000, 3)
    _track_call(trace, completion)
    if trace is not None:
        # The first call keeps its own slot; the retry writes retry_usage separately.
        trace["first_usage"] = completion.usage
    first = _validated_reply(completion)
    first_render = render(
        first,
        first.blocks,
        mode,
        locale,
        evidence,
        completion.model,
        question=question,
        article_scope=scope,
        prompt_version=version,
        provider=completion.provider,
        api_type=completion.api_type,
    )
    missing, candidates = _held_out_sources(scope, evidence, first)

    blocked = (
        not retry_completeness
        or mode == "general"
        or first.mode not in {"article", "explain"}
        or not missing
        or not candidates
        # The JSON repair already spent the budget/snapshot; a third call is not allowed.
        or completion.previous_usage is not None
        or deadline is None
        or not _accepts_deadline(client)
        # Ollama repairs JSON on its own: an opt-in second content call would double it.
        or _json_repair_enabled(client)
    )
    retry_deadline = None if blocked else _retry_deadline(deadline)
    if blocked or retry_deadline is None:
        return _public(first_render)
    if trace is not None:
        trace["retry_parts"] = missing
        trace["first_render"] = {
            "coverage": first_render["coverage"],
            "sources": [source["record_id"] for source in first_render["sources"]],
        }
    retry_payload: dict[str, Any] = {
        **payload,
        "retry_completeness": {
            "unsupported_parts": missing,
            "new_evidence_ids": candidates,
            "rules": _answer_rules(question, mode),
        },
    }
    retry_started = time.perf_counter()
    try:
        # The inner slice ends before the outer wait_for deadline; an expired inner slice
        # is our own TimeoutError, not the caller's cancellation.
        retry_client = cast(_DeadlineCompletionClient, client)
        async with asyncio.timeout_at(retry_deadline):
            retry_completion = await retry_client.complete(system, retry_payload, deadline=retry_deadline)
    except (LLMUnavailable, TimeoutError) as exc:
        # Usage the provider reported for a failed retry is still accounted for, separately.
        _record_retry_usage(trace, exc)
        if trace is not None:
            trace["retry_outcome"] = "failed"
        log.info("Completeness retry failed; keeping the first answer")
        return _public(first_render)
    _record_retry_usage(trace, retry_completion)
    candidate = _render_for_validation(
        retry_completion.data, mode, locale, evidence, retry_completion.model, question, scope, version
    )
    if candidate is None:
        # An invalid citation makes the whole candidate unusable, not just its block.
        accepted = False
    else:
        accepted = _improves(first_render, candidate, missing)
        if trace is not None:
            trace["candidate_render"] = {
                "coverage": candidate["coverage"],
                "sources": [source["record_id"] for source in candidate["sources"]],
            }
    if trace is not None:
        trace["retry_outcome"] = "applied" if accepted else "rejected"
        trace["retry_ms"] = round((time.perf_counter() - retry_started) * 1000, 3)
    return _public(candidate) if accepted and candidate is not None else _public(first_render)


def _retry_deadline(deadline: float | None) -> float | None:
    """An absolute loop time for the retry, or ``None`` when the budget cannot vouch for it.

    The slice keeps a reserve before the outer deadline and never takes the whole
    remaining tail, so timer jitter cannot fire the outer wait_for first.
    """
    if deadline is None:
        return None
    if not math.isfinite(deadline):
        return None
    now = asyncio.get_running_loop().time()
    reserve = min(RETRY_DEADLINE_MARGIN, max(0.0, (deadline - now) / 4))
    remaining = deadline - now - reserve
    if remaining <= RETRY_MIN_SLICE:
        # Too little time for a meaningful second request; skip instead of racing the deadline.
        return None
    return now + remaining * RETRY_MAX_SLICE_FRACTION


def _record_retry_usage(trace: dict[str, Any] | None, outcome: object) -> None:
    """Keep the retry's own usage, separate from the first call, on success or failure."""
    if trace is None:
        return
    if isinstance(outcome, LLMUnavailable):
        usage, previous = outcome.usage, outcome.previous_usage
    else:
        completion = cast(Completion, outcome)
        usage, previous = completion.usage, completion.previous_usage
    trace["retry_usage"] = usage
    existing = trace.get("calls")
    calls: list[dict[str, Any]] = cast("list[dict[str, Any]]", existing) if isinstance(existing, list) else []
    calls.append(usage)
    trace["calls"] = calls
    if previous is not None and trace.get("previous_usage") is None:
        trace["previous_usage"] = previous


def _validated_reply(completion: Completion) -> ModelReply:
    try:
        return ModelReply.model_validate(completion.data)
    except ValidationError:
        raise LLMUnavailable("Модель вернула ответ вне схемы", usage=completion.usage) from None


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

    loop = asyncio.get_running_loop()
    limit = loop.time() + deadline
    token = str(uuid.uuid4())
    if not await run_in_threadpool(limiter.acquire_call, token):
        raise AssistantOverloaded("Помощник перегружен")
    try:
        return await asyncio.wait_for(
            answer(
                question,
                mode,
                locale,
                context,
                client,
                allow_index_load=False,
                require_semantic=True,
                deadline=limit,
                retry_completeness=NEW_ANSWER_RETRY_COMPLETENESS,
            ),
            timeout=deadline,
        )
    finally:
        try:
            await run_in_threadpool(limiter.release_call, token)
        except redis.RedisError:
            log.warning("Could not release the assistant slot; it will expire", exc_info=True)
