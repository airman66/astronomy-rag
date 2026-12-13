"""Rank search hits and prepare context for the astronomy assistant."""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Literal, TypedDict

from app.assistant.source_policy import (
    ARTICLE_ID,
    ARTICLE_REQUEST,
    ArticleScope,
    allows_glossary,
    explicit_articles,
    forbids_glossary,
    glossary_only,
    ordered_pair,
    passage_query,
    question_parts,
    requested_term,
)
from app.catalog import bge, storage
from app.catalog.corpus import Catalogue, Record, normalized_words
from app.catalog.media import IMAGE_SUFFIXES, local_file, localized_digest, localized_filename, media_file_url
from app.catalog.search import rerank_candidates, search_with_mode
from app.infra.json_types import object_mapping


def _illustration(catalogue: Catalogue, number: int) -> dict[str, object] | None:
    """Read the illustration manifest entry from the request's own snapshot."""
    return catalogue.illustration(number)


def _hydrate(catalogue: Catalogue, record_id: str) -> Record | None:
    """Read one record from the request's own catalogue snapshot."""
    return catalogue.record(record_id)


def _within_record(
    catalogue: Catalogue, query: str, locale: str, limit: int, record_id: str
) -> list[dict[str, Any]]:
    """Read within-record FTS hits from the request's own catalogue snapshot."""
    return [dict(hit) for hit in catalogue.lexical(query, locale, limit, record_id=record_id)]


def _passage_evidence(
    record: Mapping[str, Any],
    localized: Mapping[str, Any],
    media: Mapping[str, dict[str, Any]],
    locale: str,
    section: Mapping[str, Any] | None,
    section_id: str,
    passage: Mapping[str, Any],
    used_chunks: set[tuple[str, str]],
    known: Mapping[tuple[str, str], Evidence] | None = None,
) -> Evidence | None:
    """Resolve one extra vector passage inside the current hit's own record and section.

    Duplicates are decided by the caller on the text it actually emits, so the
    already used chunk is the only precheck here. ``known`` holds the exact
    evidence already emitted per chunk: it is reused instead of re-derived, so
    a passage that is the current primary is still returned by its chunk.
    """
    chunk_id = passage.get("chunk_id")
    if not chunk_id or not passage.get("evidence_text"):
        return None
    key = (str(record["id"]), str(chunk_id))
    if known is not None and key in known:
        return known[key]
    if key in used_chunks:
        return None
    if section and section["type"] == "definition":
        return None
    if section and section["type"] != "media_collection":
        item = _section_evidence(record, localized, section, dict(passage))
    elif section_id in media:
        item = _caption_evidence(record, localized, media[section_id], locale, dict(passage))
    else:
        item = None
    if item is not None:
        used_chunks.add(key)
    return item


def image_for(
    record: Mapping[str, Any], section: Mapping[str, Any], locale: str, *, snapshot: Catalogue | None = None
) -> dict[str, Any] | None:
    """Pick the cover illustration or source media shown with one evidence section."""
    with nullcontext(snapshot) if snapshot is not None else storage.snapshot() as catalogue:
        return _image_for(record, section, locale, catalogue)


def _image_for(
    record: Mapping[str, Any], section: Mapping[str, Any], locale: str, catalogue: Catalogue
) -> dict[str, Any] | None:
    illustration = record.get("illustration")
    caption = section["type"] == "caption"
    if not caption and illustration and illustration.get("url"):
        full_illustration = _illustration(catalogue, int(record["source"]["term_number"]))
        filename = full_illustration.get("path") if full_illustration else None
        path = local_file(storage.catalogue().data, filename if isinstance(filename, str) else None)
        if path:
            source = object_mapping((full_illustration or {}).get("source") or {})
            return {
                "url": illustration["url"],
                "alt": illustration.get(f"alt_{locale}", ""),
                "caption": illustration.get(f"caption_{locale}", ""),
                "kind": "illustration",
                "credit": source.get("author"),
                "credit_url": source.get("file_page"),
                "license": source.get("license"),
                "license_url": source.get("license_url"),
                "modified": source.get("modified"),
            }
    media_ids = set(section.get("media_ids", []))
    media_items = [item for item in record.get("media", []) if not caption or item["id"] in media_ids]
    for media in sorted(media_items, key=lambda item: item["id"] not in media_ids):
        path = local_file(storage.catalogue().data, localized_filename(media, locale))
        if path and path.suffix.lower() in IMAGE_SUFFIXES:
            return {
                "url": media_file_url(media["id"], locale, localized_digest(media, locale)),
                "alt": media.get(f"alt_{locale}") or media.get(f"title_{locale}", ""),
                "caption": media.get(f"short_caption_{locale}") or media.get(f"caption_{locale}", ""),
                "kind": "source_media",
                "credit": media.get("credit"),
                "credit_url": media.get("credit_url"),
                "license": media.get("license"),
                "license_url": media.get("license_url"),
            }
    return None


EVIDENCE_LIMIT = 8
FRAGMENT_LIMIT = 1800
CONTEXT_LIMIT = 8500
ARTICLE_CONTEXT_LIMIT = 12500
ARTICLE_EVIDENCE_LIMIT = 10
COMPARISON_CONTEXT_LIMIT = 16000
COMPARISON_EVIDENCE_LIMIT = 12
COMPARISON_FRAGMENT_LIMIT = 3200
PACKING_VERSION = "2026-12-13.3"
# Offline ablation switch for Sol: edit one constant, rerun, no environment reads.
EXTRA_PASSAGES_ENABLED = True
ARTICLE_PASSAGES_REQUEST = re.compile(
    r"\b(?:по статье|из статьи|use (?:the |an? )?article|from (?:the |an? )?article)\b", re.IGNORECASE
)
DEFINITION_REQUEST = re.compile(r"\b(?:define(?:\s+(?:an?|the))?|дай(?:те)?\s+определение)\s+", re.IGNORECASE)
NON_EVIDENCE_HEADINGS = (
    "activit",
    "related media",
    "related diagram",
    "external link",
    "further reading",
    "активност",
    "учебн",
    "образовательн",
    "связанн",
    "ссылк",
    "дополнительное чтение",
)
EvidenceKind = Literal["term", "article", "caption"]


class EvidenceReference(TypedDict):
    """The stable source identifiers carried in citations."""

    record_id: str
    section_id: str
    chunk_id: str | None


@dataclass(frozen=True)
class Evidence:
    """A source fragment and its metadata captured for one prompt."""

    record: Mapping[str, Any]
    section: Mapping[str, Any]
    kind: EvidenceKind
    title: str
    heading: str
    text: str
    canonical_definition: str | None
    url: str
    review_status: str
    chunk_id: str | None
    image: dict[str, Any] | None = None

    def reference(self) -> EvidenceReference:
        """Return the record, section, and chunk identifiers for this fragment."""
        return {"record_id": self.record["id"], "section_id": self.section["id"], "chunk_id": self.chunk_id}


def _page_evidence(
    record_id: str, locale: str, catalogue: Catalogue, question: str = ""
) -> tuple[Record, Evidence] | None:
    """Resolve a user-supplied page hint against the local catalogue only."""
    record: Record | None
    if record_id.startswith("term:") and len(record_id) <= 24 and record_id[5:].isdigit():
        number = int(record_id[5:])
        if number > 2**63 - 1:
            return None
        record = catalogue.term(number)
    elif (
        record_id.startswith("article:")
        and len(record_id) <= 180
        and re.fullmatch(
            r"article:[A-Za-z0-9_.:-]+",
            record_id,
        )
    ):
        record = catalogue.article(record_id)
    else:
        return None
    if record is None or locale not in record.get("locales", {}):
        return None
    localized = record["locales"][locale]
    if question and record_id.startswith("article:"):
        sections = {section["id"]: section for section in record["sections"]}
        for hit in _within_record(catalogue, question, locale, EVIDENCE_LIMIT, record_id):
            section = sections.get(hit["section_id"])
            if section and section["type"] != "media_collection":
                if item := _section_evidence(record, localized, section, hit):
                    return record, item
    ordered = sorted(record["sections"], key=lambda section: section["type"] != "definition")
    for section in ordered:
        if item := _section_evidence(record, localized, section, {}):
            return record, item
    return None


def evidence_for(
    question: str,
    locale: str,
    *,
    prefer_article: bool = False,
    context_record_id: str | None = None,
    trace: dict[str, Any] | None = None,
    allow_index_load: bool = True,
    article_scope: ArticleScope | None = None,
    require_semantic: bool = False,
    snapshot: Catalogue | None = None,
) -> dict[str, Evidence]:
    """Keep exact passages, diversify by record and reserve space for a matching article.

    Scope resolution, FTS hits, record hydration and page hints all read from
    one catalogue snapshot. Pass ``snapshot`` to share the caller's connection;
    otherwise one is opened for this call and closed before it returns.
    """
    with nullcontext(snapshot) if snapshot is not None else storage.snapshot() as catalogue:
        return _evidence_for(
            catalogue,
            question,
            locale,
            prefer_article=prefer_article,
            context_record_id=context_record_id,
            trace=trace,
            allow_index_load=allow_index_load,
            article_scope=article_scope,
            require_semantic=require_semantic,
        )


def _evidence_for(
    catalogue: Catalogue,
    question: str,
    locale: str,
    *,
    prefer_article: bool,
    context_record_id: str | None,
    trace: dict[str, Any] | None,
    allow_index_load: bool,
    article_scope: ArticleScope | None,
    require_semantic: bool,
) -> dict[str, Evidence]:
    scope = (
        article_scope
        if article_scope is not None
        else explicit_articles(question, context_record_id, catalogue)
    )
    # Exclusions apply even when no positive record was requested: such a scope
    # is falsey but still forbids its records.
    excluded = set(scope.excluded_ids)
    if context_record_id and context_record_id in excluded:
        # The open page is only a hint. Once forbidden it stops being context
        # and is never pinned.
        context_record_id = None
    targets = [record_id for record_id in scope.record_ids if record_id not in excluded]
    # "Glossary only" keeps terms alone and drops every article.
    terms_only = glossary_only(question, requested_article=bool(scope))
    no_terms = forbids_glossary(question)
    if context_record_id and (
        (terms_only and not context_record_id.startswith("term:"))
        or (no_terms and context_record_id.startswith("term:"))
    ):
        context_record_id = None
    if scope:
        fallback = allows_glossary(question)
        focus = requested_term(question) if not targets and fallback and scope.unresolved else None
        query = focus or passage_query(question, targets, catalogue)
        hits, search_mode = search_with_mode(
            query,
            locale,
            limit=80,
            allow_index_load=allow_index_load,
            record_ids=tuple(targets)[:EVIDENCE_LIMIT],
            include_glossary=fallback,
            passage_candidates=True,
            parts=question_parts(query) if targets else (),
            assigned=ordered_pair(question, scope),
        )
        if not targets:
            # A falsey scope still carries its exclusions: keep terms only when
            # the question allows them.
            hits = (
                [
                    hit
                    for hit in hits
                    if hit["record_id"].startswith("term:") and hit["record_id"] not in excluded
                ]
                if fallback
                else []
            )
    else:
        hits, search_mode = search_with_mode(
            question, locale, limit=80, allow_index_load=allow_index_load, passage_candidates=True
        )
    if require_semantic and search_mode != "hybrid":
        raise bge.SemanticUnavailable("Семантический поиск временно недоступен")
    hits = rerank_candidates(question, hits)
    if trace is not None:
        trace["search_mode"] = search_mode
        trace["vector_hits"] = sum(bool(hit.get("chunk_id")) for hit in hits)
    records: dict[
        str,
        tuple[
            Mapping[str, Any], Mapping[str, Any], Mapping[str, Mapping[str, Any]], dict[str, dict[str, Any]]
        ],
    ] = {}
    primary: dict[str, Evidence] = {}
    # Primary and support keep the v3 order; extra passages sit behind both.
    extras: dict[tuple[str, str, str], Evidence] = {}
    later: dict[tuple[str, str, str], Evidence] = {}
    used_chunks: set[tuple[str, str]] = set()
    # One stable-first pass over record+section+text: the earliest item wins,
    # later duplicates are dropped before they can reach support or extras.
    chosen_texts: set[tuple[str, str, str]] = set()
    # Exact evidence emitted per chunk: lets a dense top-1/top-2 passage reuse
    # the very item that is already in the candidate order.
    by_chunk: dict[tuple[str, str], Evidence] = {}
    # Dense top passages per section of the hits, with their original rank.
    passage_pool: dict[str, dict[str, dict[str, Any]]] = {}
    for hit in hits:
        record_id = hit["record_id"]
        if record_id in excluded:
            continue
        if record_id not in records:
            is_term = record_id.startswith("term:")
            if (terms_only and not is_term) or ((no_terms or len(records) >= 12) and is_term):
                continue
            record = _hydrate(catalogue, record_id)
            if record is None:
                continue
            localized = record["locales"][locale]
            sections = {section["id"]: section for section in record["sections"]}
            media = {item["id"]: item for item in record.get("media", [])}
            records[record_id] = record, localized, sections, media
            definition = next(
                (section for section in sections.values() if section["type"] == "definition"), None
            )
            if definition and (item := _section_evidence(record, localized, definition, {})):
                primary[record_id] = item
                chosen_texts.add((record_id, item.section["id"], item.text))
                if item.chunk_id:
                    used_chunks.add((item.record["id"], item.chunk_id))
                    by_chunk[(item.record["id"], item.chunk_id)] = item

        record, localized, sections, media = records[record_id]
        section_id = hit["section_id"]
        section = sections.get(section_id)
        if section and section["type"] == "definition":
            if record_id in primary and not primary[record_id].chunk_id and hit.get("chunk_id"):
                item = _section_evidence(record, localized, section, hit)
                if item and item.chunk_id:
                    chosen_texts.discard(
                        (record_id, primary[record_id].section["id"], primary[record_id].text)
                    )
                    primary[record_id] = item
                    chosen_texts.add((record_id, item.section["id"], item.text))
                    used_chunks.add((item.record["id"], item.chunk_id))
                    by_chunk[(item.record["id"], item.chunk_id)] = item
            continue
        if section and section["type"] != "media_collection":
            item = _section_evidence(
                record, localized, section, hit, comparison=len(targets) > 1 and record_id in targets
            )
        else:
            item = (
                _caption_evidence(record, localized, media[section_id], locale, hit)
                if section_id in media
                else None
            )
        if item:
            key = (record_id, item.section["id"], item.text)
            if record_id not in primary:
                primary[record_id] = item
                chosen_texts.add(key)
                if item.chunk_id:
                    used_chunks.add((item.record["id"], item.chunk_id))
                    by_chunk[(item.record["id"], item.chunk_id)] = item
            elif key not in chosen_texts:
                extras.setdefault(key, item)
                chosen_texts.add(key)
        # Multi-article retrieval already emits every ranked chunk as its own hit.
        # Replaying section neighbours here could duplicate a later hit or
        # emit both a truncated version and its full indexed text.
        if len(targets) > 1 and record_id in targets:
            continue
        for passage in hit.get("passages") or ():
            if isinstance(passage.get("rank"), int):
                passage_pool.setdefault(record_id, {}).setdefault(
                    str(passage["chunk_id"]), {**passage, "section_id": section_id}
                )
        if not EXTRA_PASSAGES_ENABLED:
            continue
        for passage in hit.get("passages") or ():
            extra = _passage_evidence(
                record, localized, media, locale, section, section_id, passage, used_chunks, by_chunk
            )
            if extra is None:
                continue
            key = (record_id, extra.section["id"], extra.text)
            if key in chosen_texts or key in later:
                continue
            later[key] = extra
            if extra.chunk_id:
                by_chunk[(extra.record["id"], extra.chunk_id)] = extra

    if scope:
        if not targets:
            # Every explicit target is excluded: the glossary path, and only it,
            # remains as context.
            entries = [item for record_id, item in primary.items() if record_id.startswith("term:")]
            entries += [item for (record_id, _, _), item in extras.items() if record_id.startswith("term:")]
            entries += [item for (record_id, _, _), item in later.items() if record_id.startswith("term:")]
            return _pack_context(entries)
        allowed = ArticleScope(
            tuple(targets),
            scope.unresolved or any(record_id in excluded for record_id in scope.record_ids),
            excluded_ids=scope.excluded_ids,
        )
        return _pack_scoped(allowed, primary, extras, locale, catalogue, later)

    ordered = list(primary.values())
    if context_record_id:
        # Page-relative questions (e.g. "explain this") often have no useful
        # lexical keywords. Keep one actual section from the open page in view.
        pinned = next((item for item in ordered if item.record["id"] == context_record_id), None)
        if pinned is not None:
            ordered.remove(pinned)
        if pinned is None or context_record_id.startswith("article:"):
            page = _page_evidence(context_record_id, locale, catalogue, question)
        else:
            page = None
        if page is not None:
            record, local = page
            if pinned is None or local.section["id"] != pinned.section["id"]:
                if pinned is not None:
                    extras[(context_record_id, pinned.section["id"], pinned.text)] = pinned
                pinned = local
            records[context_record_id] = (
                record,
                record["locales"][locale],
                {section["id"]: section for section in record["sections"]},
                {item["id"]: item for item in record.get("media", [])},
            )
        if pinned is not None:
            ordered.insert(0, pinned)
    if match := DEFINITION_REQUEST.search(question):
        requested = " ".join(normalized_words(question[match.end() :]))
        definition = next(
            (
                item
                for item in ordered
                if item.canonical_definition
                and item.title
                and (requested + " ").startswith(" ".join(normalized_words(item.title)) + " ")
            ),
            None,
        )
        if definition:
            ordered.remove(definition)
            ordered.insert(0, definition)
    article = next((item for item in ordered if item.kind == "article"), None)
    prioritize_article = prefer_article or ARTICLE_REQUEST.search(question) is not None
    lead = ordered[:4]
    if article and (prefer_article or ARTICLE_PASSAGES_REQUEST.search(question)):
        record, localized, sections, _ = records[article.record["id"]]
        direct = [article]
        seen = {article.section["id"]}
        for hit in _within_record(catalogue, question, locale, 6, record["id"]):
            section = sections.get(hit["section_id"])
            if not section or section["id"] in seen:
                continue
            if item := _section_evidence(record, localized, section, hit):
                direct.append(item)
                seen.add(section["id"])
            if len(direct) == 3:
                break
        lead = [*direct, *(item for item in ordered if item is not article)][:4]
    elif article and prioritize_article:
        lead = [article, *(item for item in ordered if item is not article)][:4]
    elif article and article not in lead:
        lead = [*lead[:3], article]
    lead_ids = {item.record["id"] for item in lead}
    lead_passages = {(item.record["id"], item.section["id"], item.text) for item in lead}
    supporting = [
        item for key, item in extras.items() if item.record["id"] in lead_ids and key not in lead_passages
    ]
    if article and prioritize_article:
        supporting.sort(key=lambda item: item.record["id"] != article.record["id"])
    lead.extend(supporting[: EVIDENCE_LIMIT - len(lead)])
    rest = [item for item in ordered if item.record["id"] not in lead_ids]
    packable = [*lead, *rest, *later.values()]
    if not context_record_id:
        dense = _dense_pair(passage_pool, packable, records, locale, by_chunk, chosen_texts)
        if dense:
            packable = _promote_dense(dense, packable)
    packable = _page_context(packable, locale)
    packed = _pack_context(packable)
    if prefer_article and article and not any(item.kind == "term" for item in packed.values()):
        glossary = next((item for item in ordered if item.kind == "term"), None)
        if glossary is not None:
            packed = _pack_context([lead[0], glossary, *(item for item in lead[1:] if item is not glossary)])
    if prefer_article and article and not context_record_id:
        # Extend only after the normal ranking and glossary reservation.
        # Earlier citations keep their original IDs even if a large passage
        # had to be skipped during the first pass.
        extended = list(packed.values())
        for item in packable:
            if item.kind != "article" or not item.chunk_id:
                continue
            if any(
                other.record["id"] == item.record["id"]
                and other.section["id"] == item.section["id"]
                and item.text in other.text
                for other in extended
            ):
                continue
            extended.append(item)
        if len(extended) > len(packed):
            return _pack_context(
                extended,
                context_limit=ARTICLE_CONTEXT_LIMIT,
                evidence_limit=ARTICLE_EVIDENCE_LIMIT,
            )
    return packed


def _dense_pair(
    passage_pool: dict[str, dict[str, dict[str, Any]]],
    packable: list[Evidence],
    records: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Any]],
    locale: str,
    by_chunk: Mapping[tuple[str, str], Evidence],
    chosen_texts: set[tuple[str, str, str]],
) -> list[Evidence]:
    """Pick the dense top-1 of an article that is already in the candidate order.

    The rank-2 passage joins only when it comes from the same record and
    section. A rank-2 from another record or section never takes the slot.
    Hydration reuses the request's own records and ``known`` evidence, so no
    second snapshot is opened and the exact text stays intact.
    """
    present = {item.record["id"] for item in packable}
    for record_id, passages in passage_pool.items():
        if record_id not in present or not record_id.startswith("article:"):
            continue
        ordered_passages = sorted(passages.values(), key=lambda row: (row["rank"], str(row["chunk_id"])))
        top = next((row for row in ordered_passages if row["rank"] == 1), None)
        if top is None:
            continue
        pair = [
            _dense_evidence(record_id, top, records, locale, by_chunk, chosen_texts),
        ]
        neighbour = next(
            (
                row
                for row in ordered_passages
                if row["rank"] == 2
                and str(row.get("section_id")) == str(top.get("section_id"))
                and row["chunk_id"] != top["chunk_id"]
            ),
            None,
        )
        if neighbour is not None:
            pair.append(_dense_evidence(record_id, neighbour, records, locale, by_chunk, chosen_texts))
        resolved = [item for item in pair if item is not None]
        if resolved:
            return resolved[:2]
    return []


def _dense_evidence(
    record_id: str,
    passage: Mapping[str, Any],
    records: Mapping[str, tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any], Any]],
    locale: str,
    by_chunk: Mapping[tuple[str, str], Evidence],
    chosen_texts: set[tuple[str, str, str]],
) -> Evidence | None:
    """Reuse or hydrate one dense passage without opening another snapshot."""
    loaded = records.get(record_id)
    if loaded is None:
        return None
    record, localized, sections, media = loaded
    section_id = str(passage.get("section_id"))
    section = sections.get(section_id)
    if section is None:
        return None
    item = _passage_evidence(record, localized, media, locale, section, section_id, passage, set(), by_chunk)
    if item is None:
        return None
    if item.section["id"] != section_id:
        return None
    if " ".join(str(passage["evidence_text"]).split()) not in " ".join(item.text.split()):
        return None
    chosen_texts.add((record_id, item.section["id"], item.text))
    return item


def _promote_dense(dense: list[Evidence], packable: list[Evidence]) -> list[Evidence]:
    """Move the dense pair to the front of the candidate order.

    Other fragments of the same record+section are withdrawn from the list;
    every other group, the lead composition and the pack budget stay as they
    were, so other documents keep their coverage.
    """
    group = {(item.record["id"], item.section["id"]) for item in dense}
    kept = [item for item in packable if (item.record["id"], item.section["id"]) not in group]
    return [*dense, *kept]


def scoped_hits(
    hits: list[dict[str, Any]],
    question: str,
    locale: str,
    scope: ArticleScope,
    *,
    snapshot: Catalogue | None = None,
) -> list[dict[str, Any]]:
    """Reorder hits for an explicit article scope; shared with retrieval benchmarks.

    When ``snapshot`` is omitted, one reader snapshot is opened and closed for
    the duration of this call.
    """
    with nullcontext(snapshot) if snapshot is not None else storage.snapshot() as catalogue:
        return _scoped_hits(catalogue, hits, question, locale, scope)


def _scoped_hits(
    catalogue: Catalogue, hits: list[dict[str, Any]], question: str, locale: str, scope: ArticleScope
) -> list[dict[str, Any]]:
    query = ARTICLE_ID.sub(" ", question)
    selected: list[dict[str, Any]] = []
    for record_id in scope.record_ids[:EVIDENCE_LIMIT]:
        local = _within_record(catalogue, query, locale, EVIDENCE_LIMIT, record_id)
        global_hits = [hit for hit in hits if hit["record_id"] == record_id]
        exact = {hit["section_id"]: hit for hit in global_hits if hit.get("chunk_id")}
        # Start with the within-article ranking. Prefer exact indexed excerpts
        # over whole sections when the same section also ranked globally.
        selected.extend(exact.get(hit["section_id"], hit) for hit in local)
        seen = {hit["section_id"] for hit in local}
        selected.extend(hit for hit in global_hits if hit["section_id"] not in seen)
    if allows_glossary(question):
        selected.extend(hit for hit in hits if hit["record_id"].startswith("term:"))
    return selected


def _pack_scoped(
    scope: ArticleScope,
    primary: dict[str, Evidence],
    extras: dict[tuple[str, str, str], Evidence],
    locale: str,
    catalogue: Catalogue,
    later: dict[tuple[str, str, str], Evidence] | None = None,
) -> dict[str, Evidence]:
    groups: list[list[Evidence]] = []
    for record_id in scope.record_ids[:EVIDENCE_LIMIT]:
        passages = [item for (rid, _, _), item in extras.items() if rid == record_id]
        if item := primary.get(record_id):
            passages.insert(0, item)
        if not any(item.kind == "article" for item in passages) and (
            page := _page_evidence(record_id, locale, catalogue)
        ):
            passages.insert(0, page[1])
        if passages:
            ranked = sorted(passages, key=lambda item: item.kind != "article")
            groups.append(_page_context(ranked, locale))
    glossary = [item for record_id, item in primary.items() if record_id.startswith("term:")]
    for (record_id, _, _), item in extras.items():
        if record_id.startswith("term:"):
            glossary.append(item)
    # Give every requested article a turn before packing additional passages.
    # zip_longest works on lists, so the glossary itself is the second iterable.
    candidates = [item for row in zip_longest(*groups, glossary) for item in row if item is not None]
    tail = list((later or {}).values())
    return _pack_scoped_context(groups, glossary, candidates, tail)


def _cost(item: Evidence) -> int:
    return len(item.title) + len(item.heading) + len(item.text)


def _page_context(ranked: list[Evidence], locale: str) -> list[Evidence]:
    """Keep both ends of a broken sentence, with distinct source identities."""
    result = list(ranked)
    for anchor in ranked[:3]:
        page = re.fullmatch(r"page-([1-9]\d*)", anchor.section["id"])
        if not page or anchor.kind != "article" or not anchor.chunk_id:
            continue
        record = anchor.record
        localized = record["locales"][locale]
        blocks = localized["blocks"]
        number = int(page[1])
        for left in (number - 1, number):
            before, after = f"page-{left}", f"page-{left + 1}"
            end = (blocks.get(before, {}).get("body") or "").strip()
            start = (blocks.get(after, {}).get("body") or "").strip()
            # Ignore a standalone PDF footer only when detecting the break.
            tail = re.sub(rf"\n+\s*{left}$", "", end).rstrip()
            if not (tail and start and start[0].islower() and (tail[-1].isalpha() or tail[-1] in ",-")):
                continue
            forward = left == number
            text = " ".join(anchor.text.split())
            if forward and not any(" ".join(body.split()).endswith(text) for body in (end, tail)):
                continue
            if not forward and not " ".join(start.split()).startswith(text):
                continue
            sid = after if forward else before
            section = next((s for s in record["sections"] if s["id"] == sid), None)
            if not section or section["type"] != "article_body":
                continue
            # Use a complete canonical paragraph when the exact neighbour
            # is outside top K. Never invent a chunk ID for this excerpt.
            fragment = (start.split("\n\n", 1)[0] if forward else tail.rsplit("\n\n", 1)[-1]).strip()
            if not fragment or len(fragment) > FRAGMENT_LIMIT:
                continue
            same = [
                item for item in result if item.record["id"] == record["id"] and item.section["id"] == sid
            ]
            neighbour = next(
                (item for item in same if " ".join(fragment.split()) in " ".join(item.text.split())), None
            )
            if neighbour is not None:
                result.remove(neighbour)
            elif any(not item.chunk_id for item in same):
                continue
            else:
                neighbour = _section_evidence(record, localized, section, {"evidence_text": fragment})
                if neighbour is None:
                    continue
            result.insert(result.index(anchor) + int(forward), neighbour)
            return result
    return result


def _pack_scoped_context(
    groups: list[list[Evidence]],
    glossary: list[Evidence],
    candidates: list[Evidence],
    later: list[Evidence] | None = None,
) -> dict[str, Evidence]:
    """Reserve the cheapest reachable passage of every scope group before extras.

    The reservation is ``min(cost)`` of every non-empty group that has not been
    served yet, so an earlier pass cannot starve a later document. A group
    takes its first passage from the existing ranking that fits within
    ``remaining - reserved``.

    The planner only runs when it can prove both ends: either the minimal
    passages of all groups fit together, or they do not and the previous
    ranking is kept wholesale. Every other case keeps the prior ordering too,
    so no document is skipped by a partial plan.

    Extra passages of a scoped hit are packable but never reservable: they
    follow ``primary`` and ``extras`` in their first-seen order.
    """
    tail = list(later or ())
    comparison = sum(any(item.chunk_id and item.kind == "article" for item in group) for group in groups) >= 2
    context_limit = COMPARISON_CONTEXT_LIMIT if comparison else CONTEXT_LIMIT
    evidence_limit = COMPARISON_EVIDENCE_LIMIT if comparison else EVIDENCE_LIMIT
    if len(groups) == 1 and any(
        item.kind == "article" and item.chunk_id and item.section["id"].startswith("page-")
        for item in groups[0]
    ):
        context_limit, evidence_limit = ARTICLE_CONTEXT_LIMIT, ARTICLE_EVIDENCE_LIMIT
    budgets = [min(_cost(item) for item in group) for group in groups if group]
    firsts = [group[0] for group in groups if group]
    if sum(budgets) > context_limit or sum(_cost(item) for item in firsts) <= context_limit:
        return _pack_context([*candidates, *tail], context_limit=context_limit, evidence_limit=evidence_limit)
    remaining = context_limit
    pending = list(budgets)
    chosen: list[Evidence] = []
    for group in groups:
        if not group:
            continue
        required = pending.pop(0)
        if required > remaining or len(chosen) >= evidence_limit:
            continue
        reserved = sum(pending)
        pick = next((item for item in group if _cost(item) <= remaining - reserved), None)
        if pick is None:
            continue
        chosen.append(pick)
        remaining -= _cost(pick)
    taken = {(item.record["id"], item.section["id"], item.text) for item in chosen}
    extras = [item for item in candidates if (item.record["id"], item.section["id"], item.text) not in taken]
    covered = taken | {(item.record["id"], item.section["id"], item.text) for item in extras}
    return _pack_context(
        [
            *chosen,
            *extras,
            *(item for item in tail if (item.record["id"], item.section["id"], item.text) not in covered),
        ],
        context_limit=context_limit,
        evidence_limit=evidence_limit,
    )


def _pack_context(
    candidates: list[Evidence], *, context_limit: int = CONTEXT_LIMIT, evidence_limit: int = EVIDENCE_LIMIT
) -> dict[str, Evidence]:
    packed: dict[str, Evidence] = {}
    remaining = context_limit
    for item in candidates:
        size = len(item.text) + len(item.title) + len(item.heading)
        if size <= remaining:
            packed[f"e{len(packed) + 1}"] = item
            remaining -= size
        if len(packed) == evidence_limit:
            break
    return packed


def _section_evidence(
    record: Mapping[str, Any],
    localized: Mapping[str, Any],
    section: Mapping[str, Any],
    hit: dict[str, Any],
    *,
    comparison: bool = False,
) -> Evidence | None:
    block = localized["blocks"].get(section["id"], {})
    canonical = (block.get("body") or "").strip()
    heading = block.get("heading") or section.get("heading") or ""
    if not canonical or (
        section["type"] != "definition"
        and any(marker in str(heading).casefold() for marker in NON_EVIDENCE_HEADINGS)
    ):
        return None
    kind = "article" if record["id"].startswith("article:") else "term"
    url = (
        f"/api/v1/articles/{record['id']}"
        if kind == "article"
        else f"/api/v1/terms/{record['source']['term_number']}"
    )
    return _evidence(
        record, localized["title"], section, canonical, kind, url, hit, heading=heading, comparison=comparison
    )


def _caption_evidence(
    record: Mapping[str, Any],
    localized: Mapping[str, Any],
    media: dict[str, Any],
    locale: str,
    hit: dict[str, Any],
) -> Evidence | None:
    canonical = next(
        (
            media[f"{field}_{locale}"]
            for field in ("caption", "short_caption", "alt")
            if media.get(f"{field}_{locale}")
        ),
        "",
    )
    if not canonical.strip():
        return None
    section = {"id": media["id"], "type": "caption", "media_ids": [media["id"]]}
    return _evidence(
        record,
        localized["title"],
        section,
        canonical,
        "caption",
        f"/api/v1/media/{media['id']}",
        hit,
        heading=media.get(f"title_{locale}") or "",
        review_status=media["review"]["status"],
    )


def _evidence(
    record: Mapping[str, Any],
    title: str,
    section: Mapping[str, Any],
    canonical: str,
    kind: EvidenceKind,
    url: str,
    hit: dict[str, Any],
    *,
    heading: str,
    review_status: str | None = None,
    comparison: bool = False,
) -> Evidence | None:
    exact = hit.get("evidence_text") or ""
    is_definition = section["type"] == "definition"
    normalized = " ".join(canonical.split())
    indexed = " ".join(exact.split())
    matches = bool(indexed and (indexed == normalized if is_definition else indexed in normalized))
    fragment = exact if matches and not is_definition else canonical
    chunk_id = hit.get("chunk_id") if matches else None
    intact = comparison and chunk_id and len(fragment) <= COMPARISON_FRAGMENT_LIMIT
    if not intact and len(fragment) > FRAGMENT_LIMIT and section["type"] == "source_block":
        paragraphs = re.split(r"\n\s*\n", fragment)
        kept: list[str] = []
        size = 0
        for paragraph in paragraphs:
            size += len(paragraph) + (2 if kept else 0)
            if size > FRAGMENT_LIMIT:
                break
            kept.append(paragraph)
        if not kept:
            return None
        fragment = "\n\n".join(kept)
        chunk_id = None
    return Evidence(
        record,
        section,
        kind,
        title,
        heading,
        text=fragment,
        url=url,
        canonical_definition=canonical if is_definition else None,
        review_status=review_status or record["review"]["status"],
        chunk_id=chunk_id,
    )
