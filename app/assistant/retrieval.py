"""Rank search hits and prepare context for the astronomy assistant."""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
from math import log
from typing import Literal, TypedDict

from app.assistant import reranker
from app.assistant.source_policy import (
    ARTICLE_ID,
    ARTICLE_REQUEST,
    QUOTES,
    ArticleScope,
    allows_glossary,
    explicit_articles,
    requests_glossary,
)
from app.catalog import storage
from app.catalog.media import (
    IMAGE_SUFFIXES,
    local_file,
    localized_digest,
    localized_filename,
    media_file_url,
)
from app.catalog.search import search_with_mode


def image_for(record: dict, section: dict, locale: str) -> dict | None:
    illustration = record.get("illustration")
    caption = section["type"] == "caption"
    if not caption and illustration and illustration.get("url"):
        full_illustration = storage.get_illustration(record["source"]["term_number"])
        filename = full_illustration.get("path", "") if full_illustration else ""
        path = local_file(storage.DATA, filename)
        if path:
            source = (full_illustration or {}).get("source") or {}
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
    media_items = [
        item
        for item in record.get("media", [])
        if not caption or item["id"] in media_ids
    ]
    for media in sorted(media_items, key=lambda item: item["id"] not in media_ids):
        path = local_file(storage.DATA, localized_filename(media, locale))
        if path and path.suffix.lower() in IMAGE_SUFFIXES:
            return {
                "url": media_file_url(
                    media["id"], locale, localized_digest(media, locale)
                ),
                "alt": media.get(f"alt_{locale}") or media.get(f"title_{locale}", ""),
                "caption": media.get(f"short_caption_{locale}")
                or media.get(f"caption_{locale}", ""),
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
RERANK_LIMIT = 20
PACKING_VERSION = "2026-11-29.12"
ARTICLE_PASSAGES_REQUEST = re.compile(
    r"\b(?:по статье|из статьи|use (?:the |an? )?(?:article|pdf|document)|"
    r"from (?:the |an? )?(?:article|pdf|document))\b",
    re.IGNORECASE,
)
ARTICLE_PAGE = re.compile(
    r"\bpage[-\s]?(\d+)\b|\bстр(?:аница)?[.\s-]+(\d+)\b", re.IGNORECASE
)
DEFINITION_REQUEST = re.compile(
    r"\b(?:define(?:\s+(?:an?|the))?|дай(?:те)?\s+определение)\s+", re.IGNORECASE
)
SCOPED_QUERY_PARTS = re.compile(
    r"\b(?:and|but|while|whereas|with|between|и|а|но)\b|[.!?;]+", re.IGNORECASE
)
SCOPED_QUERY_CUES = re.compile(
    r"\b(?:compare|contrast|use(?:\s+two)?|two\s+articles?|in\s+educational\s+materials|"
    r"what\s+the\s+articles?\s+(?:indicate|say)|articles?|pdfs?|documents?|"
    r"сопостав\w*|сравни\w*|свер\w*|стать\w*|в\s+учебных\s+материалах|нужны\s+обе\s+ссылки|"
    r"что\s+указывают\s+стать\w*|mini[- ]review|мини[- ]обзор\w*)\b",
    re.IGNORECASE,
)
SCOPED_EXAMPLE_TAIL = re.compile(
    r"\b(?:one\s+example\s+from\s+each|по\s+одному\s+примеру\s+из\s+каждого)\b",
    re.IGNORECASE,
)
SCOPED_QUESTION_CLAUSE = re.compile(
    r"^[\W_]*(?:what|which|how|why|where|when|who|какой|какая|какое|какие|как|почему|чем|где|когда)\b",
    re.IGNORECASE,
)
SCOPED_SOURCE_ROLE = re.compile(
    r"^[\W_]*(?:for|about|from|with|для|о|об|по|с)\b", re.IGNORECASE
)
GLOSSARY_DIFFERENCE = re.compile(
    r"\b(?:differ\w*\s+from|difference\s+between|отлич\w*\s+от|различ\w*\s+между)\b",
    re.IGNORECASE,
)
SCOPED_QUERY_EXPANSIONS = (
    (
        re.compile(r"\bmeans\s+of\s+representation\b", re.IGNORECASE),
        "perception channels",
    ),
    (re.compile(r"\bdata\s+access\b", re.IGNORECASE), "online data archive"),
    (
        re.compile(r"\bсмен\w*\s+перспектив\w*\b", re.IGNORECASE),
        "изменение восприятия эффект обзора",
    ),
    (re.compile(r"\bаппаратур\w*\b", re.IGNORECASE), "оборудование телескоп камера"),
)
COUNT_WORDS = frozenset(
    {
        "one",
        "two",
        "three",
        "four",
        "five",
        "один",
        "одна",
        "одно",
        "два",
        "две",
        "три",
        "четыре",
        "пять",
    }
)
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
RecordParts = tuple[dict, dict, dict[str, dict], dict[str, dict]]


class EvidenceReference(TypedDict):
    record_id: str
    section_id: str
    chunk_id: str | None


@dataclass(frozen=True)
class Evidence:
    record: dict
    section: dict
    kind: EvidenceKind
    title: str
    heading: str
    text: str
    canonical_definition: str | None
    url: str
    review_status: str
    chunk_id: str | None

    def reference(self) -> EvidenceReference:
        return {
            "record_id": self.record["id"],
            "section_id": self.section["id"],
            "chunk_id": self.chunk_id,
        }


def _page_evidence(record_id: str, locale: str) -> tuple[dict, Evidence] | None:
    """Resolve a user-supplied page hint against the local catalogue only."""
    record: dict | None
    if (
        record_id.startswith("term:")
        and len(record_id) <= 24
        and record_id[5:].isdigit()
    ):
        number = int(record_id[5:])
        if number > 2**63 - 1:
            return None
        number = storage.canonical_term_number(number)
        record = storage.get_term(number)
    elif (
        record_id.startswith("article:")
        and len(record_id) <= 180
        and re.fullmatch(
            r"article:[A-Za-z0-9_.:-]+",
            record_id,
        )
    ):
        record = storage.get_article(record_id)
    else:
        return None
    if record is None or locale not in record.get("locales", {}):
        return None
    localized = record["locales"][locale]
    ordered = sorted(
        record["sections"], key=lambda section: section["type"] != "definition"
    )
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
    trace: dict | None = None,
    allow_index_load: bool = True,
    article_scope: ArticleScope | None = None,
) -> dict[str, Evidence]:
    """Keep exact passages, diversify by record and reserve space for a matching article."""
    scope = (
        article_scope
        if article_scope is not None
        else explicit_articles(question, context_record_id)
    )
    glossary_only = (
        requests_glossary(question)
        and not scope
        and not ARTICLE_REQUEST.search(question)
    )
    direct_term_hits = (
        _explicit_term_hits(question)
        if not scope and not ARTICLE_REQUEST.search(question)
        else []
    )
    hits, search_mode = search_with_mode(
        question,
        locale,
        limit=80,
        allow_index_load=allow_index_load,
        preserve_chunks=True,
    )
    if direct_term_hits:
        direct_keys = {
            (hit["record_id"], hit["section_id"]) for hit in direct_term_hits
        }
        hits = direct_term_hits + [
            hit
            for hit in hits
            if (hit["record_id"], hit["section_id"]) not in direct_keys
        ]
    hits = _canonicalize_term_hits(hits)
    original_hits = hits
    order_changed = False
    glossary_ranks: dict[str, int] = {}
    if scope:
        if scope.record_ids:
            hits = _rerank_hits(
                question,
                locale,
                hits,
                trace,
                allowed_record_ids=set(scope.record_ids),
            )
        else:
            _set_reranker_trace(trace, "bypassed", "empty_article_scope")
        hits = _scoped_hits(hits, question, locale, scope)
    elif glossary_only:
        _set_reranker_trace(trace, "bypassed", "explicit_glossary")
        definition_ranks: dict[str, int] = {}
        first_term_ranks: dict[str, int] = {}
        for rank, hit in enumerate(hits, 1):
            if hit["record_id"].startswith("term:"):
                first_term_ranks.setdefault(hit["record_id"], rank)
                if hit["section_id"] == "definition":
                    definition_ranks.setdefault(hit["record_id"], rank)
        glossary_ranks = dict(definition_ranks)
        for record_id, rank in first_term_ranks.items():
            glossary_ranks.setdefault(record_id, EVIDENCE_LIMIT * 10 + rank)
        hits = [hit for hit in hits if hit["record_id"].startswith("term:")]
    elif direct_term_hits:
        _set_reranker_trace(trace, "bypassed", "exact_term")
    elif not reranker.is_configured():
        _set_reranker_trace(trace, "bypassed", "disabled")
    elif _is_exact_term_query(question):
        _set_reranker_trace(trace, "bypassed", "exact_term")
    else:
        hits = _rerank_hits(question, locale, hits, trace)
        order_changed = hits is not original_hits
    if trace is not None:
        trace["search_mode"] = search_mode
        trace["vector_hits"] = sum(bool(hit.get("chunk_id")) for hit in hits)
    records: dict[str, RecordParts] = {}
    primary: dict[str, Evidence] = {}
    extras: dict[tuple[str, str, str], Evidence] = {}
    for hit in hits:
        record_id = hit["record_id"]
        if record_id not in records:
            is_term = record_id.startswith("term:")
            if (
                len(records) >= (EVIDENCE_LIMIT * 10 if glossary_only else 12)
                and is_term
            ):
                continue
            record = storage.get_record(record_id)
            if record is None:
                continue
            localized = record["locales"][locale]
            sections = {section["id"]: section for section in record["sections"]}
            media = {item["id"]: item for item in record.get("media", [])}
            records[record_id] = record, localized, sections, media
            definition = next(
                (
                    section
                    for section in sections.values()
                    if section["type"] == "definition"
                ),
                None,
            )
            if definition and (
                item := _section_evidence(record, localized, definition, {})
            ):
                primary[record_id] = item

        record, localized, sections, media = records[record_id]
        section_id = hit["section_id"]
        section = sections.get(section_id)
        if (
            glossary_only
            and record_id.startswith("term:")
            and (section is None or section["type"] != "definition")
        ):
            continue
        if section and section["type"] == "definition":
            if (
                record_id in primary
                and not primary[record_id].chunk_id
                and hit.get("chunk_id")
            ):
                item = _section_evidence(record, localized, section, hit)
                if item and item.chunk_id:
                    primary[record_id] = item
            continue
        if section and section["type"] != "media_collection":
            item = _section_evidence(record, localized, section, hit)
        else:
            item = (
                _caption_evidence(record, localized, media[section_id], locale, hit)
                if section_id in media
                else None
            )
        if item:
            if record_id not in primary:
                primary[record_id] = item
            else:
                extras.setdefault((record_id, item.section["id"], item.text), item)

    if scope:
        return _pack_scoped(scope, primary, extras, locale)

    ordered = list(primary.values())
    if glossary_only:
        ordered = _rerank_glossary(ordered, question, locale, glossary_ranks)
    if context_record_id:
        # Page-relative questions (e.g. "explain this") often have no useful
        # lexical keywords. Keep one actual section from the open page in view.
        pinned = next(
            (item for item in ordered if item.record["id"] == context_record_id), None
        )
        if pinned is not None:
            ordered.remove(pinned)
        elif page := _page_evidence(context_record_id, locale):
            record, pinned = page
            records[context_record_id] = (
                record,
                record["locales"][locale],
                {section["id"]: section for section in record["sections"]},
                {item["id"]: item for item in record.get("media", [])},
            )
        if pinned is not None:
            ordered.insert(0, pinned)
    if match := DEFINITION_REQUEST.search(question):
        requested = " ".join(storage.normalized_words(question[match.end() :]))
        definition = next(
            (
                item
                for item in ordered
                if item.canonical_definition
                and item.title
                and (requested + " ").startswith(
                    " ".join(storage.normalized_words(item.title)) + " "
                )
            ),
            None,
        )
        if definition:
            ordered.remove(definition)
            ordered.insert(0, definition)
    article = next((item for item in ordered if item.kind == "article"), None)
    lead = ordered[:4]
    if article and (prefer_article or ARTICLE_PASSAGES_REQUEST.search(question)):
        record, localized, sections, _ = records[article.record["id"]]
        direct = [article]
        seen = {article.section["id"]}
        article_hits = [
            hit
            for hit in hits
            if hit["record_id"] == record["id"] and hit.get("chunk_id")
        ]
        fallback_hits = storage.lexical_search(
            question, locale, 6, record_id=record["id"]
        )
        for hit in [*article_hits, *fallback_hits]:
            section = sections.get(hit["section_id"])
            if not section or section["id"] in seen:
                continue
            if item := _section_evidence(record, localized, section, hit):
                direct.append(item)
                seen.add(section["id"])
            if len(direct) == 3:
                break
        if order_changed and not scope:
            alternative = _competing_article_passages(
                original_hits, records, record["id"]
            )
            if alternative:
                direct = [*direct[:2], *alternative]
        direct_ids = {item.record["id"] for item in direct}
        lead = [
            *direct,
            *(item for item in ordered if item.record["id"] not in direct_ids),
        ][:4]
    elif article and article not in lead:
        lead = [*lead[:3], article]
    lead_ids = {item.record["id"] for item in lead}
    lead_passages = {
        (item.record["id"], item.section["id"], item.text) for item in lead
    }
    supporting = [
        item
        for key, item in extras.items()
        if item.record["id"] in lead_ids and key not in lead_passages
    ]
    lead.extend(supporting[: EVIDENCE_LIMIT - len(lead)])
    lead.extend(item for item in ordered if item.record["id"] not in lead_ids)
    packed = _pack_context(lead)
    if (
        prefer_article
        and article
        and not any(item.kind == "term" for item in packed.values())
    ):
        glossary = next((item for item in ordered if item.kind == "term"), None)
        if glossary is not None:
            return _pack_context(
                [
                    lead[0],
                    glossary,
                    *(item for item in lead[1:] if item is not glossary),
                ]
            )
    return packed


def _competing_article_passages(
    hits: list[dict],
    records: dict[str, RecordParts],
    selected_record_id: str,
) -> list[Evidence]:
    """Keep up to two distinct sections if the original leading article differs."""
    leader: str | None = None
    passages: list[Evidence] = []
    seen: set[str] = set()
    for hit in hits:
        record_id = hit["record_id"]
        if not record_id.startswith("article:"):
            continue
        parts = records.get(record_id)
        if parts is None:
            continue
        record, localized, sections, _ = parts
        section = sections.get(hit["section_id"])
        if section is None or section["type"] == "media_collection":
            continue
        item = _section_evidence(record, localized, section, hit)
        if item is None:
            continue
        if leader is None:
            leader = record_id
            if leader == selected_record_id:
                return []
        if record_id != leader or section["id"] in seen:
            continue
        seen.add(section["id"])
        passages.append(item)
        if len(passages) == 2:
            break
    return passages


def _rerank_hits(
    question: str,
    locale: str,
    hits: list[dict],
    trace: dict | None,
    *,
    allowed_record_ids: set[str] | None = None,
) -> list[dict]:
    if not reranker.is_configured():
        _set_reranker_trace(trace, "bypassed", "disabled")
        return hits

    candidate_positions = [
        index
        for index, hit in enumerate(hits)
        if allowed_record_ids is None or hit["record_id"] in allowed_record_ids
    ][:RERANK_LIMIT]
    if len(candidate_positions) < 2:
        _set_reranker_trace(trace, "bypassed", "insufficient_candidates")
        return hits

    candidate_hits = [hits[index] for index in candidate_positions]
    documents = _reranker_documents(candidate_hits, locale)
    if documents is None:
        _set_reranker_trace(trace, "fallback", "candidate_materialization_failed")
        return hits

    result = reranker.score_documents(question, documents)
    _set_reranker_trace(trace, result.status, result.reason)
    if result.status != "applied":
        return hits

    ranked = sorted(
        range(len(candidate_hits)),
        key=result.scores.__getitem__,
        reverse=True,
    )
    reranked_hits = list(hits)
    for position, candidate_index in zip(candidate_positions, ranked, strict=True):
        reranked_hits[position] = candidate_hits[candidate_index]
    return reranked_hits


def _reranker_documents(hits: list[dict], locale: str) -> list[str] | None:
    records: dict[str, dict | None] = {}
    documents: list[str] = []
    for hit in hits:
        record_id = hit["record_id"]
        if record_id not in records:
            records[record_id] = storage.get_record(record_id)
        record = records[record_id]
        item: Evidence | None = None
        if record and locale in record.get("locales", {}):
            localized = record["locales"][locale]
            sections = {section["id"]: section for section in record["sections"]}
            section = sections.get(hit["section_id"])
            if section and section["type"] != "media_collection":
                item = _section_evidence(record, localized, section, hit)
            else:
                media = {entry["id"]: entry for entry in record.get("media", [])}
                if hit["section_id"] in media:
                    item = _caption_evidence(
                        record, localized, media[hit["section_id"]], locale, hit
                    )

        body = hit.get("evidence_text")
        if not isinstance(body, str) or not body.strip():
            body = item.text if item else hit.get("excerpt", "")
        title = item.title if item else hit.get("title", "")
        heading = item.heading if item else ""
        if not all(isinstance(part, str) for part in (title, heading, body)):
            return None
        documents.append("\n".join(part for part in (title, heading, body) if part))
    return documents


def _set_reranker_trace(
    trace: dict | None, status: reranker.RerankStatus, reason: str | None
) -> None:
    if trace is None:
        return
    trace["reranker"] = {
        "status": status,
        **({"reason": reason} if reason else {}),
    }


def _is_exact_term_query(question: str) -> bool:
    query = " ".join(storage.normalized_words(question))
    if not query:
        return False
    titles: set[str] = set()
    for _, title_en, title_ru, aliases in storage.term_titles():
        titles.update(
            " ".join(storage.normalized_words(title))
            for title in (title_en, title_ru, *(aliases.split(" | ") if aliases else ()))
        )
    if query in titles:
        return True
    prefixes = (
        re.compile(r"^(?:what\s+(?:is|are)\s+(?:(?:a|an|the)\s+)?)", re.IGNORECASE),
        re.compile(r"^(?:что\s+такое\s+|кто\s+такой\s+)", re.IGNORECASE),
    )
    definition_prefix = DEFINITION_REQUEST.match(question)
    if definition_prefix:
        query = " ".join(storage.normalized_words(question[definition_prefix.end() :]))
    else:
        for prefix in prefixes:
            if match := prefix.match(question):
                query = " ".join(storage.normalized_words(question[match.end() :]))
                break
    return bool(query and query in titles)


def _rerank_glossary(
    items: list[Evidence],
    question: str,
    locale: str,
    retrieval_ranks: dict[str, int],
) -> list[Evidence]:
    """Rank retrieved glossary definitions by their distinctive question vocabulary."""
    query_words = {
        word
        for word in storage.stems(
            " ".join(
                word
                for word in storage.normalized_words(question)
                if word not in storage.STOPWORDS[locale]
            ),
            locale,
        ).split()
    }
    documents = [
        set(
            storage.stems(
                f"{item.title} {item.canonical_definition or item.text}", locale
            ).split()
        )
        for item in items
    ]
    frequencies = Counter(word for document in documents for word in document)
    count = len(items)
    lexical_scores = [
        sum(
            log((count + 1) / (frequencies[word] + 1))
            * (1.5 if word in set(storage.stems(item.title, locale).split()) else 1)
            for word in query_words & document
        )
        for document, item in zip(documents, items)
    ]
    maximum = max(lexical_scores, default=0) or 1
    query_sequence = storage.stems(question, locale).split()

    def title_is_requested(item: Evidence) -> bool:
        title = storage.stems(item.title, locale).split()
        if len(title) == 1:
            return len(storage.normalize(item.title)) >= 6 and title[0] in query_words
        return any(
            query_sequence[index : index + len(title)] == title
            for index in range(len(query_sequence) - len(title) + 1)
        )

    exact_titles = sum(title_is_requested(item) for item in items)
    if exact_titles:
        return sorted(
            items,
            key=lambda item: (
                not title_is_requested(item),
                retrieval_ranks.get(item.record["id"], count + 1),
            ),
        )
    if GLOSSARY_DIFFERENCE.search(question):
        return [
            item
            for _, item in sorted(
                enumerate(items),
                key=lambda row: lexical_scores[row[0]],
                reverse=True,
            )
        ]

    def score(index: int) -> float:
        item = items[index]
        retrieval_rank = retrieval_ranks.get(item.record["id"], count + 1)
        return 1 / (60 + retrieval_rank) + 0.04 * lexical_scores[index] / maximum

    return [
        item
        for _, item in sorted(
            enumerate(items),
            key=lambda row: score(row[0]),
            reverse=True,
        )
    ]


def _explicit_term_hits(question: str) -> list[dict]:
    """Resolve quoted glossary titles and aliases before relying on semantic rank."""
    quoted = [match.group()[1:-1] for match in QUOTES.finditer(question)]
    if not quoted:
        return []

    catalogue: dict[str, set[int]] = {}
    for number, title_en, title_ru, aliases in storage.term_titles():
        for title in (title_en, title_ru, *(aliases.split(" | ") if aliases else ())):
            key = " ".join(storage.normalized_words(title))
            if key:
                catalogue.setdefault(key, set()).add(number)

    resolved: list[int] = []
    for title in quoted:
        matches = catalogue.get(" ".join(storage.normalized_words(title)), set())
        if len(matches) == 1:
            number = next(iter(matches))
            if number not in resolved:
                resolved.append(number)
    return [
        {"record_id": f"term:{number}", "section_id": "definition"}
        for number in resolved
    ]


def _canonicalize_term_hits(hits: list[dict]) -> list[dict]:
    """Make redirected glossary hits use the target record's ID and evidence."""
    resolved: dict[int, int] = {}
    canonicalized: list[dict] = []
    for hit in hits:
        record_id = hit["record_id"]
        if record_id.startswith("term:") and record_id[5:].isdigit():
            number = int(record_id[5:])
            canonical = resolved.get(number)
            if canonical is None:
                canonical = storage.canonical_term_number(number)
                resolved[number] = canonical
            if canonical != number:
                hit = {**hit, "record_id": f"term:{canonical}"}
        canonicalized.append(hit)
    return canonicalized


def _scoped_hits(
    hits: list[dict], question: str, locale: str, scope: ArticleScope
) -> list[dict]:
    query = question
    for start, end in sorted(scope.title_spans, reverse=True):
        query = f"{query[:start]} {query[end:]}"
    query = SCOPED_EXAMPLE_TAIL.sub(
        " ", SCOPED_QUERY_CUES.sub(" ", ARTICLE_ID.sub(" ", query))
    )
    queries = list(
        dict.fromkeys(
            part.strip()
            for part in SCOPED_QUERY_PARTS.split(query)
            if len(storage.normalized_words(part)) >= 2
        )
    ) or [query]
    query_hits = [
        search_with_mode(
            _expand_scoped_query(part), locale, limit=80, preserve_chunks=True
        )[0]
        for part in queries
    ]
    parallel_questions = len(queries) >= len(scope.record_ids) and all(
        SCOPED_QUESTION_CLAUSE.match(part) for part in queries[: len(scope.record_ids)]
    )
    parallel_roles = len(queries) >= len(scope.record_ids) and all(
        SCOPED_SOURCE_ROLE.match(part) for part in queries[: len(scope.record_ids)]
    )
    map_queries_to_sources = len(scope.record_ids) > 1 and (
        parallel_questions or parallel_roles
    )
    selected = []
    requested_pages = [
        int(first or second) for first, second in ARTICLE_PAGE.findall(question)
    ]
    for source_index, record_id in enumerate(scope.record_ids[:EVIDENCE_LIMIT]):
        global_hits = [hit for hit in hits if hit["record_id"] == record_id]
        if len(scope.record_ids) == 1 and requested_pages:
            record = storage.get_article(record_id)
            if record:
                section_ids = {section["id"] for section in record["sections"]}
                selected.extend(
                    {"record_id": record_id, "section_id": f"page-{page}"}
                    for page in requested_pages
                    if f"page-{page}" in section_ids
                )
        exact: dict[str, dict] = {}
        exact_ranks: dict[str, int] = {}
        for rank, hit in enumerate(global_hits, 1):
            if hit.get("chunk_id"):
                exact.setdefault(hit["section_id"], hit)
                exact_ranks.setdefault(hit["section_id"], rank)
        ranked: dict[str, float] = {}
        passages: dict[str, dict] = {}
        passage_priorities: dict[str, tuple[float, int]] = {}
        active_queries = (
            [(queries[source_index], query_hits[source_index])]
            if map_queries_to_sources and source_index < len(queries)
            else list(zip(queries, query_hits))
        )
        for query_part, candidate_hits in active_queries:
            search_query = _expand_scoped_query(query_part)
            local = storage.lexical_search(
                search_query,
                locale,
                limit=EVIDENCE_LIMIT,
                record_id=record_id,
            )
            scoped_candidates = [
                hit
                for hit in candidate_hits
                if hit["record_id"] == record_id and hit.get("chunk_id")
            ]
            overlap_scores = _chunk_overlap_scores(
                query_part,
                [*scoped_candidates, *exact.values()],
                locale,
            )
            for section_id, hit in exact.items():
                priority = (
                    overlap_scores.get(hit["chunk_id"], 0.0),
                    -exact_ranks[section_id],
                )
                if priority > passage_priorities.get(section_id, (-1.0, 0)):
                    passages[section_id] = hit
                    passage_priorities[section_id] = priority
            for rank, hit in enumerate(local, 1):
                section_id = hit["section_id"]
                ranked[section_id] = ranked.get(section_id, 0) + 1 / (60 + rank)
                passages.setdefault(section_id, exact.get(section_id, hit))
                passage_priorities.setdefault(
                    section_id,
                    (0.0, -exact_ranks[section_id])
                    if section_id in exact
                    else (-1.0, -rank),
                )
            seen_sections: set[str] = set()
            for rank, hit in enumerate(candidate_hits, 1):
                if hit["record_id"] != record_id:
                    continue
                section_id = hit["section_id"]
                if section_id not in seen_sections:
                    ranked[section_id] = ranked.get(section_id, 0) + 1 / (60 + rank)
                    seen_sections.add(section_id)
                    passages.setdefault(section_id, hit)
                if hit.get("chunk_id"):
                    priority = (overlap_scores.get(hit["chunk_id"], 0.0), -rank)
                    if priority > passage_priorities.get(section_id, (-1.0, 0)):
                        passages[section_id] = hit
                        passage_priorities[section_id] = priority
        for rank, hit in enumerate(global_hits, 1):
            section_id = hit["section_id"]
            ranked[section_id] = ranked.get(section_id, 0) + 1 / (60 + rank)
            passages.setdefault(section_id, hit)
        selected.extend(
            passages[section_id]
            for section_id in sorted(ranked, key=ranked.__getitem__, reverse=True)
        )
    if allows_glossary(question):
        selected.extend(hit for hit in hits if hit["record_id"].startswith("term:"))
    return selected


def _expand_scoped_query(query: str) -> str:
    additions = [
        expansion
        for pattern, expansion in SCOPED_QUERY_EXPANSIONS
        if pattern.search(query)
    ]
    return f"{query} {' '.join(additions)}" if additions else query


def _chunk_overlap_scores(
    query: str, hits: list[dict], locale: str
) -> dict[str, float]:
    """Prefer the retrieved chunk that matches distinctive words in its query clause."""
    meaningful_words = [
        word
        for word in storage.normalized_words(query)
        if word not in storage.STOPWORDS[locale]
    ]
    query_words = {
        word for word in storage.stems(" ".join(meaningful_words), locale).split()
    }
    counted_nouns = {
        word
        for index, token in enumerate(meaningful_words[:-1])
        if token in COUNT_WORDS
        for word in storage.stems(meaningful_words[index + 1], locale).split()
    }
    chunks = {
        hit["chunk_id"]: set(
            storage.stems(hit.get("evidence_text") or "", locale).split()
        )
        for hit in hits
        if hit.get("chunk_id")
    }
    if not query_words or not chunks:
        return {}
    frequencies = Counter(word for words in chunks.values() for word in words)
    count = len(chunks)
    return {
        chunk_id: sum(
            log((count + 1) / (frequencies[word] + 1))
            * (4 if word in counted_nouns else 1)
            for word in query_words & words
        )
        for chunk_id, words in chunks.items()
    }


def _pack_scoped(
    scope: ArticleScope,
    primary: dict[str, Evidence],
    extras: dict[tuple[str, str, str], Evidence],
    locale: str,
) -> dict[str, Evidence]:
    groups: list[list[Evidence]] = []
    for record_id in scope.record_ids[:EVIDENCE_LIMIT]:
        passages = [item for (rid, _, _), item in extras.items() if rid == record_id]
        if item := primary.get(record_id):
            passages.insert(0, item)
        if not any(item.kind == "article" for item in passages) and (
            page := _page_evidence(record_id, locale)
        ):
            passages.insert(0, page[1])
        if passages:
            groups.append(sorted(passages, key=lambda item: item.kind != "article"))
    glossary = [
        item for record_id, item in primary.items() if record_id.startswith("term:")
    ]
    for (record_id, _, _), item in extras.items():
        if record_id.startswith("term:"):
            glossary.append(item)
    # Give every requested article a turn before packing additional passages.
    candidates = [
        item
        for row in zip_longest(*groups, glossary)
        for item in row
        if item is not None
    ]
    return _pack_context(candidates)


def _pack_context(candidates: list[Evidence]) -> dict[str, Evidence]:
    packed: dict[str, Evidence] = {}
    remaining = CONTEXT_LIMIT
    for item in candidates:
        size = len(item.text) + len(item.title) + len(item.heading)
        if size <= remaining:
            packed[f"e{len(packed) + 1}"] = item
            remaining -= size
        if len(packed) == EVIDENCE_LIMIT:
            break
    return packed


def _section_evidence(
    record: dict, localized: dict, section: dict, hit: dict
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
        record, localized["title"], section, canonical, kind, url, hit, heading=heading
    )


def _caption_evidence(
    record: dict, localized: dict, media: dict, locale: str, hit: dict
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
    record: dict,
    title: str,
    section: dict,
    canonical: str,
    kind: EvidenceKind,
    url: str,
    hit: dict,
    *,
    heading: str,
    review_status: str | None = None,
) -> Evidence | None:
    exact = hit.get("evidence_text") or ""
    is_definition = section["type"] == "definition"
    normalized = " ".join(canonical.split())
    indexed = " ".join(exact.split())
    matches = bool(
        indexed and (indexed == normalized if is_definition else indexed in normalized)
    )
    fragment = exact if matches and not is_definition else canonical
    chunk_id = hit.get("chunk_id") if matches else None
    if len(fragment) > FRAGMENT_LIMIT and section["type"] == "source_block":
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
