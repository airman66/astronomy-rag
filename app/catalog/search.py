"""Select, scope and fuse catalogue candidates before context packing."""

import logging
import sqlite3
import time
from collections.abc import Callable
from itertools import zip_longest
from typing import Any, Literal

from app.catalog import bge, storage, vector
from app.infra.metrics import count

SEMANTIC_POOL = 40
PUBLIC_MIN_SCORE = 0.51
RERANK_POOL = 20
log = logging.getLogger("glossary.search")
_last_semantic_error = float("-inf")
SearchMode = Literal["hybrid", "lexical"]


def _fuse(lexical: list[dict[str, Any]], semantic: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    fused: dict[tuple[str, str], dict[str, Any]] = {}
    for ranked in (lexical, semantic):
        seen: set[tuple[str, str]] = set()
        for item in ranked:
            key = item["record_id"], item["section_id"]
            if key in seen:
                continue
            seen.add(key)
            if key not in fused:
                fused[key] = {**item, "score": 0.0}
            if "chunk_id" in item and "chunk_id" not in fused[key]:
                fused[key].update(chunk_id=item["chunk_id"], evidence_text=item["evidence_text"])
            fused[key]["score"] += 1.0 / (60 + len(seen))
    return sorted(fused.values(), key=lambda row: (bool(row.get("exact_title")), row["score"]), reverse=True)[
        :limit
    ]


def _enrich_passages(rows: list[dict[str, Any]], semantic: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_section: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for index, item in enumerate(semantic, start=1):
        chunk_id = item.get("chunk_id")
        evidence_text = item.get("evidence_text")
        if not chunk_id or not evidence_text:
            continue
        record_id = item.get("record_id")
        section_id = item.get("section_id")
        if not record_id or not section_id:
            continue
        key = (str(record_id), str(section_id))
        selected = by_section.setdefault(key, [])
        if any(
            passage["chunk_id"] == chunk_id or passage["evidence_text"] == evidence_text
            for passage in selected
        ):
            continue
        if len(selected) >= 2:
            continue
        selected.append(
            {
                "chunk_id": chunk_id,
                "evidence_text": evidence_text,
                "rank": index,
                "score": item["score"],
            }
        )
    enriched: list[dict[str, Any]] = []
    for row in rows:
        passages = by_section.get((str(row["record_id"]), str(row["section_id"])), [])
        enriched.append({**row, "passages": passages})
    return enriched


def search_with_mode(
    query: str,
    locale: str,
    limit: int = 20,
    *,
    allow_index_load: bool = True,
    record_ids: tuple[str, ...] = (),
    include_glossary: bool = False,
    passage_candidates: bool = False,
    parts: tuple[str, ...] = (),
    assigned: bool = False,
) -> tuple[list[dict[str, Any]], SearchMode]:
    """Fuse catalogue hits or return lexical evidence when semantic retrieval is unavailable."""
    global _last_semantic_error

    try:
        if record_ids and not include_glossary:
            lexical, corpus = [], storage.corpus_version()
        else:
            hits, corpus = storage.lexical_search_snapshot(query, locale, limit)
            lexical: list[dict[str, Any]] = [dict(hit) for hit in hits]
        scope_hits: list[list[dict[str, Any]]] = []
        assigned = assigned and len(parts) == len(record_ids) == 2
        for position, record_id in enumerate(record_ids):
            local, local_corpus = storage.lexical_search_snapshot(
                parts[position] if assigned else query, locale, 8, record_id=record_id
            )
            if local_corpus != corpus:
                raise bge.SemanticUnavailable("Catalogue changed during search")
            scope_hits.append([dict(hit) for hit in local])
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise bge.SemanticUnavailable("Catalogue is unavailable") from exc
    try:
        if record_ids:
            index, embeddings = vector.encode_query(
                query, corpus, allow_index_load=allow_index_load, parts=parts
            )
            embedding = embeddings[:1]
            scope_semantic: list[list[dict[str, Any]]] = []
            within_articles: list[list[dict[str, Any]]] = []
            for position, (record_id, local) in enumerate(zip(record_ids, scope_hits), 1):
                ranked = vector.rank(index, embedding, locale, 8, -1.0, record_id=record_id)
                if parts:
                    individual = [
                        vector.rank(index, embeddings[i : i + 1], locale, 8, -1.0, record_id=record_id)
                        for i in ([position] if assigned else range(1, len(parts) + 1))
                    ]
                    if assigned and local:
                        # Prefer an exact passage from the best lexical page.
                        match = next(
                            (hit for hit in individual[0] if hit["section_id"] == local[0]["section_id"]),
                            None,
                        )
                        if match:
                            individual[0].insert(1, match)
                    ranked = _interleave_parts(ranked, individual)
                scope_semantic.append(ranked)
                pages = any(hit["section_id"].startswith("page-") for hit in ranked)
                if passage_candidates and (len(record_ids) > 1 or parts or pages):
                    within_articles.append(_scoped_passages(local, ranked))
                else:
                    within_articles.append(_scoped_rank(local, ranked))
            if include_glossary:
                semantic = vector.rank(index, embedding, locale, SEMANTIC_POOL, -1.0)
                glossary = [
                    item for item in _fuse(lexical, semantic, limit) if item["record_id"].startswith("term:")
                ]
            else:
                glossary = []
                semantic = []
            if passage_candidates:
                within_articles = [
                    _enrich_passages(group, ranked) for group, ranked in zip(within_articles, scope_semantic)
                ]
                if glossary:
                    glossary = _enrich_passages(glossary, semantic)
            results = [item for group in within_articles for item in group] + glossary
        elif corpus:
            semantic = vector.search(
                query,
                locale,
                min(limit, SEMANTIC_POOL),
                corpus_sha=corpus,
                allow_index_load=allow_index_load,
            )
            results = _fuse(lexical, semantic, limit)
            if passage_candidates:
                results = _enrich_passages(results, semantic)
        else:
            raise bge.SemanticUnavailable("No catalogue is available")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        now = time.monotonic()
        if now - _last_semantic_error > 60:
            log.warning("semantic search unavailable: %s: %s", type(exc).__name__, exc)
            _last_semantic_error = now
        count("astronomy_search_lexical_total")
        if record_ids:
            return [item for group in scope_hits for item in group] + [
                item for item in lexical if item["record_id"].startswith("term:")
            ], "lexical"
        return lexical, "lexical"
    count("astronomy_search_hybrid_total")
    return results, "hybrid"


def _interleave_parts(
    combined: list[dict[str, Any]], individual: list[list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Keep distinct passages from each question and the shared context, within one article."""
    selected: dict[str, dict[str, Any]] = {}
    for row in zip_longest(*individual, combined):
        for hit in row:
            if hit is not None:
                selected.setdefault(hit["chunk_id"], hit)
                if len(selected) == 8:
                    return list(selected.values())
    return list(selected.values())


def _scoped_rank(lexical: list[dict[str, Any]], semantic: list[dict[str, Any]]) -> list[dict[str, Any]]:
    exact = {hit["section_id"]: hit for hit in reversed(semantic)}
    seen = {hit["section_id"] for hit in lexical}
    return [exact.get(hit["section_id"], hit) for hit in lexical] + [
        hit for hit in semantic if hit["section_id"] not in seen
    ]


def _scoped_passages(lexical: list[dict[str, Any]], semantic: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep ranked semantic chunks per document in order, then lexical-only sections."""
    seen = {hit["section_id"] for hit in semantic}
    return list(semantic) + [hit for hit in lexical if hit["section_id"] not in seen]


def rerank_candidates(query: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rescore the leading candidates when the optional reranker is enabled."""
    if not bge.rerank_enabled():
        return hits
    head = hits[:RERANK_POOL]
    passages = [f"{hit['title']}\n{hit.get('evidence_text') or hit['excerpt']}" for hit in head]
    encoder = vector.active_encoder()
    scores = bge.rerank(query, passages) if encoder is None else bge.rerank_with(encoder, query, passages)
    if scores is None:
        return hits
    ranked = sorted(zip(scores, head), key=lambda row: row[0], reverse=True)
    return [hit for _, hit in ranked] + hits[RERANK_POOL:]


def paged_search(
    query: str,
    locale: str,
    limit: int,
    *,
    semantic: Callable[[str, str, int], list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], Literal["hybrid"]]:
    """Fuse FTS hits with a semantic ranker bound to the caller's runtime generation."""
    query = " ".join(query.split())
    try:
        lexical, corpus = storage.lexical_search_snapshot(query, locale, limit, include_exact=True)
        if not corpus:
            raise bge.SemanticUnavailable("No catalogue is available")
        if semantic is None:
            matches = vector.search(
                query,
                locale,
                min(limit, SEMANTIC_POOL),
                PUBLIC_MIN_SCORE,
                corpus_sha=corpus,
                allow_index_load=False,
            )
        else:
            matches = semantic(query, locale, min(limit, SEMANTIC_POOL))
    except (sqlite3.Error, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise bge.SemanticUnavailable("Semantic search unavailable") from exc
    matching_records = {item["record_id"] for item in matches}
    confirmed = [
        dict(item) for item in lexical if item.get("exact_title") or item["record_id"] in matching_records
    ]
    count("astronomy_search_hybrid_total")
    return _fuse(confirmed, matches, limit), "hybrid"
