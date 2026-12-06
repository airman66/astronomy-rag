"""Select, scope and fuse catalogue candidates before context packing."""

import logging
import sqlite3
import time
from typing import Literal

from app.catalog import bge, storage, vector
from app.infra.metrics import count

SEMANTIC_POOL = 40
PUBLIC_MIN_SCORE = 0.62
RERANK_POOL = 20
log = logging.getLogger("glossary.search")
_last_semantic_error = float("-inf")
SearchMode = Literal["hybrid", "lexical"]


def _fuse(lexical: list[dict], semantic: list[dict], limit: int) -> list[dict]:
    fused: dict[tuple[str, str], dict] = {}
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
    return sorted(fused.values(), key=lambda row: (bool(row.get("exact_title")), row["score"]), reverse=True)[:limit]


def search_with_mode(
    query: str, locale: str, limit: int = 20, *, allow_index_load: bool = True,
    record_ids: tuple[str, ...] = (), include_glossary: bool = False,
) -> tuple[list[dict], SearchMode]:
    global _last_semantic_error

    try:
        if record_ids and not include_glossary:
            lexical, corpus = [], storage.corpus_version()
        else:
            lexical, corpus = storage.lexical_search_snapshot(query, locale, limit)
        scope_hits = []
        for record_id in record_ids:
            local, local_corpus = storage.lexical_search_snapshot(query, locale, 8, record_id=record_id)
            if local_corpus != corpus:
                raise bge.SemanticUnavailable("Catalogue changed during search")
            scope_hits.append(local)
    except (sqlite3.Error, OSError, ValueError) as exc:
        raise bge.SemanticUnavailable("Catalogue is unavailable") from exc
    try:
        if record_ids:
            index, embedding = vector.encode_query(query, corpus, allow_index_load=allow_index_load)
            within_articles = [
                _scoped_rank(local, vector.rank(index, embedding, locale, 8, -1.0, record_id=record_id))
                for record_id, local in zip(record_ids, scope_hits)
            ]
            if include_glossary:
                semantic = vector.rank(index, embedding, locale, SEMANTIC_POOL, -1.0)
                glossary = [
                    item for item in _fuse(lexical, semantic, limit) if item["record_id"].startswith("term:")
                ]
            else:
                glossary = []
            results = [item for group in within_articles for item in group] + glossary
        elif corpus:
            semantic = vector.search(
                query, locale, min(limit, SEMANTIC_POOL), corpus_sha=corpus, allow_index_load=allow_index_load,
            )
            if semantic is None:
                raise bge.SemanticUnavailable("No semantic candidates are available")
            results = _fuse(lexical, semantic, limit)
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


def _scoped_rank(lexical: list[dict], semantic: list[dict]) -> list[dict]:
    exact = {hit["section_id"]: hit for hit in reversed(semantic)}
    seen = {hit["section_id"] for hit in lexical}
    return [exact.get(hit["section_id"], hit) for hit in lexical] + [
        hit for hit in semantic if hit["section_id"] not in seen
    ]


def rerank_candidates(query: str, hits: list[dict]) -> list[dict]:
    if not bge.RERANK_ENABLED:
        return hits
    head = hits[:RERANK_POOL]
    scores = bge.rerank(query, [f"{hit['title']}\n{hit.get('evidence_text') or hit['excerpt']}" for hit in head])
    if scores is None:
        return hits
    ranked = sorted(zip(scores, head), key=lambda row: row[0], reverse=True)
    return [hit for _, hit in ranked] + hits[RERANK_POOL:]


def paged_search(query: str, locale: str, limit: int) -> tuple[list[dict], Literal["hybrid"]]:
    query = " ".join(query.split())
    try:
        lexical, corpus = storage.lexical_search_snapshot(query, locale, limit, include_exact=True)
        if not corpus:
            raise bge.SemanticUnavailable("No catalogue is available")
        semantic = vector.search(
            query, locale, min(limit, SEMANTIC_POOL), PUBLIC_MIN_SCORE, corpus_sha=corpus, allow_index_load=False,
        )
    except (sqlite3.Error, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise bge.SemanticUnavailable("Semantic search unavailable") from exc
    matching_records = {item["record_id"] for item in semantic}
    confirmed = [item for item in lexical if item.get("exact_title") or item["record_id"] in matching_records]
    count("astronomy_search_hybrid_total")
    return _fuse(confirmed, semantic, limit), "hybrid"
