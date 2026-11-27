"""Merge lexical and semantic result lists with reciprocal rank fusion."""

import logging
import os
import time
from collections import OrderedDict
from threading import Lock
from typing import Literal

from app.catalog import storage, vector
from app.catalog.index import MANIFEST_NAME
from app.infra.metrics import count

SEMANTIC_POOL = int(os.getenv("SEMANTIC_POOL") or "40")
log = logging.getLogger("glossary.search")


_last_semantic_error = float("-inf")


def search_with_mode(
    query: str, locale: str, limit: int = 20, *, allow_index_load: bool = True,
    preserve_chunks: bool = False,
) -> tuple[list[dict], Literal["hybrid", "lexical"]]:
    """Hybrid FTS + vector search; falls back to FTS alone when embeddings are unavailable."""
    global _last_semantic_error

    lexical, corpus_sha = storage.lexical_search_snapshot(query, locale, limit)
    if corpus_sha is None:
        count("astronomy_search_lexical_total")
        return lexical, "lexical"

    try:
        semantic = vector.search(
            query, locale, min(limit, SEMANTIC_POOL), corpus_sha=corpus_sha, allow_index_load=allow_index_load,
        )
    except Exception as exc:  # embedding server/model/index problems must not break search
        now = time.monotonic()
        if now - _last_semantic_error > 60:
            log.warning("semantic search unavailable, using lexical results: %s: %s", type(exc).__name__, exc)
            _last_semantic_error = now
        semantic = None
    if semantic is None:
        count("astronomy_search_lexical_total")
        return lexical, "lexical"
    if preserve_chunks:
        lexical_ranks = {
            (item["record_id"], item["section_id"]): rank
            for rank, item in enumerate(lexical, 1)
        }
        semantic_sections: set[tuple[str, str]] = set()
        fused_chunks: dict[tuple[str, str, str | None], dict] = {}
        for rank, item in enumerate(semantic, 1):
            section = item["record_id"], item["section_id"]
            semantic_sections.add(section)
            chunk_id = item.get("chunk_id")
            key = (*section, chunk_id)
            if key in fused_chunks:
                continue
            fused_chunks[key] = {
                **item,
                "score": 1.0 / (60 + rank)
                + (1.0 / (60 + lexical_ranks[section]) if section in lexical_ranks else 0.0),
            }
        for rank, item in enumerate(lexical, 1):
            section = item["record_id"], item["section_id"]
            if section not in semantic_sections:
                fused_chunks[(*section, None)] = {**item, "score": 1.0 / (60 + rank)}
        count("astronomy_search_hybrid_total")
        return sorted(fused_chunks.values(), key=lambda row: row["score"], reverse=True)[:limit], "hybrid"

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
    count("astronomy_search_hybrid_total")
    return sorted(fused.values(), key=lambda row: row["score"], reverse=True)[:limit], "hybrid"


_PAGE_CACHE_TTL = 15.0
_PAGE_CACHE_LIMIT = 128
_page_cache: OrderedDict[tuple, tuple[float, list[dict]]] = OrderedDict()
_page_lock = Lock()


def _page_generation() -> tuple | None:
    try:
        files = (storage.DB, vector.DATA / "index" / MANIFEST_NAME)
        stamps = []
        for file in files:
            stat = file.stat()
            stamps.append((file.resolve(), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    except OSError:
        return None
    return tuple(stamps), vector.loaded_generation()


def paged_search(query: str, locale: str, limit: int) -> tuple[list[dict], Literal["hybrid", "lexical"]]:
    # Share a pool across pages without changing the case of semantic query terms.
    query = " ".join(query.split())
    generation = _page_generation()
    if generation is None:
        return search_with_mode(query, locale, limit, allow_index_load=False)
    key = (query, locale, limit, generation)
    with _page_lock:
        cached = _page_cache.get(key)
        if cached and time.monotonic() - cached[0] < _PAGE_CACHE_TTL:
            _page_cache.move_to_end(key)
            count("astronomy_search_cache_hits_total")
            count("astronomy_search_hybrid_total")
            return cached[1], "hybrid"
    rows, mode = search_with_mode(query, locale, limit, allow_index_load=False)
    if mode == "hybrid" and _page_generation() == generation:
        with _page_lock:
            _page_cache[key] = time.monotonic(), rows
            _page_cache.move_to_end(key)
            if len(_page_cache) > _PAGE_CACHE_LIMIT:
                _page_cache.popitem(last=False)
    return rows, mode
