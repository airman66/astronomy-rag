"""Load a verified FAISS generation and rank vectors within the requested scope."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import faiss
import numpy as np

from app.catalog import bge, storage
from app.catalog.index import MANIFEST_NAME, artifact_generation, load_artifacts
from app.infra.config import data_directory

DATA = data_directory()
RETRY_AFTER_FAILURE = 60.0
PROBE_INTERVAL = 5.0
_lock = Lock()
log = logging.getLogger("glossary.vector")


@dataclass(frozen=True)
class VectorIndex:
    generation: tuple
    index: faiss.IndexFlatIP
    mapping: list[dict]
    chunks: dict[str, dict]
    corpus: str


_loaded: VectorIndex | None = None
_confirmation: tuple[float, tuple] | None = None
_failure: tuple[tuple, float, str] | None = None


def _generation(root: Path) -> tuple:
    return root.resolve(), artifact_generation(root)


def loaded_generation() -> tuple | None:
    loaded = _loaded
    if loaded is not None and loaded.generation == _generation(DATA / "index"):
        return loaded.generation
    return None


def load() -> VectorIndex | None:
    global _loaded, _failure
    root = DATA / "index"
    if not _lock.acquire(blocking=False):
        return current()
    try:
        if not (root / MANIFEST_NAME).is_file():
            return None
        generation = _generation(root)
        if _loaded is not None and _loaded.generation == generation:
            return _loaded
        failed = _failure
        if failed is not None and failed[0] == generation and time.monotonic() - failed[1] < RETRY_AFTER_FAILURE:
            raise ValueError(failed[2])
        try:
            index, mapping, chunks, manifest, _ = load_artifacts(root, require_current_encoding=True)
            if generation != _generation(root):
                raise ValueError("Index artifacts changed during loading")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            _failure = (generation, time.monotonic(), str(exc))
            log.warning("vector index unavailable: %s", exc)
            raise
        _failure = None
        _loaded = VectorIndex(generation, index, mapping, chunks, manifest["corpus_sha256"])
        log.info("vector index loaded: %s chunks", index.ntotal)
        return _loaded
    finally:
        _lock.release()


def current() -> VectorIndex | None:
    loaded, confirmation = _loaded, _confirmation
    if loaded is None or confirmation is None:
        return None
    checked, generation = confirmation
    if time.monotonic() - checked >= PROBE_INTERVAL + bge.QUERY_TIMEOUT:
        return None
    if generation == loaded.generation == _generation(DATA / "index"):
        return loaded
    return None


def invalidate_probe() -> None:
    global _confirmation
    _confirmation = None


def compatible_index(corpus: str | None, *, allow_index_load: bool = True) -> VectorIndex:
    loaded = load() if allow_index_load else current()
    if loaded is None or not corpus or loaded.corpus != corpus:
        raise bge.SemanticUnavailable("Vector index does not match the SQLite catalogue")
    return loaded


def probe(corpus: str | None) -> tuple:
    global _confirmation
    try:
        loaded = compatible_index(corpus)
        position = len(loaded.mapping) // 2
        sample = loaded.chunks[loaded.mapping[position]["chunk_id"]]["search_text"]
        [query] = bge.encode([sample])
        if float(query @ loaded.index.reconstruct(position)) < 0.999:
            raise bge.SemanticUnavailable("BGE probe does not match the index")
        if loaded.generation != loaded_generation():
            raise bge.SemanticUnavailable("Vector index changed during compatibility probe")
    except bge.EmbeddingBusy:
        raise
    except Exception:
        invalidate_probe()
        raise
    _confirmation = (time.monotonic(), loaded.generation)
    return loaded.generation


def search(
    query: str, locale: str, limit: int = 20, min_score: float = -1.0,
    *, timeout: float = bge.QUERY_TIMEOUT, corpus_sha: str | None = None, allow_index_load: bool = True,
) -> list[dict]:
    loaded, query_vector = encode_query(
        query, corpus_sha if corpus_sha is not None else storage.corpus_version(),
        timeout=timeout, allow_index_load=allow_index_load,
    )
    return rank(loaded, query_vector, locale, limit, min_score)


def encode_query(
    query: str, corpus: str | None, *, timeout: float = bge.QUERY_TIMEOUT, allow_index_load: bool = True,
) -> tuple[VectorIndex, np.ndarray]:
    loaded = compatible_index(corpus, allow_index_load=allow_index_load)
    query_vector = bge.encode([query], timeout=timeout)
    if allow_index_load:
        valid = loaded.generation == loaded_generation()
    else:
        valid = loaded is current()
    if not valid:
        raise bge.SemanticUnavailable("Vector index changed during search")
    return loaded, query_vector


def rank(
    loaded: VectorIndex, query_vector: np.ndarray, locale: str, limit: int, threshold: float,
    *, record_id: str | None = None,
) -> list[dict]:
    return rank_chunks(
        loaded.index, loaded.mapping, loaded.chunks, query_vector, locale, limit, threshold, record_id=record_id,
    )


def rank_chunks(
    index, mapping: list[dict], chunks: dict[str, dict], query_vector,
    locale: str, limit: int, threshold: float, *, record_id: str | None = None,
) -> list[dict]:
    """Apply locale and article filters before the FAISS top K."""
    if limit <= 0 or index.ntotal == 0:
        return []
    eligible = []
    for position, row in enumerate(mapping):
        chunk = chunks[row["chunk_id"]]
        source = chunk.get("source_record_id") or chunk["record_id"]
        if chunk["locale"] == locale and (record_id is None or source == record_id):
            eligible.append(position)
    if not eligible:
        return []
    selector = faiss.IDSelectorBatch(np.asarray(eligible, dtype=np.int64))
    params = faiss.SearchParameters()
    params.sel = selector
    scores, identifiers = index.search(query_vector, min(limit, len(eligible)), params=params)
    result: list[dict] = []
    for score, identifier in zip(scores[0], identifiers[0]):
        if identifier < 0 or float(score) < threshold:
            continue
        chunk = chunks[mapping[int(identifier)]["chunk_id"]]
        record_id, section_id = chunk["record_id"], chunk["section_id"]
        if chunk.get("media_id") and chunk.get("source_record_id"):
            record_id, section_id = chunk["source_record_id"], chunk["media_id"]
        result.append({
            "record_id": record_id,
            "section_id": section_id,
            "kind": chunk["kind"],
            "title": chunk["title"],
            "excerpt": chunk["text"][:400],
            "chunk_id": chunk["id"],
            "evidence_text": chunk["text"],
            "url": chunk["url"],
            "review_status": chunk["review_status"],
            "score": float(score),
        })
    return result
