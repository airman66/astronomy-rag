"""Load a verified FAISS generation and rank vectors within the requested scope."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Self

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
_failure: tuple[tuple, float, str] | None = None


def _absolute(root: Path) -> Path:
    return Path(root).resolve()


def _generation(root: Path) -> tuple:
    return _absolute(root), artifact_generation(root)


def bound_generation() -> tuple | None:
    """Return the generation the active index is pinned to, if it is loaded and present."""
    loaded = _loaded
    if loaded is not None and loaded.generation == _generation(DATA / "index"):
        return loaded.generation
    return None


loaded_generation = bound_generation


def load() -> VectorIndex | None:
    global _loaded, _failure
    root = DATA / "index"
    if not _lock.acquire(blocking=False):
        return _loaded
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
            candidate = _read_index(root, generation)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            _failure = (generation, time.monotonic(), str(exc))
            log.warning("vector index unavailable: %s", exc)
            raise
        _failure = None
        _loaded = candidate
        log.info("vector index loaded: %s chunks", candidate.index.ntotal)
        return _loaded
    finally:
        _lock.release()


def _read_index(root: Path, generation: tuple) -> VectorIndex:
    index, mapping, chunks, manifest, _ = load_artifacts(root, require_current_encoding=True)
    if generation != _generation(root):
        raise ValueError("Index artifacts changed during loading")
    return VectorIndex(generation, index, mapping, chunks, manifest["corpus_sha256"])


class VectorReadiness:
    """Hold verified artifacts and their BGE confirmation for one runtime."""

    def __init__(self, root: Path | None = None) -> None:
        """Pin an index directory, or use the process-local CLI index facade."""
        self.root = root
        self._lock = Lock()
        self._closed = False
        self._epoch = 0
        self._confirmed: tuple[float, VectorIndex] | None = None
        self._candidate: VectorIndex | None = None
        self._failure: tuple[tuple, float, str] | None = None

    def close(self) -> None:
        """Withdraw confirmation and prevent outstanding probes from publishing."""
        with self._lock:
            self._closed = True
            self._confirmed = None
            self._candidate = None
            self._epoch += 1

    def __enter__(self) -> Self:
        """Return the readiness scope."""
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None,
    ) -> None:
        """Close the readiness scope."""
        self.close()

    def current(self) -> VectorIndex | None:
        """Return a live confirmation for the artifacts still on disk."""
        with self._lock:
            confirmation = self._confirmed
        if confirmation is None:
            return None
        checked, loaded = confirmation
        if time.monotonic() - checked >= PROBE_INTERVAL + bge.QUERY_TIMEOUT:
            return None
        return loaded if loaded.generation == _generation(self._root()) else None

    def _root(self) -> Path:
        return self.root if self.root is not None else DATA / "index"

    def _load(self, root: Path) -> VectorIndex | None:
        if self.root is None:
            return load()
        if not (root / MANIFEST_NAME).is_file():
            return None
        generation = _generation(root)
        cached = self._candidate
        if cached is not None and cached.generation == generation:
            return cached
        failed = self._failure
        if failed is not None and failed[0] == generation and time.monotonic() - failed[1] < RETRY_AFTER_FAILURE:
            raise bge.SemanticUnavailable(failed[2])
        try:
            candidate = _read_index(root, generation)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            with self._lock:
                if not self._closed:
                    self._failure = (generation, time.monotonic(), str(exc))
            raise
        with self._lock:
            if not self._closed:
                self._candidate = candidate
                self._failure = None
        return candidate

    def probe(self, corpus: str | None, *, encoder: bge.Client | None = None) -> tuple:
        """Probe one artifact generation and publish only while it is still active."""
        root = self._root()
        with self._lock:
            if self._closed:
                raise bge.SemanticUnavailable("Readiness record is closed")
            self._epoch += 1
            epoch = self._epoch
        try:
            loaded = self._load(root)
            if loaded is None or not corpus or loaded.corpus != corpus:
                raise bge.SemanticUnavailable("Vector index does not match the SQLite catalogue")
            position = len(loaded.mapping) // 2
            sample = loaded.chunks[loaded.mapping[position]["chunk_id"]]["search_text"]
            [query] = bge.encode_with(encoder, [sample])
            if float(query @ loaded.index.reconstruct(position)) < 0.999:
                raise bge.SemanticUnavailable("BGE probe does not match the index")
            if loaded.generation != _generation(root):
                raise bge.SemanticUnavailable("Vector index changed during compatibility probe")
        except bge.EmbeddingBusy:
            raise
        except Exception:
            with self._lock:
                if epoch == self._epoch:
                    self._confirmed = None
            raise
        with self._lock:
            if self._closed or epoch != self._epoch or root != self._root():
                raise bge.SemanticUnavailable("Readiness record closed or superseded during probe")
            self._confirmed = (time.monotonic(), loaded)
        return loaded.generation

    def invalidate(self) -> None:
        """Clear the current confirmation and invalidate any in-flight probe."""
        with self._lock:
            self._confirmed = None
            self._epoch += 1


_default = VectorReadiness()
_active: ContextVar[tuple[VectorReadiness, bge.Client] | None] = ContextVar("active_vector_runtime", default=None)


@contextmanager
def use_runtime(readiness: VectorReadiness, encoder: bge.Client) -> Iterator[None]:
    """Bind the verified index and reusable encoder to one HTTP request."""
    token = _active.set((readiness, encoder))
    try:
        yield
    finally:
        _active.reset(token)


def active_encoder() -> bge.Client | None:
    """Return the current HTTP runtime's BGE client if one is active."""
    runtime = _active.get()
    return runtime[1] if runtime is not None else None


def current() -> VectorIndex | None:
    """Return the index confirmed for this request or CLI run."""
    runtime = _active.get()
    return (runtime[0] if runtime is not None else _default).current()


def invalidate_probe() -> None:
    """Withdraw the CLI readiness confirmation."""
    _default.invalidate()


def probe(corpus: str | None) -> tuple:
    """Probe the CLI readiness record."""
    return _default.probe(corpus)


def compatible_index(corpus: str | None, *, allow_index_load: bool = True) -> VectorIndex:
    loaded = load() if allow_index_load else current()
    if loaded is None or not corpus or loaded.corpus != corpus:
        raise bge.SemanticUnavailable("Vector index does not match the SQLite catalogue")
    return loaded


def search(
    query: str, locale: str, limit: int = 20, min_score: float = -1.0,
    *, timeout: float = bge.QUERY_TIMEOUT, corpus_sha: str | None = None, allow_index_load: bool = True,
    encoder: bge.Client | None = None,
) -> list[dict]:
    loaded, query_vector = encode_query(
        query, corpus_sha if corpus_sha is not None else storage.corpus_version(),
        timeout=timeout, allow_index_load=allow_index_load, encoder=encoder,
    )
    return rank(loaded, query_vector, locale, limit, min_score)


def encode_query(
    query: str, corpus: str | None, *, timeout: float = bge.QUERY_TIMEOUT, allow_index_load: bool = True,
    encoder: bge.Client | None = None,
) -> tuple[VectorIndex, np.ndarray]:
    loaded = compatible_index(corpus, allow_index_load=allow_index_load)
    query_vector = bge.encode_with(encoder or active_encoder(), [query], timeout=timeout)
    if allow_index_load:
        valid = loaded.generation == bound_generation()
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
