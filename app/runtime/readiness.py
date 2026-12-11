"""Semantic index readiness for a single service instance."""

import logging
import sqlite3
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import TracebackType
from typing import Self

from app.catalog import bge, storage, vector

STOP_TIMEOUT = 2.0
log = logging.getLogger("glossary.readiness")


class SemanticReadiness:
    """Run a bounded background probe with an instance-owned index and BGE client."""

    def __init__(
        self,
        *,
        index_allowed: bool = True,
        root: Path | None = None,
        corpus_reader: Callable[[], str | None] | None = None,
        encoder: bge.Client | None = None,
        encoder_url: str | None = None,
        catalogue: storage.CatalogueConfig | None = None,
    ) -> None:
        """Bind the catalogue, artifacts and HTTP client once for this lifetime."""
        self._index_allowed = index_allowed
        self.index = vector.VectorReadiness((root if root is not None else storage.DATA) / "index")
        self._corpus_reader = corpus_reader
        self._catalogue = catalogue
        self._owns_encoder = encoder is None
        self.encoder = encoder if encoder is not None else bge.Client(encoder_url)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def corpus(self) -> str | None:
        """Read the identity of the catalogue visible to this service."""
        with self.request():
            return self._corpus_reader() if self._corpus_reader is not None else storage.corpus_version()

    def ready(self, corpus: str | None) -> bool:
        """Report whether a confirmed generation matches the catalogue."""
        loaded = self.index.current()
        return self._index_allowed and loaded is not None and loaded.corpus == corpus

    @contextmanager
    def request(self) -> Generator[None, None, None]:
        """Scope catalogue and semantic reads to the live service instance."""
        catalogue = storage.use_catalogue(self._catalogue) if self._catalogue is not None else nullcontext()
        with catalogue, vector.use_runtime(self.index, self.encoder):
            yield

    def start(self) -> None:
        """Start the background probe if the release permits semantic search."""
        if not self._index_allowed or self._thread is not None or self._stop.is_set():
            return
        self._thread = threading.Thread(
            target=self._check,
            args=(self._stop,),
            name="semantic-readiness",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        """Withdraw readiness, stop probing and close an owned encoder."""
        self.index.close()
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_TIMEOUT)
            if thread.is_alive():
                log.warning("BGE readiness probe still running after shutdown")
        if self._owns_encoder:
            self.encoder.close()

    def _check(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.index.probe(self.corpus(), encoder=self.encoder)
            except bge.EmbeddingBusy:
                pass
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error):
                self.index.invalidate()
            stop.wait(vector.PROBE_INTERVAL)

    def __enter__(self) -> Self:
        """Start monitoring within a managed scope."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop the managed monitor."""
        self.close()
