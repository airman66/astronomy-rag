"""Rebuildable SQLite catalogue and bilingual FTS5 index, read through one snapshot.

Building and refreshing the database lives in :mod:`app.catalog.builder`;
each read goes through :class:`app.catalog.reader.Reader`. The module-level
functions keep the historical API for CLI flags and quick lookups that open
their own short-lived snapshot.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.catalog import builder, corpus, reader
from app.catalog.corpus import CatalogueCandidate, CatalogueRow, Record
from app.catalog.reader import SCHEMA_VERSION
from app.corpus.records import IllustrationView

DATA = Path(os.getenv("DATA_DIR", "data"))
DB = Path(os.getenv("CATALOG_DB_PATH") or DATA / "glossary.db")
READ_ONLY = os.getenv("CATALOG_READ_ONLY") == "1"
RECHECK_SECONDS = 30.0
_checked: dict[str, float] = {}
log = logging.getLogger("glossary.storage")
WORD = corpus.WORD
STOPWORDS = corpus.STOPWORDS
normalize = corpus.normalize
normalized_words = corpus.normalized_words


@dataclass(frozen=True)
class CatalogueConfig:
    """Paths and write policy for a command or API lifetime."""

    data: Path
    database: Path
    read_only: bool
    release: Path | None = None

    @classmethod
    def from_environment(cls, release: Path | None, *, default: Path = Path("data")) -> "CatalogueConfig":
        """Create settings after the caller has loaded its environment and pinned a release."""
        if release is not None:
            return cls(release, release / "glossary.db", True, release)
        root = Path(os.getenv("DATA_DIR", str(default)))
        return cls(
            root,
            Path(os.getenv("CATALOG_DB_PATH") or root / "glossary.db"),
            os.getenv("CATALOG_READ_ONLY") == "1",
        )


_catalogue_config: ContextVar[CatalogueConfig | None] = ContextVar("catalogue_config", default=None)


def bound_catalogue() -> CatalogueConfig | None:
    """Return settings bound to this operation, if any."""
    return _catalogue_config.get()


def catalogue() -> CatalogueConfig:
    """Return the active catalogue configuration, falling back to the local workspace."""
    return bound_catalogue() or CatalogueConfig(DATA, DB, READ_ONLY)


@contextmanager
def use_catalogue(config: CatalogueConfig) -> Generator[None, None, None]:
    """Use one catalogue for the duration of a command or request."""
    token = _catalogue_config.set(config)
    try:
        yield
    finally:
        _catalogue_config.reset(token)


def stems(text: str, locale: str) -> str:
    """Return the stemmed normalized words of ``text`` for the FTS stem column."""
    return builder.stems(text, locale)


def canonical_files(root: Path | None = None) -> list[Path]:
    """Return the canonical files for the current storage operation."""
    root = catalogue().data if root is None else root
    return builder.canonical_files(root)


def fingerprint(root: Path | None = None) -> str:
    """Return the fingerprint for the current storage operation."""
    root = catalogue().data if root is None else root
    digest = hashlib.sha256(SCHEMA_VERSION.encode())
    for path in canonical_files(root):
        stat = path.stat()
        digest.update(
            f"{path.relative_to(root).as_posix()}|{stat.st_size}|{stat.st_mtime_ns}|{stat.st_ctime_ns}|{stat.st_ino}\n".encode()
        )
    return digest.hexdigest()


def connection() -> sqlite3.Connection:
    """Open one read-only connection, rebuilding a writable catalogue first if needed."""
    config = catalogue()
    if not config.read_only:
        ensure_database()
    db = sqlite3.connect(f"{config.database.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


_active_snapshot: ContextVar[reader.Reader | None] = ContextVar("catalogue_snapshot", default=None)


@contextmanager
def snapshot() -> Generator[reader.Reader, None, None]:
    """Reuse the active read transaction within one synchronous catalogue operation."""
    current = _active_snapshot.get()
    if current is not None:
        yield current
        return
    config = catalogue()
    with reader.open_for_reads(config.database, config.read_only, ensure_database) as opened:
        token = _active_snapshot.set(opened)
        try:
            yield opened
        finally:
            _active_snapshot.reset(token)


def ensure_database(force_check: bool = False, *, allow_stale: bool = True) -> None:
    """Rebuild the DB when it is missing or the canonical JSON set changed (checked every 30 s)."""
    config = catalogue()
    builder.ensure_database(
        config.database,
        config.read_only,
        _checked,
        config.data,
        recheck=RECHECK_SECONDS,
        rebuild=rebuild_database,
        force_check=force_check,
        allow_stale=allow_stale,
    )


def rebuild_database(current_fingerprint: str | None = None) -> None:
    """Rebuild the configured database from the canonical JSON under ``DATA``."""
    config = catalogue()
    builder.build_database(config.data, config.database, current_fingerprint)


def build_database(
    root: Path,
    destination: Path,
    current_fingerprint: str | None = None,
    *,
    immutable: bool = False,
) -> None:
    """Build the database."""
    builder.build_database(root, destination, current_fingerprint, immutable=immutable)


def corpus_version() -> str | None:
    """Return the corpus version for the current storage operation."""
    with snapshot() as current:
        return current.corpus


def database_corpus(path: Path) -> str | None:
    """Read the identity of an already-built catalogue without rebuilding it."""
    return reader.database_corpus(path)


def illustration_view(item: dict[str, Any]) -> IllustrationView:
    """Return the illustration view for the current storage operation."""
    return builder.illustration_view(item)


def get_term(number: int) -> Record | None:
    """Get the term."""
    with snapshot() as current:
        return current.term(number)


def get_illustration(number: int) -> dict[str, Any] | None:
    """Get the illustration."""
    with snapshot() as current:
        return current.illustration(number)


def get_article(identifier: str) -> Record | None:
    """Get the article."""
    with snapshot() as current:
        return current.article(identifier)


def article_titles() -> list[tuple[str, str, str]]:
    """Return the article titles for the current storage operation."""
    with snapshot() as current:
        return current.article_titles()


def get_media(identifier: str) -> dict[str, Any] | None:
    """Get the media."""
    with snapshot() as current:
        return current.media(identifier)


def get_record(record_id: str) -> Record | None:
    """Look up a canonical record ID produced by the catalogue or index."""
    with snapshot() as current:
        return current.record(record_id)


def list_records(
    kind: str,
    *,
    page: int,
    page_size: int,
    locale: str,
    query: str = "",
    category: str = "",
    letter: str = "",
    status: str = "",
) -> tuple[list[CatalogueRow], int]:
    """List the records."""
    with snapshot() as current:
        return current.list_records(
            kind,
            page=page,
            page_size=page_size,
            locale=locale,
            query=query,
            category=category,
            letter=letter,
            status=status,
        )


def letters(locale: str) -> list[dict[str, Any]]:
    """First letters of term titles in the requested language, for an alphabet index."""
    with snapshot() as current:
        return current.letters(locale)


def categories(locale: str) -> list[dict[str, Any]]:
    """Return the categories for the current storage operation."""
    with snapshot() as current:
        return current.categories(locale)


def _expression(query: str, locale: str) -> str | None:
    return corpus.expression(query, locale)


def lexical_search(
    query: str, locale: str, limit: int, *, record_id: str | None = None
) -> list[CatalogueCandidate]:
    """Return the lexical search for the current storage operation."""
    with snapshot() as current:
        return current.lexical(query, locale, limit, record_id=record_id)


def lexical_search_snapshot(
    query: str,
    locale: str,
    limit: int,
    *,
    record_id: str | None = None,
    include_exact: bool = False,
) -> tuple[list[CatalogueCandidate], str | None]:
    """Read the lexical hits and their corpus version in one SQLite snapshot."""
    expression = _expression(query, locale)
    with snapshot() as current:
        version = current.corpus
        matches = current.lexical(query, locale, limit, record_id=record_id) if expression else []
        if include_exact:
            matches = [*current.exact_terms(query, locale), *matches]
    return matches, version
