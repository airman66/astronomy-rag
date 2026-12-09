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
import threading
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from app.catalog import builder, corpus, reader
from app.catalog.corpus import CatalogueCandidate, CatalogueRow, Record
from app.catalog.reader import SCHEMA_VERSION
from app.corpus.records import IllustrationView
from app.infra.config import RELEASE_DIR, data_directory

DATA = data_directory()
DB = DATA / "glossary.db" if RELEASE_DIR else Path(os.getenv("CATALOG_DB_PATH") or DATA / "glossary.db")
READ_ONLY = RELEASE_DIR is not None or os.getenv("CATALOG_READ_ONLY") == "1"
RECHECK_SECONDS = 30.0
_lock = threading.Lock()
_checked: dict[str, float] = {}
log = logging.getLogger("glossary.storage")
WORD = corpus.WORD
STOPWORDS = corpus.STOPWORDS
normalize = corpus.normalize
normalized_words = corpus.normalized_words


def stems(text: str, locale: str) -> str:
    """Return the stemmed normalized words of ``text`` for the FTS stem column."""
    return builder.stems(text, locale)


def canonical_files(root: Path | None = None) -> list[Path]:
    """Return the canonical files for the current storage operation."""
    root = DATA if root is None else root
    return builder.canonical_files(root)


def fingerprint(root: Path | None = None) -> str:
    """Return the fingerprint for the current storage operation."""
    root = DATA if root is None else root
    digest = hashlib.sha256(SCHEMA_VERSION.encode())
    for path in canonical_files(root):
        stat = path.stat()
        digest.update(
            f"{path.relative_to(root).as_posix()}|{stat.st_size}|{stat.st_mtime_ns}|{stat.st_ctime_ns}|{stat.st_ino}\n".encode()
        )
    return digest.hexdigest()


def connection() -> sqlite3.Connection:
    """Open one read-only connection, rebuilding a writable catalogue first if needed."""
    if not READ_ONLY:
        ensure_database()
    db = sqlite3.connect(f"{DB.resolve().as_uri()}?mode=ro", uri=True)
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
    with reader.open_for_reads(DB, READ_ONLY, ensure_database) as opened:
        token = _active_snapshot.set(opened)
        try:
            yield opened
        finally:
            _active_snapshot.reset(token)


def ensure_database(force_check: bool = False, *, allow_stale: bool = True) -> None:
    """Rebuild the DB when it is missing or the canonical JSON set changed (checked every 30 s)."""
    builder.ensure_database(
        DB,
        READ_ONLY,
        _checked,
        DATA,
        recheck=RECHECK_SECONDS,
        rebuild=rebuild_database,
        force_check=force_check,
        allow_stale=allow_stale,
    )


def rebuild_database(current_fingerprint: str | None = None) -> None:
    """Rebuild the configured database from the canonical JSON under ``DATA``."""
    builder.build_database(globals()["DATA"], globals()["DB"], current_fingerprint)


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
