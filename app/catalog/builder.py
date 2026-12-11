"""Build and refresh the SQLite catalogue from canonical JSON.

The destination is written to a temporary sibling and only replaces the live
database once the canonical inputs are confirmed unchanged, so readers keep
their already-open snapshot while the new generation is prepared.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Any

from app.catalog.corpus import expression, normalized_words, record_files, stemmer_for
from app.catalog.reader import SCHEMA_VERSION
from app.corpus import Record, read_record
from app.corpus.records import IllustrationView
from app.corpus.workspace import corpus_snapshot
from app.infra.json_types import object_mapping

log = logging.getLogger("glossary.storage")

_lock = threading.Lock()


def canonical_files(root: Path) -> list[Path]:
    """Return the canonical record files plus the illustration manifest that feed the catalogue."""
    return record_files(root) + sorted((root / "illustrations").glob("manifest.json"))


def fingerprint(root: Path) -> str:
    """Return the rebuild trigger over schema version, paths, sizes and timestamps."""
    digest = hashlib.sha256(SCHEMA_VERSION.encode())
    for path in canonical_files(root):
        stat = path.stat()
        digest.update(
            f"{path.relative_to(root).as_posix()}|{stat.st_size}|{stat.st_mtime_ns}|{stat.st_ctime_ns}|{stat.st_ino}\n".encode()
        )
    return digest.hexdigest()


def stored_fingerprint(database: Path) -> str | None:
    """Return the fingerprint stored in a compatible database, or ``None``."""
    try:
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT value FROM meta WHERE key='fingerprint' "
                "AND EXISTS (SELECT 1 FROM meta WHERE key='schema_version' AND value=?) "
                "AND EXISTS (SELECT 1 FROM terms)",
                (SCHEMA_VERSION,),
            ).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def stems(text: str, locale: str) -> str:
    """Return the stemmed normalized words of ``text`` for the FTS stem column."""
    words = normalized_words(text)
    stemmer = stemmer_for(locale)
    if stemmer is None:
        return " ".join(words)
    return " ".join(stemmer(word) for word in words)


def ensure_database(
    database: Path,
    read_only: bool,
    checked: dict[str, float],
    data: Path,
    *,
    recheck: float,
    rebuild: Callable[[str | None], None],
    force_check: bool = False,
    allow_stale: bool = True,
) -> None:
    """Rebuild the DB when it is missing or the canonical JSON set changed.

    ``checked`` is shared by callers so the recheck interval is honoured across
    module-level lookups; ``recheck`` is that interval in seconds, ``data`` is
    the canonical JSON root to fingerprint and ``rebuild`` builds a new database.
    """
    if read_only:
        if stored_fingerprint(database) is None:
            raise ValueError("Read-only catalogue is missing or incompatible")
        return
    key = str(database)
    if not force_check and database.exists() and time.monotonic() - checked.get(key, -recheck) < recheck:
        return
    build = rebuild
    with _lock:
        if not force_check and database.exists() and time.monotonic() - checked.get(key, -recheck) < recheck:
            return
        stored = stored_fingerprint(database)
        try:
            current = fingerprint(data)
            if stored != current:
                build(current)
        except (OSError, ValueError, LookupError, TypeError, AttributeError, OverflowError, sqlite3.Error):
            if stored is None or not allow_stale:
                raise
            log.exception("Catalog rebuild failed, serving the previous database for %s seconds", recheck)
        checked[key] = time.monotonic()


def build_database(
    root: Path,
    destination: Path,
    current_fingerprint: str | None = None,
    *,
    immutable: bool = False,
) -> None:
    """Populate ``destination`` from canonical JSON and swap it in atomically."""
    from app.catalog.corpus import corpus_digest

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.building")
    try:
        with nullcontext() if immutable else corpus_snapshot(root):
            initial = current_fingerprint or fingerprint(root)
            source_sha = corpus_digest(root)
            stored_fingerprint_value = source_sha if immutable else initial
            with closing(sqlite3.connect(temporary)) as db:
                _populate_database(db, stored_fingerprint_value, root, source_sha)
            if fingerprint(root) != initial or corpus_digest(root) != source_sha:
                raise ValueError("Catalogue inputs changed during the build")
            temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    log.info("glossary database rebuilt")


def _illustrations(root: Path) -> dict[int, dict[str, Any]]:
    path = root / "illustrations" / "manifest.json"
    if not path.exists():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    result: dict[int, dict[str, Any]] = {}
    for item in manifest.get("items", []):
        if item.get("status") in ("generated", "approved") and item.get("path"):
            result[int(item["term_number"])] = item
    return result


def _populate_database(db: sqlite3.Connection, current_fingerprint: str, root: Path, source_sha: str) -> None:
    term_paths = sorted((root / "processed" / "terms").glob("*.json"))
    if not term_paths:
        raise ValueError("No canonical term records")

    illustrations = _illustrations(root)
    db.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE terms (number INTEGER PRIMARY KEY, title_en TEXT NOT NULL,
            title_ru TEXT NOT NULL, title_en_norm TEXT NOT NULL, title_ru_norm TEXT NOT NULL,
            aliases_norm TEXT NOT NULL, categories TEXT NOT NULL, review_status TEXT NOT NULL,
            payload TEXT NOT NULL);
        CREATE TABLE articles (id TEXT PRIMARY KEY, title_en TEXT NOT NULL,
            title_ru TEXT NOT NULL, title_en_norm TEXT NOT NULL, title_ru_norm TEXT NOT NULL,
            review_status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE media (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE illustrations (term_number INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        CREATE VIRTUAL TABLE search_fts USING fts5(
            record_id UNINDEXED, section_id UNINDEXED, locale UNINDEXED,
            kind UNINDEXED, title UNINDEXED, body UNINDEXED, url UNINDEXED, review_status UNINDEXED,
            title_norm, body_norm, title_stem, body_stem,
            tokenize='unicode61 remove_diacritics 2');
        """
    )

    def normalize(text: str) -> str:
        from app.catalog.corpus import normalize as corpus_normalize

        return corpus_normalize(text)

    def index(
        record_id: str,
        section_id: str,
        locale: str,
        kind: str,
        title: str,
        body: str,
        url: str,
        status: str,
        heading: str = "",
    ) -> None:
        searchable_title = f"{title} {heading}" if heading else title
        db.execute(
            "INSERT INTO search_fts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                record_id,
                section_id,
                locale,
                kind,
                title,
                body,
                url,
                status,
                normalize(searchable_title),
                normalize(body),
                stems(searchable_title, locale),
                stems(body, locale),
            ),
        )

    seen_media: set[str] = set()

    def index_media(record: Record) -> None:
        for item in record.get("media", []):
            if item["id"] in seen_media:
                continue
            seen_media.add(item["id"])
            db.execute("INSERT INTO media VALUES (?,?)", (item["id"], json.dumps(item, ensure_ascii=False)))
            for locale in ("en", "ru"):
                title = item.get(f"title_{locale}") or ""
                captions = (
                    item.get(f"short_caption_{locale}"),
                    item.get(f"caption_{locale}"),
                    item.get(f"alt_{locale}"),
                )
                body = " ".join(filter(None, captions))
                if title or body:
                    index(
                        record["id"],
                        item["id"],
                        locale,
                        item["kind"],
                        title,
                        body,
                        f"/api/v1/media/{item['id']}",
                        item["review"]["status"],
                    )

    for path in term_paths:
        term = read_record(path)
        source = term.get("source", {})
        term_number = source.get("term_number")
        if not isinstance(term_number, (str, int)):
            raise ValueError(f"{term['id']}: invalid term number")
        number = int(term_number)
        en, ru = term["locales"]["en"], term["locales"]["ru"]
        status = term["review"]["status"]
        if number in illustrations:
            term["illustration"] = illustration_view(illustrations[number])
            db.execute(
                "INSERT INTO illustrations VALUES (?,?)",
                (number, json.dumps(illustrations[number], ensure_ascii=False)),
            )
        aliases = " | ".join(en.get("aliases", []) + ru.get("aliases", []))
        db.execute(
            "INSERT INTO terms VALUES (?,?,?,?,?,?,?,?,?)",
            (
                number,
                en["title"],
                ru["title"],
                normalize(en["title"]),
                normalize(ru["title"]),
                normalize(aliases),
                json.dumps(term.get("metadata", {}).get("categories", [])),
                status,
                json.dumps(term, ensure_ascii=False),
            ),
        )
        url = f"/api/v1/terms/{number}"
        for locale, loc in (("en", en), ("ru", ru)):
            index(
                term["id"],
                "title",
                locale,
                "term",
                loc["title"],
                ", ".join(loc.get("aliases", [])),
                url,
                status,
            )
            for section in term["sections"]:
                block = loc.get("blocks", {}).get(section["id"], {})
                if body := block.get("body"):
                    index(term["id"], section["id"], locale, "term", loc["title"], body, url, status)
        index_media(term)
    for path in sorted((root / "processed" / "articles").glob("*.json")):
        article = read_record(path)
        en, ru = article["locales"]["en"], article["locales"]["ru"]
        status = article["review"]["status"]
        db.execute(
            "INSERT INTO articles VALUES (?,?,?,?,?,?,?)",
            (
                article["id"],
                en["title"],
                ru["title"],
                normalize(en["title"]),
                normalize(ru["title"]),
                status,
                json.dumps(article, ensure_ascii=False),
            ),
        )
        url = f"/api/v1/articles/{article['id']}"
        for locale, loc in (("en", en), ("ru", ru)):
            for section in article["sections"]:
                block = loc.get("blocks", {}).get(section["id"], {})
                if body := block.get("body"):
                    index(
                        article["id"],
                        section["id"],
                        locale,
                        "article",
                        loc["title"],
                        body,
                        url,
                        status,
                        block.get("heading", ""),
                    )
        index_media(article)
    db.execute("INSERT INTO meta VALUES ('fingerprint', ?)", (current_fingerprint,))
    db.execute("INSERT INTO meta VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
    db.execute("INSERT INTO meta VALUES ('corpus_sha256', ?)", (source_sha,))
    db.commit()


def illustration_view(item: dict[str, Any]) -> IllustrationView:
    """Shape an illustration manifest entry as the API and records expose it."""
    source: dict[str, Any] = object_mapping(item.get("source") or {})
    number = int(item["term_number"])
    url = f"/api/v1/terms/{number}/illustration"
    if digest := item.get("sha256"):
        url = f"{url}?v={digest}"
    return {
        "term_number": number,
        "url": url,
        "width": item.get("width"),
        "height": item.get("height"),
        "alt_ru": item.get("alt_ru", ""),
        "alt_en": item.get("alt_en", ""),
        "caption_ru": item.get("caption_ru", ""),
        "kind": item.get("kind", "conceptual"),
        "status": item.get("status"),
        "generator": item.get("generator", ""),
        "source_type": item.get("source_type", "generated"),
        "file_page": source.get("file_page"),
        "article_url": source.get("article_url"),
        "author": source.get("author"),
        "license": source.get("license"),
        "license_url": source.get("license_url"),
        "modified": source.get("modified"),
    }


__all__ = [
    "SCHEMA_VERSION",
    "build_database",
    "canonical_files",
    "ensure_database",
    "expression",
    "fingerprint",
    "illustration_view",
    "stems",
    "stored_fingerprint",
]
