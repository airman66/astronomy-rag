"""Read one consistent SQLite snapshot of the catalogue.

A request opens one :class:`Reader` for the database generation it wants and
reads FTS hits, records, images and media from that single connection. The
canonical corpus identity is read in the same transaction, so a database that
is replaced on disk mid-request either keeps answering from the open file or
fails cleanly instead of fusing two generations.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any, cast

from app.catalog.corpus import (
    CatalogueCandidate,
    CatalogueRow,
    Record,
)
from app.catalog.corpus import (
    expression as catalogue_expression,
)
from app.corpus import decode_record

SCHEMA_VERSION = "9"
_ARTICLE_PREFIX = "article:"
_TERM_PREFIX = "term:"


class CatalogueUnavailable(ValueError):
    """The configured catalogue cannot provide a readable snapshot."""


class Reader:
    """One read-only connection and the corpus identity read inside it.

    ``open`` starts the snapshot transaction and stores ``corpus``; every
    later call answers from that transaction until ``close`` releases it.
    """

    def __init__(self, connection: sqlite3.Connection, path: str, corpus: str | None) -> None:
        """Initialize the reader with its configured dependencies."""
        self.db = connection
        self.path = path
        self.corpus = corpus
        self._closed = False

    @classmethod
    def open(cls, path: Path) -> Reader | None:
        """Open a snapshot of ``path``, or return ``None`` if it is not a compatible catalogue."""
        try:
            connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        except sqlite3.Error:
            return None
        connection.row_factory = sqlite3.Row
        reader = cls(connection, str(path), None)
        try:
            reader.db.execute("BEGIN")
            reader.corpus = _ready_corpus(reader.db)
        except sqlite3.Error:
            reader.db.close()
            return None
        if reader.corpus is None:
            reader.db.close()
            return None
        return reader

    def close(self) -> None:
        """Release the connection; closing twice is harmless."""
        if not self._closed:
            self._closed = True
            self.db.close()

    def __enter__(self) -> Reader:
        """Enter the managed reader scope."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Release the reader resources when the scope exits."""
        self.close()

    def _payload(self, query: str, identifier: object) -> Record | None:
        row = self.db.execute(query, (identifier,)).fetchone()
        return decode_record(json.loads(row[0])) if row else None

    def term(self, number: int) -> Record | None:
        """Return the canonical term record for ``number``, if present."""
        return self._payload("SELECT payload FROM terms WHERE number=?", number)

    def illustration(self, number: int) -> dict[str, Any] | None:
        """Return the stored illustration manifest entry for a term number."""
        row = self.db.execute("SELECT payload FROM illustrations WHERE term_number=?", (number,)).fetchone()
        return cast(dict[str, Any], json.loads(row[0])) if row else None

    def article(self, identifier: str) -> Record | None:
        """Return the canonical article record for ``identifier``, if present."""
        return self._payload("SELECT payload FROM articles WHERE id=?", identifier)

    def media(self, identifier: str) -> dict[str, Any] | None:
        """Return the canonical media item stored under ``identifier``."""
        row = self.db.execute("SELECT payload FROM media WHERE id=?", (identifier,)).fetchone()
        return cast(dict[str, Any], json.loads(row[0])) if row else None

    def record(self, record_id: str) -> Record | None:
        """Look up a canonical record ID produced by the catalogue or index."""
        if record_id.startswith(_TERM_PREFIX):
            suffix = record_id.removeprefix(_TERM_PREFIX)
            if not suffix.isdigit():
                return None
            return self.term(int(suffix))
        if record_id.startswith(_ARTICLE_PREFIX):
            return self.article(record_id)
        return None

    def article_titles(self) -> list[tuple[str, str, str]]:
        """Return ``(id, title_en, title_ru)`` for every article in the snapshot."""
        return [
            (row[0], row[1], row[2]) for row in self.db.execute("SELECT id, title_en, title_ru FROM articles")
        ]

    def list_records(
        self,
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
        """List terms or articles with the language, category, letter and status filters."""
        is_term = kind == "term"
        table = "terms" if is_term else "articles"
        params = {
            "is_term": is_term,
            "ru": locale == "ru",
            "needle": f"%{_like(normalize(query))}%" if query else "",
            "category": category if is_term else "",
            "letter": f"{_like(normalize(letter)[:1])}%" if letter else "",
            "status": status,
            "limit": page_size,
            "offset": min((page - 1) * page_size, 2**63 - 1),
        }
        rows = self.db.execute(_LIST_SQL, params).fetchall()
        total = rows[0]["total"]
        if rows[0]["identifier"] is None:
            return [], total
        result: list[CatalogueRow] = []
        for row in rows:
            payload = decode_record(json.loads(row["payload"]))
            title = row["title_ru" if locale == "ru" else "title_en"] or row["title_en"]
            illustration = payload.get("illustration")
            metadata = payload.get("metadata", {})
            listed: CatalogueRow = {
                "id": payload["id"],
                "title": title,
                "title_en": row["title_en"],
                "url": f"/api/v1/{table}/{row['identifier']}",
                "review_status": row["review_status"],
                "categories": cast(list[str], metadata.get("categories", [])),
                "categories_ru": cast(list[str], metadata.get("categories_ru", [])),
                "illustration_url": illustration["url"] if illustration else None,
            }
            result.append(listed)
        return result, total

    def letters(self, locale: str) -> list[dict[str, object]]:
        """First letters of term titles in the requested language, for an alphabet index."""
        rows = self.db.execute(
            "SELECT substr(CASE WHEN ? THEN title_ru_norm ELSE title_en_norm END, 1, 1) AS letter, "
            "COUNT(*) AS count FROM terms GROUP BY letter ORDER BY letter",
            (locale == "ru",),
        ).fetchall()
        return [
            {"letter": row["letter"].upper(), "count": row["count"]}
            for row in rows
            if row["letter"] and row["letter"].isalpha()
        ]

    def categories(self, locale: str) -> list[dict[str, object]]:
        """Count terms per category, using the localized name when available."""
        counts: dict[str, dict[str, object]] = {}
        for (payload,) in self.db.execute("SELECT payload FROM terms"):
            metadata = decode_record(json.loads(payload)).get("metadata", {})
            names_ru = cast(list[str], metadata.get("categories_ru", []))
            for index, name in enumerate(cast(list[str], metadata.get("categories", []))):
                entry = counts.setdefault(name, {"id": name, "title": name, "count": 0})
                if locale == "ru" and index < len(names_ru) and names_ru[index]:
                    entry["title"] = names_ru[index]
                entry["count"] = cast(int, entry["count"]) + 1
        return sorted(
            counts.values(), key=lambda item: (-cast(int, item["count"]), normalize(cast(str, item["title"])))
        )

    def exact_terms(self, query: str, locale: str) -> list[CatalogueCandidate]:
        """Return terms whose title or alias equals the normalized query."""
        return _exact_terms(self.db, query, locale)

    def lexical(
        self, query: str, locale: str, limit: int, *, record_id: str | None = None
    ) -> list[CatalogueCandidate]:
        """Return FTS hits for ``query`` within the snapshot, optionally scoped to one record."""
        expression = catalogue_expression(query, locale)
        if not expression:
            return []
        return _lexical_matches(self.db, expression, locale, limit, record_id)


def open_for_reads(
    path: Path,
    read_only: bool,
    ensure: Callable[[], None] | None = None,
) -> Reader:
    """Open the snapshot a request should read, refreshing a writable catalogue first.

    ``ensure`` runs before the snapshot is opened for a writable catalogue and
    is skipped in read-only deployments. A missing or incompatible database
    raises ``CatalogueUnavailable`` instead of returning ``None``.
    """
    try:
        if not read_only and ensure is not None:
            ensure()
        opened = Reader.open(path)
    except (OSError, ValueError) as exc:
        raise CatalogueUnavailable("Could not open the catalogue") from exc
    if opened is None:
        raise CatalogueUnavailable("Catalogue is missing or incompatible")
    return opened


def open_snapshot(path: Path) -> Reader | None:
    """Open a consistent read snapshot of a ready catalogue, or ``None`` if it is not one."""
    return Reader.open(path)


def corpus_version(reader: Reader) -> str | None:
    """Return the canonical corpus identity the snapshot was opened with."""
    return reader.corpus


def database_corpus(path: Path) -> str | None:
    """Read the identity of an already-built catalogue without rebuilding it."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        return _ready_corpus(db)


def _ready_corpus(db: sqlite3.Connection) -> str | None:
    compatible = db.execute(
        "SELECT 1 FROM meta WHERE key='schema_version' AND value=? AND EXISTS (SELECT 1 FROM terms)",
        (SCHEMA_VERSION,),
    ).fetchone()
    if compatible:
        db.execute("SELECT rowid FROM search_fts LIMIT 1").fetchone()
        return _stored_corpus(db)
    return None


def _stored_corpus(db: sqlite3.Connection) -> str | None:
    row = db.execute("SELECT value FROM meta WHERE key='corpus_sha256'").fetchone()
    return row[0] if row else None


# Matching helpers below are shared by the builder when it fills the FTS table.
WORD = __import__("re").compile(r"[^\W_]+", __import__("re").UNICODE)


def normalize(text: str) -> str:
    """Case- and ё-insensitive form used for matching; displayed text stays unchanged."""
    return (text or "").casefold().replace("ё", "е")


def _like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


_LIST_SQL = r"""WITH records AS (
    SELECT number AS identifier, title_en_norm, title_ru_norm, aliases_norm, categories, review_status
    FROM terms WHERE :is_term
    UNION ALL
    SELECT id, title_en_norm, title_ru_norm, '', '[]', review_status
    FROM articles WHERE NOT :is_term
), filtered AS (
    SELECT identifier, title_en_norm, review_status,
           CASE WHEN :ru THEN title_ru_norm ELSE title_en_norm END AS sort_title
    FROM records
    WHERE (:needle = '' OR title_en_norm LIKE :needle ESCAPE '\'
        OR title_ru_norm LIKE :needle ESCAPE '\' OR aliases_norm LIKE :needle ESCAPE '\')
      AND (:category = '' OR EXISTS (SELECT 1 FROM json_each(records.categories) WHERE value=:category))
      AND (:letter = '' OR sort_title LIKE :letter ESCAPE '\')
      AND (:status = '' OR review_status=:status)
), page AS (
    SELECT * FROM filtered ORDER BY sort_title, title_en_norm, identifier LIMIT :limit OFFSET :offset
)
SELECT total, page.identifier, page.review_status,
       COALESCE(terms.title_en, articles.title_en) AS title_en,
       COALESCE(terms.title_ru, articles.title_ru) AS title_ru,
       COALESCE(terms.payload, articles.payload) AS payload
FROM (SELECT COUNT(*) AS total FROM filtered)
LEFT JOIN page ON 1
LEFT JOIN terms ON :is_term AND terms.number = page.identifier
LEFT JOIN articles ON NOT :is_term AND articles.id = page.identifier
ORDER BY page.sort_title, page.title_en_norm, page.identifier"""


def _exact_terms(db: sqlite3.Connection, query: str, locale: str) -> list[CatalogueCandidate]:
    name = normalize(query)
    if not name.strip():
        return []
    matches: list[CatalogueCandidate] = []
    for row in db.execute(
        "SELECT number, title_en, title_ru, title_en_norm, title_ru_norm, aliases_norm, review_status "
        "FROM terms ORDER BY number"
    ):
        title = row[f"title_{locale}"]
        if name != row[f"title_{locale}_norm"] and name not in row["aliases_norm"].split(" | "):
            continue
        number = row["number"]
        matches.append(
            {
                "record_id": f"term:{number}",
                "section_id": "title",
                "kind": "term",
                "title": title,
                "excerpt": "",
                "url": f"/api/v1/terms/{number}",
                "review_status": row["review_status"],
                "score": 1.0,
                "exact_title": True,
            }
        )
    return matches


def _lexical_matches(
    db: sqlite3.Connection,
    expression: str,
    locale: str,
    limit: int,
    record_id: str | None,
) -> list[CatalogueCandidate]:
    rows = db.execute(
        "SELECT record_id,section_id,locale,kind,title,body,url,review_status,"
        "bm25(search_fts, 0,0,0,0,0,0,0,0, 8,1,6,0.8) AS score FROM search_fts "
        "WHERE search_fts MATCH ? AND locale=? AND (? IS NULL OR record_id=?) ORDER BY score LIMIT ?",
        (expression, locale, record_id, record_id, limit),
    ).fetchall()
    return [
        CatalogueCandidate(
            record_id=row["record_id"],
            section_id=row["section_id"],
            kind=row["kind"],
            title=row["title"],
            excerpt=row["body"][:400],
            url=row["url"],
            review_status=row["review_status"],
            score=-row["score"],
        )
        for row in rows
    ]
