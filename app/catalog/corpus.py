"""Content identity and typed borders shared by the canonical JSON, SQLite and FAISS."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from threading import local
from typing import Literal, Protocol, Required, TypedDict, cast

from app.corpus.records import Record as Record
from app.infra.files import checksum

WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOPWORDS = {
    "ru": set(
        "а без бы в во вот все всё где да для до если есть еще ещё же за и из или их к как ка ко когда кто ли либо мне мой на над не нет ни но о об один от по под при про с со так такое такой там то тот у уже чем что чтобы это эта этот я как почему зачем какой какая какие расскажи объясни покажи".split()
    ),
    "en": set(
        "a an and are as at be by can do does for from how i in is it its me of on or the this that to was what when where which who why with tell explain show".split()
    ),
}

Locale = Literal["en", "ru"]
RecordKind = Literal["term", "article"]
SearchMode = Literal["hybrid", "lexical"]


class CatalogueCandidate(TypedDict, total=False):
    """One ranked search hit before it is hydrated into evidence."""

    record_id: Required[str]
    section_id: Required[str]
    kind: Required[str]
    title: Required[str]
    excerpt: Required[str]
    url: Required[str]
    review_status: Required[str]
    score: Required[float]
    chunk_id: str
    evidence_text: str
    exact_title: bool


class SearchChunk(TypedDict, total=False):
    """One indexed chunk row as stored in ``chunks.jsonl`` and served by the index."""

    id: Required[str]
    record_id: Required[str]
    source_record_id: str
    section_id: Required[str]
    media_id: str
    locale: Required[str]
    kind: Required[str]
    title: Required[str]
    text: Required[str]
    search_text: str
    url: Required[str]
    review_status: Required[str]
    content_hash: str


class CatalogueRow(TypedDict, total=False):
    """A listed term or article with the fields the HTTP listing returns."""

    id: str
    title: str
    title_en: str
    url: str
    review_status: str
    categories: list[str]
    categories_ru: list[str]
    illustration_url: str | None


def normalize(text: str) -> str:
    """Case- and ё-insensitive form used for matching; displayed text stays unchanged."""
    return (text or "").casefold().replace("ё", "е")


def normalized_words(text: str) -> list[str]:
    """Return the normalized word tokens of ``text`` in order."""
    return WORD.findall(normalize(text))


@lru_cache(maxsize=4)
def stemmer_for(locale: str) -> Callable[[str], str] | None:
    """Return the Snowball stemmer for a locale, or ``None`` when it is not installed."""
    try:
        import snowballstemmer  # pyright: ignore[reportMissingTypeStubs]
    except ImportError:  # stemming improves recall but is not required for correctness
        return None
    # Snowball does not ship stubs. The catalogue only calls stemWord.
    factory = cast(Callable[[str], _Stemmer], snowballstemmer.stemmer)
    algorithm = "russian" if locale == "ru" else "english"
    thread = local()

    def stem(word: str) -> str:
        # Snowball mutates the engine's cursor and text while stemming.
        engine = cast(_Stemmer | None, getattr(thread, "engine", None))
        if engine is None:
            engine = factory(algorithm)
            thread.engine = engine
        return str(engine.stemWord(word))

    return stem


class _Stemmer(Protocol):
    """The one Snowball call the catalogue uses from the untyped package."""

    def stemWord(self, word: str) -> object: ...


def expression(query: str, locale: str) -> str | None:
    """Build the FTS5 MATCH expression for a query, or ``None`` when every word is noise."""
    words = normalized_words(query)[:12]
    meaningful = [word for word in words if word not in STOPWORDS[locale]] or words
    if not meaningful:
        return None
    stemmer = stemmer_for(locale)
    parts: list[str] = []
    for word in meaningful:
        alternatives = [f'{{title_norm body_norm}} : "{word}"*']
        stem = stemmer(word) if stemmer else word
        if len(stem) >= 3:
            alternatives.append(f'{{title_stem body_stem}} : "{stem}"' + ("*" if len(stem) >= 4 else ""))
        parts.append("(" + " OR ".join(alternatives) + ")")
    return " OR ".join(parts)


class Catalogue(Protocol):
    """Read access to one SQLite snapshot of the catalogue.

    Every method must answer from the same connection, so callers can mix
    scope resolution, FTS, records, images and media without seeing a
    replaced database between phases. ``corpus`` is the canonical corpus
    identity the snapshot was opened with.
    """

    corpus: str | None

    def term(self, number: int) -> Record | None:
        """Return the term for the current catalogue operation."""
        ...

    def article(self, identifier: str) -> Record | None:
        """Return the article for the current catalogue operation."""
        ...

    def record(self, record_id: str) -> Record | None:
        """Return the record for the current catalogue operation."""
        ...

    def illustration(self, number: int) -> dict[str, object] | None:
        """Return the illustration for the current catalogue operation."""
        ...

    def media(self, identifier: str) -> dict[str, object] | None:
        """Return the media for the current catalogue operation."""
        ...

    def article_titles(self) -> list[tuple[str, str, str]]:
        """Return the article titles for the current catalogue operation."""
        ...

    def exact_terms(self, query: str, locale: str) -> list[CatalogueCandidate]:
        """Return the exact terms for the current catalogue operation."""
        ...

    def lexical(
        self,
        query: str,
        locale: str,
        limit: int,
        *,
        record_id: str | None = None,
    ) -> list[CatalogueCandidate]:
        """Return the lexical for the current catalogue operation."""
        ...

    def close(self) -> None:
        """Close any open resources owned by the catalogue."""
        ...


def record_files(root: Path) -> list[Path]:
    """Enumerate canonical files in stable corpus order."""
    return sorted((root / "processed" / "terms").glob("*.json")) + sorted(
        (root / "processed" / "articles").glob("*.json")
    )


def corpus_digest(root: Path) -> str:
    """Hash relative paths and exact bytes of all canonical records."""
    digest = hashlib.sha256()
    for path in record_files(root):
        entry = f"{path.relative_to(root).as_posix()} {checksum(path)}\n"
        digest.update(entry.encode())
    return digest.hexdigest()
