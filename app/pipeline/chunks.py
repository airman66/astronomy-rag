"""Semantic chunks derived solely from normalized source records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from functools import lru_cache
from typing import TypedDict, cast

from tokenizers import Tokenizer

from app.catalog.corpus import corpus_digest, record_files
from app.catalog.index import CHUNK_MANIFEST_NAME, index_writer
from app.corpus.workspace import corpus_snapshot
from app.infra.config import data_directory
from app.infra.files import write_bytes, write_json

DATA = data_directory()

CHUNK_VERSION = "3"
TOKENIZER_MODEL = "Qwen/Qwen3-Embedding-8B"


class Chunk(TypedDict):
    """One indexable unit of a record section, caption or article paragraph."""

    id: str
    content_hash: str
    record_id: str
    section_id: str
    locale: str
    title: str
    heading: str
    text: str
    search_text: str
    kind: str
    url: str
    review_status: str
    media_id: str | None
    source_record_id: str | None


class ChunkManifest(TypedDict):
    """Identity of a generated chunk file, pinned together with its source corpus."""

    chunk_version: str
    corpus_sha256: str
    budget_tokens: int
    overlap: float
    tokenizer_model: str
    chunk_count: int
    chunks_sha256: str


@lru_cache(maxsize=1)
def tokenizer() -> Tokenizer:
    """Load and cache the embedding-model tokenizer used for budget accounting."""
    return Tokenizer.from_pretrained(TOKENIZER_MODEL)


def token_count(text: str) -> int:
    """Count model tokens in ``text`` so chunk budgets match what the model sees."""
    return len(tokenizer().encode(text).ids)


def sha(text: str) -> str:
    """Return the hex SHA-256 digest of ``text`` encoded as UTF-8."""
    return hashlib.sha256(text.encode()).hexdigest()


def _split_prose(paragraph: str, budget: int) -> list[str]:
    """Split overlong prose by sentences first, and by words only if needed.

    Formulas, tables and multi-line lists are returned whole even when they
    exceed the budget, because splitting them would corrupt their structure.
    """
    if token_count(paragraph) <= budget:
        return [paragraph]
    if (
        "\\begin{" in paragraph
        or "$$" in paragraph
        or re.search(r"(?m)^\s*(?:[-*•]|\d+[.)])\s", paragraph)
        or re.search(r"(?m)^\s*\|[^\n]*\|", paragraph)
    ):
        return [paragraph]

    def split_sentence(sentence: str) -> list[str]:
        if token_count(sentence) <= budget:
            return [sentence]
        pieces: list[str] = []
        words: list[str] = []
        for word in sentence.split():
            if words and token_count(" ".join([*words, word])) > budget:
                pieces.append(" ".join(words))
                words = []
            if token_count(word) > budget:
                # Do not clip identifiers or scientific words in the middle.
                if words:
                    pieces.append(" ".join(words))
                    words = []
                pieces.append(word)
            else:
                words.append(word)
        if words:
            pieces.append(" ".join(words))
        return pieces

    sentences: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        if sentence.strip():
            for piece in split_sentence(sentence):
                sentences.append(piece.strip())
    result: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and token_count(" ".join([*current, sentence])) > budget:
            result.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        result.append(" ".join(current))
    return result


def paragraphs(body: str, budget: int, overlap: float) -> list[str]:
    """Pack article prose at paragraph/sentence boundaries with bounded overlap."""
    if budget <= 0 or not 0 <= overlap < 1:
        raise ValueError("budget must be positive and overlap in [0, 1)")
    parts: list[str] = []
    for paragraph in re.split(r"\n\s*\n", body):
        if paragraph.strip():
            parts.extend(_split_prose(paragraph.strip(), budget))
    if not parts:
        return []
    groups: list[str] = []
    current: list[str] = []
    for part in parts:
        count = token_count(part)
        if current and token_count("\n\n".join([*current, part])) > budget:
            groups.append("\n\n".join(current))
            # Retain complete previous paragraphs only while both overlap
            # and the next group remain inside the token budget.
            retained: list[str] = []
            for old in reversed(current):
                candidate = [old, *retained]
                if (
                    token_count("\n\n".join(candidate)) > budget * overlap
                    or token_count("\n\n".join([*candidate, part])) > budget
                ):
                    break
                retained = candidate
            current = retained
        current.append(part)
        if count > budget:
            # Large unsplittable scientific blocks intentionally overflow.
            groups.append("\n\n".join(current))
            current = []
    if current:
        groups.append("\n\n".join(current))
    return groups


def make_chunk(
    record_id: str,
    section_id: str,
    locale: str,
    title: str,
    heading: str,
    body: str,
    kind: str,
    url: str,
    status: str,
    ordinal: int = 0,
    media_id: str | None = None,
    source_record_id: str | None = None,
) -> Chunk:
    """Assemble one chunk row whose identifier is stable across rebuilds."""
    identifier = f"{record_id}/{section_id}/{locale}/{ordinal}"
    searchable = " → ".join(filter(None, (title, heading))) + "\n" + body
    return {
        "id": identifier,
        "content_hash": sha(searchable),
        "record_id": record_id,
        "section_id": section_id,
        "locale": locale,
        "title": title,
        "heading": heading,
        "text": body,
        "search_text": searchable,
        "kind": kind,
        "url": url,
        "review_status": status,
        "media_id": media_id,
        # Media captions are indexed once; search maps them back to the first record that shows them.
        "source_record_id": source_record_id,
    }


def build_chunks(budget: int = 400, overlap: float = 0.1) -> list[Chunk]:
    """Read every canonical record and emit its section and caption chunks.

    Article prose is paragraph-packed; terms and formula/table sections stay
    whole. Each media caption is indexed once and linked back to the first
    record that shows it. The result is sorted by chunk id.
    """
    result: list[Chunk] = []
    seen_media: set[tuple[str, str]] = set()
    for path in record_files(DATA):
        record = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
        record_id = str(record["id"])
        kind = "article" if record_id.startswith("article:") else "term"
        source = cast(dict[str, object], record["source"])
        route = (
            f"/api/v1/articles/{record_id}" if kind == "article" else f"/api/v1/terms/{source['term_number']}"
        )
        review = cast(dict[str, str], record["review"])
        locales = cast(dict[str, object], record["locales"])
        sections = cast(list[dict[str, object]], record["sections"])
        for locale in ("en", "ru"):
            loc = cast(dict[str, object], locales[locale])
            blocks = cast(dict[str, dict[str, str]], loc.get("blocks", {}))
            title = str(loc["title"])
            for section in sections:
                section_id = str(section["id"])
                block = blocks.get(section_id, {})
                body = (block.get("body") or "").strip()
                if not body:
                    continue
                if kind == "article" and section["type"] not in ("definition", "formula", "table"):
                    groups = paragraphs(body, budget, overlap)
                else:
                    groups = [body]
                for ordinal, part in enumerate(groups):
                    result.append(
                        make_chunk(
                            record_id,
                            section_id,
                            locale,
                            title,
                            block.get("heading") or "",
                            part,
                            kind,
                            route,
                            review["status"],
                            ordinal,
                        )
                    )
            for item in cast(list[dict[str, object]], record.get("media", [])):
                media_item_id = str(item["id"])
                key = media_item_id, locale
                if key in seen_media:
                    continue
                seen_media.add(key)
                body = (
                    item.get(f"caption_{locale}")
                    or item.get(f"short_caption_{locale}")
                    or item.get(f"alt_{locale}")
                    or ""
                )
                body = str(body).strip()
                if body:
                    media_review = cast(dict[str, str], item["review"])
                    result.append(
                        make_chunk(
                            media_item_id,
                            "caption",
                            locale,
                            str(item.get(f"title_{locale}") or ""),
                            "",
                            body,
                            str(item["kind"]),
                            f"/api/v1/media/{media_item_id}",
                            media_review["status"],
                            media_id=media_item_id,
                            source_record_id=record_id,
                        )
                    )
    return sorted(result, key=lambda chunk: chunk["id"])


def write_chunks(budget: int = 400, overlap: float = 0.1) -> ChunkManifest:
    """Write ``chunks.jsonl`` and its manifest under an exclusive index lock.

    The corpus digest is checked before and after chunking so a concurrent
    canonical write cannot produce an index attributed to the wrong sources.
    """
    root = DATA / "index"
    with corpus_snapshot(DATA), index_writer(root):
        source_sha = corpus_digest(DATA)
        chunks = build_chunks(budget, overlap)
        if corpus_digest(DATA) != source_sha:
            raise ValueError("Canonical JSON changed during chunk generation")
        content = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in chunks
        ).encode()
        manifest = ChunkManifest(
            chunk_version=CHUNK_VERSION,
            corpus_sha256=source_sha,
            budget_tokens=budget,
            overlap=overlap,
            tokenizer_model=TOKENIZER_MODEL,
            chunk_count=len(chunks),
            chunks_sha256=hashlib.sha256(content).hexdigest(),
        )
        write_bytes(root / "chunks.jsonl", content)
        write_json(root / CHUNK_MANIFEST_NAME, manifest)
    return manifest


def main() -> None:
    """Rebuild the chunk file from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--overlap", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(write_chunks(args.budget, args.overlap)))
