"""Load validated Astro4Edu source bundles for normalization."""

import json
from io import StringIO
from pathlib import Path
from typing import Any, cast

from bs4 import BeautifulSoup

from app.pipeline.records import (
    API,
    BASE,
    JsonObject,
    TermSources,
    as_objects,
    as_text,
    attach_section_media,
    normalize_media,
    opt_text,
    page_sections,
)
from app.pipeline.snapshots import (
    Fetcher,
    FetchError,
    Snapshot,
    json_object,
    save_snapshot,
    snapshot_digest,
    source_snapshot,
)

Envelope = dict[str, Any]


def parse_envelope(content: bytes) -> Envelope:
    """Reject error envelopes and inconsistent pagination before replacing a cached response."""
    envelope: Envelope = json_object(content)
    rows = envelope.get("results")
    next_page = envelope.get("next")
    count = envelope.get("count")
    if not isinstance(rows, list) or next_page is not None and not isinstance(next_page, str):
        raise ValueError("Invalid Astro4Edu results envelope")
    if count is not None and (type(count) is not int or count < len(cast(list[object], rows))):
        raise ValueError("Invalid Astro4Edu result count")
    return envelope


def _complete(envelope: Envelope) -> list[JsonObject]:
    rows = as_objects(envelope["results"])
    if envelope.get("next") or envelope.get("count", len(rows)) != len(rows):
        raise ValueError("Incomplete Astro4Edu results")
    return rows


def _term_data(content: bytes, number: int) -> JsonObject | None:
    rows = _complete(parse_envelope(content))
    if not rows:
        return None
    if len(rows) != 1 or rows[0].get("term_number") != number or not opt_text(rows[0].get("term_name")):
        raise ValueError(f"Unexpected term response for {number}")
    return rows[0]


def _page(content: bytes) -> tuple[str, list[JsonObject]]:
    html = StringIO(content.decode("utf-8"), newline=None).read()
    sections = page_sections(html, [])
    if not any(item["type"] == "definition" and item["body"] for item in sections):
        raise ValueError("Missing Astro4Edu term definition")
    return html, sections


def _media_page(content: bytes, kind: str) -> tuple[Envelope, list[JsonObject]]:
    envelope = parse_envelope(content)
    return envelope, [normalize_media(row, kind) for row in as_objects(envelope["results"])]


def _media_from_links(
    path: Path, url: str, html: str, kind: str, fetch: Fetcher, refresh: bool
) -> tuple[list[Snapshot], list[JsonObject]]:
    page_kind = "diagram" if kind == "diagram" else "media"
    soup = BeautifulSoup(html, "html.parser")
    slugs = list(
        dict.fromkeys(
            href.rstrip("/").rsplit("/", 1)[-1]
            for anchor in soup.select(f'a[href^="/resources/{page_kind}/"]')
            if isinstance(href := anchor.get("href"), str)
        )
    )
    if not slugs:
        raise FetchError(f"Media listing unavailable and no source links to recover: {url}")
    base = url.partition("?")[0]
    rows: list[JsonObject] = []

    def one(content: bytes, slug: str) -> JsonObject:
        matches = _complete(parse_envelope(content))
        if len(matches) != 1 or normalize_media(matches[0], kind)["id"] != f"{kind}:{slug}":
            raise ValueError(f"Missing or mismatched Astro4Edu {kind}: {slug}")
        return matches[0]

    for slug in slugs:
        if not slug or Path(slug).name != slug or slug in {".", ".."}:
            raise ValueError(f"Invalid source media slug: {slug}")
        _, row = source_snapshot(
            path.parent / "by_slug" / f"{slug}.json",
            lambda: fetch(f"{base}?slug={slug}&language=en"),
            lambda content: one(content, slug),
            refresh=refresh,
        )
        rows.append(row)
    data = Envelope(count=len(rows), next=None, results=rows, source="page_slugs")
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    aggregate = Snapshot(save_snapshot(path, encoded), encoded)
    # The aggregate contains the full upstream records so cached re-import uses the same inputs.
    return [aggregate], [normalize_media(row, kind) for row in rows]


def _media(
    path: Path, url: str, html: str, kind: str, fetch: Fetcher, refresh: bool
) -> tuple[list[Snapshot], list[JsonObject]]:
    def start(content: bytes) -> tuple[Envelope, list[JsonObject]]:
        envelope, rows = _media_page(content, kind)
        if not envelope.get("next"):
            _complete(envelope)
        return envelope, rows

    try:
        first, (envelope, rows) = source_snapshot(path, lambda: fetch(url), start, refresh=refresh)
    except FetchError:
        return _media_from_links(path, url, html, kind, fetch, refresh)
    snapshots = [first]
    if not envelope.get("next"):
        return snapshots, rows
    count = envelope.get("count")
    if not isinstance(count, int) or count <= len(rows) or not rows:
        raise ValueError(f"Invalid media pagination: {url}")
    for page in range(2, count + 1):
        next_path = path.with_name(f"{path.stem}.page-{page}{path.suffix}")
        part, (envelope, batch) = source_snapshot(
            next_path,
            lambda: fetch(f"{url}&page={page}"),
            lambda content: _media_page(content, kind),
            refresh=refresh,
        )
        if not batch or envelope.get("count", count) != count:
            raise ValueError(f"Inconsistent Astro4Edu media page {page}: {url}")
        snapshots.append(part)
        rows.extend(batch)
        if len(rows) > count:
            raise ValueError(f"Too many Astro4Edu media rows: {url}")
        if not envelope.get("next"):
            break
    if envelope.get("next") or len(rows) != count or len({as_text(row["id"]) for row in rows}) != count:
        raise ValueError(f"Incomplete or duplicated Astro4Edu media rows: {url}")
    return snapshots, rows


def term_sources(data: Path, number: int, fetch: Fetcher, *, refresh: bool) -> TermSources | None:
    """Read the exact immutable set of sources used to build one term."""
    raw = data / "raw"
    term_snapshot, term = source_snapshot(
        raw / "terms" / f"{number}.json",
        lambda: fetch(f"{API}/glossary-terms/?language=en&term-number={number}"),
        lambda content: _term_data(content, number),
        refresh=refresh,
    )
    if term is None:
        return None
    url = opt_text(term.get("url")) or f"{BASE}/resources/glossary/term/{number}/"
    page_snapshot, (html, sections) = source_snapshot(
        raw / "pages" / f"{number}.html", lambda: fetch(url, binary=True), _page, refresh=refresh
    )
    snapshots = [term_snapshot, page_snapshot]
    media: dict[str, JsonObject] = {}
    for endpoint, kind in (("multimedia", "media"), ("diagrams", "diagram")):
        inputs, rows = _media(
            raw / endpoint / f"{number}.json",
            f"{API}/{endpoint}/?glossary-term={number}&language=en",
            html,
            kind,
            fetch,
            refresh,
        )
        snapshots.extend(inputs)
        media.update((as_text(row["id"]), row) for row in rows)
    normalized = list(media.values())
    attach_section_media(sections, normalized)
    return TermSources(
        term,
        url,
        sections,
        normalized,
        [item.path for item in snapshots],
        snapshot_digest(snapshots),
    )
