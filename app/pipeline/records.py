"""Normalize Astro4Edu records and reconcile them with prior translations.

This module turns one raw Astro4Edu glossary snapshot (API payload plus page
HTML plus retrieved media) into a single normalized record, preserving any
translations and review decisions recorded in the previous version of that
record. Only pure data transformations live here: nothing touches the network,
and file-system access is limited to the read-only snapshot hashing helper.

Every value coming from untrusted sources (API payloads, page HTML, previously
persisted JSON) is validated at the boundary by the helpers below before it is
consumed, so the rest of the code works with typed dictionaries.
"""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

BASE = "https://www.astro4edu.org"
API = f"{BASE}/oae-api"

# A stale translation is reported with the flag path, its previous English
# source and the Russian text that must not be lost.
StaleTranslationCallback = Callable[[str, str | None, str | None], None]

# Loosely typed JSON object used for raw payloads and persisted records.
JsonObject = dict[str, Any]


def now() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def as_object(value: object) -> JsonObject:
    """Validate that ``value`` is a JSON object and return it typed."""
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object, got {type(value).__name__}")
    return cast(JsonObject, value)


def as_objects(value: object) -> list[JsonObject]:
    """Validate that ``value`` is a list of JSON objects and return it typed."""
    if not isinstance(value, list):
        raise TypeError(f"expected a JSON array, got {type(value).__name__}")
    items: list[JsonObject] = []
    for item in cast(list[object], value):
        items.append(as_object(item))
    return items


def objects(value: object) -> list[JsonObject]:
    """Return ``value`` as a list of objects, tolerating a missing key (``None``)."""
    if value is None:
        return []
    return as_objects(value)


def as_text(value: object) -> str:
    """Return ``value`` as text when it is a string or number, else an empty string."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def as_texts(value: object) -> list[str]:
    """Return a list of strings from a JSON array, dropping non-string entries."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"expected a JSON array, got {type(value).__name__}")
    return [item for item in cast(list[object], value) if isinstance(item, str)]


def as_ints(value: object) -> list[int]:
    """Preserve the integer identifiers in a source array."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError(f"expected a JSON array, got {type(value).__name__}")
    result: list[int] = []
    for item in cast(list[object], value):
        if type(item) is not int:
            raise TypeError(f"expected an integer identifier, got {type(item).__name__}")
        result.append(item)
    return result


def opt_text(value: object) -> str | None:
    """Return ``value`` as text or ``None`` when it is absent or not textual."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return None


def object_at(source: JsonObject, key: str) -> JsonObject:
    """Read a nested object from a JSON object, defaulting to ``{}``."""
    value = source.get(key)
    return as_object(value) if value is not None else {}


def objects_at(source: JsonObject, key: str) -> list[JsonObject]:
    """Read a nested array of objects from a JSON object, defaulting to ``[]``."""
    return objects(source.get(key))


def find_index(collection: Iterable[JsonObject], target: JsonObject) -> int:
    """Return the position of ``target`` inside ``collection`` (``-1`` if absent)."""
    for index, item in enumerate(collection):
        if item is target:
            return index
    return -1


def media_id(item: JsonObject, kind: str) -> str:
    """Build a stable identifier for a media or diagram payload."""
    if kind == "diagram":
        slug = item.get("diagram_slug")
    else:
        url = item.get("record_url")
        slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1] if isinstance(url, str) else None
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError(f"Astro4Edu {kind} has no stable identifier")
    return f"{kind}:{slug}"


def select_caption(item: JsonObject) -> JsonObject:
    """Pick the English caption object from a media payload, or an empty one."""
    for caption in objects_at(item, "captions"):
        if caption.get("language_code") == "en":
            return caption
    return {}


def normalize_media(item: JsonObject, kind: str) -> JsonObject:
    """Flatten one media or diagram payload into a normalized media row."""
    caption = select_caption(item) if kind == "media" else item
    source_url = item.get("file_url") if kind == "media" else item.get("multimedia_file")
    title = caption.get("file_title") if kind == "media" else item.get("diagram_title")
    return {
        "id": media_id(item, kind),
        "kind": kind,
        "file_type": item.get("file_type") if kind == "media" else "img",
        "source_url": source_url if isinstance(source_url, str) else None,
        "record_url": opt_text(item.get("record_url")) or opt_text(item.get("diagram_url")),
        "original_path": None,
        "ru_path": None,
        "sha256": None,
        "size": None,
        "title_en": as_text(title) or "",
        "title_ru": "",
        "short_caption_en": as_text(caption.get("short_caption")) if kind == "media" else "",
        "short_caption_ru": "",
        "caption_en": as_text(caption.get("caption")),
        "caption_ru": "",
        "alt_en": as_text(caption.get("alt_text")),
        "alt_ru": "",
        "credit": caption.get("credit") if kind == "media" else item.get("credit_text"),
        "credit_url": item.get("credit_url"),
        "license": item.get("license"),
        "license_url": item.get("license_url"),
        "term_numbers": as_ints(item.get("glossary_terms")),
        "source_language": opt_text(item.get("language_code")) or "en",
        "review": {"status": "draft", "reviewer": None},
    }


def page_sections(html: str, media: list[JsonObject]) -> list[JsonObject]:
    """Split the glossary page HTML into normalized section objects.

    Sections keep their source order, heading, plain body, outbound links and
    the media identifiers they reference. The unclassified "you may also be
    interested in" block is skipped.
    """
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one("div.main")
    if main is None:
        raise ValueError("Missing main page content")
    result: list[JsonObject] = []
    for section in main.find_all("section"):
        heading_tag = section.select_one("h2.module-title")
        if heading_tag is None or heading_tag.get_text(" ", strip=True) == "You may also be interested in":
            continue
        heading = heading_tag.get_text(" ", strip=True)
        name = heading.lower()
        body = ""
        if name.startswith("glossary term"):
            section_id, kind = "definition", "definition"
            description = next(
                (p for p in section.select("p") if p.get_text(" ", strip=True).startswith("Description:")),
                None,
            )
            if description is not None:
                body = description.get_text(" ", strip=True).removeprefix("Description:").strip()
        elif "other languages" in name:
            section_id, kind = "other_languages", "language_links"
        elif "related media" in name:
            section_id, kind = "related_media", "media_collection"
        elif "related diagram" in name:
            section_id, kind = "related_diagrams", "media_collection"
        else:
            section_id = f"section_{len(result) + 1}"
            kind = "source_block"
            body = section.get_text(" ", strip=True)
        links: list[JsonObject] = []
        for anchor in section.select("a[href]"):
            href = anchor.get("href")
            if isinstance(href, str) and href.startswith(("/resources/", "https://")):
                links.append({"text": anchor.get_text(" ", strip=True), "url": urljoin(BASE, href)})
        result.append(
            {
                "id": section_id,
                "type": kind,
                "heading": heading,
                "body": body,
                "links": links,
                "media_ids": [],
                "source_html": str(section),
            }
        )
    attach_section_media(result, media)
    return result


def attach_section_media(sections: list[JsonObject], media: list[JsonObject]) -> None:
    """Bind the normalized outbound links to their stable media IDs."""
    media_by_url = {
        urlparse(as_text(m.get("record_url"))).path.rstrip("/"): as_text(m.get("id")) for m in media
    }
    for section in sections:
        identifiers = (
            media_by_url.get(urlparse(as_text(link.get("url"))).path.rstrip("/"))
            for link in objects_at(section, "links")
        )
        section["media_ids"] = list(dict.fromkeys(identifier for identifier in identifiers if identifier))


@dataclass
class TermSources:
    """Raw inputs for one glossary term plus their combined snapshot digest."""

    term: JsonObject
    page_url: str
    sections: list[JsonObject]
    media: list[JsonObject]
    snapshots: list[Path]
    sha256: str


def snapshot_hash(paths: list[Path]) -> str:
    """Hash the concatenated byte lengths and contents of the raw snapshots."""
    source_digest = hashlib.sha256()
    for path in paths:
        content = path.read_bytes()
        source_digest.update(len(content).to_bytes(8, "big"))
        source_digest.update(content)
    return source_digest.hexdigest()


def merge_sections(
    sections: list[JsonObject], prior: JsonObject, keep_stale: StaleTranslationCallback
) -> bool:
    """Carry prior section translations over and flag any source change.

    Returns ``True`` when the English source differs from the previous record,
    in which case affected Russian text is reported through ``keep_stale``.
    """
    old_sections = {as_text(section.get("id")): section for section in objects_at(prior, "sections")}
    old_locales = object_at(prior, "locales")
    old_ru_blocks = object_at(object_at(old_locales, "ru"), "blocks")
    source_changed = False
    for index, section in enumerate(sections):
        section_id = as_text(section.get("id"))
        previous = old_sections.get(section_id, {})
        if prior and not previous:
            source_changed = True  # a new section has no translation or review yet
        for field in ("heading", "body"):
            if previous.get(field) == section.get(field):
                if field + "_ru" in previous:
                    section[field + "_ru"] = previous[field + "_ru"]
            elif previous:
                source_changed = True
                keep_stale(
                    f"/sections/{index}/{field}_ru",
                    opt_text(previous.get(field)),
                    opt_text(previous.get(field + "_ru")),
                )
        old_links = {
            (as_text(link.get("url")), as_text(link.get("text"))): link
            for link in objects_at(previous, "links")
        }
        new_links = {
            (as_text(link.get("url")), as_text(link.get("text"))) for link in objects_at(section, "links")
        }
        if previous and set(old_links) != new_links:
            source_changed = True
        for link in objects_at(section, "links"):
            old_link = old_links.get((as_text(link.get("url")), as_text(link.get("text"))), {})
            if "text_ru" in old_link:
                link["text_ru"] = old_link["text_ru"]
        for old_index, link in enumerate(objects_at(previous, "links")):
            if (as_text(link.get("url")), as_text(link.get("text"))) not in new_links:
                keep_stale(
                    f"/sections/{index}/links/{old_index}/text_ru",
                    opt_text(link.get("text")),
                    opt_text(link.get("text_ru")),
                )
    prior_sections = objects_at(prior, "sections")
    for old_id in set(old_sections) - {as_text(section.get("id")) for section in sections}:
        source_changed = True
        old = old_sections[old_id]
        old_index = find_index(prior_sections, old)
        old_block = object_at(old_ru_blocks, old_id)
        for field in ("heading", "body"):
            keep_stale(
                f"/sections/{old_index}/{field}_ru",
                opt_text(old.get(field)),
                opt_text(old.get(f"{field}_ru")),
            )
            keep_stale(
                f"/locales/ru/blocks/{old_id}/{field}",
                opt_text(old.get(field)),
                opt_text(old_block.get(field)),
            )
        for link_index, link in enumerate(objects_at(old, "links")):
            keep_stale(
                f"/sections/{old_index}/links/{link_index}/text_ru",
                opt_text(link.get("text")),
                opt_text(link.get("text_ru")),
            )
    return source_changed


def merge_media(
    media_rows: list[JsonObject], prior: JsonObject, keep_stale: StaleTranslationCallback
) -> bool:
    """Carry prior media translations and review state over, flagging changes.

    A changed original file or English caption invalidates the row's review;
    otherwise the previous review object is preserved verbatim.
    """
    prior_media = objects_at(prior, "media")
    old_media = {as_text(item.get("id")): item for item in prior_media}
    media_ids = {as_text(item.get("id")) for item in media_rows}
    source_changed = bool(prior and media_ids != set(old_media))
    for old_id in set(old_media) - media_ids:
        old = old_media[old_id]
        old_index = find_index(prior_media, old)
        for field in ("title", "short_caption", "caption", "alt"):
            keep_stale(
                f"/media/{old_index}/{field}_ru",
                opt_text(old.get(f"{field}_en")),
                opt_text(old.get(f"{field}_ru")),
            )
    for media_index, row in enumerate(media_rows):
        previous = old_media.get(as_text(row.get("id")), {})
        old_digest, new_digest = previous.get("sha256"), row.get("sha256")
        source_file_changed = bool(
            previous
            and (
                old_digest
                and new_digest
                and old_digest != new_digest
                or row.get("source_url") != previous.get("source_url")
                and (not old_digest or old_digest != new_digest)
            )
        )
        media_changed = source_file_changed
        for field in ("title", "short_caption", "caption", "alt"):
            translated = f"{field}_ru"
            if row.get(field + "_en") == previous.get(field + "_en"):
                if translated in previous:
                    row[translated] = previous[translated]
            elif previous:
                media_changed = True
                keep_stale(
                    f"/media/{media_index}/{translated}",
                    opt_text(previous.get(field + "_en")),
                    opt_text(previous.get(translated)),
                )
        if not source_file_changed:
            for fields in (("ru_path", "ru_sha256"), ("original_path", "sha256", "size")):
                if not row.get(fields[0]):
                    for field in fields:
                        if field in previous:
                            row[field] = previous[field]
        # Changes to the original file or captions invalidate media review.
        if media_changed:
            source_changed = True
        elif "review" in previous:
            row["review"] = previous["review"]
    return source_changed


def merge_term(number: int, sources: TermSources, prior: JsonObject, *, refresh: bool) -> JsonObject:
    """Build the normalized record for one term, preserving prior translations.

    When ``refresh`` is false the previous fetch timestamp is reused. Any change
    in the English source marks the record as needing review and records the
    displaced Russian text under ``stale_translations`` instead of dropping it.
    """
    term, page_url = sources.term, sources.page_url
    sections, media_rows, raw_paths = sources.sections, sources.media, sources.snapshots
    # A changed English source invalidates its translation, but an editor's Russian text is
    # never discarded: it is kept here for the next translation/review pass.
    stale = objects_at(prior, "stale_translations")

    def keep_stale(path: str, previous_en: str | None, previous_ru: str | None) -> None:
        if previous_ru and previous_ru.strip():
            stale.append(
                {
                    "path": path,
                    "previous_en": previous_en or "",
                    "previous_ru": previous_ru,
                    "detected_at": now(),
                }
            )

    sections_changed = merge_sections(sections, prior, keep_stale)
    media_changed = merge_media(media_rows, prior, keep_stale)
    source_changed = sections_changed or media_changed
    old_locales = object_at(prior, "locales")
    old_en = object_at(old_locales, "en")
    old_ru = object_at(old_locales, "ru")
    old_metadata = object_at(prior, "metadata")
    title = as_text(term.get("term_name"))
    aliases = as_texts(term.get("alternate_terms"))
    categories = as_texts(term.get("categories"))
    same_title = old_en.get("title") == title
    same_aliases = old_en.get("aliases") == aliases
    same_categories = old_metadata.get("categories") == categories

    blocks_en: JsonObject = {
        as_text(section.get("id")): {
            "heading": as_text(section.get("heading")),
            "body": as_text(section.get("body")),
        }
        for section in sections
    }
    old_en_blocks = object_at(old_en, "blocks")
    old_ru_blocks = object_at(old_ru, "blocks")
    blocks_ru: JsonObject = {}
    for section in sections:
        section_id = as_text(section.get("id"))
        previous_en = object_at(old_en_blocks, section_id)
        previous_ru = object_at(old_ru_blocks, section_id)
        translated: JsonObject = {}
        for field, text in object_at(blocks_en, section_id).items():
            assert isinstance(text, str)
            previous = previous_en.get(field)
            translated[field] = as_text(previous_ru.get(field)) if previous == text else ""
            if previous and previous != text:
                source_changed = True
                keep_stale(
                    f"/locales/ru/blocks/{section_id}/{field}",
                    opt_text(previous),
                    opt_text(previous_ru.get(field)),
                )
        blocks_ru[section_id] = translated

    if old_en and not same_title:
        source_changed = True
    if old_en and not same_aliases:
        source_changed = True
        translation = as_texts(old_ru.get("aliases"))
        for index, value in enumerate(as_texts(old_en.get("aliases"))):
            keep_stale(
                f"/locales/ru/aliases/{index}",
                value,
                translation[index] if index < len(translation) else None,
            )
    if old_metadata and not same_categories:
        source_changed = True
        translation = as_texts(old_metadata.get("categories_ru"))
        for index, value in enumerate(as_texts(old_metadata.get("categories"))):
            keep_stale(
                f"/metadata/categories_ru/{index}",
                value,
                translation[index] if index < len(translation) else None,
            )
    source = object_at(prior, "source")
    fetched_at = opt_text(source.get("fetched_at"))
    if not fetched_at or refresh and source.get("sha256") != sources.sha256:
        fetched_at = now()
    record: JsonObject = {
        "id": f"term:{number}",
        "kind": "term_page",
        "source": {
            "type": "astro4edu_glossary",
            "term_number": number,
            "url": page_url,
            "api_url": f"{API}/glossary-terms/?language=en&term-number={number}",
            "language": "en",
            "fetched_at": fetched_at,
            "sha256": sources.sha256,
            "raw_snapshots": [path.as_posix() for path in raw_paths],
        },
        "metadata": {
            "approval_level": term.get("term_approval_level"),
            "categories": categories,
            "category_ids": as_ints(term.get("category_ids")),
            "categories_ru": as_texts(old_metadata.get("categories_ru")) if same_categories else [],
            "related_term_numbers": as_ints(term.get("linked_terms")),
            "redirect_term_number": term.get("override_term_number"),
            "credit": "IAU OAE",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/deed.en",
        },
        "sections": sections,
        "locales": {
            "en": {
                "title": title,
                "aliases": aliases,
                "blocks": blocks_en,
            },
            "ru": {
                "title": opt_text(old_ru.get("title")) or "" if same_title else "",
                "aliases": as_texts(old_ru.get("aliases")) if same_aliases else [],
                "blocks": blocks_ru,
            },
        },
        "media": media_rows,
        "review": {
            "status": "draft",
            "reviewer": None,
            "notes": "Source changed; translation requires review",
        }
        if source_changed
        else object_at(prior, "review") or {"status": "draft", "reviewer": None},
    }
    if old_en.get("title") and not same_title:
        keep_stale("/locales/ru/title", opt_text(old_en.get("title")), opt_text(old_ru.get("title")))
    if stale:
        record["stale_translations"] = stale
    return record
