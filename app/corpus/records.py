"""Decode the required structure of canonical JSON records without rewriting extensions."""

import json
from pathlib import Path
from typing import Any, Required, TypedDict, cast

from app.infra.json_types import object_list, object_mapping


class ReviewInfo(TypedDict, total=False):
    """Editorial state attached to a canonical record or media item."""

    status: Required[str]
    reviewer: str | None


class RecordSection(TypedDict, total=False):
    """One source section and the links or media attributed to it."""

    id: Required[str]
    type: Required[str]
    heading: str
    heading_ru: str
    body: str
    body_ru: str
    media_ids: list[str]
    links: list[dict[str, str]]


class LocalizedBlock(TypedDict, total=False):
    """Localized heading and text for a stable section ID."""

    heading: str
    body: str


class LocalizedContent(TypedDict, total=False):
    """One language's title, aliases and section translations."""

    title: Required[str]
    aliases: list[str]
    blocks: dict[str, LocalizedBlock]


class IllustrationView(TypedDict, total=False):
    """Illustration fields embedded in the catalogue view."""

    term_number: int
    url: Required[str]
    width: int | None
    height: int | None
    alt_ru: str
    alt_en: str
    caption_ru: str
    kind: str
    status: str | None
    generator: str
    source_type: str
    file_page: str | None
    article_url: str | None
    author: str | None
    license: str | None
    license_url: str | None
    modified: str | None


class AuthoredMedia(TypedDict):
    """A canonical media item as authored and translated for one record."""

    id: str
    kind: str
    review: ReviewInfo


class Record(TypedDict, total=False):
    """A canonical term or article record stored in the catalogue."""

    id: Required[str]
    kind: str
    source: dict[str, object]
    metadata: dict[str, object]
    sections: Required[list[RecordSection]]
    locales: Required[dict[str, LocalizedContent]]
    media: list[dict[str, Any]]
    review: Required[ReviewInfo]
    illustration: IllustrationView


def decode_record(value: object) -> Record:
    """Validate the common fields required by readers, preserving all authored fields."""
    record = object_mapping(value)
    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id.startswith(("term:", "article:")):
        raise ValueError(f"Invalid record ID: {record_id!r}")
    locales = object_mapping(record.get("locales"))
    for locale in ("en", "ru"):
        language = object_mapping(locales.get(locale))
        if not isinstance(language.get("title"), str):
            raise ValueError(f"{record_id}: invalid {locale} title")
    if not isinstance(object_mapping(record.get("review")).get("status"), str):
        raise ValueError(f"{record_id}: invalid review status")
    for entry in object_list(record.get("sections")):
        section = object_mapping(entry)
        if not isinstance(section.get("id"), str) or not isinstance(section.get("type"), str):
            raise ValueError(f"{record_id}: invalid section ID or type")
    return cast(Record, record)


def read_record(path: Path) -> Record:
    """Read and decode one canonical term or article file."""
    value: object = json.loads(path.read_text(encoding="utf-8"))
    return decode_record(value)
