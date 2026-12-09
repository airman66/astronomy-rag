"""Enumerate source/translation fields and edit their stable JSON paths.

This module owns the path keys of translations. Three explicit operations are
kept apart, because they differ in what they may create:

* :func:`fields` and :func:`string_slots` describe existing fields.
* :func:`get_path` and :func:`set_path` read or replace an existing path; a
  missing element or a non-index segment for a list raises ``ValueError`` and
  nothing is created.
* :func:`ensure_translation_fields` and :func:`ensure_field` create the
  missing target containers (empty string, empty list or empty block) that a
  translation write needs.
* :func:`apply_translation` writes one translation; :func:`set_editorial_path`
  replaces an existing editorial value and refuses to create anything.

``app.pipeline.translate`` validates a copy of a record before writing it, so a
failed validation never touches the bytes on disk.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator
from typing import Any, cast

TERM_LINK = re.compile(r"/resources/glossary/term/(\d+)/?$")


def _parts(path: str) -> list[str]:
    parts = [part for part in path.strip("/").split("/") if part]
    if not parts:
        raise ValueError("empty path")
    return parts


def _child(container: Any, segment: str, path: str) -> Any:
    if isinstance(container, list):
        items = cast(list[Any], container)
        if not segment.isdigit():
            raise ValueError(f"path {path!r} has a non-index segment for a list")
        index = int(segment)
        if not 0 <= index < len(items):
            raise ValueError(f"path {path!r} has an index {index} outside the list")
        return items[index]
    if isinstance(container, dict):
        mapping = cast(dict[str, Any], container)
        if segment not in mapping:
            raise ValueError(f"path {path!r} is missing segment {segment!r}")
        return mapping[segment]
    raise ValueError(f"path {path!r} goes through a scalar value")


def get_path(obj: Any, path: str) -> Any:
    """Read an existing path; never creates or invents structure."""
    current = obj
    for segment in _parts(path):
        current = _child(current, segment, path)
    return current


def set_path(obj: Any, path: str, value: Any) -> None:
    """Replace an existing path; missing elements raise ``ValueError``."""
    parts = _parts(path)
    parent: Any = obj
    for segment in parts[:-1]:
        parent = _child(parent, segment, path)
    last = parts[-1]
    if isinstance(parent, list):
        items = cast(list[Any], parent)
        if not last.isdigit() or not 0 <= int(last) < len(items):
            raise ValueError(f"path {path!r} has an index outside the list")
        items[int(last)] = value
    elif isinstance(parent, dict):
        mapping = cast(dict[str, Any], parent)
        if last not in mapping:
            raise ValueError(f"path {path!r} is missing")
        mapping[last] = value
    else:
        raise ValueError(f"path {path!r} goes through a scalar value")


def apply_translation(record: dict[str, Any], path: str, value: str) -> None:
    """Write one translated value into an existing field."""
    set_path(record, path, value)


def set_editorial_path(record: dict[str, Any], path: str, value: str) -> None:
    """Replace a value an editor changed, on an existing path or its copy.

    The operation exists so editorial edits are visibly distinct from
    translation writes and from creating missing fields.
    """
    set_path(record, path, value)


def _existing(parent: Any, segment: str) -> Any:
    if isinstance(parent, list):
        items = cast(list[Any], parent)
        if not segment.isdigit():
            raise ValueError(f"non-index segment {segment!r} for a list")
        index = int(segment)
        if not 0 <= index < len(items):
            raise ValueError(f"index {index} outside the list")
        return items[index]
    if isinstance(parent, dict):
        mapping = cast(dict[str, Any], parent)
        if segment not in mapping:
            raise ValueError(f"missing segment {segment!r}")
        return mapping[segment]
    raise ValueError(f"path goes through a scalar at {segment!r}")


def _container(segment: str, next_segment: str | None) -> type:
    if next_segment is not None and next_segment.isdigit():
        return list
    return dict


def ensure_field(record: dict[str, Any], path: str) -> str:
    """Create the missing containers of ``path`` and return its writable slot.

    Intermediate segments are created as lists when the next segment is an
    index and as objects otherwise; the final segment becomes an empty string.
    An existing path is left untouched apart from padding a shorter list.
    """
    parts = _parts(path)
    current: Any = record
    for index, segment in enumerate(parts[:-1]):
        next_segment = parts[index + 1]
        try:
            current = _existing(current, segment)
        except ValueError:
            kind = _container(segment, next_segment)
            if isinstance(current, list):
                if not segment.isdigit():
                    raise
                target: list[Any] | dict[str, Any] = cast(list[Any], current)
            elif isinstance(current, dict):
                target = cast(dict[str, Any], current)
            else:
                raise ValueError(f"path goes through a scalar at {segment!r}") from None
            created = kind()
            if isinstance(target, list):
                index = int(segment)
                items = target
                while len(items) <= index:
                    items.append(None)
                if items[index] is not None:
                    raise ValueError(f"segment {segment!r} holds another type") from None
                items[index] = created
            else:
                target[segment] = created
            current = created
    last = parts[-1]
    if isinstance(current, list):
        items = cast(list[Any], current)
        if not last.isdigit():
            raise ValueError(f"non-index segment {last!r} for a list")
        index = int(last)
        while len(items) <= index:
            items.append("")
        return last
    if isinstance(current, dict):
        mapping = cast(dict[str, Any], current)
        if last not in mapping:
            mapping[last] = ""
        return last
    raise ValueError("translation path goes through a scalar value")


def ensure_translation_fields(record: dict[str, Any]) -> None:
    """Create the RU aliases, RU categories and RU blocks a record needs.

    Existing values are kept; only missing containers and empty padding are
    added, so a translation write never invents a translation.
    """
    locales: dict[str, Any] = record.setdefault("locales", {})
    en: dict[str, Any] = locales.setdefault("en", {})
    ru: dict[str, Any] = locales.setdefault("ru", {})
    source_aliases: object = en.get("aliases", [])
    if isinstance(source_aliases, list) and source_aliases:
        aliases = cast(list[object], source_aliases)
        target_aliases: object = ru.setdefault("aliases", [])
        if not isinstance(target_aliases, list):
            raise ValueError("ru aliases must be a list")
        ru_aliases = cast(list[Any], target_aliases)
        while len(ru_aliases) < len(aliases):
            ru_aliases.append("")
    metadata: dict[str, Any] = record.setdefault("metadata", {})
    source_categories: object = metadata.get("categories", [])
    if isinstance(source_categories, list) and source_categories:
        categories = cast(list[object], source_categories)
        target_categories: object = metadata.setdefault("categories_ru", [])
        if not isinstance(target_categories, list):
            raise ValueError("categories_ru must be a list")
        ru_categories = cast(list[Any], target_categories)
        while len(ru_categories) < len(categories):
            ru_categories.append("")
    en_blocks: object = en.get("blocks", {})
    if isinstance(en_blocks, dict):
        blocks = cast(dict[str, Any], en_blocks)
        raw_ru_blocks: object = ru.setdefault("blocks", {})
        if not isinstance(raw_ru_blocks, dict):
            raise ValueError("ru blocks must be an object")
        ru_blocks = cast(dict[str, Any], raw_ru_blocks)
        for block_id, block in blocks.items():
            if not isinstance(block, dict):
                continue
            target: dict[str, Any] = ru_blocks.setdefault(block_id, {})
            for field_name, value in cast(dict[str, Any], block).items():
                if isinstance(value, str) and field_name not in target:
                    target[field_name] = ""


def validate_copy(record: dict[str, Any], validate: Any) -> dict[str, Any]:
    """Validate a deep copy of ``record``; the caller may write only on success."""
    candidate = copy.deepcopy(record)
    validate(candidate)
    return candidate



def fields(record: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Every non-empty translatable EN field with the path of its Russian counterpart."""
    locales = record.get("locales", {})
    en, ru = locales.get("en", {}), locales.get("ru", {})
    metadata = record.get("metadata", {})
    sections = record.get("sections", [])

    def item(kind: str, en_path: str, ru_path: str, source: Any, target: Any, **extra: Any):
        if isinstance(source, str) and source.strip():
            return {
                "kind": kind,
                "en_path": en_path,
                "ru_path": ru_path,
                "en": source,
                "ru": target if isinstance(target, str) else "",
                **extra,
            }
        return None

    candidates = [item("title", "/locales/en/title", "/locales/ru/title", en.get("title"), ru.get("title"))]
    ru_aliases = ru.get("aliases", [])
    for index, alias in enumerate(en.get("aliases", [])):
        candidates.append(
            item(
                "alias",
                f"/locales/en/aliases/{index}",
                f"/locales/ru/aliases/{index}",
                alias,
                ru_aliases[index] if index < len(ru_aliases) else "",
            )
        )
    categories_ru = metadata.get("categories_ru", [])
    for index, category in enumerate(metadata.get("categories", [])):
        candidates.append(
            item(
                "category",
                f"/metadata/categories/{index}",
                f"/metadata/categories_ru/{index}",
                category,
                categories_ru[index] if index < len(categories_ru) else "",
            )
        )
    section_types = {section["id"]: section["type"] for section in sections}
    for block_id, block in en.get("blocks", {}).items():
        target = ru.get("blocks", {}).get(block_id, {})
        for field in ("heading", "body"):
            kind = (
                "heading"
                if field == "heading"
                else ("definition" if section_types.get(block_id) == "definition" else "section_body")
            )
            candidates.append(
                item(
                    kind,
                    f"/locales/en/blocks/{block_id}/{field}",
                    f"/locales/ru/blocks/{block_id}/{field}",
                    block.get(field),
                    target.get(field),
                )
            )
    for index, section in enumerate(sections):
        for field in ("heading", "body"):
            kind = (
                "heading"
                if field == "heading"
                else ("definition" if section["type"] == "definition" else "section_body")
            )
            candidates.append(
                item(
                    kind,
                    f"/sections/{index}/{field}",
                    f"/sections/{index}/{field}_ru",
                    section.get(field),
                    section.get(f"{field}_ru"),
                )
            )
        for link_index, link in enumerate(section.get("links", [])):
            match = TERM_LINK.search(link.get("url", ""))
            candidates.append(
                item(
                    "link",
                    f"/sections/{index}/links/{link_index}/text",
                    f"/sections/{index}/links/{link_index}/text_ru",
                    link.get("text"),
                    link.get("text_ru"),
                    target_term=int(match.group(1)) if match else None,
                )
            )
    for index, media in enumerate(record.get("media", [])):
        for field in ("title", "short_caption", "caption", "alt"):
            candidates.append(
                item(
                    f"media_{field}",
                    f"/media/{index}/{field}_en",
                    f"/media/{index}/{field}_ru",
                    media.get(f"{field}_en"),
                    media.get(f"{field}_ru"),
                    media_id=media["id"],
                    media_reviewed=media.get("review", {}).get("status") == "reviewed",
                )
            )
    yield from (candidate for candidate in candidates if candidate)
