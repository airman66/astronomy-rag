"""Canonical inputs, review checkpoints, and report paths."""

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from app.infra.config import ROOT, data_directory
from app.infra.files import existing_path
from app.infra.files import write_json as write_json_atomic
from app.infra.json_types import object_mapping
from app.pipeline.translation_fields import fields
from scripts.translation_review.settings import AuditSettings

# Historical entry points keep their original defaults.
DATA = data_directory(ROOT / "data")
TERMS = DATA / "processed/terms"

REVIEW_PROMPT_VERSION = "audit-review-2026-11-14.1"
# Preserve the Codex review version used when DeepSeek ran out of credit.
CODEX_REVIEW_VERSION = "audit-review-codex-2026-11-14.1"
REVIEW_VERSIONS = {REVIEW_PROMPT_VERSION, CODEX_REVIEW_VERSION}
VERIFY_PROMPT_VERSION = "audit-verify-2026-12-09.1"
LEGACY_VERIFY_PROMPT_VERSION = "audit-verify-2026-11-14.1"
# Preserve the Codex verification version used when DeepSeek was unavailable.
CODEX_VERIFY_VERSION = "audit-verify-codex-2026-11-14.1"
VERIFY_VERSIONS = {VERIFY_PROMPT_VERSION, LEGACY_VERIFY_PROMPT_VERSION, CODEX_VERIFY_VERSION}
ISSUE_TYPES = {
    "calque",
    "grammar",
    "terminology",
    "meaning",
    "omission",
    "addition",
    "number",
    "unit",
    "formula",
    "untranslated",
    "link",
    "consistency",
    "punctuation",
    "other",
}
VERDICTS = {"ok", "fix", "source_error", "uncertain"}
NL = "\n"


def legacy_translation_path(data: Path, filename: str) -> Path:
    """Return the legacy translation path for the current common operation."""
    return data / "eval" / "translation_legacy" / filename


def legacy_translation_input(data: Path, filename: str) -> Path:
    """Return the legacy translation input for the current common operation."""
    return existing_path(legacy_translation_path(data, filename), data / "eval" / filename)


def now() -> str:
    """Return the current UTC timestamp for an audit record."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(source: str, translated: str) -> str:
    """Hash the English source and current translation as a review unit ID."""
    return hashlib.sha256((source + "\0" + translated).encode()).hexdigest()


def load_terms(settings: AuditSettings) -> dict[str, dict[str, Any]]:
    """Load the terms."""
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(settings.terms.glob("*.json"), key=lambda p: int(p.stem)):
        record: dict[str, Any] = object_mapping(json.loads(path.read_text(encoding="utf-8")))
        records[record["id"]] = record
    return records


def load_records(settings: AuditSettings) -> dict[str, dict[str, Any]]:
    """Load the records."""
    if not settings.review_corpus:
        return load_terms(settings)
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(settings.articles.glob("oae-*.json")):
        record: dict[str, Any] = object_mapping(json.loads(path.read_text(encoding="utf-8")))
        records[record["id"]] = record
    return records


def manual_definition_edits(
    records: dict[str, dict[str, Any]],
    settings: AuditSettings,
) -> Iterator[tuple[str, str, str, dict[str, Any]]]:
    """Return the manual definition edits for the current common operation."""
    ledger_path = settings.journal("manual_terms.json")
    if not ledger_path.exists():
        return
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))["records"]
    for record_id, evidence in ledger.items():
        definition = evidence.get("definition", {})
        record = records.get(record_id)
        if not record or "previous_ru" not in definition:
            continue
        for field in fields(record):
            if (
                field["kind"] == "definition"
                and hashlib.sha256(field["en"].encode()).hexdigest() == definition["en_sha256"]
                and hashlib.sha256(field["ru"].encode()).hexdigest() == definition["ru_sha256"]
            ):
                yield record_id, field["ru_path"], field["ru"], definition


def manual_media_edits(
    records: dict[str, dict[str, Any]],
    settings: AuditSettings,
) -> Iterator[tuple[str, str, str]]:
    """Return the manual media edits for the current common operation."""
    ledger_path = settings.review_ledger("manual_media.json")
    if not ledger_path.exists():
        return
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))["records"]
    for record_id, evidence in ledger.items():
        record = records.get(record_id)
        if record is None:
            continue
        for index, media in enumerate(record.get("media", [])):
            audited = evidence.get(media["id"], {}).get("fields", {})
            for field, hashes in audited.items():
                en = media.get(f"{field}_en", "")
                ru = media.get(f"{field}_ru", "")
                if (
                    hashlib.sha256(en.encode()).hexdigest() == hashes["en_sha256"]
                    and hashlib.sha256(ru.encode()).hexdigest() == hashes["ru_sha256"]
                ):
                    yield record_id, f"/media/{index}/{field}_ru", ru


def manual_page_edits(
    records: dict[str, dict[str, Any]],
    settings: AuditSettings,
) -> Iterator[tuple[str, str, str]]:
    """Match the reviewed pair in each section and its mirrored locale block."""
    ledger_path = settings.review_ledger("manual_pages.json")
    if not ledger_path.exists():
        return
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    for record_id, review in payload.get("titles", {}).items():
        record = records.get(record_id)
        if record is not None:
            title_en = record["locales"]["en"]["title"]
            title_ru = record["locales"]["ru"]["title"]
            if (
                title_en.strip()
                and title_ru.strip()
                and hashlib.sha256(title_en.encode()).hexdigest() == review["en_sha256"]
                and hashlib.sha256(title_ru.encode()).hexdigest() == review["ru_sha256"]
            ):
                yield record_id, "/locales/ru/title", title_ru
    ledger = payload["records"]
    for record_id, evidence in ledger.items():
        record = records.get(record_id)
        if record is None:
            continue
        blocks_en = record["locales"]["en"].get("blocks", {})
        blocks_ru = record["locales"]["ru"].get("blocks", {})
        for index, section in enumerate(record["sections"]):
            section_id = section["id"]
            review = evidence.get(section_id, {})
            body_en = section.get("body") or ""
            body_ru = section.get("body_ru") or ""
            if (
                body_en.strip()
                and body_ru.strip()
                and hashlib.sha256(body_en.encode()).hexdigest() == review.get("en_sha256")
                and hashlib.sha256(body_ru.encode()).hexdigest() == review.get("ru_sha256")
            ):
                yield record_id, f"/sections/{index}/body_ru", body_ru
                if (
                    blocks_en.get(section_id, {}).get("body") == body_en
                    and blocks_ru.get(section_id, {}).get("body") == body_ru
                ):
                    yield record_id, f"/locales/ru/blocks/{section_id}/body", body_ru

            if not review.get("heading_links_en_sha256"):
                continue
            heading_en = section.get("heading") or ""
            heading_ru = section.get("heading_ru") or ""
            links = section.get("links", [])
            headings_and_links = (
                ("en", heading_en, [(link["url"], link.get("text", "")) for link in links]),
                ("ru", heading_ru, [(link["url"], link.get("text_ru", "")) for link in links]),
            )
            if any(
                hashlib.sha256(
                    json.dumps([heading, labels], ensure_ascii=False, separators=(",", ":")).encode()
                ).hexdigest()
                != review.get(f"heading_links_{lang}_sha256")
                for lang, heading, labels in headings_and_links
            ):
                continue
            if heading_en.strip() and heading_ru.strip():
                yield record_id, f"/sections/{index}/heading_ru", heading_ru
                if (
                    blocks_en.get(section_id, {}).get("heading") == heading_en
                    and blocks_ru.get(section_id, {}).get("heading") == heading_ru
                ):
                    yield record_id, f"/locales/ru/blocks/{section_id}/heading", heading_ru
            for link_index, link in enumerate(links):
                if link.get("text", "").strip() and link.get("text_ru", "").strip():
                    yield record_id, f"/sections/{index}/links/{link_index}/text_ru", link["text_ru"]


def record_path(record: dict[str, Any], settings: AuditSettings) -> Path:
    """Return the record path for the current common operation."""
    if (number := record["source"].get("term_number")) is not None:
        return settings.terms / f"{number}.json"
    return settings.articles / f"{record['id'].removeprefix('article:')}.json"


def terms_by_number(records: dict[str, dict[str, Any]], settings: AuditSettings) -> dict[int, dict[str, Any]]:
    """Return the terms by number for the current common operation."""
    terms = load_terms(settings) if settings.review_corpus else records
    return {
        number: record
        for record in terms.values()
        if (number := record["source"].get("term_number")) is not None
    }


def write_json(path: Path, value: Any) -> None:
    """Write the JSON."""
    write_json_atomic(path, value, indent=1)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete checkpoint rows and tolerate a torn last append."""
    try:
        with path.open("rb") as source:
            fcntl.flock(source, fcntl.LOCK_SH)
            lines = source.readlines()
    except FileNotFoundError:
        return []
    rows: list[dict[str, Any]] = []
    for line in lines:
        if line.strip():
            try:
                rows.append(object_mapping(json.loads(line)))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue  # also tolerate earlier damaged lines from legacy writers
    return rows


def _repair_tail(target: BinaryIO) -> None:
    end = target.seek(0, os.SEEK_END)
    if not end:
        return
    target.seek(end - 1)
    if target.read(1) == b"\n":
        return
    position = end
    while position:
        start = max(0, position - 8192)
        target.seek(start)
        newline = target.read(position - start).rfind(b"\n")
        if newline >= 0:
            position = start + newline + 1
            break
        position = start
    target.seek(position)
    try:
        object_mapping(json.loads(target.read()))
    except (ValueError, UnicodeDecodeError):
        target.truncate(position)
    else:
        target.write(b"\n")


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Recover the last row, then append and sync the batch under a process lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as target:
        fcntl.flock(target, fcntl.LOCK_EX)
        _repair_tail(target)
        for row in rows:
            target.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        target.flush()
        os.fsync(target.fileno())


def latest(rows: list[dict[str, Any]], version: str | set[str]) -> dict[str, dict[str, Any]]:
    """Select the latest checkpoint for each unit among the requested versions."""
    versions = {version} if isinstance(version, str) else version
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("prompt_version") in versions:
            result[row["unit"]] = row
    return result
