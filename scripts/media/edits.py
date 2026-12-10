"""Register localized diagrams without overwriting their source images.

The localization journal is written before the canonical links are switched, so
an interrupted run keeps both the old link and the new journal entry. The next
run compares the actual value with either side and completes the same operation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.infra.config import ROOT, data_directory
from app.infra.files import checksum
from app.pipeline.transactions import Replacement, canonical_commit
from scripts.media.ocr import labels

DATA = data_directory(ROOT / "data").resolve()
JOURNAL = DATA / "image_edits.json"


def recorded_path(path: Path) -> str:
    """Return the journal path, relative to the data root when the file lives inside it."""
    if path.is_relative_to(DATA):
        return (Path("data") / path.relative_to(DATA)).as_posix()
    return path.as_posix()


def localized_entries(previous: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Describe every localized file and the records that refer to its media ID."""
    processed = sorted((DATA / "processed" / "terms").glob("*.json"))
    records = {path: json.loads(path.read_text()) for path in processed}
    media_by_id: dict[str, list[tuple[Path, str, dict[str, Any]]]] = defaultdict(list)
    for path, record in records.items():
        for item in record.get("media", []):
            media_by_id[item["id"]].append((path, record["id"], item))

    entries: dict[str, dict[str, Any]] = {}
    unregistered: list[str] = []
    for ru_path in sorted((DATA / "media" / "ru").glob("*")):
        if ru_path.name.startswith(".") or not ru_path.is_file():
            continue
        matches = media_by_id.get(ru_path.stem.replace("_", ":", 1))
        if not matches:
            unregistered.append(ru_path.stem)
            continue
        media_id = matches[0][2]["id"]
        original_matches = list((DATA / "media" / "original").glob(ru_path.stem + ".*"))
        if len(original_matches) != 1:
            raise FileNotFoundError(f"Expected one original for {ru_path.stem}: {original_matches}")
        original = original_matches[0]
        original_path = recorded_path(original)
        ru_digest = checksum(ru_path)
        saved = previous.get(media_id, {})
        entries[media_id] = {
            "media_id": media_id,
            "record_ids": sorted({record_id for _, record_id, _ in matches}),
            "source_url": matches[-1][2]["source_url"],
            "original_path": original_path,
            "ru_path": recorded_path(ru_path),
            "ru_sha256": ru_digest,
            "source_labels": saved["source_labels"]
            if saved.get("original_path") == original_path and "source_labels" in saved
            else labels(original, "eng"),
            "ru_labels": saved["ru_labels"]
            if saved.get("ru_sha256") == ru_digest and "ru_labels" in saved
            else labels(ru_path, "rus+eng"),
        }
    if unregistered:
        raise ValueError(f"Localized files without a referring record: {unregistered[:5]}")
    return entries


def journal_items(
    previous: dict[str, dict[str, Any]], entries: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Merge scanned localizations into the journal, keeping review metadata."""
    items = deepcopy(previous)
    stamp = datetime.now(timezone.utc).isoformat()
    for media_id, entry in entries.items():
        current = items.get(media_id)
        if current is None:
            items[media_id] = {
                **entry,
                "status": "edited",
                "edited_at": stamp,
                "reviewer_notes": (
                    "ChatGPT image editing; OCR inventory is provisional. "
                    "Verify every label and scientific geometry before publication."
                ),
            }
            continue
        changed = any(current.get(field) != entry[field] for field in ("ru_path", "ru_sha256", "record_ids"))
        current.update(entry)
        if changed:
            current["edited_at"] = stamp
    return items


def load_journal(path: Path) -> dict[str, Any] | None:
    """Read the localization journal, or ``None`` when it does not exist yet."""
    if not path.is_file():
        return None
    journal: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    journal.setdefault("schema_version", 1)
    journal.setdefault("items", [])
    return journal


def read_records() -> dict[Path, dict[str, Any]]:
    """Read every canonical term record that may refer to a localized media item."""
    records: dict[Path, dict[str, Any]] = {}
    for path in sorted((DATA / "processed" / "terms").glob("*.json")):
        records[path] = json.loads(path.read_text(encoding="utf-8"))
    return records


def link_records(
    records: dict[Path, dict[str, Any]],
    entries: dict[str, dict[str, Any]],
) -> dict[Path, dict[str, Any]]:
    """Copy localized paths into a copy of each record that refers to their media ID."""
    updated: dict[Path, dict[str, Any]] = {}
    for media_id, entry in entries.items():
        for path, record in records.items():
            if record["id"] not in entry["record_ids"]:
                continue
            target = updated.setdefault(path, deepcopy(record))
            for item in target.get("media", []):
                if item["id"] == media_id:
                    item["ru_path"] = entry["ru_path"]
                    item["ru_sha256"] = entry["ru_sha256"]
    return updated


def register(journal: dict[str, Any] | None = None, *, operation_id: str | None = None) -> dict[str, Any]:
    """Record the journal first, then switch canonical links under one transaction.

    The journal on disk is read under the lock; ``journal`` optionally supplies
    the expected previous content for callers that already hold a snapshot.
    """
    snapshot = journal
    with canonical_commit(DATA) as transaction:
        on_disk = load_journal(JOURNAL)
        previous = {item["media_id"]: item for item in (on_disk or {}).get("items", [])}
        entries = localized_entries(previous)
        items = journal_items(previous, entries)
        records = read_records()
        updated = link_records(records, entries)
        changed = {path: record for path, record in updated.items() if record != records[path]}
        stamp = operation_id or transaction.operation_id
        replacements: list[Replacement] = []
        for item in items.values():
            if item.get("status") == "edited" and not item.get("operation_id"):
                item["operation_id"] = stamp
        ordered = [items[key] for key in sorted(items)]
        if ordered != (on_disk or {}).get("items", []):
            current = on_disk or {"schema_version": 1, "items": []}
            replacements.append(
                Replacement(
                    JOURNAL,
                    "localization journal",
                    deepcopy(on_disk),
                    {**current, "items": ordered},
                    indent=1,
                )
            )
        replacements.extend(
            Replacement(path, record["id"], records[path], record) for path, record in changed.items()
        )
        transaction.write(replacements)
    if snapshot is not None:
        snapshot.update({**(on_disk or {"schema_version": 1}), "items": ordered})
    return {"journal": len(ordered), "linked": len(changed)}


def main() -> None:
    """Register every localized image and report the journal and link counts."""
    result = register()
    print(f"registered {result['journal']} localized images, linked {result['linked']} records")
