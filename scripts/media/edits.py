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

from app.catalog.media import local_file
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
    root = DATA.resolve()
    if path.is_relative_to(root):
        return (Path("data") / path.relative_to(root)).as_posix()
    return path.as_posix()


def _original_for(stem: str, items: list[dict[str, Any]]) -> tuple[Path, str]:
    directory = DATA / "media" / "original"
    recorded = {item["original_path"] for item in items if item.get("original_path")}
    if recorded:
        paths = {local_file(DATA, name) for name in recorded}
        if None in paths:
            raise FileNotFoundError(f"Missing canonical original for {stem}: {sorted(recorded)}")
        if len(paths) != 1:
            raise ValueError(f"Conflicting canonical originals for {stem}: {sorted(recorded)}")
        original = next(path for path in paths if path is not None)
    else:
        candidates = list(directory.glob(stem + ".*"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"Expected one original for {stem}: {candidates}")
        original = candidates[0].resolve()
    if not original.is_relative_to(directory.resolve()):
        raise ValueError(f"Original for {stem} is outside {directory}")
    sha256 = checksum(original)
    if any(item.get("sha256") not in (None, sha256) for item in items):
        raise ValueError(f"Canonical original checksum mismatch for {stem}")
    return original, sha256


def localized_entries(
    previous: dict[str, dict[str, Any]], records: dict[Path, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Describe every localized file and the records that refer to its media ID."""
    media_by_id: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for record in records.values():
        for item in record.get("media", []):
            media_by_id[item["id"]].append((record["id"], item))

    entries: dict[str, dict[str, Any]] = {}
    unregistered: list[str] = []
    for ru_path in sorted((DATA / "media" / "ru").glob("*")):
        if ru_path.name.startswith(".") or not ru_path.is_file():
            continue
        matches = media_by_id.get(ru_path.stem.replace("_", ":", 1))
        if not matches:
            unregistered.append(ru_path.stem)
            continue
        media_id = matches[0][1]["id"]
        original, original_digest = _original_for(ru_path.stem, [item for _, item in matches])
        original_path = recorded_path(original)
        ru_digest = checksum(ru_path)
        saved = previous.get(media_id, {})
        previous_digest = saved.get("original_sha256")
        same_original = (
            previous_digest == original_digest
            if previous_digest
            else local_file(DATA, saved.get("original_path")) == original
        )
        if saved and not same_original and saved.get("ru_sha256") == ru_digest:
            # Keep the older localization in the journal until its new version arrives.
            continue
        entries[media_id] = {
            "media_id": media_id,
            "record_ids": sorted({record_id for record_id, _ in matches}),
            "source_url": matches[-1][1]["source_url"],
            "original_path": original_path,
            "original_sha256": original_digest,
            "ru_path": recorded_path(ru_path),
            "ru_sha256": ru_digest,
            "source_labels": saved["source_labels"]
            if same_original and "source_labels" in saved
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
    """Read canonical terms and articles that may share a localized media item."""
    records: dict[Path, dict[str, Any]] = {}
    for folder in ("terms", "articles"):
        for path in sorted((DATA / "processed" / folder).glob("*.json")):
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
        records = read_records()
        entries = localized_entries(previous, records)
        items = journal_items(previous, entries)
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
