"""Refresh the cover manifest and verify cover files and attribution.

python -m scripts.illustrations manifest          # refresh from canonical records
python -m scripts.illustrations verify --complete # check that every term has a cover
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import stat
import struct
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from app.catalog.media import cover_file, previous_covers
from app.infra.config import ROOT, data_directory
from app.infra.files import checksum, existing_path
from app.infra.files import write_json as write_json_atomic

DATA = data_directory(ROOT / "data")
TERMS = DATA / "processed" / "terms"
DIRECTORY = DATA / "illustrations"
MANIFEST = DIRECTORY / "manifest.json"
SELECTION = DIRECTORY / "selection"
REPORTS = DIRECTORY / "reports"
FILES = DATA / "media" / "illustrations"
STAGING_DIRECTORY = ".staged-covers"
SCHEMA_VERSION = 1


def selection_input(filename: str) -> Path:
    """Return the selection input for the current manifest operation."""
    return existing_path(SELECTION / filename, DIRECTORY / filename)


def now() -> str:
    """Return the current UTC timestamp for an audit record."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    """Write the JSON."""
    write_json_atomic(path, value, indent=1)


class Manifest(TypedDict):
    """The illustration manifest: schema version, timestamp and per-term items."""

    schema_version: int
    updated_at: NotRequired[str]
    items: list[dict[str, Any]]


def empty_manifest() -> Manifest:
    """Return an in-memory manifest with no items."""
    return {"schema_version": SCHEMA_VERSION, "updated_at": "", "items": []}


def load_manifest(*, allow_missing: bool = False) -> Manifest:
    """Load the manifest, or an empty one when ``allow_missing`` permits absence."""
    if allow_missing and not MANIFEST.exists():
        return empty_manifest()
    manifest: Manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return manifest


@contextmanager
def manifest_lock(path: Path) -> Generator[None]:
    """Serialize writers to the given cover manifest."""
    lock_path = path.with_name(f".{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def image_size(path: Path) -> tuple[str, int, int]:
    """Format and dimensions from the file header (PNG, JPEG, WebP) without extra libraries."""
    with path.open("rb") as source:
        data = source.read(65536)
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", data[16:24])
        return "png", width, height
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                height, width = struct.unpack(">HH", data[i + 5 : i + 9])
                return "jpeg", width, height
            length = struct.unpack(">H", data[i + 2 : i + 4])[0]
            i += 2 + length
        raise ValueError("JPEG without frame header")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X":
            width = 1 + int.from_bytes(data[24:27], "little")
            height = 1 + int.from_bytes(data[27:30], "little")
            return "webp", width, height
        if chunk == b"VP8 ":
            width, height = struct.unpack("<HH", data[26:30])
            return "webp", width & 0x3FFF, height & 0x3FFF
        if chunk == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return "webp", (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    raise ValueError("unsupported image format")


def verify_cover(root: Path, cover: dict[str, Any], *, active: bool) -> Path:
    """Check the file, digest and dimensions of a recorded cover version."""
    path = cover_file(root, cover.get("path"))
    if path is None:
        raise ValueError(f"file missing {cover.get('path')}")
    check_cover(path, cover, active=active)
    return path


def check_cover(path: Path, cover: dict[str, Any], *, active: bool) -> None:
    """Validate a resolved cover, including one still awaiting publication."""
    if checksum(path) != cover.get("sha256"):
        raise ValueError(f"checksum mismatch for {cover['path']}")
    width, height = cover.get("width"), cover.get("height")
    if active or (width is not None and height is not None):
        try:
            _, actual_width, actual_height = image_size(path)
        except struct.error as exc:
            raise ValueError(f"invalid image header for {cover['path']}") from exc
        if (actual_width, actual_height) != (width, height):
            raise ValueError(f"size differs from manifest for {cover['path']}")


def has_staged_link(path: Path, *, identity: os.stat_result | None = None) -> bool:
    """Recognize a file installed by an interrupted manifest write."""
    staged = path.parent / STAGING_DIRECTORY / path.name
    try:
        published = path.stat() if identity is None else identity
        return os.path.samestat(published, staged.stat())
    except FileNotFoundError:
        return False


def build_manifest() -> Manifest:
    """Merge canonical records with prior manifest entries under the publication lock."""
    with manifest_lock(MANIFEST):
        return _build_manifest()


def _build_manifest() -> Manifest:
    manifest = load_manifest(allow_missing=True)
    existing: dict[int, dict[str, Any]] = {int(item["term_number"]): item for item in manifest["items"]}
    items: list[dict[str, Any]] = []
    for path in sorted(TERMS.glob("*.json"), key=lambda p: int(p.stem)):
        record = json.loads(path.read_text(encoding="utf-8"))
        number = int(record["source"]["term_number"])
        base = {
            "term_id": record["id"],
            "term_number": number,
            "title_en": record["locales"]["en"]["title"],
            "title_ru": record["locales"]["ru"]["title"],
            "categories": record["metadata"].get("categories", []),
        }
        item = existing.get(number, {})
        merged = {
            "kind": "conceptual",
            "alt_ru": "",
            "alt_en": "",
            "caption_ru": "",
            "status": "pending",
            "path": None,
            "width": None,
            "height": None,
            "bytes": None,
            "sha256": None,
            "generator": "",
            "source_type": None,
            "source": None,
            "generated_at": None,
            "last_error": None,
            "review": {"status": "unreviewed", "reviewer": None, "notes": None},
            **item,
            **base,
        }
        items.append(merged)
    manifest = empty_manifest()
    manifest["updated_at"] = now()
    manifest["items"] = items
    write_json(MANIFEST, manifest)
    print(f"manifest: {len(items)} terms", flush=True)
    return manifest


def verify(complete: bool = False) -> int:
    """Verify one snapshot, retrying if a publication changed its file inventory."""
    while True:
        manifest = load_manifest(allow_missing=True)
        summary, problems, orphans = _verify(manifest, complete)
        if not orphans or load_manifest(allow_missing=True) == manifest:
            break
    print(json.dumps({**summary, "problems": len(problems)}, ensure_ascii=False), flush=True)
    for problem in problems[:40]:
        print(" -", problem)
    return 1 if problems else 0


def _verify(manifest: Manifest, complete: bool) -> tuple[dict[str, Any], list[str], list[str]]:
    records = {int(p.stem) for p in TERMS.glob("*.json")}
    problems: list[str] = []
    if complete and not records:
        problems.append("no canonical terms found")
    numbers = [int(item["term_number"]) for item in manifest["items"]]
    if sorted(numbers) != sorted(records):
        missing = sorted(records - set(numbers))
        extra = sorted(set(numbers) - records)
        problems.append(f"manifest/record mismatch: missing {missing[:10]}, unknown {extra[:10]}")
    if len(numbers) != len(set(numbers)):
        problems.append("duplicate term numbers in manifest")
    counts: dict[str, int] = {}
    referenced: set[Path] = set()
    for item in manifest["items"]:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
        number = item["term_number"]
        try:
            for previous in previous_covers(item):
                referenced.add(verify_cover(DATA, previous, active=False))
        except ValueError as exc:
            problems.append(f"term {number}: previous cover: {exc}")
        if item["status"] in ("generated", "approved"):
            try:
                referenced.add(verify_cover(DATA, item, active=True))
            except ValueError as exc:
                problems.append(f"term {number}: {exc}")
            if not item.get("alt_ru"):
                problems.append(f"term {item['term_number']}: missing alt_ru")
            if item.get("source_type") in ("wikimedia", "astro4edu", "related"):
                source: dict[str, Any] = item.get("source") or {}
                license_name = str(source.get("license", "")).casefold()
                public_domain = (
                    "public domain" in license_name or license_name.startswith("pd-") or license_name == "pd"
                )
                if not all(source.get(field) for field in ("file_page", "license")) or (
                    not public_domain and not source.get("license_url")
                ):
                    problems.append(f"term {item['term_number']}: missing source attribution")
        elif complete:
            problems.append(f"term {item['term_number']}: no cover")
    orphans = _orphaned_covers(referenced)
    if orphans:
        problems.append(f"files without manifest entry: {orphans[:10]}")
    return {"terms": len(numbers), "records": len(records), "statuses": counts}, problems, orphans


def _orphaned_covers(referenced: set[Path]) -> list[str]:
    result: list[str] = []
    for path in FILES.glob("*"):
        if path.resolve() in referenced:
            continue
        try:
            identity = path.stat()
        except FileNotFoundError:
            continue
        # Compare the inode we observed even if recovery has since unlinked the path.
        if stat.S_ISREG(identity.st_mode) and not has_staged_link(path, identity=identity):
            result.append(path.name)
    return result


def main() -> int:
    """Parse options and run the manifest command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["manifest", "verify"])
    parser.add_argument("--complete", action="store_true", help="require a ready cover for every term")
    args = parser.parse_args()
    if args.command == "verify":
        return verify(args.complete)
    build_manifest()
    return 0
