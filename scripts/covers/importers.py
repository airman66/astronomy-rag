"""Import and verify covers from Commons, Astro4Edu and related terms.

A cover is first prepared under an immutable path derived from its digest. Only
after validation is its manifest entry switched to the new version. The previous
file, and every published release that references it, stay untouched.
"""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from app.catalog.media import cover_file, cover_versions, local_file, previous_covers
from app.infra.files import checksum
from scripts.covers.manifest import (
    DATA,
    FILES,
    MANIFEST,
    REPORTS,
    STAGING_DIRECTORY,
    Manifest,
    check_cover,
    has_staged_link,
    image_size,
    load_manifest,
    manifest_lock,
    selection_input,
    verify_cover,
    write_json,
)
from scripts.covers.sources import (
    CACHE,
    download,
    freely_licensed,
    image_metadata,
    normalized,
)
from scripts.media.ocr import ocr_latin

REJECTED_MATCHES = {
    13,
    14,
    24,
    35,
    45,
    47,
    59,
    60,
    68,
    78,
    80,
    81,
    83,
    85,
    96,
    107,
    109,
    139,
    146,
    158,
    198,
    204,
    226,
    228,
    229,
    241,
    247,
    249,
    260,
    302,
    304,
    316,
    320,
    353,
    354,
    355,
    371,
    389,
    396,
    399,
    409,
    438,
    446,
    448,
    456,
    465,
    475,
    484,
    508,
    510,
    522,
    523,
    524,
    528,
}


@dataclass(frozen=True)
class PreparedCover:
    """A validated cover version stored under an immutable digest path."""

    path: Path
    sha256: str
    bytes: int
    width: int
    height: int


def _cover_recorded_path(path: Path) -> str:
    """Return the manifest path for a cover, relative to the data root when possible."""
    if path.is_relative_to(DATA):
        return path.relative_to(DATA).as_posix()
    if path.is_relative_to(DATA.parent):
        return (Path("data") / path.relative_to(DATA.parent)).as_posix()
    return path.as_posix()


def json_object(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk as a plain mapping."""
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return cast(dict[str, Any], value)


def versioned_cover_path(number: int, digest: str) -> Path:
    """Return the immutable per-release path of one cover version."""
    return FILES / f"{number}-{digest}.webp"


def prepare_cover(source: str, number: int) -> PreparedCover:
    """Convert, inspect and store one source image by digest before any manifest change."""
    FILES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FILES) as directory:
        converted = Path(directory) / f"{number}.webp"
        subprocess.run(
            [
                "magick",
                source,
                "-auto-orient",
                "-resize",
                "960x960>",
                "-strip",
                "-quality",
                "84",
                str(converted),
            ],
            check=True,
            capture_output=True,
            timeout=40,
        )
        _, width, height = image_size(converted)
        if min(width, height) < 240 or not 0.35 <= width / height <= 3:
            raise ValueError(f"unsuitable_dimensions:{width}x{height}")
        latin = ocr_latin(converted)
        if latin:
            raise ValueError(f"latin_text:{latin}")
        content = converted.read_bytes()
    return store_candidate(number, content, width, height)


def store_candidate(number: int, content: bytes, width: int, height: int) -> PreparedCover:
    """Keep candidate bytes outside the published file inventory until selection."""
    digest = hashlib.sha256(content).hexdigest()
    with manifest_lock(MANIFEST):
        target = versioned_cover_path(number, digest)
        if not target.exists():
            target = FILES / STAGING_DIRECTORY / target.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                write_once(target, content, digest)
        verify_version(target, digest)
    return PreparedCover(target, digest, len(content), width, height)


def write_once(target: Path, content: bytes, digest: str) -> None:
    """Create an immutable version exactly once, tolerating a parallel writer."""
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.part")
    try:
        with temporary.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
            raise ValueError(f"cover_staging_mismatch:{target.name}")
        try:
            os.link(temporary, target)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def make_cover(source: str, target: Path) -> tuple[int, int]:
    """Convert and validate a cover without publishing it.

    ``target`` keeps the per-term file name; the staged bytes land under the
    immutable digest path next to it.
    """
    prepared = prepare_cover(source, int(target.stem))
    return prepared.width, prepared.height


def cover_metadata(prepared: PreparedCover) -> dict[str, Any]:
    """Return the manifest fields that describe one validated cover version."""
    stamp = datetime.now(timezone.utc).isoformat()
    return {
        "status": "generated",
        "path": _cover_recorded_path(FILES / prepared.path.name),
        "width": prepared.width,
        "height": prepared.height,
        "bytes": prepared.bytes,
        "sha256": prepared.sha256,
        "generated_at": stamp,
        "replaced_at": stamp,
    }


def file_metadata(target: Path, width: int, height: int) -> dict[str, Any]:
    """Return manifest fields for an existing cover file (legacy callers)."""
    return {
        "status": "generated",
        "path": target.relative_to(DATA).as_posix(),
        "width": width,
        "height": height,
        "bytes": target.stat().st_size,
        "sha256": checksum(target),
    }


def publish_manifest(
    manifest: Manifest,
    *,
    items: Iterable[dict[str, Any]],
    report: dict[str, Any] | None = None,
    report_path: Path | None = None,
) -> None:
    """Validate the merged covers before writing the manifest and its report."""
    planned = list(items)
    target = dict(manifest)
    with manifest_lock(MANIFEST):
        current = json_object(MANIFEST) if MANIFEST.is_file() else None
        recover_staging((current or {}).get("items", []))
        target["items"] = merge_manifest_items(planned, current)
        staged_files: dict[Path, Path] = {}
        for item in target["items"]:
            try:
                if item["status"] in ("generated", "approved"):
                    staged_file = validate_candidate(item)
                    if staged_file is not None:
                        staged, destination = staged_file
                        staged_files[staged] = destination
                for previous in previous_covers(item):
                    verify_cover(DATA, previous, active=False)
            except ValueError as exc:
                raise ValueError(f"Unvalidated cover manifest: term {item['term_number']}: {exc}") from exc
        target["updated_at"] = datetime.now(timezone.utc).isoformat()
        for staged, destination in staged_files.items():
            if not destination.exists():
                os.link(staged, destination)
        write_json(MANIFEST, target)
        for staged in staged_files:
            staged.unlink(missing_ok=True)
        if report is not None and report_path is not None:
            write_json(report_path, report)
    manifest["items"] = target["items"]
    manifest["updated_at"] = target["updated_at"]


def recover_staging(items: list[dict[str, Any]]) -> None:
    """Reconcile pending hard links with the last published manifest under its lock."""
    published = {cover_file(DATA, version.get("path")) for item in items for version in cover_versions(item)}
    for staged in (FILES / STAGING_DIRECTORY).glob("*.webp"):
        destination = FILES / staged.name
        if not has_staged_link(destination):
            continue
        if destination.resolve() in published:
            staged.unlink()
        else:
            destination.unlink()


def candidate_location(item: dict[str, Any]) -> tuple[Path, Path] | None:
    """Locate a staged candidate for a canonical digest path."""
    digest = item.get("sha256")
    if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        return None
    destination = versioned_cover_path(int(item["term_number"]), digest)
    if item.get("path") != _cover_recorded_path(destination):
        return None
    staged = FILES / STAGING_DIRECTORY / destination.name
    return (staged, destination) if staged.is_file() else None


def validate_candidate(item: dict[str, Any]) -> tuple[Path, Path] | None:
    """Validate the selected file and return its staging path if still present."""
    candidate = candidate_location(item)
    if candidate is None or candidate[1].exists():
        verify_cover(DATA, item, active=True)
    else:
        check_cover(candidate[0], item, active=True)
    return candidate


def merge_manifest_items(
    planned: list[dict[str, Any]],
    current: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Re-apply planned covers over the manifest as it is under the lock.

    A term that another importer published after ``planned`` was built keeps its
    newer entry, so a stale import cannot roll it back.
    """
    planned_by_number = {int(item["term_number"]): item for item in planned}
    if current is None:
        return [planned_by_number[number] for number in sorted(planned_by_number)]
    merged: list[dict[str, Any]] = []
    for entry in current.get("items", []):
        number = int(entry["term_number"])
        replacement = planned_by_number.get(number)
        if replacement is None:
            merged.append(entry)
            continue
        if replacement["status"] in ("generated", "approved") and (
            entry["status"] not in ("generated", "approved") or is_newer(replacement, entry)
        ):
            updated = {
                **entry,
                **{key: value for key, value in replacement.items() if key not in TERM_FIELDS},
            }
            retain_covers(updated, entry)
            merged.append(updated)
        else:
            merged.append(entry)
    return merged


def retain_covers(updated: dict[str, Any], current: dict[str, Any]) -> None:
    """Carry the previously published cover and its history into a replacement."""
    history = list(previous_covers(current))
    if current["status"] in ("generated", "approved"):
        history.insert(0, {key: value for key, value in current.items() if key != "previous"})
    seen = {updated["path"]}
    retained: list[dict[str, Any]] = []
    for version in history:
        if version["path"] not in seen:
            retained.append(version)
            seen.add(version["path"])
    if retained:
        updated["previous"] = retained
    else:
        updated.pop("previous", None)


STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
TERM_FIELDS = {"term_id", "term_number", "title_en", "title_ru", "categories"}


def is_newer(planned: dict[str, Any], current: dict[str, Any]) -> bool:
    """Return whether a planned entry was prepared after the one already on disk."""
    stamp = str(planned.get("generated_at") or planned.get("replaced_at") or "")
    known = str(current.get("generated_at") or current.get("replaced_at") or "")
    stamp_match, known_match = STAMP.match(stamp), STAMP.match(known)
    if stamp_match is None:
        return False
    if known_match is None:
        return True
    return (stamp_match.group(), stamp) > (known_match.group(), known)


def verify_version(path: Path, digest: str) -> None:
    """Confirm that an immutable version still has the bytes its name promises."""
    if not path.is_file() or checksum(path) != digest:
        raise ValueError(f"cover_version_mismatch:{path.name}")


def publish_cover(prepared: Path, target: Path) -> PreparedCover:
    """Stage an already converted cover for publication."""
    content = prepared.read_bytes()
    _, width, height = image_size(prepared)
    return store_candidate(int(target.stem), content, width, height)


def import_one(item: dict[str, Any], candidate: dict[str, Any], *, curated: bool = False) -> tuple[int, str]:
    """Import the one."""
    number = int(item["term_number"])
    if number in REJECTED_MATCHES and not curated:
        return number, "semantic_mismatch"
    metadata = candidate.get("metadata")
    if not metadata:
        return number, "missing"
    if (
        not curated
        and item.get("source_type") == "wikimedia"
        and item.get("status") in ("generated", "approved")
        and cover_file(DATA, item.get("path")) is not None
    ):
        return number, "existing"
    try:
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            download(metadata["download_url"], raw)
            prepared = prepare_cover(str(raw), number)
        item.update(
            {
                **cover_metadata(prepared),
                "generator": "Wikimedia Commons",
                "source_type": "wikimedia",
                "source": {
                    **metadata,
                    "article_url": candidate.get("article_url"),
                    "imported_at": datetime.now(timezone.utc).isoformat(),
                    "modified": "resized and converted to WebP",
                },
                "alt_ru": item["title_ru"],
                "alt_en": item["title_en"],
                "caption_ru": f"{item['title_ru']}. Источник: Wikimedia Commons.",
                "review": {
                    "status": "unreviewed",
                    "reviewer": None,
                    "notes": "Сверены лицензия, размер и OCR; смысл и вид требуют редакторской проверки.",
                },
                "last_error": None,
            }
        )
        return number, "imported"
    except Exception as exc:
        return number, str(exc)[:160]


def import_all(workers: int) -> None:
    """Import the all."""
    manifest = load_manifest()
    candidates = json.loads(selection_input(CACHE.name).read_text(encoding="utf-8"))["items"]
    pending: list[dict[str, Any]] = [
        item
        for item in manifest["items"]
        if isinstance(candidates.get(str(item["term_number"])), dict)
        and cast(dict[str, Any], candidates[str(item["term_number"])]).get("metadata")
    ]
    results: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(import_one, item, candidates[str(item["term_number"])]) for item in pending]
        for future in as_completed(futures):
            results.append(future.result())
    report: dict[str, Any] = {
        "imported": sum(s in ("imported", "existing") for _, s in results),
        "unresolved": [
            {"term_number": n, "reason": s} for n, s in sorted(results) if s not in ("imported", "existing")
        ],
        "no_match": [
            int(key)
            for key, value in candidates.items()
            if not (isinstance(value, dict) and cast(dict[str, Any], value).get("metadata"))
        ],
    }
    publish_manifest(
        manifest,
        items=manifest["items"],
        report=report,
        report_path=REPORTS / "wikimedia_report.json",
    )
    print(json.dumps(report, ensure_ascii=False))


def import_astro(*, curated: bool = False) -> None:
    """Use already licensed, locally stored source media where Wikimedia has no usable cover."""
    manifest = load_manifest()
    overrides: dict[str, Any] = json_object(selection_input("curated_astro.json")) if curated else {}
    results: list[dict[str, Any]] = []
    for item in manifest["items"]:
        number = int(item["term_number"])
        if curated and str(number) not in overrides:
            continue
        if not curated and item.get("source_type") == "wikimedia":
            continue
        record = json.loads((DATA / "processed" / "terms" / f"{number}.json").read_text())
        selected = None
        term_words = set(normalized(item["title_en"]))

        def relevance(media: dict[str, Any]) -> int:
            description = " ".join(
                str(media.get(field) or "") for field in ("title_en", "short_caption_en", "alt_en")
            )
            words = set(normalized(description))
            score = 5 * len(term_words & words)
            if item["title_en"].casefold() in description.casefold():
                score += 10
            if media.get("ru_path"):
                score += 2
            if str(media.get("original_path") or "").casefold().endswith(".gif"):
                score -= 2
            return score

        media_options = sorted(record.get("media", []), key=relevance, reverse=True)
        if curated:
            media_options = [media for media in media_options if media.get("id") == overrides[str(number)]]
        for media in media_options:
            license_name = str(media.get("license") or "")
            if not freely_licensed(license_name):
                continue
            for field in ("ru_path", "original_path"):
                path = local_file(DATA, media.get(field))
                if path is None or not path.is_relative_to((DATA / "media").resolve()):
                    continue
                try:
                    selected = (media, field, prepare_cover(f"{path}[0]", number))
                    break
                except (subprocess.CalledProcessError, TimeoutError, ValueError):
                    continue
            if selected:
                break
        if not selected:
            results.append({"term_number": number, "reason": "no_suitable_source_media"})
            continue
        media, field, prepared = selected
        item.update(
            {
                **cover_metadata(prepared),
                "generator": "Astro4Edu source media",
                "source_type": "astro4edu",
                "source": {
                    "file_page": media.get("source_url"),
                    "article_url": record["source"].get("url"),
                    "license": media.get("license"),
                    "license_url": media.get("license_url"),
                    "author": media.get("credit"),
                    "media_id": media.get("id"),
                    "imported_at": datetime.now(timezone.utc).isoformat(),
                    "modified": "resized and converted to WebP",
                    "from_locale": field,
                },
                "alt_ru": media.get("alt_ru") or media.get("title_ru") or item["title_ru"],
                "alt_en": media.get("alt_en") or media.get("title_en") or item["title_en"],
                "caption_ru": media.get("short_caption_ru") or media.get("title_ru") or item["title_ru"],
                "review": {
                    "status": "unreviewed",
                    "reviewer": None,
                    "notes": "Лицензия и OCR проверены; выбор изображения требует редакторской проверки.",
                },
                "last_error": None,
            }
        )
    publish_manifest(
        manifest,
        items=manifest["items"],
        report={
            "imported": sum(i.get("source_type") == "astro4edu" for i in manifest["items"]),
            "unresolved": results,
        },
        report_path=REPORTS / ("astro_curated_report.json" if curated else "astro_fallback_report.json"),
    )
    print(
        json.dumps(
            {
                "imported": sum(i.get("source_type") == "astro4edu" for i in manifest["items"]),
                "unresolved": len(results),
            },
            ensure_ascii=False,
        )
    )


def import_related() -> None:
    """Apply explicit, reviewable links to an image of a related glossary concept."""
    mapping = json_object(selection_input("related_fallbacks.json"))
    manifest = load_manifest()
    by_number = {int(item["term_number"]): item for item in manifest["items"]}
    imported: list[int] = []
    skipped: list[int] = []
    for raw_number, raw_donor in mapping.items():
        number = int(raw_number)
        if isinstance(raw_donor, dict):
            donor_spec = cast(dict[str, Any], raw_donor)
            donor_number = int(donor_spec["donor"])
            force = bool(donor_spec.get("force"))
        else:
            donor_number = int(raw_donor)
            force = False
        item, donor = by_number[number], by_number[donor_number]
        if item.get("source_type") in ("wikimedia", "astro4edu") and not force:
            continue
        recorded_source = donor.get("source")
        source = cast(dict[str, Any], recorded_source) if isinstance(recorded_source, dict) else {}
        if not source.get("file_page") or not source.get("license"):
            skipped.append(number)
            continue
        with manifest_lock(MANIFEST):
            candidate = candidate_location(donor)
            donor_path = cover_file(DATA, donor.get("path")) or (candidate[0] if candidate else None)
            if donor_path is None:
                skipped.append(number)
                continue
            _, width, height = image_size(donor_path)
            content = donor_path.read_bytes()
        prepared = store_candidate(number, content, width, height)
        item.update(
            {
                **cover_metadata(prepared),
                "generator": "Licensed related image",
                "source_type": "related",
                "source": {
                    **source,
                    "related_term_number": donor_number,
                    "related_title_ru": donor["title_ru"],
                },
                "alt_ru": donor.get("alt_ru") or donor["title_ru"],
                "alt_en": donor.get("alt_en") or donor["title_en"],
                "caption_ru": f"Связанное изображение: «{donor['title_ru']}».",
                "review": {
                    "status": "unreviewed",
                    "reviewer": None,
                    "notes": "Связанный термин, а не прямое изображение понятия; требуется редакторская проверка.",
                },
                "last_error": None,
            }
        )
        imported.append(number)
    publish_manifest(manifest, items=manifest["items"])
    print(json.dumps({"imported": imported, "skipped": skipped}, ensure_ascii=False))


def import_curated() -> None:
    """Import manually selected Commons files for ambiguous or missing matches."""
    mapping = json_object(selection_input("curated_wikimedia.json"))
    manifest = load_manifest()
    by_number = {int(item["term_number"]): item for item in manifest["items"]}
    results: list[tuple[int, str]] = []
    for raw_number, file_title in mapping.items():
        number = int(raw_number)
        current = by_number[number]
        recorded_source = current.get("source")
        known_source = cast(dict[str, Any], recorded_source) if isinstance(recorded_source, dict) else {}
        if (
            current.get("status") in ("generated", "approved")
            and known_source.get("file_title") == file_title
        ):
            results.append((number, "existing"))
            continue
        metadata = image_metadata(file_title)
        if not metadata:
            results.append((number, "no_free_file_metadata"))
            continue
        results.append(
            import_one(
                by_number[number],
                {"metadata": metadata, "article_url": None},
                curated=True,
            )
        )
    publish_manifest(manifest, items=manifest["items"])
    print(json.dumps({"results": sorted(results)}, ensure_ascii=False))
