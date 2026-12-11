"""Reconcile shared asset versions and record-local media metadata."""

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from app.catalog.media import local_file
from app.corpus.workspace import file_lock
from app.infra.files import checksum
from app.pipeline.records import JsonObject, as_object, as_objects, as_text, opt_text
from app.pipeline.snapshots import Fetcher, ImmutableMismatch, digest, write_immutable
from app.pipeline.transactions import Replacement, canonical_commit

ORIGINAL_FIELDS = ("source_url", "original_path", "sha256", "size")
LOCALIZED_FIELDS = ("ru_path", "ru_sha256")
SOURCE_IMAGE_CHANGED_REVIEW: JsonObject = {
    "status": "draft",
    "reviewer": None,
    "notes": "Source image changed; localization requires review",
}


@dataclass(frozen=True)
class MediaReference:
    """One occurrence of a shared media ID in a canonical record."""

    path: Path
    record: JsonObject
    item: JsonObject


def read_records(data: Path) -> dict[Path, JsonObject]:
    """Read canonical records in deterministic order while holding the corpus lock."""
    return {
        path: as_object(json.loads(path.read_bytes()))
        for folder in ("terms", "articles")
        for path in sorted((data / "processed" / folder).glob("*.json"))
    }


def media_references(records: dict[Path, JsonObject]) -> dict[str, list[MediaReference]]:
    """Index the terms and reviews that refer to each media ID."""
    result: dict[str, list[MediaReference]] = defaultdict(list)
    for path, record in records.items():
        for item in as_objects(record.get("media", [])):
            result[as_text(item["id"])].append(MediaReference(path, record, item))
    return dict(result)


def original_version(item: JsonObject) -> tuple[object, object, object]:
    """The version a download or localization was prepared against."""
    return item.get("source_url"), item.get("sha256"), item.get("original_path")


def set_original(item: JsonObject, asset: JsonObject) -> bool:
    """Update an original and detach a localization if its source changed."""
    before_url, before_digest, _ = original_version(item)
    after_url, after_digest, _ = original_version(asset)
    changed = (before_digest is not None and before_digest != after_digest) or (
        before_url != after_url and (before_digest is None or before_digest != after_digest)
    )
    for field in ORIGINAL_FIELDS:
        if field in asset:
            item[field] = asset[field]
    if changed:
        item.update(ru_path=None, ru_sha256=None, review=SOURCE_IMAGE_CHANGED_REVIEW.copy())
    return changed


def _localized(data: Path, asset: JsonObject, refs: list[MediaReference]) -> JsonObject:
    expected = asset.get("sha256")
    if not expected:
        return {}
    candidates = {
        (as_text(ref.item.get("ru_path")), as_text(ref.item.get("ru_sha256")))
        for ref in refs
        if ref.item.get("sha256") == expected and ref.item.get("ru_path") and ref.item.get("ru_sha256")
    }
    if len(candidates) != 1:
        return {}
    ((relative, sha256),) = candidates
    path = local_file(data, relative)
    return {"ru_path": relative, "ru_sha256": sha256} if path and checksum(path) == sha256 else {}


def _term_choices(refs: list[MediaReference], preferred_ids: set[int] | None) -> MediaReference | None:
    terms = [ref for ref in refs if ref.path.parent.name == "terms"]
    if not terms:
        return None
    if preferred_ids:
        preferred = [ref for ref in terms if int(ref.path.stem) in preferred_ids]
        if preferred:
            terms = preferred
    return max(
        terms,
        key=lambda ref: (
            opt_text(as_object(ref.record.get("source", {})).get("fetched_at")) or "",
            bool(ref.item.get("sha256")),
        ),
    )


def _download(data: Path, item: JsonObject, fetch: Fetcher, refresh: bool) -> tuple[JsonObject, bool] | None:
    url = opt_text(item.get("source_url"))
    if not url:
        return None
    matches = re.findall(r"\.(png|jpe?g|webp|gif|svg|tiff?)(?:/|$)", urlparse(url).path, re.I)
    if item.get("file_type") not in (None, "img") and not matches:
        return None
    extension = "." + matches[-1].lower() if matches else ".bin"
    identifier = as_text(item["id"]).replace(":", "_")
    if not identifier or Path(identifier).name != identifier:
        raise ValueError(f"Invalid media identifier: {identifier}")
    base = data / "media" / "original" / f"{identifier}{extension}"
    expected = opt_text(item.get("sha256"))
    recorded = local_file(data, opt_text(item.get("original_path")))
    recorded_sha = checksum(recorded) if recorded else None
    if recorded_sha and expected and recorded_sha != expected:
        raise ValueError(f"local file differs from recorded checksum {expected[:12]}")
    if recorded is not None and not refresh:
        return {**item, "sha256": recorded_sha, "size": recorded.stat().st_size}, False

    content = fetch(url, binary=True)
    actual = digest(content)
    if not content:
        raise ValueError("empty media file")
    if expected and actual != expected and not refresh:
        raise ValueError(f"checksum mismatch: source changed since import ({expected[:12]} → {actual[:12]})")
    if recorded is not None and recorded_sha == actual:
        path = recorded
    else:
        try:
            write_immutable(base, content)
            path = base
        except ImmutableMismatch:
            path = base.with_name(f"{base.stem}.{actual}{extension}")
            write_immutable(path, content)
    return {
        **item,
        "original_path": path.relative_to(data).as_posix() if path != recorded else item["original_path"],
        "sha256": actual,
        "size": len(content),
    }, path != recorded


def prepare_media(
    data: Path,
    refs: dict[str, list[MediaReference]],
    fetch: Fetcher,
    workers: int,
    *,
    refresh: bool,
    preferred_ids: set[int] | None,
) -> tuple[dict[str, JsonObject], int, int]:
    """Download each original outside the corpus lock and report failed IDs."""
    outcomes: dict[str, JsonObject] = {}
    downloaded = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(_download, data, source.item, fetch, refresh): identifier
            for identifier, references in refs.items()
            if (source := _term_choices(references, preferred_ids)) is not None
        }
        for future in as_completed(jobs):
            identifier = jobs[future]
            try:
                result = future.result()
            except Exception as exc:
                failed += 1
                print(f"media {identifier}: {exc}", flush=True)
            else:
                if result is not None:
                    asset, changed = result
                    downloaded += int(changed)
                    outcomes[identifier] = asset
    return outcomes, downloaded, failed


def media_conflicts(
    initial: dict[str, list[MediaReference]],
    current: dict[str, list[MediaReference]],
    assets: dict[str, JsonObject],
) -> set[str]:
    """Identify IDs whose originals changed while preparing the downloads."""
    conflicts: set[str] = set()
    for identifier, asset in assets.items():
        versions = {ref.path: original_version(ref.item) for ref in initial.get(identifier, [])}
        known_versions = set(versions.values())
        permitted = original_version(asset)
        for ref in current.get(identifier, []):
            version = original_version(ref.item)
            if version == permitted:
                continue
            if ref.path in versions:
                compatible = version == versions[ref.path]
            else:
                compatible = version in known_versions or version[:2] == (permitted[0], None)
            if not compatible:
                conflicts.add(identifier)
                break
    return conflicts


def reconcile_media(
    data: Path,
    records: dict[Path, JsonObject],
    assets: dict[str, JsonObject],
    donors: dict[str, list[MediaReference]],
) -> dict[Path, JsonObject]:
    """Apply one version of an asset to every current reference, including articles."""
    changed: dict[Path, JsonObject] = {}
    localizations = {
        identifier: _localized(data, asset, donors.get(identifier, []))
        for identifier, asset in assets.items()
    }
    for path, before in records.items():
        if not any(item["id"] in assets for item in as_objects(before.get("media", []))):
            continue
        record = deepcopy(before)
        for item in as_objects(record["media"]):
            identifier = as_text(item["id"])
            if (asset := assets.get(identifier)) is None:
                continue
            if set_original(item, asset):
                record["review"] = SOURCE_IMAGE_CHANGED_REVIEW.copy()
            if not item.get("ru_path"):
                item.update(localizations[identifier])
        if record != before:
            changed[path] = record
    return changed


def record_updates(before: dict[Path, JsonObject], after: dict[Path, JsonObject]) -> list[Replacement]:
    """Describe changed records for one recoverable canonical commit."""
    return [
        Replacement(path, as_text(record["id"]), before.get(path), record)
        for path, record in after.items()
        if record != before.get(path)
    ]


def mirror_media(
    data: Path, fetch: Fetcher, workers: int, *, refresh: bool, preferred_ids: set[int] | None
) -> tuple[int, int]:
    """Refresh original files without re-importing the underlying text."""
    data = data.resolve()
    with file_lock(data / ".import-locks" / "glossary.lock"):
        with canonical_commit(data):
            initial = media_references(read_records(data))
        assets, downloaded, failed = prepare_media(
            data, initial, fetch, workers, refresh=refresh, preferred_ids=preferred_ids
        )
        with canonical_commit(data) as transaction:
            before = read_records(data)
            current = media_references(before)
            conflicts = media_conflicts(initial, current, assets)
            for identifier in sorted(conflicts):
                del assets[identifier]
                print(
                    f"media {identifier}: original changed during download; retry against the current records"
                )
            transaction.write(record_updates(before, reconcile_media(data, before, assets, current)))
    return downloaded, failed + len(conflicts)


def inherit_assets(
    data: Path,
    media: list[JsonObject],
    *,
    from_glossary: bool = False,
    references: dict[str, list[MediaReference]] | None = None,
) -> None:
    """Resolve newly linked originals against the latest records before publishing."""
    if not (data / "media" / "original").is_dir():
        return
    identifiers = {as_text(item["id"]) for item in media}
    if not identifiers:
        return
    by_id = references if references is not None else media_references(read_records(data))
    for item in media:
        refs = by_id.get(as_text(item["id"]), [])
        if from_glossary:
            source = _term_choices(refs, None)
        else:
            source = next(
                (
                    ref
                    for ref in refs
                    if ref.item.get("source_url") == item.get("source_url") and ref.item.get("sha256")
                ),
                None,
            )
        if source is not None and source.item.get("sha256"):
            set_original(item, source.item)
            if not item.get("ru_path"):
                item.update(_localized(data, source.item, refs))
