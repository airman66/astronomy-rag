"""Resumable mirror of the Astro4Edu English glossary and linked media."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import cast

from app.corpus.workspace import file_lock
from app.infra.config import data_directory
from app.pipeline.astro4edu import Envelope, parse_envelope, term_sources
from app.pipeline.media_assets import (
    MediaReference,
    inherit_assets,
    media_conflicts,
    media_references,
    mirror_media,
    prepare_media,
    read_records,
    reconcile_media,
    record_updates,
    set_original,
)
from app.pipeline.records import API, JsonObject, TermSources, as_objects, merge_term, objects_at
from app.pipeline.snapshots import FetchError, fetch, source_snapshot
from app.pipeline.snapshots import current_snapshot as current_snapshot
from app.pipeline.snapshots import save_snapshot as save_snapshot
from app.pipeline.transactions import CommitConflict, canonical_commit

DATA = data_directory()


def raw_json(path: Path, url: str, *, refresh: bool = False) -> Envelope:
    """Read a validated paginated JSON envelope."""
    return source_snapshot(path, lambda: fetch(url), parse_envelope, refresh=refresh)[1]


def load_term_sources(number: int, *, refresh: bool = False) -> TermSources | None:
    """Gather byte-accurate provenance before touching canonical records."""
    return term_sources(DATA, number, fetch, refresh=refresh)


def import_term(number: int, *, refresh: bool = False) -> tuple[int, str]:
    """Serialize competing imports of one term and merge into the latest canonical record."""
    locks = DATA / ".import-locks"
    with file_lock(locks / "glossary.lock", shared=True), file_lock(locks / f"term-{number}.lock"):
        sources = load_term_sources(number, refresh=refresh)
        if sources is None:
            return number, "missing"
        data = DATA.resolve()
        with canonical_commit(data) as transaction:
            before = read_records(data)
            current = media_references(before)
            updated = _normalized(data, before, current, {number: sources}, refresh, {})
            _require_confirmed_originals(current, updated)
            transaction.write(record_updates(before, updated))
    return number, "imported"


def download_media(
    workers: int = 8, *, refresh: bool = False, preferred_ids: set[int] | None = None
) -> tuple[int, int]:
    """Mirror original assets and reconcile references in terms and OAE articles."""
    return mirror_media(DATA, fetch, workers, refresh=refresh, preferred_ids=preferred_ids)


def discover_max_id(*, refresh: bool = False) -> tuple[int, int]:
    """Read current API pagination and use its count as a coverage gate."""
    first = raw_json(
        DATA / "raw" / "glossary_pages" / "1.json",
        f"{API}/glossary-terms/?language=en&page=1",
        refresh=refresh,
    )
    first_rows = as_objects(first["results"])
    count = int(cast(int | str, first["count"]))
    size = len(first_rows)
    if not size:
        raise ValueError("Glossary API returned an empty first page")
    max_id = max(int(cast(int, row["term_number"])) for row in first_rows)
    pages = (count + size - 1) // size
    for page in range(2, pages + 1):
        try:
            envelope = raw_json(
                DATA / "raw" / "glossary_pages" / f"{page}.json",
                f"{API}/glossary-terms/?language=en&page={page}",
                refresh=refresh,
            )
            max_id = max(
                max_id, *(int(cast(int, row["term_number"])) for row in as_objects(envelope["results"]))
            )
        except RuntimeError:
            # Per-ID fetching below is resilient to large truncated pages.
            pass
    prior = [int(path.stem) for path in (DATA / "processed" / "terms").glob("*.json") if path.stem.isdigit()]
    return max(max_id, *(prior or [0]), count + 100), count


def main() -> None:
    """Mirror the glossary and optionally its media from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-id", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--download-media", action="store_true")
    parser.add_argument("--media-only", action="store_true")
    parser.add_argument("--ids", nargs="*", type=int)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.max_id is not None and args.max_id < 1:
        parser.error("--workers and --max-id must be positive")
    preferred_ids = set(args.ids) if args.ids is not None else None
    try:
        if args.media_only:
            media_summary = download_media(args.workers, refresh=args.refresh, preferred_ids=preferred_ids)
            print("media summary", media_summary, flush=True)
            if media_summary[1]:
                raise SystemExit(1)
            return
        with file_lock(DATA / ".import-locks" / "glossary.lock"):
            _import_glossary(args, preferred_ids)
    except (CommitConflict, FetchError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


def _prepare_terms(
    numbers: list[int] | range, workers: int, refresh: bool
) -> tuple[dict[int, TermSources], int]:
    sources: dict[int, TermSources] = {}
    missing = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(load_term_sources, number, refresh=refresh): number for number in numbers}
        for future in as_completed(futures):
            number = futures[future]
            try:
                source = future.result()
            except Exception as exc:
                failed += 1
                print(f"term {number}: {exc}", flush=True)
            else:
                if source is None:
                    missing += 1
                else:
                    sources[number] = source
    print("import summary", {"validated": len(sources), "missing": missing, "failed": failed}, flush=True)
    return sources, failed


def _normalized(
    data: Path,
    before: dict[Path, JsonObject],
    refs: dict[str, list[MediaReference]],
    sources: dict[int, TermSources],
    refresh: bool,
    assets: dict[str, JsonObject],
) -> dict[Path, JsonObject]:
    updated: dict[Path, JsonObject] = {}
    for number, prepared in sorted(sources.items()):
        source = deepcopy(prepared)
        path = data / "processed" / "terms" / f"{number}.json"
        prior = before.get(path, {})
        for item in source.media:
            if (asset := assets.get(str(item["id"]))) is not None:
                set_original(item, asset)
        existing_ids = {row["id"] for row in objects_at(prior, "media")}
        inherit_assets(
            data,
            [item for item in source.media if item["id"] not in existing_ids and item["id"] not in assets],
            references=refs,
        )
        updated[path] = merge_term(number, source, prior, refresh=refresh)
    return updated


def _require_confirmed_originals(
    prior: dict[str, list[MediaReference]], updated: dict[Path, JsonObject]
) -> None:
    for identifier, refs in media_references(updated).items():
        label = f"media {identifier}: source URL changed without a confirmed original; rerun with --refresh"
        for ref in refs:
            if ref.item.get("sha256"):
                continue
            if any(
                other.item.get("sha256") and other.item.get("source_url") != ref.item.get("source_url")
                for other in prior.get(identifier, [])
            ):
                raise ValueError(label)


def _import_glossary(args: argparse.Namespace, preferred_ids: set[int] | None) -> None:
    data = DATA.resolve()
    expected = None
    if args.ids is not None:
        numbers = list(dict.fromkeys(cast(list[int], args.ids)))
    elif args.max_id is not None:
        numbers = range(1, args.max_id + 1)
        preferred_ids = set(numbers)
    else:
        maximum, expected = discover_max_id(refresh=args.refresh)
        numbers = range(1, maximum + 1)
    sources, failed = _prepare_terms(numbers, args.workers, args.refresh)
    if failed:
        raise SystemExit(1)
    if expected is not None and len(sources) != expected:
        raise ValueError(f"API count mismatch: validated {len(sources)} of {expected}")
    if expected is not None:
        committed = {
            int(path.stem) for path in (data / "processed/terms").glob("*.json") if path.stem.isdigit()
        }
        if missing := sorted(committed - sources.keys()):
            raise ValueError(f"Previously imported terms missing upstream: {missing}")

    assets: dict[str, JsonObject] = {}
    initial: dict[str, list[MediaReference]] = {}
    if args.download_media or args.refresh:
        with canonical_commit(data):
            before = read_records(data)
            initial = media_references(before)
            proposed = _normalized(data, before, initial, sources, args.refresh, {})
        assets, downloaded, failed = prepare_media(
            data,
            media_references({**before, **proposed}),
            fetch,
            args.workers,
            refresh=args.refresh,
            preferred_ids=preferred_ids,
        )
        print("media summary", (downloaded, failed), flush=True)
        if failed:
            raise SystemExit(1)
    with canonical_commit(data) as transaction:
        before = read_records(data)
        current = media_references(before)
        if conflicts := media_conflicts(initial, current, assets):
            raise CommitConflict(f"Media originals changed during import: {', '.join(sorted(conflicts))}")
        proposed = _normalized(data, before, current, sources, args.refresh, assets)
        proposed.update(reconcile_media(data, {**before, **proposed}, assets, current))
        _require_confirmed_originals(current, proposed)
        transaction.write(record_updates(before, proposed))
    print(f"imported {len(sources)} terms", flush=True)
