"""Build, verify and atomically publish a coordinated catalogue release."""

import argparse
import fcntl
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, cast

from app.catalog import release as release_store
from app.catalog import storage
from app.catalog.index import INDEX_FILES, index_writer
from app.catalog.media import cover_file, cover_versions, recorded_file
from app.catalog.release import RELEASE_MANIFEST
from app.corpus.workspace import corpus_snapshot, file_lock
from app.infra.config import data_directory
from app.infra.files import checksum, write_json


def prepare_catalog() -> None:
    """Ensure the working glossary database exists and is current for a release."""
    config = storage.catalogue()
    if config.read_only:
        storage.ensure_database(force_check=True, allow_stale=False)
        return
    database = config.database
    database.parent.mkdir(parents=True, exist_ok=True)
    with database.with_name(f".{database.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        storage.ensure_database(force_check=True, allow_stale=False)


def publish(source: Path, releases: Path) -> Path:
    """Assemble, verify and atomically point ``current`` at a checksum-named release."""
    with file_lock(releases / ".publish.lock"):
        return _publish(source, releases)


def _publish(source: Path, releases: Path) -> Path:
    from scripts.index.verify import verify_index

    current = releases / "current"
    if current.exists() and not current.is_symlink():
        raise ValueError("Release pointer must be a symlink")
    with tempfile.TemporaryDirectory(prefix=".build-", dir=releases) as directory:
        stage = Path(directory) / "release"
        with corpus_snapshot(source), index_writer(source / "index"):
            for relative in ("processed/terms", "processed/articles", "raw/reviews"):
                original = source / relative
                if original.is_dir():
                    shutil.copytree(original, stage / relative, ignore=shutil.ignore_patterns(".*.tmp"))
            copy_media(source, stage)
            (stage / "index").mkdir()
            for name in INDEX_FILES:
                shutil.copy2(source / "index" / name, stage / "index" / name)
        # Shared release helpers return plain ``dict``/``Any`` values. Going through a
        # casted module object keeps that unknown surface at this one boundary instead
        # of spreading ``Any`` through the rest of the publish flow.
        shared = cast("Any", release_store)
        verify_index(stage / "index", require_current_chunking=True)
        shared.verify_media_files(stage)
        storage.build_database(stage, stage / "glossary.db", immutable=True)
        write_json(stage / RELEASE_MANIFEST, shared.release_manifest(stage))
        release = releases / checksum(stage / RELEASE_MANIFEST)
        if not release.exists():
            try:
                stage.rename(release)
            except OSError:
                if not release.is_dir():
                    raise
        if stage.exists():  # The version already existed and may have changed since it was built.
            shared.verify_release(release, expected_id=release.name)
        link = releases / f".current-{uuid.uuid4().hex}"
        try:
            link.symlink_to(release.name, target_is_directory=True)
            link.replace(current)
        finally:
            link.unlink(missing_ok=True)
    return release


def copy_media(source: Path, stage: Path) -> None:
    """Copy the media and only the covers referenced by one manifest snapshot."""
    relative = Path("illustrations/manifest.json")
    manifest = source / relative
    media = source / "media"
    if media.is_dir():

        def exclude_covers(directory: str, _entries: list[str]) -> set[str]:
            ignored = {name for name in _entries if name.startswith(".") and name.endswith(".tmp")}
            if Path(directory) == media:
                ignored.add("illustrations")
            return ignored

        shutil.copytree(media, stage / "media", ignore=exclude_covers)
    if not manifest.is_file():
        return
    snapshot = manifest.read_bytes()
    (stage / relative).parent.mkdir(parents=True, exist_ok=True)
    document = json.loads(snapshot)
    relocated = False
    for item in document.get("items", []):
        for version in cover_versions(item):
            filename = version.get("path")
            path = cover_file(source, filename) if isinstance(filename, str) else None
            if path is None:
                raise ValueError(f"Published cover for term {item['term_number']} is missing")
            assert isinstance(filename, str)
            recorded = recorded_file(source, filename).absolute()
            source_root = (
                source.absolute() if recorded.is_relative_to(source.absolute()) else source.resolve()
            )
            cover_path = recorded.relative_to(source_root)
            if not cover_path.is_relative_to(Path("media/illustrations")) or ".." in cover_path.parts:
                raise ValueError(f"Invalid cover path for term {item['term_number']}: {filename}")
            destination = stage / cover_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            if recorded_file(stage, filename) != destination:
                version["path"] = cover_path.as_posix()
                relocated = True
    if relocated:
        write_json(stage / relative, document, indent=1)
    else:
        (stage / relative).write_bytes(snapshot)


def main() -> None:
    """Dispatch the ``prepare``, ``publish`` and ``verify`` release subcommands."""
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    build = commands.add_parser("publish")
    build.add_argument("releases", type=Path)
    build.add_argument("--source", default=data_directory(), type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("release", type=Path)
    args = cli.parse_args()
    if args.command == "publish":
        print(json.dumps({"release": str(publish(args.source, args.releases))}))
    elif args.command == "verify":
        cast("Any", release_store).verify_release(args.release)
    else:
        prepare_catalog()


if __name__ == "__main__":
    main()
