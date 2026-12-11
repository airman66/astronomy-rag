"""Coordinate canonical writes and consistent snapshots of the working corpus."""

import fcntl
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

LOCK_FILE = ".canonical-write.lock"
INTENT_FILE = ".canonical-intent.json"
CONFLICTS = ".canonical-conflicts"


@contextmanager
def file_lock(path: Path, *, shared: bool = False) -> Generator[None]:
    """Lock a stable file for all participating processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


@contextmanager
def corpus_lock(root: Path, *, shared: bool = False) -> Generator[None]:
    """Lock the directory even on read-only deployments and honor existing writer locks."""
    if not shared:
        root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        path = root / LOCK_FILE
        if not shared:
            with file_lock(path):
                yield
            return
        try:
            lock = path.open("rb")
        except FileNotFoundError:
            yield
        else:
            with lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                yield
    finally:
        os.close(descriptor)


@contextmanager
def corpus_snapshot(root: Path) -> Generator[None]:
    """Read one corpus revision and refuse to publish partially applied operations."""
    with corpus_lock(root, shared=True):
        if (root / INTENT_FILE).exists() or any((root / CONFLICTS).glob("*.json")):
            raise ValueError(f"Unfinished canonical writes in {root}; run translation_audit recover")
        yield
