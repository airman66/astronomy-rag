"""Recoverable commits for canonical JSON and their existing audit ledgers."""

import fcntl
import json
import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from app.infra.json_types import object_list, object_mapping

LOCK_FILE = ".canonical-write.lock"
INTENT_FILE = ".canonical-intent.json"


class CommitConflict(RuntimeError):
    """A record or ledger changed outside the active canonical transaction."""


@dataclass(frozen=True)
class Replacement:
    """One planned JSON replacement with the original snapshot for comparison."""

    path: Path
    record_id: str
    old: object
    new: object
    indent: int = 2


@dataclass(frozen=True)
class CanonicalCommit:
    """A write lock for one data directory and a stable operation ID."""

    root: Path
    operation_id: str

    def write(self, replacements: list[Replacement]) -> None:
        """Check the latest JSON, persist intent, and publish each changed file."""
        if not replacements:
            return
        if len({item.path.resolve() for item in replacements}) != len(replacements):
            raise ValueError("A canonical commit may replace a file only once")
        entries = [
            {
                "path": item.path.resolve().relative_to(self.root).as_posix(),
                "record_id": item.record_id,
                "old": _json_snapshot(item.old),
                "new": _json_snapshot(item.new),
                "indent": item.indent,
            }
            for item in replacements
        ]
        for item, entry in zip(replacements, entries, strict=True):
            if _read(item.path) != entry["old"]:
                raise CommitConflict(
                    f"{self.operation_id}: {item.record_id} changed at {entry['path']}; reload the record"
                )
        pending = self.root / INTENT_FILE
        _write_json(pending, {"version": 1, "id": self.operation_id, "entries": entries})
        _recover(self.root)


@contextmanager
def canonical_commit(data_root: Path) -> Generator[CanonicalCommit, None, None]:
    """Recover pending history before taking a new canonical write snapshot."""
    root = data_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK_FILE).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _recover(root)
        yield CanonicalCommit(root, uuid4().hex)


def _json_snapshot(value: object) -> object:
    # Normalize tuples to the arrays that are stored on disk.
    result: object = json.loads(json.dumps(value, ensure_ascii=False))
    return result


def _read(path: Path) -> object:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    data: object = json.loads(content)
    return data


def _recover(root: Path) -> None:
    pending = root / INTENT_FILE
    intent = _read(pending)
    if intent is None:
        return
    document = object_mapping(intent)
    if document.get("version") != 1:
        raise ValueError(f"Invalid canonical commit intent: {pending}")
    operation_id = document.get("id")
    entries = object_list(document.get("entries"))
    if not isinstance(operation_id, str):
        raise ValueError(f"Invalid canonical commit intent: {pending}")
    outstanding: list[tuple[Path, object, int]] = []
    for entry in entries:
        replacement = object_mapping(entry)
        relative = replacement.get("path")
        record_id = replacement.get("record_id")
        indent = replacement.get("indent")
        if not isinstance(relative, str) or not isinstance(record_id, str) or not isinstance(indent, int):
            raise ValueError(f"Invalid canonical commit entry: {pending}")
        path = (root / relative).resolve()
        if root not in path.parents or path == pending:
            raise ValueError(f"Invalid canonical commit path: {relative}")
        actual = _read(path)
        new = replacement["new"]
        old = replacement["old"]
        if actual == new:
            continue
        if actual != old:
            raise CommitConflict(
                f"{operation_id}: {record_id} changed at {relative}; intent remains at {pending}"
            )
        outstanding.append((path, new, indent))
    for path, data, indent in outstanding:
        _write_json(path, data, indent)
    pending.unlink()
    _sync_directory(root)


def _write_json(path: Path, value: object, indent: int = 2) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _sync_directory(path.parent.parent)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            mode = (
                stat.S_IMODE(path.stat().st_mode)
                if path.exists()
                else (0o600 if path.name == INTENT_FILE else 0o644)
            )
            os.fchmod(stream.fileno(), mode)
            json.dump(value, stream, ensure_ascii=False, indent=indent)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def _sync_directory(path: Path) -> None:
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)
