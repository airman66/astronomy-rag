"""Recoverable commits for canonical JSON and their existing audit ledgers."""

import ctypes
import hashlib
import json
import os
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from app.corpus.workspace import CONFLICTS, INTENT_FILE, LOCK_FILE, corpus_lock
from app.infra.files import sync_directory as _sync_directory
from app.infra.json_types import object_list, object_mapping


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
    blocked: dict[Path, CommitConflict] = field(default_factory=dict)

    def require_available(self, paths: list[Path]) -> None:
        """Reject writes that intersect an unresolved transaction."""
        for path in paths:
            if conflict := self.blocked.get(path.resolve()):
                raise CommitConflict(str(conflict))

    def write(self, replacements: list[Replacement]) -> None:
        """Check the latest JSON, persist intent, and publish each changed file."""
        if not replacements:
            return
        self.require_available([item.path for item in replacements])
        if len({item.path.resolve() for item in replacements}) != len(replacements):
            raise ValueError("A canonical commit may replace a file only once")
        relative_paths = [item.path.resolve().relative_to(self.root).as_posix() for item in replacements]
        for relative in relative_paths:
            _intent_path(self.root, relative)
        entries = [
            {
                "path": relative,
                "record_id": item.record_id,
                "old": _json_snapshot(item.old),
                "new": _json_snapshot(item.new),
                "indent": item.indent,
            }
            for item, relative in zip(replacements, relative_paths, strict=True)
        ]
        for item, entry in zip(replacements, entries, strict=True):
            if _read(item.path) != entry["old"]:
                raise CommitConflict(
                    f"{self.operation_id}: {item.record_id} changed at {entry['path']}; reload the record"
                )
        pending = self.root / INTENT_FILE
        _write_json(pending, {"version": 1, "id": self.operation_id, "entries": entries})
        _recover(self.root, pending)


@contextmanager
def canonical_commit(data_root: Path) -> Generator[CanonicalCommit, None, None]:
    """Recover pending history before taking a new canonical write snapshot."""
    root = data_root.resolve()
    with corpus_lock(root):
        newly_blocked: dict[Path, CommitConflict] = {}
        if failure := _recover_active(root):
            archived, conflict = failure
            newly_blocked = _blocked_paths(root, archived, conflict)
        blocked: dict[Path, CommitConflict] = {}
        for pending in sorted((root / CONFLICTS).glob("*.json")):
            blocked.update(_blocked_paths(root, pending))
        blocked.update(newly_blocked)
        yield CanonicalCommit(root, uuid4().hex, blocked)


def recover_corpus(data_root: Path) -> None:
    """Retry active and parked writes while retaining unresolved conflicts for review."""
    root = data_root.resolve()
    with corpus_lock(root):
        _recover_active(root)
        conflicts: list[str] = []
        for pending in sorted((root / CONFLICTS).glob("*.json")):
            try:
                _recover(root, pending)
            except CommitConflict as exc:
                conflicts.append(str(exc))
        if conflicts:
            raise CommitConflict("\n".join(conflicts))


def _recover_active(root: Path) -> tuple[Path, CommitConflict] | None:
    pending = root / INTENT_FILE
    try:
        _recover(root, pending)
    except CommitConflict as exc:
        # Keep the entire operation, including already installed files and its ledger.
        archive = root / CONFLICTS
        archive.mkdir(exist_ok=True)
        archived = archive / f"{uuid4().hex}.json"
        pending.rename(archived)
        _sync_directory(archive)
        _sync_directory(root)
        return archived, CommitConflict(str(exc).replace(str(pending), str(archived)))
    return None


def _blocked_paths(
    root: Path, pending: Path, failure: CommitConflict | None = None
) -> dict[Path, CommitConflict]:
    document = object_mapping(_read(pending))
    paths: dict[Path, CommitConflict] = {}
    for entry in object_list(document["entries"]):
        item = object_mapping(entry)
        path = _intent_path(root, item.get("path"))
        paths[path] = failure or CommitConflict(
            f"{document.get('id')}: {item.get('record_id')} has an unresolved change at {pending}"
        )
    return paths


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


def _recover(root: Path, pending: Path) -> None:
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
    replacements: list[Replacement] = []
    outstanding: list[Replacement] = []
    for entry in entries:
        replacement = object_mapping(entry)
        relative = replacement.get("path")
        record_id = replacement.get("record_id")
        indent = replacement.get("indent")
        if not isinstance(relative, str) or not isinstance(record_id, str) or not isinstance(indent, int):
            raise ValueError(f"Invalid canonical commit entry: {pending}")
        path = _intent_path(root, relative)
        item = Replacement(path, record_id, replacement["old"], replacement["new"], indent)
        replacements.append(item)
        _recover_swap(item, pending, operation_id)
        if _needs_write(item, pending, operation_id):
            outstanding.append(item)
    for item in outstanding:
        _write_json(
            item.path,
            item.new,
            item.indent,
            replacement=item,
            operation_id=operation_id,
            pending=pending,
        )
    for item in replacements:
        if _needs_write(item, pending, operation_id):
            raise CommitConflict(
                f"{operation_id}: {item.record_id} changed after publication; intent remains at {pending}"
            )
    pending.unlink()
    _sync_directory(pending.parent)


def _intent_path(root: Path, relative: object) -> Path:
    if not isinstance(relative, str):
        raise ValueError(f"Invalid canonical commit path: {relative}")
    path = (root / relative).resolve()
    if (
        root not in path.parents
        or path in (root / LOCK_FILE, root / INTENT_FILE)
        or root / CONFLICTS in path.parents
    ):
        raise ValueError(f"Invalid canonical commit path: {relative}")
    return path


def _needs_write(item: Replacement, pending: Path, operation_id: str) -> bool:
    conflict = f"{operation_id}: {item.record_id} changed at {item.path}; intent remains at {pending}"
    try:
        actual = _read(item.path)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CommitConflict(conflict) from exc
    if actual == item.new:
        return False
    if actual != item.old:
        raise CommitConflict(conflict)
    return True


def _swap_path(item: Replacement, operation_id: str) -> Path:
    identifier = hashlib.sha256(operation_id.encode()).hexdigest()[:24]
    return item.path.with_name(f".{item.path.name}.{identifier}.canonical-swap")


def _contains(path: Path, value: object) -> bool:
    try:
        return _read(path) == value
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False


def _exchange_paths(first: Path, second: Path) -> None:
    """Atomically exchange two files, keeping the displaced inode accessible."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        exchange = libc.renamex_np
        exchange.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        result: int = exchange(os.fsencode(first), os.fsencode(second), 0x2)  # RENAME_SWAP
    elif sys.platform == "linux":
        exchange = libc.renameat2
        exchange.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        at_fdcwd = -100
        result = exchange(at_fdcwd, os.fsencode(first), at_fdcwd, os.fsencode(second), 0x2)  # RENAME_EXCHANGE
    else:
        raise OSError("Canonical file exchange requires Linux or macOS")
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(second))


def _recover_swap(item: Replacement, pending: Path, operation_id: str) -> None:
    swap = _swap_path(item, operation_id)
    if not os.path.lexists(swap):
        return
    if _contains(swap, item.new) or _contains(swap, item.old):
        # A staged proposal or a displaced, expected version can be recreated from the intent.
        swap.unlink()
        _sync_directory(swap.parent)
        return
    if _contains(item.path, item.new):
        # Restore the editor's version. If another save lands during restoration,
        # the second exchange preserves that newer file under the swap name too.
        try:
            _exchange_paths(swap, item.path)
        except FileNotFoundError:
            pass
        else:
            _sync_directory(swap.parent)
            if _contains(swap, item.new):
                swap.unlink()
                _sync_directory(swap.parent)
    conflict = f"{operation_id}: {item.record_id} changed during replacement; intent remains at {pending}"
    if os.path.lexists(swap):
        conflict += f"; displaced file saved at {swap}"
    raise CommitConflict(conflict)


def _install(temporary: Path, item: Replacement, pending: Path, operation_id: str) -> None:
    if not _needs_write(item, pending, operation_id):
        return
    if item.old is None:
        try:
            os.link(temporary, item.path)
        except FileExistsError as exc:
            if _needs_write(item, pending, operation_id):
                raise CommitConflict(f"{operation_id}: {item.record_id} appeared during creation") from exc
        _sync_directory(item.path.parent)
        return
    swap = _swap_path(item, operation_id)
    temporary.rename(swap)
    _sync_directory(swap.parent)
    try:
        _exchange_paths(swap, item.path)
    except FileNotFoundError as exc:
        raise CommitConflict(
            f"{operation_id}: {item.record_id} disappeared; intent remains at {pending}"
        ) from exc
    _sync_directory(swap.parent)
    _recover_swap(item, pending, operation_id)


def _write_json(
    path: Path,
    value: object,
    indent: int = 2,
    *,
    replacement: Replacement | None = None,
    operation_id: str | None = None,
    pending: Path | None = None,
) -> None:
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
            if replacement is None:
                temporary.replace(path)
                _sync_directory(path.parent)
            else:
                assert pending is not None and operation_id is not None
                _install(temporary, replacement, pending, operation_id)
        finally:
            temporary.unlink(missing_ok=True)
