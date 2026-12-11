"""Read and store immutable source snapshots with part-by-part validation."""

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import requests

from app.infra.files import sync_directory, write_bytes
from app.pipeline.records import BASE

HEADERS = {"User-Agent": "glossary-rag-import/1.0 (+https://astro4edu.org/)"}
Fetcher = Callable[..., bytes]


class FetchError(RuntimeError):
    """The upstream source could not be retrieved."""


def fetch(url: str, *, binary: bool = False) -> bytes:
    """Fetch one source with bounded retries for transient errors."""
    url = url.replace("http://www.astro4edu.org", BASE).replace("http://astro4edu.org", BASE)
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            response = requests.get(url, headers=HEADERS, timeout=(10, 45))
            response.raise_for_status()
            if not binary:
                response.json()
            return response.content
        except requests.HTTPError as exc:
            last_error = exc
            if (
                exc.response is not None
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code not in (408, 429)
            ):
                break
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if "/oae-api/diagrams/?glossary-term=" in url and "IncompleteRead" in str(exc):
                break
        if attempt < 5:
            time.sleep(min(0.5 * 2**attempt, 8))
    raise FetchError(f"Failed to fetch {url}: {last_error}")


@dataclass(frozen=True)
class Snapshot:
    """The immutable source path paired with the exact bytes used by the caller."""

    path: Path
    content: bytes


def digest(content: bytes) -> str:
    """Return lowercase SHA-256 for source bytes."""
    return hashlib.sha256(content).hexdigest()


def snapshot_digest(snapshots: list[Snapshot]) -> str:
    """Hash the exact inputs, with length delimiters matching the historical format."""
    combined = hashlib.sha256()
    for snapshot in snapshots:
        combined.update(len(snapshot.content).to_bytes(8, "big"))
        combined.update(snapshot.content)
    return combined.hexdigest()


def current_snapshot(path: Path) -> Path:
    """Resolve the current snapshot, checking the historical pointer format."""
    pointer = path.with_suffix(path.suffix + ".current")
    try:
        name = pointer.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return path
    versioned = name.startswith(f"{path.stem}.") and name.endswith(path.suffix)
    if not name or Path(name).name != name or not (name == path.name or versioned):
        raise ValueError(f"Invalid raw snapshot pointer: {pointer}")
    return path.with_name(name)


class ImmutableMismatch(ValueError):
    """An existing immutable file contains different bytes."""


def write_immutable(target: Path, content: bytes) -> None:
    """Install complete bytes once and accept a concurrent writer of identical content."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    if target.exists():
        if target.read_bytes() != content:
            raise ImmutableMismatch(f"Immutable file differs: {target}")
        sync_directory(target.parent)
        return
    try:
        with temporary.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.read_bytes() != content:
                raise ImmutableMismatch(f"Immutable file differs: {target}") from None
        sync_directory(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_snapshot(path: Path, content: bytes) -> Path:
    """Preserve the base file and all later versions before switching the pointer."""
    current = current_snapshot(path)
    try:
        if current.read_bytes() == content:
            return current
    except FileNotFoundError:
        pass
    try:
        write_immutable(path, content)
        target = path
    except ImmutableMismatch:
        target = path.with_name(f"{path.stem}.{digest(content)}{path.suffix}")
        write_immutable(target, content)
    pointer = path.with_suffix(path.suffix + ".current")
    if target != path or pointer.exists():
        write_bytes(pointer, f"{target.name}\n".encode(), durable=True)
    return target


def source_bytes(path: Path, load: Callable[[], bytes], *, refresh: bool = False) -> Snapshot:
    """Read cached bytes or fetch and persist one immutable snapshot."""
    return source_snapshot(path, load, bytes, refresh=refresh)[0]


def source_snapshot[T](
    path: Path, load: Callable[[], bytes], decode: Callable[[bytes], T], *, refresh: bool = False
) -> tuple[Snapshot, T]:
    """Validate fresh content before caching and return its exact path and decoded value."""
    current = current_snapshot(path)
    if not refresh:
        try:
            content = current.read_bytes()
        except FileNotFoundError:
            pass
        else:
            return Snapshot(current, content), decode(content)
    content = load()
    value = decode(content)
    return Snapshot(save_snapshot(path, content), content), value


def json_object(content: bytes) -> dict[str, object]:
    """Read an upstream JSON object before storing it."""
    from app.infra.json_types import object_mapping

    value: object = json.loads(content)
    return object_mapping(value)
