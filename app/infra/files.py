"""Atomic writes and content hashes for durable local artifacts."""

import hashlib
import json
import uuid
from pathlib import Path


def existing_path(path: Path, legacy: Path) -> Path:
    """Prefer a file in the current layout, with a fallback for older data directories."""
    if not path.exists() and legacy.is_file():
        return legacy
    return path


def write_bytes(path: Path, content: bytes) -> None:
    """Write ``content`` through a sibling temporary file so readers never see partial data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object, *, indent: int | None = 2) -> None:
    """Serialize ``value`` as UTF-8 JSON with a trailing newline, written atomically."""
    content = json.dumps(value, ensure_ascii=False, indent=indent) + "\n"
    write_bytes(path, content.encode("utf-8"))


def checksum(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
