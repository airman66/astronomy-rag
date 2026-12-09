"""Content identity for evaluation inputs and file locations.

Hashes name exactly the bytes or the value that an experiment freezes, so a
reported ``sha256`` keeps the same meaning wherever it appears.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

from app.infra.config import ROOT
from app.infra.files import checksum


def digest(payload: object) -> str:
    """SHA-256 of compact, key-sorted JSON with non-ASCII text preserved.

    Two values that serialize identically produce the same digest regardless of
    mapping insertion order, so it identifies a frozen prompt or request body.
    """
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def suite_sha256(source: bytes) -> str:
    """SHA-256 of the exact suite bytes that were read."""
    return hashlib.sha256(source).hexdigest()


def index_manifest_sha256(data_directory_path: Path) -> str | None:
    """Hash of ``index/index-manifest.json`` under ``data_directory_path``.

    ``None`` means no manifest is deployed yet; that is a diagnostic fact of the
    run, not an error.
    """
    manifest = data_directory_path / "index" / "index-manifest.json"
    return checksum(manifest) if manifest.is_file() else None


def env_path(*parts: str, default: str = "data") -> Path:
    """``DATA_DIR`` (after ``.env`` is loaded) joined with ``parts``.

    Resolution is at call time: a value replaced after import, including one
    read from a CLI ``--env-file``, is honoured.
    """
    return Path(os.getenv("DATA_DIR") or default).joinpath(*parts)


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON document whose top level must be an object.

    A suite or manifest that is not an object fails here, at the input, rather
    than later as an attribute error on a list or scalar.
    """
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return cast(dict[str, Any], value)


def default_suite_root() -> Path:
    """Repository default for evaluation suites, independent of ``DATA_DIR``."""
    return ROOT / "data" / "eval" / "assistant"


def frozen_digest(data: object) -> str:
    """Hash the sorted JSON encoding used by versioned benchmark checkpoints."""
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def read_json(path: Path) -> Any:
    """Read a historical JSON checkpoint with its original object or array shape."""
    return json.loads(path.read_text())
