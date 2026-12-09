"""Verify shipped FAISS artefacts without downloading model weights.

This catches a stale or partial index push, corrupted vector mapping and
incorrect manifest versions; it does not assess semantic answer quality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from app.catalog import index as index_store
from app.catalog.corpus import corpus_digest
from app.pipeline.chunks import CHUNK_VERSION


def verify_index(root: Path, *, require_current_chunking: bool = False) -> dict[str, int]:
    """Check manifest hashes, vector mapping and optional corpus provenance."""
    index, _mapping, raw_chunks, raw_manifest, raw_config = cast("Any", index_store).load_artifacts(
        root, require_current_encoding=True
    )
    chunks = cast("dict[str, dict[str, Any]]", raw_chunks)
    manifest = cast("dict[str, Any]", raw_manifest)
    config = cast("dict[str, Any]", raw_config)
    if require_current_chunking:
        if config.get("chunk_version") != CHUNK_VERSION:
            raise ValueError(f"Rebuild the index with chunking version {CHUNK_VERSION}")
        if manifest.get("corpus_sha256") != corpus_digest(root.parent):
            raise ValueError("Index does not match the canonical corpus")
    return {"chunks": len(chunks), "dimensions": index.d, "vectors": index.ntotal}


def main() -> None:
    """Verify the index directory named on the command line and print counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index_dir", type=Path)
    parser.add_argument("--require-current-chunking", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_index(args.index_dir, require_current_chunking=args.require_current_chunking)))


if __name__ == "__main__":
    main()
