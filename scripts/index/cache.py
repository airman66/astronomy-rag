"""Read and publish the cache shared by the embedding build and seed commands."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, cast
from zipfile import ZIP_DEFLATED, ZipFile

import faiss
import numpy as np

from app.catalog import index as index_store
from app.catalog.embedding import ENCODING_SHA256
from app.catalog.index import ARTIFACT_HASH_FIELDS, index_writer
from app.infra.files import checksum


def cache_path(root: Path, encoding_sha256: str) -> Path:
    """Return the encoding-specific cache file expected inside ``root``."""
    return root / f"embedding-cache-{encoding_sha256[:16]}.npz"


def read_cache(path: Path) -> dict[str, np.ndarray]:
    """Load cached vectors by content hash, returning an empty mapping when absent."""
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as stored:
        vectors = cast("dict[str, np.ndarray[Any, Any]]", {key: stored[key] for key in stored.files})
    return vectors


def save_cache(path: Path, vectors: dict[str, np.ndarray]) -> None:
    """Atomically write the vector cache as a deflated ``.npz`` archive."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for key, vector in vectors.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as entry:
                    np.save(entry, vector, allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def seed(root: Path) -> None:
    """Fill the embedding cache from the published index, holding the writer lock."""
    with index_writer(root):
        _seed(root)


def _seed(root: Path) -> None:
    """Reconstruct vectors for cache misses while the caller owns the lock."""
    # Shared on-disk helpers are typed in ``app.catalog.index``; names are read through
    # the module so their (deliberately plain ``dict``) signatures stay visible here.
    shared = cast("Any", index_store)
    manifest: dict[str, Any] = shared.read_manifest(root)
    shared.check_encoding(manifest)
    # Seeding after re-chunking reuses the previous FAISS and its mapping.
    for name in ("index.faiss", "vector-map.json"):
        if checksum(root / name) != manifest[ARTIFACT_HASH_FIELDS[name]]:
            raise ValueError(f"Index file checksum mismatch: {name}")
    mapping: list[dict[str, Any]] = json.loads((root / "vector-map.json").read_text())
    index = faiss.read_index(str(root / "index.faiss"))
    if index.ntotal != len(mapping):
        raise SystemExit("index and vector map disagree")
    cache_file = cache_path(root, ENCODING_SHA256)
    cache = read_cache(cache_file)
    added = 0
    for row in mapping:
        if row["content_hash"] not in cache:
            vector = cast("np.ndarray[Any, Any]", cast("Any", index).reconstruct(int(row["vector_id"])))
            cache[row["content_hash"]] = vector.astype("float32")
            added += 1
    save_cache(cache_file, cache)
    print(json.dumps({"cache": cache_file.name, "vectors": len(cache), "added": added}))


def seed_main() -> None:
    """Parse command-line arguments and seed the default or given index directory."""
    parser = argparse.ArgumentParser(description="Seed the embedding cache from the published FAISS index.")
    parser.add_argument("index_dir", type=Path, nargs="?", default=Path("data/index"))
    seed(parser.parse_args().index_dir)
