"""Build the FAISS index from chunks.jsonl using the Linux CPU BGE service."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from app.catalog.bge import encode
from app.catalog.embedding import ENCODING, ENCODING_SHA256
from app.catalog.index import (
    CHUNK_MANIFEST_NAME,
    MANIFEST_NAME,
    index_writer,
    read_chunks,
)
from app.infra.files import checksum, write_json
from scripts.index.cache import cache_path, read_cache, save_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index_dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    build(args.index_dir, args.batch_size)


def build(root: Path, batch_size: int) -> None:
    if not 1 <= batch_size <= 32:
        raise ValueError("Embedding batch size must be between 1 and 32")
    with index_writer(root):
        _build(root, batch_size)


def _embedding_matrix(vectors: list) -> np.ndarray:
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("Expected a matrix of embedding vectors")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Embedding vectors must have finite, nonzero norms")
    return matrix


def _build(root: Path, batch_size: int) -> None:
    chunks_file = root / "chunks.jsonl"
    config_file = root / CHUNK_MANIFEST_NAME
    config_bytes = config_file.read_bytes()
    source = json.loads(config_bytes)
    if not source.get("corpus_sha256"):
        raise ValueError("Missing corpus provenance; rebuild chunks first")
    chunks = read_chunks(chunks_file)
    if checksum(chunks_file) != source["chunks_sha256"] or len(chunks) != source["chunk_count"]:
        raise ValueError("Chunk manifest does not match chunks.jsonl")
    if not chunks:
        raise ValueError("No chunks to index")
    cache_file = cache_path(root, ENCODING_SHA256)
    cache = read_cache(cache_file)
    keys = [row["content_hash"] for row in chunks]
    missing_by_hash = {}
    for row in chunks:
        key = row["content_hash"]
        if key not in cache:
            missing_by_hash.setdefault(key, row)
    missing = sorted(missing_by_hash.values(), key=lambda row: len(row["search_text"]))
    checkpoint = 0
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        vectors = encode([row["search_text"] for row in batch], timeout=180)
        for row, vector in zip(batch, vectors):
            cache[row["content_hash"]] = vector
        if start + len(batch) - checkpoint >= 512:
            save_cache(cache_file, cache)
            checkpoint = start + len(batch)
        print(f"embedded {min(start + len(batch), len(missing))}/{len(missing)}", flush=True)
    matrix = _embedding_matrix([cache[key] for key in keys])
    if matrix.shape != (len(chunks), ENCODING["dimension"]):
        raise ValueError("Cached vectors have an incompatible dimension")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4):
        raise ValueError("Cached vectors must have unit L2 norm")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    mapping = [
        {"vector_id": i, "chunk_id": row["id"], "content_hash": row["content_hash"]}
        for i, row in enumerate(chunks)
    ]
    with tempfile.TemporaryDirectory(dir=root) as directory:
        staging = Path(directory)
        index_temp = staging / "index.faiss"
        map_temp = staging / "vector-map.json"
        faiss.write_index(index, str(index_temp))
        write_json(map_temp, mapping)
        save_cache(cache_file, {key: cache[key] for key in set(keys)})
        manifest = {
            "schema_version": 2,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "encoding": ENCODING,
            "dimension": int(matrix.shape[1]),
            "chunk_count": len(chunks),
            "chunk_config": source,
            "corpus_sha256": source["corpus_sha256"],
            "chunks_sha256": source["chunks_sha256"],
            "index_sha256": checksum(index_temp),
            "vector_map_sha256": checksum(map_temp),
            "metric": "inner_product",
        }
        write_json(staging / MANIFEST_NAME, manifest)
        if config_file.read_bytes() != config_bytes or checksum(chunks_file) != source["chunks_sha256"]:
            raise ValueError("Chunks changed during index build")
        for name in (index_temp.name, map_temp.name, MANIFEST_NAME):
            (staging / name).replace(root / name)
    print(
        json.dumps(
            {"chunks": len(chunks), "dimension": int(matrix.shape[1]), "model_revision": ENCODING["revision"]}
        )
    )
