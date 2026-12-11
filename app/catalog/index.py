"""The on-disk format shared by index generation and search."""

import fcntl
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import faiss
import numpy as np
from numpy.typing import NDArray

from app.catalog.embedding import ENCODING
from app.infra.files import checksum

MANIFEST_NAME = "index-manifest.json"
CHUNK_MANIFEST_NAME = "chunk-manifest.json"
ARTIFACT_HASH_FIELDS = {
    "chunks.jsonl": "chunks_sha256",
    "index.faiss": "index_sha256",
    "vector-map.json": "vector_map_sha256",
}
INDEX_FILES = (MANIFEST_NAME, CHUNK_MANIFEST_NAME, *ARTIFACT_HASH_FIELDS)


@contextmanager
def index_writer(root: Path) -> Generator[None]:
    """Serialize concurrent writes of chunk and vector artifacts."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".index-write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def file_generation(path: Path) -> tuple[int, ...] | None:
    """Identify a file by the metadata used to detect a replacement."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def artifact_generation(root: Path) -> tuple[Any, ...]:
    """Identify the set of files comprising the current index."""
    return tuple(file_generation(root / name) for name in INDEX_FILES)


def read_manifest(root: Path) -> dict[str, Any]:
    """Read the index manifest and its associated metadata."""
    return json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))


def read_chunks(path: Path) -> list[dict[str, Any]]:
    """Read chunk documents keyed by their stable IDs."""
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def check_chunk_manifest(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify that chunk metadata describes the indexed corpus."""
    try:
        chunks: dict[str, Any] = json.loads((root / CHUNK_MANIFEST_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError("Missing chunk manifest") from None
    if (
        chunks["chunks_sha256"] != manifest["chunks_sha256"]
        or chunks["chunk_count"] != manifest["chunk_count"]
        or chunks.get("corpus_sha256") != manifest.get("corpus_sha256")
        or manifest.get("chunk_config", chunks) != chunks
    ):
        raise ValueError("Chunk manifest does not match index manifest")
    if not manifest.get("corpus_sha256") or "chunk_config" not in manifest:
        raise ValueError("Missing index corpus provenance")
    return chunks


def check_encoding(manifest: dict[str, Any]) -> None:
    """Require the embedding profile expected by the consumer."""
    if manifest.get("schema_version") != 2 or manifest.get("encoding") != ENCODING:
        raise ValueError("Index encoding does not match the pinned BGE configuration")
    if manifest.get("dimension") != ENCODING["dimension"] or manifest.get("metric") != "inner_product":
        raise ValueError("Invalid BGE index dimensions or metric")


def load_artifacts(
    root: Path,
    *,
    require_current_encoding: bool = False,
):
    """Load FAISS, chunks, and their mapping after integrity checks."""
    import faiss
    import numpy as np

    generation = artifact_generation(root)
    manifest = read_manifest(root)
    for name, field in ARTIFACT_HASH_FIELDS.items():
        if checksum(root / name) != manifest[field]:
            raise ValueError(f"Index file checksum mismatch: {name}")
    config = check_chunk_manifest(root, manifest)
    current_encoding = require_current_encoding or manifest.get("schema_version") == 2
    if current_encoding:
        check_encoding(manifest)
    elif manifest.get("normalization", "L2") != "L2":
        raise ValueError("Index must use L2-normalized vectors")

    index = faiss.read_index(str(root / "index.faiss"))
    mapping: list[dict[str, Any]] = json.loads((root / "vector-map.json").read_text(encoding="utf-8"))
    rows = read_chunks(root / "chunks.jsonl")
    chunks = {row["id"]: row for row in rows}
    count = manifest["chunk_count"]
    if (
        not (len(rows) == len(chunks) == len(mapping) == index.ntotal == count)
        or index.d != manifest["dimension"]
    ):
        raise ValueError("Index dimension, count or chunk IDs mismatch")
    if not isinstance(index, faiss.IndexFlatIP) or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("FAISS index must use inner-product metric")
    mapped_ids: set[str] = set()
    for position, item in enumerate(mapping):
        chunk_id = item["chunk_id"]
        chunk = chunks.get(chunk_id)
        if chunk is None:
            raise ValueError(f"Vector {position} references an unknown chunk")
        if chunk_id in mapped_ids:
            raise ValueError(f"Vector {position} references a duplicate chunk ID: {chunk_id}")
        mapped_ids.add(chunk_id)
        if item.get("vector_id", None if current_encoding else position) != position:
            raise ValueError(f"Vector {position} has a non-sequential ID")
        if item.get("content_hash", None if current_encoding else chunk.get("content_hash")) != chunk.get(
            "content_hash"
        ):
            raise ValueError(f"Vector {position} hash disagrees with its chunk")
    vectors = _reconstructed(index, count)
    if not count or vectors is None or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Index has missing or non-normalized vectors")
    if artifact_generation(root) != generation:
        raise ValueError("Index artifacts changed during loading")
    return index, mapping, chunks, manifest, config


def _reconstructed(index: faiss.Index, count: int) -> NDArray[np.float32] | None:
    """Return the stored vectors when the index can reconstruct them."""
    reconstruct = getattr(index, "reconstruct_n", None)
    if reconstruct is None:
        return None
    return cast(NDArray[np.float32], reconstruct(0, count))


def model_path(models: Path, manifest: dict[str, Any]) -> Path:
    """Resolve a historical model path relative to the index root."""
    filename = manifest.get("model_file")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename or filename == "..":
        raise ValueError("Embedding model must be a local filename")
    return models / filename


def embedding_data(payload: object, model: str, filename: str) -> list[dict[str, Any]]:
    """Validate embedding metadata before index verification."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid embedding server response")
    response = cast(dict[str, Any], payload)
    reported = response.get("model")
    if not isinstance(reported, str) or (reported != model and Path(reported).name != filename):
        raise ValueError("Embedding server returned a different or missing model ID")
    data = response["data"]
    if not isinstance(data, list):
        raise ValueError("Invalid embedding server response")
    return cast(list[dict[str, Any]], data)
