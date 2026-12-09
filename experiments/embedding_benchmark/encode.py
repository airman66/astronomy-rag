"""Encode benchmark inputs in a process with its own OpenMP runtime."""

import hashlib
import json
import platform
import resource
import sys
import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import numpy as np
import requests

from app.catalog.index import embedding_data
from app.infra.files import checksum, write_json

GEMMA_FILE = "embeddinggemma-2-BF16.gguf"
GEMMA_SHA = "68bae29d62fb8c7d23e98d21fd4662753ddd636e6b62b8a70dfe059a9844f216"
GEMMA_REFERENCE = Path(__file__).with_name("gemma_mean_reference.json")
MODELS = {
    "gemma2": (
        "ggml-org/embeddinggemma-2-GGUF",
        "6ea3e3a309d12a4779cfda98b8c19800d2d5da71",
        768,
    ),
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", 1024),
}


def normalize(values, rows: int, dimension: int) -> np.ndarray:
    """Return the normalize for the current encode operation."""
    matrix = np.ascontiguousarray(np.atleast_2d(values), dtype="float32")
    if matrix.shape != (rows, dimension):
        raise ValueError(
            f"Expected {rows} vectors of dimension {dimension}, got {matrix.shape}"
        )
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid embedding norms")
    return matrix / norms[:, None]


def gemma_document(row: dict[str, Any]) -> str:
    """Return the gemma document for the current encode operation."""
    passage = "\n".join(filter(None, (row["heading"], row["text"])))
    return f"title: {row['title'] or 'none'} | text: {passage}"


def peak_rss_bytes() -> int:
    """Return the peak RSS bytes for the current encode operation."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def gemma_encoder(url: str, model_id: str):
    """Return the gemma encoder for the current encode operation."""
    session = requests.Session()

    def encode(texts: list[str], batch_size: int, progress: bool = False):
        embeddings = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            response = session.post(
                url,
                json={
                    "input": batch,
                    "model": model_id,
                    "encoding_format": "float",
                },
                timeout=120,
            )
            if not response.ok:
                raise ValueError(
                    f"Gemma embeddings failed for offset {offset}: {response.text[:400]}"
                )
            rows = sorted(
                embedding_data(response.json(), model_id, GEMMA_FILE),
                key=lambda row: row["index"],
            )
            if [row["index"] for row in rows] != list(range(len(batch))):
                raise ValueError("Unexpected Gemma result indices")
            embeddings.extend(row["embedding"] for row in rows)
            if progress and offset % (batch_size * 32) == 0:
                print(f"Gemma 2: {len(embeddings)}/{len(texts)} chunks", flush=True)
        return embeddings

    return encode


def gemma_server_signature(
    url: str, model_id: str, model_file: Path
) -> tuple[dict[str, Any], np.ndarray]:
    """Return the gemma server signature for the current encode operation."""
    response = requests.get(urljoin(url, "/props"), timeout=30)
    response.raise_for_status()
    props = response.json()
    served_file = props.get("model_path")
    if (
        not served_file
        or not Path(served_file).exists()
        or not model_file.samefile(served_file)
    ):
        raise ValueError(
            f"Gemma server must load the GGUF provided via --gemma-file: {served_file!r}"
        )

    if checksum(model_file) != GEMMA_SHA:
        raise ValueError("Gemma GGUF checksum does not match the pinned release")

    # /props omits pooling. Compare both input formats with a known mean-pooling run.
    reference_bytes = GEMMA_REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    probes = reference["inputs"]
    vectors = normalize(
        gemma_encoder(url, model_id)(probes, len(probes)),
        len(probes),
        MODELS["gemma2"][2],
    )
    if reference["weights_sha256"] != GEMMA_SHA or not same_gemma_probe(
        vectors, reference["embeddings"], max_distance=0.05
    ):
        raise ValueError(
            "Gemma embeddings do not match the reference; use --pooling mean"
        )
    return {
        "build_info": props["build_info"],
        "context_size": props["default_generation_settings"]["n_ctx"],
        "parallel_slots": props["total_slots"],
        "pooling": "mean",
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
    }, vectors


def same_gemma_probe(
    probe: np.ndarray,
    reference: list[Any] | np.ndarray | None,
    *,
    max_distance: float = 0.01,
) -> bool:
    """Return the same gemma probe for the current encode operation."""
    if reference is None:
        return False
    vectors = np.asarray(reference, dtype="float32")
    # Metal can produce slightly different vectors as the server processes batches.
    return vectors.shape == probe.shape and bool(
        np.all(np.linalg.norm(probe - vectors, axis=1) <= max_distance)
    )


def qwen_server_signature(url: str, manifest: dict[str, Any], model_file: Path) -> dict[str, Any]:
    """Verify the Qwen server serves the GGUF pinned in the index manifest.

    llama-server echoes the requested model alias, so the response model ID
    cannot detect a wrong server; /props model_path plus the weights checksum
    can. The runner separately checks effective pooling against indexed vectors.
    """
    response = requests.get(urljoin(url, "/props"), timeout=30)
    response.raise_for_status()
    props = response.json()
    served_file = props.get("model_path")
    if (
        not served_file
        or not Path(served_file).exists()
        or not model_file.samefile(served_file)
    ):
        raise ValueError(
            f"Qwen server must load the GGUF pinned in the index manifest: {served_file!r}"
        )
    if checksum(model_file) != manifest["model_sha256"]:
        raise ValueError("Qwen GGUF checksum does not match the index manifest")
    return {
        "build_info": props["build_info"],
        "context_size": props["default_generation_settings"]["n_ctx"],
        "parallel_slots": props["total_slots"],
    }


def bge_encoder(request: dict[str, Any], model_id: str, revision: str):
    """Return the BGE encoder for the current encode operation."""
    torch = import_module("torch")
    sentence_transformers = import_module("sentence_transformers")
    Pooling = import_module(
        "sentence_transformers.sentence_transformer.modules"
    ).Pooling
    device, dtype = request["device"], request["dtype"]
    torch.set_num_threads(request["threads"])
    load_start = time.perf_counter()
    model = sentence_transformers.SentenceTransformer(
        model_id,
        revision=revision,
        device=device,
        model_kwargs={"dtype": getattr(torch, dtype)},
    )
    pooling_modes = [
        module.pooling_mode for module in model if isinstance(module, Pooling)
    ]
    if pooling_modes != ["cls"]:
        raise ValueError(f"BGE-M3 requires CLS pooling, got {pooling_modes!r}")
    config = {
        "implementation": "sentence-transformers",
        "device": device,
        "dtype": dtype,
        "model_max_tokens": model.max_seq_length,
        "pooling": pooling_modes[0],
        "torch": version("torch"),
        "sentence_transformers": version("sentence-transformers"),
        "transformers": version("transformers"),
        "weights_load_ms": round(1000 * (time.perf_counter() - load_start), 3),
        "model_parameter_bytes": sum(
            p.numel() * p.element_size() for p in model.parameters()
        ),
        "document_format": "search_text",
        "query_format": "unprompted",
        "threads": request["threads"],
    }

    def encode(texts: list[str], batch_size: int, progress: bool = False):
        return model.encode(texts, batch_size=batch_size, show_progress_bar=progress)

    return encode, config


def main() -> None:
    """Parse options and run the encode command."""
    request = json.load(sys.stdin)
    model_id, revision, dimension = MODELS[request["arm"]]
    gemma = request["arm"] == "gemma2"
    if gemma:
        encode = gemma_encoder(request["gemma_url"], model_id)
        backend = {
            "implementation": "llama.cpp",
            "quantization": "BF16",
            "weights_sha256": GEMMA_SHA,
            "weights_file_bytes": request["weights_file_bytes"],
            "server": request["server"],
            "pooling": request["server"]["pooling"],
            "document_format": "title | heading + body",
            "query_format": "QuestionAnswering",
        }
    else:
        encode, backend = bge_encoder(request, model_id, revision)
    config = {
        **backend,
        "id": model_id,
        "revision": revision,
        "dimension": dimension,
        "batch_size": request["batch_size"],
    }
    output = Path(request["output"])
    if request["chunk_ids"]:
        with Path(request["chunks_path"]).open(encoding="utf-8") as file:
            rows = (json.loads(line) for line in file if line.strip())
            chunks = {row["id"]: row for row in rows}
        rows = [chunks[chunk_id] for chunk_id in request["chunk_ids"]]
        documents = (
            [gemma_document(row) for row in rows]
            if gemma
            else [row["search_text"] for row in rows]
        )
        started = time.perf_counter()
        vectors = normalize(
            encode(documents, request["batch_size"], progress=True),
            len(rows),
            dimension,
        )
        config["document_encoding_ms"] = round(
            1000 * (time.perf_counter() - started), 3
        )
        np.save(output / "documents.npy", vectors, allow_pickle=False)

    questions = [
        f"task: question answering | query: {question}" if gemma else question
        for question in request["questions"]
    ]
    encode(questions[:1], 1)
    vectors, latencies = [], []
    for question in questions:
        started = time.perf_counter()
        vectors.append(normalize(encode([question], 1), 1, dimension)[0])
        latencies.append(round(1000 * (time.perf_counter() - started), 3))
    np.save(output / "queries.npy", np.stack(vectors), allow_pickle=False)
    if not gemma:
        torch = import_module("torch")
        config["encoder_peak_rss_bytes"] = peak_rss_bytes()
        if request["device"] == "mps":
            config["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
        elif request["device"].startswith("cuda"):
            config["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(
                request["device"]
            )
    write_json(output / "encoder.json", {"model": config, "embedding_ms": latencies})


if __name__ == "__main__":
    main()
