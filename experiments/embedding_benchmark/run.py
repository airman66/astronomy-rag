"""Compare embeddings over the production chunks and RU/EN retrieval rubrics."""

from typing import Any
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import faiss
import numpy as np
import requests

from app.assistant import retrieval
from app.catalog import search, storage, vector
from app.catalog.index import (
    MANIFEST_NAME,
    embedding_data,
    file_generation,
    load_artifacts,
    model_path,
)
from app.infra.files import checksum, write_json
from experiments.embedding_benchmark.encode import (
    GEMMA_SHA,
    MODELS,
    gemma_server_signature,
    normalize,
    peak_rss_bytes,
    qwen_server_signature,
    same_gemma_probe,
)
from experiments.rag_ab.retrieval import (
    canonical_lexical,
    ms_since,
    questions_with_sha,
    stage,
)
from app.evaluation import percentile

SUITES = (
    Path("data/eval/assistant/oae_passage_questions.json"),
    Path("data/eval/assistant/full_questions.json"),
)
POOL = 40
REPO_ROOT = Path(__file__).resolve().parents[2]
RETRIEVAL_CODE_FILES = (
    "app/catalog/search.py",
    "app/catalog/storage.py",
    "app/catalog/vector.py",
    "app/assistant/source_policy.py",
    "app/assistant/retrieval.py",
)
type ExpectedGroups = tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]


def retrieval_code_sha256() -> dict[str, str]:
    """Fingerprint dense ranking, FTS, RRF, article scope and context packing."""
    return {path: checksum(REPO_ROOT / path) for path in RETRIEVAL_CODE_FILES}


def read_source_index(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    content = (root / MANIFEST_NAME).read_bytes()
    manifest = json.loads(content)
    return manifest, {
        "manifest_sha256": hashlib.sha256(content).hexdigest(),
        "index_sha256": manifest["index_sha256"],
        "vector_map_sha256": manifest["vector_map_sha256"],
    }


def qwen_encoder(url: str, manifest: dict[str, Any]):
    session = requests.Session()

    def encode(text: str, *, as_query: bool = True):
        prompt = (
            f"Instruct: {manifest['query_instruction']}\nQuery: {text}"
            if as_query
            else text
        )
        response = session.post(
            url,
            json={
                "input": prompt,
                "model": manifest["model"],
                "encoding_format": "float",
            },
            timeout=30,
        )
        response.raise_for_status()
        rows = embedding_data(
            response.json(), manifest["model"], manifest["model_file"]
        )
        if len(rows) != 1 or rows[0]["index"] != 0:
            raise ValueError("Expected one embedding from llama-server")
        return rows[0]["embedding"]

    return encode


def check_qwen_pooling(
    encode, index, mapping: list[dict[str, Any]], chunks: dict[str, dict[str, Any]]
) -> None:
    """Check document embeddings against the vectors already stored in the Qwen index."""
    if not mapping:
        raise ValueError("Cannot verify Qwen pooling against an empty index")
    positions = list(dict.fromkeys((0, len(mapping) // 2, len(mapping) - 1)))
    texts = [
        chunks[mapping[position]["chunk_id"]]["search_text"] for position in positions
    ]
    vectors = normalize(
        [encode(text, as_query=False) for text in texts], len(positions), index.d
    )
    reference = normalize(
        [index.reconstruct(position) for position in positions], len(positions), index.d
    )
    # Allow numerical differences between the server that built the index and this run.
    if ((vectors * reference).sum(axis=1) < 0.99).any():
        raise ValueError(
            "Qwen embeddings do not match the index; start llama-server with --pooling last"
        )


def encode_candidate(
    args, mapping: list[dict[str, Any]], questions: list[str], chunks_file: Path, manifest: dict[str, Any]
):
    model_id, revision, dimension = MODELS[args.model]
    signature = {
        "format": 1,
        "chunks_sha256": manifest["chunks_sha256"],
        "vector_map_sha256": manifest["vector_map_sha256"],
        "id": model_id,
        "revision": revision,
        "batch_size": args.batch_size,
    }
    runtime = {}
    probe = None
    if args.model == "gemma2":
        signature["weights_sha256"] = GEMMA_SHA
        signature["server"], probe = gemma_server_signature(
            args.gemma_url, model_id, args.gemma_file
        )
        runtime = {
            "gemma_url": args.gemma_url,
            "weights_file_bytes": args.gemma_file.stat().st_size,
        }
    else:
        signature.update(
            device=args.device,
            dtype=args.dtype,
            threads=args.threads,
            torch=version("torch"),
            sentence_transformers=version("sentence-transformers"),
            transformers=version("transformers"),
        )
    index_path = args.output.with_suffix(".faiss")
    manifest_path = args.output.with_suffix(".index.json")
    index = None
    index_sha = None
    cached_encoding_ms = None
    generation = file_generation(index_path)
    if generation is not None and manifest_path.exists():
        cached = json.loads(manifest_path.read_bytes())
        if (
            cached["encoder"] == signature
            and (
                probe is None or same_gemma_probe(probe, cached.get("embedding_probe"))
            )
            and cached["index_sha256"] == checksum(index_path)
        ):
            cached_index = faiss.read_index(str(index_path))
            if (
                cached_index.d == dimension
                and cached_index.ntotal == len(mapping)
                and file_generation(index_path) == generation
            ):
                index = cached_index
                index_sha = cached["index_sha256"]
                cached_encoding_ms = cached["document_encoding_ms"]

    with TemporaryDirectory(dir=args.output.parent) as temp:
        subprocess.run(
            [sys.executable, "-m", "experiments.embedding_benchmark.encode"],
            input=json.dumps(
                {
                    **signature,
                    **runtime,
                    "arm": args.model,
                    "questions": questions,
                    "output": temp,
                    "chunks_path": str(chunks_file),
                    "chunk_ids": [item["chunk_id"] for item in mapping]
                    if index is None
                    else [],
                }
            ),
            text=True,
            check=True,
        )
        if checksum(chunks_file) != manifest["chunks_sha256"]:
            raise ValueError("Benchmark chunks changed during encoding")
        if probe is not None:
            server, final_probe = gemma_server_signature(
                args.gemma_url, model_id, args.gemma_file
            )
            if server != signature["server"] or not same_gemma_probe(
                probe, final_probe
            ):
                raise ValueError("Gemma server changed during encoding")
        encoder = json.loads((Path(temp) / "encoder.json").read_bytes())
        config = encoder["model"]
        queries = np.load(Path(temp) / "queries.npy", allow_pickle=False)
        if index is None:
            vectors = np.load(Path(temp) / "documents.npy", allow_pickle=False)
            index = faiss.IndexFlatIP(dimension)
            index.add(vectors)
            temporary = Path(temp) / "index.faiss"
            faiss.write_index(index, str(temporary))
            index_sha = checksum(temporary)
            temporary.replace(index_path)
            write_json(
                manifest_path,
                {
                    "encoder": signature,
                    "index_sha256": index_sha,
                    "document_encoding_ms": config["document_encoding_ms"],
                    **(
                        {"embedding_probe": probe.tolist()} if probe is not None else {}
                    ),
                },
            )
        else:
            config["document_encoding_ms"] = cached_encoding_ms
    return queries, encoder["embedding_ms"], index, config, index_sha


def expectations(case: dict[str, Any]) -> ExpectedGroups:
    sources = list(case.get("evidence", []))
    for fact in case.get("facts", []):
        sources.extend(fact.get("evidence", []))
    unique = dict.fromkeys(tuple(group) for group in sources)
    return (
        [[{"source": source, "quote": ""} for source in group] for group in unique],
        [[passage] for passage in case.get("passages", [])],
    )


def benchmark_cases() -> tuple[list[tuple[dict[str, Any], ExpectedGroups]], dict[str, str]]:
    cases, suites = [], {}
    seen = set()
    for suite in SUITES:
        questions, suites[str(suite)] = questions_with_sha(suite)
        for case in questions:
            groups = expectations(case)
            if any(groups) and case.get("requested_mode") != "general":
                case_id = case["id"]
                if case_id in seen:
                    raise ValueError(f"Duplicate benchmark question: {case_id}")
                seen.add(case_id)
                cases.append((case, groups))
    return cases, suites


def run_case(
    case: dict[str, Any],
    groups,
    encode,
    index,
    mapping,
    chunks,
    score: float,
    embedding: np.ndarray | None,
    embed_ms: float | None,
    export_semantic: bool,
) -> dict[str, Any]:
    question, locale = case["question"], case["locale"]
    started = time.perf_counter()
    semantic = None
    if encode is not None:
        embedding = normalize(encode(question), 1, index.d)
        embed_ms = ms_since(started)
        started = time.perf_counter()
    if embedding is not None:
        semantic = vector.rank_chunks(
            index, mapping, chunks, embedding, locale, POOL, score
        )
    with (
        patch.object(vector, "search", return_value=semantic),
        patch.object(search, "SEMANTIC_POOL", POOL),
    ):
        hits, mode = search.search_with_mode(question, locale, limit=80)
    search_ms = round(ms_since(started) + (embed_ms or 0), 3)
    if mode != ("hybrid" if embedding is not None else "lexical"):
        raise ValueError(f"{case['id']}: unexpected search mode {mode}")

    started = time.perf_counter()
    with patch.object(retrieval, "search_with_mode", return_value=(hits, mode)):
        evidence = retrieval.evidence_for(
            question,
            locale,
            prefer_article=case.get("requested_mode") == "article",
            context_record_id=case.get("context_record_id"),
        )
    retrieval_ms = round(search_ms + ms_since(started), 3)
    packed = [{**item.reference(), "text": item.text} for item in evidence.values()]
    # FTS rows identify entire sections, while semantic rows identify a specific chunk.
    hybrid = [
        row if "evidence_text" in row else canonical_lexical([row], locale)[0]
        for row in hits
    ]
    stages = {"semantic": semantic or [], "search": hybrid, "packed": packed}
    return {
        "id": case["id"],
        "locale": locale,
        **({"semantic_hits": semantic} if export_semantic else {}),
        "embedding_ms": embed_ms,
        "search_ms": search_ms,
        "retrieval_ms": retrieval_ms,
        "ranks": {
            metric: {name: stage(rows, labels) for name, rows in stages.items()}
            for metric, labels in zip(("sources", "passages"), groups)
            if labels
        },
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"cases": len(rows)}
    for metric in ("sources", "passages"):
        subset = [row["ranks"][metric] for row in rows if metric in row["ranks"]]
        if not subset:
            continue
        measures = {}
        for stage_name, cutoffs in (
            ("semantic", (10, 40)),
            ("search", (10, 40)),
            ("packed", (8,)),
        ):
            ranks = [row[stage_name] for row in subset]
            flat = [rank for row in ranks for rank in row]
            measures[stage_name] = {
                **{
                    f"recall@{k}": round(
                        sum(rank is not None and rank <= k for rank in flat)
                        / len(flat),
                        4,
                    )
                    for k in cutoffs
                },
                "mrr": round(
                    sum(1 / rank for rank in flat if rank is not None) / len(flat), 4
                ),
                "all_groups_found": sum(
                    all(rank is not None for rank in row) for row in ranks
                ),
            }
        result[metric] = {"cases": len(subset), **measures}
    for timing in ("embedding_ms", "search_ms", "retrieval_ms"):
        values = [row[timing] for row in rows if row[timing] is not None]
        result[timing] = {
            f"p{int(p * 100)}": percentile(values, p) for p in (0.50, 0.95)
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lexical", "qwen", *MODELS), required=True)
    parser.add_argument("--qwen-url", default="http://127.0.0.1:8080/v1/embeddings")
    parser.add_argument("--gemma-url", default="http://127.0.0.1:18736/v1/embeddings")
    parser.add_argument(
        "--gemma-file", type=Path, help="Local copy of the pinned Gemma BF16 GGUF"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-score", type=float, default=-1.0)
    parser.add_argument(
        "--export-semantic",
        action="store_true",
        help="Save the ordered semantic candidates for paired retrieval replay",
    )
    parser.add_argument(
        "--case-limit", type=int, help="Truncate the question set for smoke runs"
    )
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("Choose a .json output path")
    if args.model == "gemma2" and (
        args.gemma_file is None or not args.gemma_file.is_file()
    ):
        parser.error("Provide the published BF16 GGUF via --gemma-file")
    if args.batch_size < 1 or args.threads < 1 or not -1 <= args.min_score <= 1:
        parser.error("Use positive batch/thread counts and a cosine cutoff in [-1, 1]")
    if args.case_limit is not None and args.case_limit < 1:
        parser.error("Use a positive case limit")

    retrieval_hashes = retrieval_code_sha256()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    root = storage.DATA / "index"
    index, mapping, chunks, manifest, _ = load_artifacts(root)
    source_manifest, source_index = read_source_index(root)
    if source_manifest != manifest:
        raise ValueError("Index manifest changed during loading")
    storage.ensure_database()
    if storage.corpus_version() != manifest["corpus_sha256"]:
        raise ValueError("Vector index does not match the SQLite catalogue")
    cases, suites = benchmark_cases()
    cases = cases[: args.case_limit]
    faiss.omp_set_num_threads(args.threads)

    encode = None
    embeddings: list[np.ndarray | None] = [None] * len(cases)
    latencies: list[float | None] = [None] * len(cases)
    model = None
    model_file = None
    qwen_server = None
    index_sha = None
    index_bytes = 0
    if args.model == "qwen":
        encode = qwen_encoder(args.qwen_url, manifest)
        model_file = model_path(storage.DATA / "models", manifest)
        qwen_server = qwen_server_signature(args.qwen_url, manifest, model_file)
        check_qwen_pooling(encode, index, mapping, chunks)
        model = {
            key: manifest[key]
            for key in (
                "model",
                "model_revision",
                "model_sha256",
                "dimension",
                "quantization",
                "pooling",
            )
        }
        model["server"] = qwen_server
        index_sha = source_index["index_sha256"]
        index_bytes = (root / "index.faiss").stat().st_size
    elif args.model in MODELS:
        queries = [case["question"] for case, _ in cases]
        encoded, latencies, index, model, index_sha = encode_candidate(
            args,
            mapping,
            queries,
            root / "chunks.jsonl",
            manifest,
        )
        embeddings = [encoded[i : i + 1] for i in range(len(queries))]
        index_bytes = args.output.with_suffix(".faiss").stat().st_size
    # Warm the model once. The baseline uses one HTTP call per measured query.
    if encode is not None:
        encode(cases[0][0]["question"])

    rows = [
        run_case(
            case,
            groups,
            encode,
            index,
            mapping,
            chunks,
            args.min_score,
            embedding,
            latency,
            args.export_semantic,
        )
        for (case, groups), embedding, latency in zip(
            cases, embeddings, latencies, strict=True
        )
    ]
    if qwen_server is not None and model_file is not None and encode is not None:
        if qwen_server_signature(args.qwen_url, manifest, model_file) != qwen_server:
            raise ValueError("Qwen server changed during the benchmark")
        check_qwen_pooling(encode, index, mapping, chunks)
    if retrieval_code_sha256() != retrieval_hashes:
        raise ValueError("Retrieval code changed during the benchmark")
    all_locales = {"all": summarize(rows)}
    for locale in sorted({row["locale"] for row in rows}):
        all_locales[locale] = summarize(
            [row for row in rows if row["locale"] == locale]
        )
    report = {
        "model": model,
        "arm": args.model,
        "system": platform.platform(),
        "chunks_sha256": manifest["chunks_sha256"],
        "chunk_count": len(chunks),
        "index_bytes": index_bytes,
        "index_sha256": index_sha,
        "source_index": source_index,
        "suite_sha256": suites,
        "semantic_pool": POOL,
        "min_score": args.min_score,
        "packing_version": retrieval.PACKING_VERSION,
        "retrieval_code_sha256": retrieval_hashes,
        "peak_process_rss_bytes": peak_rss_bytes(),
        "metrics": all_locales,
        "cases": rows,
    }
    write_json(args.output, report)
    print(args.output)
    print(all_locales["all"])


if __name__ == "__main__":
    main()
