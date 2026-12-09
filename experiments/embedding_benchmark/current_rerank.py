"""Compare rerankers on frozen candidates from the current retrieval pipeline."""

import argparse
import hashlib
import json
import math
import re
import time
from collections.abc import Callable
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

from app.infra.files import checksum, write_json

TOP = 20
MAX_LENGTH = 512
MODELS = {
    "minilm": (
        "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "1427fd652930e4ba29e8149678df786c240d8825",
    ),
    "gte": (
        "Alibaba-NLP/gte-multilingual-reranker-base",
        "9ba3cad4568fc0c9299265c963d1eb11df23840d",
    ),
    "bge-v2": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "qwen-0.6b": (
        "Qwen/Qwen3-Reranker-0.6B",
        "e61197ed45024b0ed8a2d74b80b4d909f1255473",
    ),
}


def replay_inputs() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Replay the inputs."""
    from app.assistant import retrieval
    from app.catalog import storage
    from app.catalog.index import ARTIFACT_HASH_FIELDS, artifact_generation
    from experiments.embedding_benchmark.run import (
        benchmark_cases,
        read_source_index,
        retrieval_code_sha256,
    )

    storage.ensure_database()
    root = storage.DATA / "index"
    generation = artifact_generation(root)
    manifest, source_index = read_source_index(root)
    if manifest["corpus_sha256"] != storage.corpus_version():
        raise ValueError("The catalogue and current index do not match")
    for filename, hash_field in ARTIFACT_HASH_FIELDS.items():
        if checksum(root / filename) != manifest[hash_field]:
            raise ValueError(
                f"Benchmark {filename} does not match the current index manifest"
            )
    if artifact_generation(root) != generation:
        raise ValueError("Benchmark index artifacts changed during verification")
    cases, suites = benchmark_cases()
    return {case["id"]: case for case, _ in cases}, {
        "suite_sha256": suites,
        "chunks_sha256": manifest["chunks_sha256"],
        "source_index": source_index,
        "packing_version": retrieval.PACKING_VERSION,
        "retrieval_code_sha256": retrieval_code_sha256(),
    }


def prepare(paths: list[Path]) -> dict[str, Any]:
    """Return the prepare for the current current rerank operation."""
    from app.assistant import retrieval
    from app.catalog import search, vector
    from experiments.embedding_benchmark.run import POOL
    from experiments.rag_ab.retrieval import canonical_lexical

    canonical: Callable[[list[dict[str, Any]], str], list[dict[str, Any]]] = (
        canonical_lexical
    )

    def scoped_pool(
        case: dict[str, Any], hits: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], bool]:
        question, locale = case["question"], case["locale"]
        scope = retrieval.explicit_articles(question, case.get("context_record_id"))
        selected: list[dict[str, Any]] = (
            retrieval.scoped_hits(hits, question, locale, scope) if scope else hits
        )
        return selected, bool(scope)

    questions, provenance = replay_inputs()
    cases: dict[str, dict[str, Any]] = {}
    arms: dict[str, dict[str, Any]] = {}
    for path in paths:
        content = path.read_bytes()
        report = json.loads(content)
        for key, value in provenance.items():
            if report.get(key) != value:
                raise ValueError(
                    f"{path}: candidate export differs from current {key}; export again"
                )
        if report["semantic_pool"] != POOL or report["min_score"] != -1.0:
            raise ValueError(f"{path}: unexpected retrieval settings")
        arm = report["arm"]
        index_sha = report.get("index_sha256")
        if not isinstance(index_sha, str) or not re.fullmatch(
            r"[0-9a-f]{64}", index_sha
        ):
            raise ValueError(f"{path}: missing or invalid index_sha256; export again")
        if arm == "qwen" and index_sha != provenance["source_index"]["index_sha256"]:
            raise ValueError(
                f"{path}: Qwen index_sha256 differs from the current index; export again"
            )
        if arm in arms:
            raise ValueError(f"Repeated arm: {arm}")
        saved_cases_pre: list[dict[str, Any]] = report["cases"]
        ids = {row["id"] for row in saved_cases_pre}
        if len(ids) != len(saved_cases_pre) or ids != questions.keys():
            raise ValueError(
                f"{path}: expected all {len(questions)} benchmark questions exactly once"
            )
        arms[arm] = {
            "model": report["model"],
            "index_sha256": index_sha,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        saved_cases: list[dict[str, Any]] = report["cases"]
        for saved in saved_cases:
            case = questions[saved["id"]]
            question, locale = case["question"], case["locale"]
            if saved["locale"] != locale or not isinstance(
                saved["semantic_hits"], list
            ):
                raise ValueError(f"{case['id']}: missing semantic hits")
            with (
                patch.object(vector, "search", return_value=saved["semantic_hits"]),
                patch.object(search, "SEMANTIC_POOL", POOL),
            ):
                hits, mode = search.search_with_mode(question, locale, limit=80)
            if mode != "hybrid":
                raise ValueError(f"{case['id']}: expected hybrid retrieval")
            eligible, scoped = scoped_pool(case, hits)
            texts: list[str] = []
            for hit in eligible[:TOP]:
                hit_text: str = hit["title"]
                evidence_text: str = (
                    str(hit["evidence_text"])
                    if "evidence_text" in hit
                    else str(canonical([hit], str(locale))[0]["text"])
                )
                texts.append("\n".join(filter(None, (hit_text, evidence_text))))
            row = cases.setdefault(
                case["id"], {"case": case, "scoped": scoped, "arms": {}}
            )
            row["arms"][arm] = {
                "hits": eligible,
                "texts": texts,
                "baseline_ranks": saved["ranks"],
            }
    if not cases:
        raise ValueError("No benchmark candidates to replay")
    return {
        "arms": arms,
        "cases": cases,
        **provenance,
    }


def qwen_scorer(
    torch: Any,
    repo: str,
    revision: str,
    device: str,
    dtype: Any,
    batch_size: int,
) -> Callable[[str, list[str]], list[float]]:
    """Return the Qwen scorer for the current current rerank operation."""
    transformers = import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        repo, revision=revision, padding_side="left"
    )
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, dtype=dtype
        )
        .to(device)
        .eval()
    )
    system = (
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        'Note that the answer can only be "yes" or "no".'
    )
    prefix = tokenizer.encode(
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n",
        add_special_tokens=False,
    )
    suffix = tokenizer.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    yes = tokenizer.convert_tokens_to_ids("yes")
    no = tokenizer.convert_tokens_to_ids("no")
    instruction = (
        "Given a web search query, retrieve relevant passages that answer the query"
    )

    @torch.inference_mode()  # type: ignore[untyped-decorator]
    def score(query: str, docs: list[str]) -> list[float]:
        texts = [
            f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"
            for doc in docs
        ]
        ids = tokenizer(
            texts,
            truncation=True,
            max_length=MAX_LENGTH - len(prefix) - len(suffix),
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        ordered = sorted(range(len(ids)), key=lambda index: len(ids[index]))
        scores = [0.0] * len(docs)
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start : start + batch_size]
            inputs = tokenizer.pad(
                {"input_ids": [prefix + ids[i] + suffix for i in batch]},
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
            for i, value in zip(
                batch,
                (logits[:, yes].float() - logits[:, no].float()).cpu().tolist(),
                strict=True,
            ):
                scores[i] = value
        return scores

    return score


def score_pools(args: Any, pools: dict[str, Any]) -> dict[str, Any]:
    """Score the pools."""
    torch: Any = import_module("torch")
    torch.set_num_threads(4)
    repo, revision = MODELS[args.model]
    dtype = getattr(torch, args.dtype)
    score: Callable[[str, list[str]], list[float]]
    if args.model == "qwen-0.6b":
        score = qwen_scorer(torch, repo, revision, args.device, dtype, args.batch_size)
    else:
        CrossEncoder: Any = import_module("sentence_transformers").CrossEncoder
        model: Any = CrossEncoder(
            repo,
            revision=revision,
            device=args.device,
            max_length=MAX_LENGTH,
            activation_fn=torch.nn.Identity(),
            model_kwargs={"dtype": dtype, "use_safetensors": True},
        )

        def cross_encoder_score(query: str, docs: list[str]) -> list[float]:
            return (
                model.predict(
                    [(query, doc) for doc in docs],
                    batch_size=args.batch_size,
                    show_progress_bar=False,
                )
                .reshape(-1)
                .tolist()
            )

        score = cross_encoder_score

    cases: dict[str, dict[str, Any]] = {}
    for case_id, row in pools["cases"].items():
        docs = list(
            dict.fromkeys(doc for arm in row["arms"].values() for doc in arm["texts"])
        )
        started = time.perf_counter()
        values = score(row["case"]["question"], docs) if docs else []
        if len(values) != len(docs) or not all(
            math.isfinite(value) for value in values
        ):
            raise ValueError(f"{case_id}: invalid model scores")
        by_text = dict(zip(docs, values, strict=True))
        cases[case_id] = {
            "scores": {
                arm: [by_text[doc] for doc in data["texts"]]
                for arm, data in row["arms"].items()
            },
            "unique_pairs": len(docs),
            "elapsed_ms": round(1000 * (time.perf_counter() - started), 3),
        }
        if len(cases) % 10 == 0:
            print(f"{args.model}: {len(cases)}/{len(pools['cases'])}", flush=True)
    return {
        "model": args.model,
        "repo": repo,
        "revision": revision,
        "device": args.device,
        "dtype": args.dtype,
        "max_length": MAX_LENGTH,
        "batch_size": args.batch_size,
        "versions": {
            lib: version(lib)
            for lib in ("torch", "transformers", "sentence-transformers")
        },
        "cases": cases,
    }


def evaluate(pools: dict[str, Any], models: dict[str, Any]) -> dict[str, Any]:
    """Return the evaluate for the current current rerank operation."""
    from app.assistant import retrieval
    from experiments.embedding_benchmark.run import expectations
    from experiments.rag_ab.retrieval import stage

    questions, provenance = replay_inputs()
    for key, value in provenance.items():
        if pools.get(key) != value:
            raise ValueError(
                f"Frozen candidates no longer match current {key}; export and prepare again"
            )
    cases = pools["cases"]
    if cases.keys() != questions.keys() or any(
        row["case"] != questions[case_id] for case_id, row in cases.items()
    ):
        raise ValueError(
            "Frozen candidates do not cover the current benchmark questions"
        )

    rows: list[dict[str, Any]] = []
    for case_id, row in cases.items():
        case = row["case"]
        for arm, data in row["arms"].items():
            for model, report in models.items():
                hits = data["hits"]
                if report is not None:
                    scores = report["cases"][case_id]["scores"][arm]
                    if len(scores) != min(len(hits), TOP):
                        raise ValueError(f"{case_id}: missing scores for {model}")
                    ranked = sorted(
                        zip(scores, hits[:TOP], strict=True),
                        key=lambda pair: pair[0],
                        reverse=True,
                    )
                    hits = [hit for _, hit in ranked] + hits[TOP:]
                with (
                    patch.object(
                        retrieval, "search_with_mode", return_value=(hits, "hybrid")
                    ),
                    patch.object(retrieval, "scoped_hits", return_value=hits) as scope,
                ):
                    evidence = retrieval.evidence_for(
                        case["question"],
                        case["locale"],
                        prefer_article=case.get("requested_mode") == "article",
                        context_record_id=case.get("context_record_id"),
                    )
                if scope.called != row["scoped"]:
                    raise ValueError(
                        f"{case_id}: scope differs from the frozen pipeline"
                    )
                packed = [
                    {**item.reference(), "text": item.text}
                    for item in evidence.values()
                ]
                ranks = {
                    metric: stage(packed, groups)
                    for metric, groups in zip(
                        ("sources", "passages"), expectations(case), strict=True
                    )
                    if groups
                }
                if model == "off" and any(
                    r != data["baseline_ranks"][metric]["packed"]
                    for metric, r in ranks.items()
                ):
                    raise ValueError(
                        f"{arm}/{case_id}: current control differs from the original benchmark"
                    )
                rows.append(
                    {
                        "id": case_id,
                        "locale": case["locale"],
                        "arm": arm,
                        "model": model,
                        "ranks": ranks,
                        "scoped": row["scoped"],
                    }
                )

    metrics: dict[str, dict[str, Any]] = {}
    for arm in pools["arms"]:
        metrics[arm] = {}
        for model in models:
            selected: list[dict[str, Any]] = [
                row for row in rows if row["arm"] == arm and row["model"] == model
            ]
            metrics[arm][model] = {
                metric: {
                    locale: sum(
                        all(rank is not None for rank in row["ranks"][metric])
                        for row in selected
                        if metric in row["ranks"]
                        and (locale == "all" or row["locale"] == locale)
                    )
                    for locale in ("all", "ru", "en")
                }
                for metric in ("passages", "sources")
            }
    return {
        **provenance,
        "embedding_arms": pools["arms"],
        "metrics": metrics,
        "cases": rows,
    }


def main():
    """Parse options and run the current rerank command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--pools", type=Path, required=True)
    score_parser.add_argument("--model", choices=MODELS, required=True)
    score_parser.add_argument("--device", default="mps")
    score_parser.add_argument(
        "--dtype", choices=("float32", "bfloat16"), default="bfloat16"
    )
    score_parser.add_argument("--batch-size", type=int, default=8)
    evaluate_parser = commands.add_parser("evaluate")
    evaluate_parser.add_argument("--pools", type=Path, required=True)
    evaluate_parser.add_argument("--scores", type=Path, nargs="*", default=[])
    for command in (prepare_parser, score_parser, evaluate_parser):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score" and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "prepare":
        write_json(args.output, prepare(args.candidates))
        return
    source = args.pools.read_bytes()
    pools = json.loads(source)
    pools_sha = hashlib.sha256(source).hexdigest()
    if args.command == "score":
        result = score_pools(args, pools)
        result["pools_sha256"] = pools_sha
    else:
        models = {"off": None}
        rerankers = {}
        for path in args.scores:
            source = path.read_bytes()
            report = json.loads(source)
            model = report["model"]
            if (
                report["pools_sha256"] != pools_sha
                or model in models
                or (report["repo"], report["revision"]) != MODELS.get(model)
            ):
                raise ValueError(f"Incompatible or repeated score file: {path}")
            models[model] = report
            rerankers[model] = {
                **{
                    key: report[key]
                    for key in (
                        "repo",
                        "revision",
                        "device",
                        "dtype",
                        "max_length",
                        "batch_size",
                        "versions",
                    )
                },
                "scores_sha256": hashlib.sha256(source).hexdigest(),
            }
        result: dict[str, Any] = {
            "pools_sha256": pools_sha,
            "rerankers": rerankers,
            **evaluate(pools, models),
        }
        print(json.dumps(result["metrics"], indent=2))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
