"""Replay frozen dense candidates through the November MiniLM retrieval pipeline."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(questions, report, sidecar_url, evaluate_retrieval, vector):
    candidates = {row["id"]: row for row in report["cases"]}
    if list(candidates) != [case["id"] for case in questions]:
        raise ValueError("Candidate IDs and order must match the suite")

    def semantic(query, locale, limit, **_):
        if (query, locale) != (case["question"], case["locale"]):
            raise ValueError("Historical pipeline requested a different query")
        if candidate["locale"] != locale or not isinstance(
            candidate["semantic_hits"], list
        ):
            raise ValueError("Missing or mislabeled semantic candidates")
        return candidate["semantic_hits"][:limit]

    rows = []
    with (
        patch.dict(os.environ, {"ASSISTANT_RERANKER_URL": sidecar_url}),
        patch.object(vector, "search", side_effect=semantic),
    ):
        for case in questions:
            candidate = candidates[case["id"]]
            started = time.perf_counter()
            row = evaluate_retrieval(case)
            if (
                row["search_mode"] != "hybrid"
                or row["reranker"]["status"] == "fallback"
            ):
                raise ValueError(
                    f"{case['id']}: {row['search_mode']} / {row['reranker']}"
                )
            rows.append(
                {
                    **row,
                    "locale": case["locale"],
                    "replay_ms": round(1000 * (time.perf_counter() - started), 3),
                }
            )
    return rows


def summary(rows, percentile):
    return {
        label: {
            "cases": len(batch),
            "exact": sum(row["all_expected"] for row in batch),
            "p50_ms": percentile([row["replay_ms"] for row in batch], 0.5),
            "p95_ms": percentile([row["replay_ms"] for row in batch], 0.95),
            "reranker": dict(Counter(row["reranker"]["status"] for row in batch)),
        }
        for label, batch in [
            ("all", rows),
            *(
                (locale, [row for row in rows if row["locale"] == locale])
                for locale in sorted({row["locale"] for row in rows})
            ),
        ]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline", type=Path, required=True, help="Checkout or archive of 080ca6d"
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("data/eval/assistant/oae_passage_questions.json"),
    )
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument(
        "--reranker-url", required=True, help="Local MiniLM /rerank endpoint"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pipeline = args.pipeline.resolve()
    sys.path.insert(0, str(pipeline))
    os.environ["SEMANTIC_POOL"] = "40"

    from app.catalog import storage, vector
    from app.infra.files import write_json
    from scripts.evaluation.retrieval import evaluate_retrieval, percentile

    with urlopen(
        args.reranker_url.rsplit("/", 1)[0] + "/health", timeout=5
    ) as response:
        reranker = json.load(response)
    if reranker != {
        "status": "ok",
        "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "revision": "1427fd652930e4ba29e8149678df786c240d8825",
    }:
        raise ValueError(f"Unexpected reranker: {reranker}")

    manifest = json.loads((storage.DATA / "index" / "index-manifest.json").read_bytes())
    storage.ensure_database()
    if storage.corpus_version() != manifest["corpus_sha256"]:
        raise ValueError("Catalogue does not match the index")
    report = json.loads(args.candidates.read_bytes())
    suite = json.loads(args.suite.read_bytes())["questions"]
    suite_sha = digest(args.suite)
    if (
        suite_sha not in report["suite_sha256"].values()
        or report["chunks_sha256"] != manifest["chunks_sha256"]
    ):
        raise ValueError("Candidates use a different suite or corpus")
    if report["semantic_pool"] != 40:
        raise ValueError("Expected the historical top-40 dense pool")

    result = {
        "arm": report["arm"],
        "model": report["model"],
        "min_score": report["min_score"],
        "chunks_sha256": report["chunks_sha256"],
        "suite_sha256": suite_sha,
        "reranker": reranker,
        "pipeline_sha256": {
            name: digest(pipeline / name)
            for name in (
                "app/assistant/retrieval.py",
                "app/catalog/search.py",
                "scripts/evaluation/retrieval.py",
                "scripts/reranker_sidecar.py",
            )
        },
        "variants": {},
    }
    for label, url in (("off", ""), ("on", args.reranker_url)):
        rows = evaluate(suite, report, url, evaluate_retrieval, vector)
        metrics = summary(rows, percentile)
        result["variants"][label] = {"metrics": metrics, "cases": rows}
        print(label, metrics, flush=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
