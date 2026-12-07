"""Freeze a shared production RAG request for each benchmark case."""

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path

from app.api.routes.health import SemanticReadiness
from app.assistant.prompts import ANSWER_PROMPT
from app.assistant.service import prepare_answer
from app.catalog import storage, vector
from app.infra.files import checksum, write_json
from experiments.gigachat4.run import EVAL, digest, input_provenance, read_json
from experiments.rag_ab.live import run_batches
from experiments.rag_ab.retrieval import evidence_row

SUITES = {
    "astronomy": EVAL / "astronomy_v1_questions.json",
    "legacy": EVAL / "questions.json",
    "full": EVAL / "full_questions.json",
    "article": EVAL / "article_questions.json",
    "oae": EVAL / "oae_passage_questions.json",
    "ab": Path("experiments/rag_ab/questions.json"),
}
REPEATS = Path("experiments/rag_ab/repeat-cases.json")


def cases_for(suite: str, path: Path) -> list[dict]:
    if suite == "holdout":
        raw = [json.loads(line) for line in path.read_text().splitlines()]
    else:
        raw = read_json(path)["questions"]
    cases = []
    for row in raw:
        case = {
            "id": f"{suite}/{row['id']}",
            "question": row["question"],
            "locale": row["locale"],
            "requested_mode": row.get("requested_mode", "auto"),
        }
        if "context_record_id" in row:
            case["context_record_id"] = row["context_record_id"]
        cases.append(case)
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError(f"{suite}: duplicate IDs")
    return cases


def request_key(case: dict) -> str:
    return digest(
        [
            case["question"],
            case["locale"],
            case["requested_mode"],
            case.get("context_record_id"),
        ]
    )


async def snapshot(case: dict, key: str) -> dict:
    trace: dict = {}
    mode = case["requested_mode"]
    payload, evidence, scope = await prepare_answer(
        case["question"],
        mode,
        case["locale"],
        {"record_id": case.get("context_record_id")},
        trace=trace,
        allow_index_load=False,
    )
    if mode != "general" and trace.get("search_mode") != "hybrid":
        raise RuntimeError(f"{case['id']}: hybrid retrieval unavailable")
    return {
        "id": key,
        "payload": payload,
        "evidence": [evidence_row(name, item) for name, item in evidence.items()],
        "scope": {"record_ids": scope.record_ids, "unresolved": scope.unresolved}
        if scope
        else None,
        "retrieval_ms": trace["retrieval_ms"],
        "search_mode": trace.get("search_mode", "skipped"),
    }


async def freeze(
    out: Path, holdout: Path | None, previous: Path | None, concurrency: int
) -> None:
    paths = dict(SUITES)
    if holdout is not None:
        paths["holdout"] = holdout
    provenance = {
        "production": input_provenance(),
        "questions": {name: checksum(path) for name, path in paths.items()},
        "repeats": checksum(REPEATS),
        "previous": checksum(previous) if previous else None,
    }
    marker = out / "freeze-configuration.json"
    if marker.is_file() and read_json(marker) != provenance:
        raise ValueError("Frozen corpus, prompt, or suite changed")
    write_json(marker, provenance)
    base = [case for suite, path in paths.items() for case in cases_for(suite, path)]
    source_cases = {}
    for case in base:
        source_cases.setdefault(request_key(case), case)
    reused = {}
    if previous:
        old = read_json(previous)
        if (
            old["configuration"] != provenance["production"]
            or old["system"] != ANSWER_PROMPT
        ):
            raise ValueError("Previous benchmark inputs differ from production")
        cases_by_id = {case["id"]: case for case in base}
        for row in old["inputs"]:
            case_id = f"astronomy/{row['id']}"
            key = request_key(cases_by_id[case_id])
            reused[key] = {**row, "id": key}

    pending = [key for key in source_cases if key not in reused]
    if pending:
        corpus = await asyncio.to_thread(storage.corpus_version)
        await asyncio.to_thread(vector.probe, corpus)

    async def worker(key: str) -> dict:
        return await snapshot(source_cases[key], key)

    with SemanticReadiness().monitor() if pending else nullcontext():
        fresh = await run_batches(
            pending, worker, out / "freeze.jsonl", lambda row: row["id"], concurrency
        )
    requests = {**reused, **fresh}
    repeats = read_json(REPEATS)
    rows = [
        {"id": case["id"], "request": request_key(case), "replicate": 0}
        for case in base
    ]
    rows.extend(
        {"id": case["id"], "request": request_key(case), "replicate": replicate}
        for case in base
        if case["id"].startswith("ab/") and case["id"].split("/", 1)[1] in repeats
        for replicate in (1, 2)
    )
    if provenance["production"] != input_provenance():
        raise ValueError("Production inputs changed during freeze")
    write_json(
        out / "inputs.json",
        {
            "configuration": provenance,
            "system": ANSWER_PROMPT,
            "cases": rows,
            "requests": requests,
        },
    )
    print(
        f"{len(base)} cases, {len(requests)} unique requests, {len(rows) - len(base)} repeats"
    )


if __name__ == "__main__":
    import argparse

    from app.infra.config import load_env

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--reuse-astronomy", type=Path)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    load_env()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(freeze(args.out, args.holdout, args.reuse_astronomy, args.concurrency))
