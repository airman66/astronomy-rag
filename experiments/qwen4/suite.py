"""Freeze a shared production RAG request for each benchmark case."""

import asyncio
import fcntl
import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

from app.assistant.prompts import ANSWER_PROMPT
from app.assistant.service import prepare_answer
from app.catalog import bge
from app.catalog.embedding import ENCODING
from app.evaluation.artifacts import frozen_digest as digest
from app.evaluation.artifacts import read_json
from app.evaluation.checkpoint import run_batches
from app.evaluation.packed import evidence_row
from app.infra.files import checksum, write_json
from app.runtime import SemanticReadiness
from experiments.gigachat4.run import EVAL, input_provenance

SCHEMA_VERSION = 2
ASTRONOMY_RUBRIC = EVAL / "astronomy_v1_rubric.json"
SUITES = {
    "astronomy": EVAL / "astronomy_v1_questions.json",
    "legacy": EVAL / "questions.json",
    "full": EVAL / "full_questions.json",
    "article": EVAL / "article_questions.json",
    "oae": EVAL / "oae_passage_questions.json",
    "ab": Path("experiments/rag_ab/questions.json"),
}
REPEATS = Path("experiments/rag_ab/repeat-cases.json")


def cases_for(suite: str, path: Path) -> list[dict[str, Any]]:
    """Return the cases for for the current suite operation."""
    if suite == "holdout":
        raw: list[dict[str, Any]] = [
            json.loads(line) for line in path.read_text().splitlines()
        ]
    else:
        raw = read_json(path)["questions"]
    cases: list[dict[str, Any]] = []
    for row in raw:
        case: dict[str, Any] = {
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


def request_key(case: dict[str, Any]) -> str:
    """Return the request key for the current suite operation."""
    return digest(
        [
            case["question"],
            case["locale"],
            case["requested_mode"],
            case.get("context_record_id"),
        ]
    )


async def snapshot(case: dict[str, Any], key: str) -> dict[str, Any]:
    """Return the snapshot for the current suite operation."""
    trace: dict[str, Any] = {}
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


def reuse_astronomy(
    previous: Path,
    production: dict[str, Any],
    astronomy_questions_sha: str,
    base: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the reuse astronomy for the current suite operation."""
    old: dict[str, Any] = read_json(previous)
    old_configuration: dict[str, Any] = old.get("configuration") or {}
    old_production: dict[str, Any] = old_configuration.get("production") or {}
    if old_production.get("mechanical_schema_version") != SCHEMA_VERSION:
        raise ValueError(
            "--reuse-astronomy requires qwen4 inputs.json frozen under the current schema"
        )
    mismatch = sorted(
        key for key in production if old_production.get(key) != production[key]
    )
    if mismatch:
        raise ValueError(
            "--reuse-astronomy incompatible previous inputs: " + ", ".join(mismatch)
        )
    old_questions: dict[str, Any] = old_configuration.get("questions") or {}
    if old_questions.get("astronomy") != astronomy_questions_sha:
        raise ValueError("--reuse-astronomy: astronomy question set changed")
    if old.get("system") != ANSWER_PROMPT:
        raise ValueError("--reuse-astronomy incompatible system prompt")
    raw_requests = old.get("requests")
    raw_cases = old.get("cases")
    if not isinstance(raw_requests, dict) or not isinstance(raw_cases, list):
        raise ValueError("--reuse-astronomy requires a qwen4 v2 inputs.json")
    try:
        requests = cast("dict[str, dict[str, Any]]", raw_requests)
        cases = cast("list[dict[str, Any]]", raw_cases)
        well_formed = all(
            raw_requests[key] is value for key, value in requests.items()
        ) and all(
            isinstance(value, dict)
            for value in cast("list[Any]", raw_cases)
        )
    except TypeError as exc:
        raise ValueError("--reuse-astronomy requires a qwen4 v2 inputs.json") from exc
    if not well_formed:
        raise ValueError("--reuse-astronomy requires a qwen4 v2 inputs.json")
    cases_by_id: dict[str, dict[str, Any]] = {
        case["id"]: case for case in base if case["id"].startswith("astronomy/")
    }
    reused: dict[str, dict[str, Any]] = {}
    for case in cases:
        case_id = case["id"]
        if not case_id.startswith("astronomy/") or case["replicate"] != 0:
            continue
        if case_id not in cases_by_id:
            raise ValueError(f"--reuse-astronomy: unknown case {case_id}")
        request_id = case["request"]
        if request_id not in requests:
            raise ValueError(f"--reuse-astronomy: missing request {request_id}")
        key = request_key(cases_by_id[case_id])
        if key != request_id:
            raise ValueError(f"--reuse-astronomy: request key drifted for {case_id}")
        reused[key] = {**requests[request_id], "id": key}
    if not reused:
        raise ValueError("--reuse-astronomy: previous inputs contain no astronomy cases")
    return reused


async def freeze(
    out: Path, holdout: Path | None, previous: Path | None, concurrency: int
) -> None:
    """Return the freeze for the current suite operation."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".freeze.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"{out}: freeze already running") from exc
        try:
            await _freeze(out, holdout, previous, concurrency)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


async def _freeze(
    out: Path, holdout: Path | None, previous: Path | None, concurrency: int
) -> None:
    paths: dict[str, Path] = dict(SUITES)
    if holdout is not None:
        paths["holdout"] = holdout
    base_production = input_provenance()
    production: dict[str, Any] = {
        **base_production,
        "mechanical_schema_version": SCHEMA_VERSION,
        "encoder": ENCODING["model"],
        "encoder_revision": ENCODING["revision"],
        "encoder_dimension": ENCODING["dimension"],
        "rerank_enabled": bge.RERANK_ENABLED,
    }
    provenance = {
        "production": production,
        "questions": {name: checksum(path) for name, path in paths.items()},
        "rubrics": {"astronomy": checksum(ASTRONOMY_RUBRIC)},
        "repeats": checksum(REPEATS),
        "previous": checksum(previous) if previous else None,
    }
    provenance_questions = cast("dict[str, Any]", provenance["questions"])
    marker = out / "freeze-configuration.json"
    if marker.is_file() and read_json(marker) != provenance:
        raise ValueError("Frozen corpus, prompt, or suite changed")
    write_json(marker, provenance)
    base = [case for suite, path in paths.items() for case in cases_for(suite, path)]
    source_cases: dict[str, dict[str, Any]] = {}
    for case in base:
        source_cases.setdefault(request_key(case), case)
    reused: dict[str, dict[str, Any]] = {}
    if previous:
        reused = reuse_astronomy(
            previous,
            production,
            str(provenance_questions["astronomy"]),
            base,
        )

    pending = [key for key in source_cases if key not in reused]
    async def worker(key: str) -> dict[str, Any]:
        return await snapshot(source_cases[key], key)

    with ExitStack() as stack:
        if pending:
            runtime = SemanticReadiness()
            stack.callback(runtime.close)
            corpus = await asyncio.to_thread(runtime.corpus)
            await asyncio.to_thread(runtime.index.probe, corpus, encoder=runtime.encoder)
            stack.enter_context(runtime)
            stack.enter_context(runtime.request())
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
    if base_production != input_provenance():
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
