"""Full RU/EN assistant evaluation using the production orchestration.

The command is a thin scenario over :mod:`app.evaluation`: packing the evidence
snapshot, source checks and aggregates come from there, while this module owns
the case schema of a suite, the ``--check`` policy and the report layout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from app.assistant.client import AssistantNotConfigured, AssistantUnavailable, CompletionClient
from app.assistant.prompts import PROMPT_VERSION
from app.assistant.retrieval import evidence_for
from app.assistant.service import answer
from app.catalog import storage
from app.evaluation import (
    covers,
    env_path,
    evidence_rows,
    index_manifest_sha256,
    matches_source,
    passage_rank,
    percentile,
    suite_sha256,
    valid_sources,
)
from app.evaluation.response import evaluate_response as evaluate_response
from app.infra.config import assistant_deadline, load_env, release_directory
from app.infra.files import write_json
from app.llm.client import LLMClient
from app.llm.errors import LLMNotConfigured
from app.llm.profiles import LLMProfile, ProviderSettingsError

__all__ = [
    "covers",
    "evaluate_response",
    "evaluate_retrieval",
    "main",
    "matches_source",
    "passage_rank",
    "percentile",
    "price",
    "summarize",
    "valid_sources",
]

EVALUATION = env_path("eval", "assistant")


def _workspace() -> Path:
    """Local evaluation workspace: ``DATA_DIR``, never the read-only release.

    Reports and default suites live in the workspace even when the catalogue
    and index are read from a published release.
    """
    return Path(os.getenv("DATA_DIR", "data"))


def _optional_file(value: str) -> Path | None:
    """``--suite``/``--output`` value; an empty string means "use the default"."""
    return Path(value) if value else None


def _parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--suite", type=_optional_file, help="Question suite (JSON)")
    parser.add_argument("--output", type=_optional_file, help="Report path")
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Alternative .env read before settings; process variables still win",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help="Check evidence packing without LLM calls"
    )
    parser.add_argument(
        "--require-search-mode",
        choices=("hybrid", "lexical"),
        help="Reject retrieval executed in another mode",
    )
    parser.add_argument("--check", action="store_true", help="Exit with an error if any selected case fails")
    parser.add_argument("--case", action="append", help="Run only these case IDs")
    parser.add_argument("--limit", type=int, help="Run the first N selected cases")
    parser.add_argument("--input-usd", type=float, help="USD per million uncached input tokens")
    parser.add_argument("--output-usd", type=float, help="USD per million output tokens")
    parser.add_argument("--cached-input-usd", type=float, help="USD per million cached input tokens")
    return parser


def evaluate_retrieval(case: Mapping[str, Any]) -> dict[str, Any] | None:
    """Pack the evidence of one case without calling a model.

    ``None`` means the case asks for a general answer and names no evidence, so
    it has nothing to measure here.
    """
    mode = case.get("requested_mode", "auto")
    groups: list[list[str]] = [list(group) for group in case.get("evidence", [])]
    for fact in case.get("facts", []):
        groups.extend(list(group) for group in fact.get("evidence", []))
    passages = case.get("passages", [])
    has_expectations = bool(groups or passages)
    if mode == "general" and not has_expectations:
        return None
    trace: dict[str, Any] = {}
    evidence = (
        {}
        if mode == "general"
        else evidence_for(
            case["question"],
            case["locale"],
            prefer_article=mode == "article",
            context_record_id=case.get("context_record_id"),
            trace=trace,
        )
    )
    fragments = evidence_rows(evidence)
    sources = [item.reference() for item in evidence.values()]
    missing = [group for group in groups if not covers([group], sources)]
    ranks = [passage_rank(passage, fragments) for passage in passages]
    return {
        "id": case["id"],
        "evidence": sources,
        "missing_groups": missing,
        "passage_ranks": ranks,
        "missing_passages": [p for p, rank in zip(passages, ranks) if rank is None],
        "all_expected": (not missing and all(rank is not None for rank in ranks))
        if has_expectations
        else None,
        **trace,
    }


def price(
    usage: Mapping[str, Any],
    input_rate: float,
    output_rate: float,
    cached_rate: float | None,
    *,
    api_type: str = "openai_chat",
) -> float | None:
    """Estimated USD for one attempt under the CLI tariff.

    Returns ``None`` when the provider's usage cannot be priced unambiguously,
    for example a cache write on the messages protocol, which has its own rate.
    """
    if api_type == "ollama_chat":
        incoming, outgoing = usage.get("prompt_eval_count"), usage.get("eval_count")
        cached = usage.get("prompt_eval_cached_count", 0)
    elif api_type == "anthropic_messages":
        incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
        # Cache creation has its own tariff. The CLI has no cache write rate.
        if usage.get("cache_creation_input_tokens") not in (None, 0):
            return None
        cached = usage.get("cache_read_input_tokens")
        if cached is None:
            cached = 0
        if type(incoming) is not int or incoming < 0 or type(cached) is not int or cached < 0:
            return None
        incoming += cached
    else:
        prefix, output = ("input", "output") if api_type == "openai_responses" else ("prompt", "completion")
        incoming, outgoing = usage.get(f"{prefix}_tokens"), usage.get(f"{output}_tokens")
        details = usage.get(f"{prefix}_tokens_details")
        cached: object = (
            cast(dict[str, Any], details).get("cached_tokens", 0) if isinstance(details, dict) else 0
        )
        if api_type == "openai_chat":
            cached = usage.get("prompt_cache_hit_tokens", cached)
    if type(incoming) is not int or type(outgoing) is not int or min(incoming, outgoing) < 0:
        return None
    if type(cached) is not int or not 0 <= cached <= incoming or cached_rate is None:
        cached = 0
    return (
        (incoming - cached) * input_rate + cached * (cached_rate or 0) + outgoing * output_rate
    ) / 1_000_000


async def live_case(
    case: Mapping[str, Any],
    client: CompletionClient,
    args: argparse.Namespace,
    *,
    api_type: str,
) -> dict[str, Any]:
    """Call the assistant for one case and record its outcome, including failures."""
    started = time.perf_counter()
    trace: dict[str, Any] = {}
    row: dict[str, Any] = {
        "id": case["id"],
        "question": case["question"],
        "locale": case["locale"],
        "expected_modes": case["expected_modes"],
        "passed": False,
    }
    try:
        result = await asyncio.wait_for(
            answer(
                case["question"],
                case.get("requested_mode", "auto"),
                case["locale"],
                {"record_id": case["context_record_id"]} if "context_record_id" in case else None,
                client,
                trace=trace,
            ),
            timeout=assistant_deadline(),
        )
        row.update(result=result, **evaluate_response(case, result, trace["evidence"]))
    except AssistantNotConfigured:
        raise
    except (AssistantUnavailable, TimeoutError) as exc:
        row["error"] = str(exc) or type(exc).__name__
    row["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    row["retrieval_ms"] = trace.get("retrieval_ms")
    row["llm_ms"] = trace.get("llm_ms")
    row["search_mode"] = trace.get("search_mode")
    row["vector_hits"] = trace.get("vector_hits")
    row["usage"] = trace.get("usage", {})
    previous_usage = trace.get("previous_usage")
    if previous_usage is not None:
        row["previous_usage"] = previous_usage
    row["evidence"] = trace.get("evidence", [])
    if args.input_usd is not None and args.output_usd is not None:
        attempts = [row["usage"]] if previous_usage is None else [previous_usage, row["usage"]]
        costs = [
            price(usage, args.input_usd, args.output_usd, args.cached_input_usd, api_type=api_type)
            for usage in attempts
        ]
        row["estimated_cost_usd"] = None if None in costs else sum(cost for cost in costs if cost is not None)
    return row


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate live rows; every selected case stays in each denominator."""
    good = sum(bool(row["passed"]) for row in rows)
    times = [float(row["latency_ms"]) for row in rows]
    facts = [ok for row in rows for ok in row.get("facts", {}).values()]
    costs = [cost for row in rows if (cost := row.get("estimated_cost_usd")) is not None]
    total = sum(costs) if len(costs) == len(rows) else None
    return {
        "cases": len(rows),
        "passed": good,
        "mode_correct": sum(row.get("mode_correct", False) for row in rows),
        "coverage_correct": sum(row.get("coverage_correct", False) for row in rows),
        "sources_valid": sum(row.get("source_valid", False) for row in rows),
        "facts_verified": sum(facts),
        "facts_checked": len(facts),
        "errors": sum("error" in row for row in rows),
        "p50_ms": percentile(times, 0.5),
        "p95_ms": percentile(times, 0.95),
        "estimated_total_usd": total,
        "estimated_usd_per_1000_valid": 1000 * total / good if total is not None and good else None,
        "confusion": {
            expected: dict(
                Counter(
                    row.get("result", {}).get("mode", "error")
                    for row in rows
                    if row["expected_modes"][0] == expected
                )
            )
            for expected in sorted({row["expected_modes"][0] for row in rows})
        },
    }


def _params(profile: LLMProfile) -> dict[str, Any]:
    """Profile parameters as plain JSON values; they come from environment JSON."""
    return profile.params


def _thinking_type(profile: LLMProfile) -> str:
    params = _params(profile)
    thinking = params.get("thinking")
    template = params.get("chat_template_kwargs")
    thinking_type: object = cast(dict[str, Any], thinking).get("type") if isinstance(thinking, dict) else None
    if isinstance(template, dict) and "enable_thinking" in template:
        thinking_type = "enabled" if cast(dict[str, Any], template)["enable_thinking"] else "disabled"
    effort = _effort(profile)
    if thinking_type is None and effort == "none":
        thinking_type = "disabled"
    return thinking_type if isinstance(thinking_type, str) else "default"


def _effort(profile: LLMProfile) -> object:
    """The reasoning effort a profile reports, in the field its protocol uses."""
    params = _params(profile)
    reasoning = params.get("reasoning")
    effort: object = (
        cast(dict[str, Any], reasoning).get("effort")
        if isinstance(reasoning, dict)
        else params.get("reasoning_effort")
    )
    return params.get("think") if profile.api_type == "ollama_chat" else effort


def _reasoning_effort(profile: LLMProfile) -> str | bool | None:
    effort = _effort(profile)
    return effort if isinstance(effort, (str, bool)) else None


def _retrieval_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evidence metrics of a retrieval-only run.

    ``evidence_cases`` counts cases with at least one criterion; the passage
    denominator is the number of required passages, using the experiment's own
    convention (``mm`` in ``config/chunk_config.json``) of one quarantine-robust
    sampling per required passage with ten-request windows.
    """
    ranks = [rank for row in rows for rank in row["passage_ranks"]]
    return {
        "cases": len(rows),
        "evidence_cases": sum(row["all_expected"] is not None for row in rows),
        "with_all_evidence": sum(row["all_expected"] is True for row in rows),
        "passages_checked": len(ranks),
        "passages_found": sum(rank is not None for rank in ranks),
        "passage_mrr": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 4) if ranks else None,
    }


def _search_metrics(rows: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    retrieval_ids = {case["id"] for case in cases if case.get("requested_mode") != "general"}
    searched = {row["id"]: row for row in rows if row["id"] in retrieval_ids}
    search_modes = Counter(
        searched.get(case_id, {}).get("search_mode") or "missing" for case_id in retrieval_ids
    )
    return {
        "search_modes": dict(search_modes),
        "with_vector_hits": sum(bool(row.get("vector_hits")) for row in searched.values()),
    }


async def main() -> None:
    """Run the suite selected by the command line and write its report."""
    parser = _parser(__doc__ or "")
    args = parser.parse_args()
    if (args.input_usd is None) != (args.output_usd is None) or any(
        not math.isfinite(rate) or rate < 0
        for rate in (args.input_usd, args.output_usd, args.cached_input_usd)
        if rate is not None
    ):
        parser.error("Provide both non-negative finite input and output prices")
    load_env(args.env_file)
    config = storage.CatalogueConfig.from_environment(release_directory())
    with storage.use_catalogue(config):
        await _run(args, parser)


async def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    evaluation = _workspace() / "eval" / "assistant"
    suite = args.suite or evaluation / "full_questions.json"
    source = suite.read_bytes()
    cases: list[dict[str, Any]] = json.loads(source)["questions"]
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]
        if set(args.case) - {case["id"] for case in cases}:
            parser.error("Unknown case ID")
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]
    if not cases:
        parser.error("No cases selected")

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_version": PROMPT_VERSION,
        "suite_sha256": suite_sha256(source),
        "index_sha256": index_manifest_sha256(storage.catalogue().data),
    }
    rows: list[dict[str, Any]] = []
    run_metrics: dict[str, Any]
    if args.retrieval_only:
        for case in cases:
            if (row := evaluate_retrieval(case)) is not None:
                rows.append(row)
        run_metrics = _retrieval_metrics(rows)
    else:
        client = LLMClient()
        try:
            try:
                profile = client.validate()
                assistant_deadline()
            except (LLMNotConfigured, ProviderSettingsError, ValueError) as exc:
                parser.error(str(exc))
            thinking_type = _thinking_type(profile)
            report.update(
                provider=profile.provider,
                model=profile.model,
                api_type=profile.api_type,
                max_tokens=profile.max_tokens,
                thinking=thinking_type,
                reasoning_effort=_reasoning_effort(profile),
                pricing={
                    "input": args.input_usd,
                    "output": args.output_usd,
                    "cached_input": args.cached_input_usd,
                },
            )
            for case in cases:
                try:
                    rows.append(await live_case(case, client, args, api_type=profile.api_type))
                except AssistantNotConfigured as exc:
                    report["aborted"] = str(exc)
                    break
                print(
                    case["id"], "PASS" if rows[-1]["passed"] else "FAIL", round(rows[-1]["latency_ms"]), "ms"
                )
        finally:
            await client.aclose()
        run_metrics = summarize(rows) if rows else {"cases": 0}
    run_metrics.update(_search_metrics(rows, cases))
    report.update(metrics=run_metrics, results=rows)
    output = args.output or evaluation / (
        "full_retrieval_report.json" if args.retrieval_only else "full_report.json"
    )
    write_json(output, report)
    print(json.dumps(run_metrics, ensure_ascii=False))
    if "aborted" in report:
        raise SystemExit(report["aborted"])
    _exit_status(args, rows, run_metrics, output)


def _exit_status(
    args: argparse.Namespace,
    rows: Sequence[Mapping[str, Any]],
    run_metrics: Mapping[str, Any],
    output: Path,
) -> None:
    """Report failures and choose the exit code.

    ``--check`` needs at least one graded criterion. ``--retrieval-only`` grades
    evidence coverage; a suite without any evidence expectation is a diagnostic
    run and is accepted only without ``--check``.
    """
    if args.require_search_mode and set(run_metrics.get("search_modes", {})) != {args.require_search_mode}:
        raise SystemExit(f"Required {args.require_search_mode} search for every retrieval case. See {output}")
    if args.retrieval_only and args.check and not run_metrics.get("evidence_cases"):
        raise SystemExit(
            f"Evaluation check failed: no graded criteria in {len(rows)} selected cases. See {output}"
        )
    if not args.check:
        return
    outcome = "all_expected" if args.retrieval_only else "passed"
    failures = [row for row in rows if row.get(outcome) is False]
    for row in failures:
        if args.retrieval_only:
            print(row["id"], "missing", row["missing_groups"], row["missing_passages"])
    if not rows or failures:
        ids = ", ".join(str(row["id"]) for row in failures) or "no cases"
        raise SystemExit(f"Evaluation check failed for {ids}. See {output}")


if __name__ == "__main__":
    asyncio.run(main())
