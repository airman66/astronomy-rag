"""Opens-only provider launcher over the shared ``app.llm`` transport.

One profile, chosen by ``--provider`` or ``ASSISTANT_PROVIDER``, answers the
public full-suite sample. ``prepare_answer`` packs each case once, the launcher
freezes that payload and prompt, calls the model exactly once per case, and
renders the reply with the production ``render`` over the same evidence. A
second profile runs over byte-identical frozen inputs; a drift in the system or
payload hash stops the comparison before another provider call.

Checkpoint rows are plain JSON keyed by ``row["id"]`` and hold volumes only:
statuses, timings, tokens, cache counters, reported cost and the attempt
denominator. Raw requests, prompts, headers, proxy settings, reasoning text and
secrets never reach a row or a summary.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from app.assistant.client import AssistantUnavailable, Completion
from app.assistant.prompts import ANSWER_PROMPT, PROMPT_VERSION
from app.assistant.service import ModelReply, prepare_answer, prompt_for, prompt_version_for, render
from app.evaluation import digest, index_manifest_sha256, percentile, suite_sha256
from app.evaluation.checkpoint import run_batches
from app.infra.config import assistant_deadline, data_directory, load_env
from app.infra.files import write_json
from app.llm.client import CompletionClient, LLMClient
from app.llm.errors import LLMNotConfigured
from app.llm.profiles import LLMProfile, profile_from_env
from app.llm.wire import build_transport
from scripts.evaluation.retrieval import price

SCHEMA_VERSION = 1
PHASE = "answer-quality-opens"
CONCURRENCY = 2
OUTPUT_DIR = Path("experiments/answer_quality/out")
NOISY_LOGGERS = ("httpx", "httpcore", "app.llm.transport")

FIXED_TRANSPORTS: dict[str, frozenset[str]] = {
    "deepseek": frozenset({"openai_responses"}),
    "openrouter": frozenset({"openai_chat"}),
    "ollama": frozenset({"openai_responses", "openai_chat", "ollama_chat"}),
}

SAFE_SETTINGS = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
    "thinking",
    "think",
    "reasoning",
)

KNOWN_IDS: tuple[str, ...] = (
    "term-exoplanet-ru",
    "term-light-year-en",
    "term-dark-matter-ru",
    "term-redshift-en",
    "article-exoplanet-detection-ru",
    "article-stellar-magnitudes-en",
    "explain-no-article-ru",
    "explain-gravity-en",
    "general-1-ru",
    "general-1-en",
    "partial-ru",
    "insufficient-en",
)

Status = Literal["ok", "schema", "unfinished", "not_configured", "error"]
ERROR_CLASSES = {
    "schema": "SchemaError",
    "unfinished": "UnfinishedAnswer",
    "not_configured": "LLMNotConfigured",
    "error": "LLMUnavailable",
}


class ProfileGuardError(ValueError):
    """The selected profile is outside its fixed transport or exact route."""


class FrozenInputError(ValueError):
    """A comparison input drifted from the frozen hash or between profiles."""


@dataclass(frozen=True)
class Case:
    """Public question selected for a profile comparison."""

    id: str
    question: str
    locale: str
    mode: str
    context_record_id: str | None = None


@dataclass(frozen=True)
class Frozen:
    """The exact bytes every profile sends, plus the ordered citations."""

    id: str
    prepared_sha256: str
    payload_sha256: str
    system_sha256: str
    payload: dict[str, object] = field(repr=False)
    evidence: dict[str, Any] = field(repr=False, default_factory=dict)
    citations: tuple[str, ...] = ()
    scope: Any = field(repr=False, default=None)


@dataclass(frozen=True)
class Priced:
    """Per-million-token rates for one pinned profile."""

    input_usd: float
    output_usd: float
    cached_input_usd: float | None = None


def _context_record_id(row: Mapping[str, Any]) -> str | None:
    """Read the explicit page hint from the question itself."""
    record = row.get("context_record_id")
    return record if isinstance(record, str) and record else None


def known_cases(known: Sequence[str] | None, questions: Sequence[Mapping[str, Any]]) -> list[Case]:
    """Known public cases in list order; an override must exist and be unique."""
    ids = tuple(known) if known else KNOWN_IDS
    if not ids or not all(str(case_id).strip() for case_id in ids):
        raise ValueError("The known ID list must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError("The known ID list contains duplicates")
    by_id = {str(row["id"]): row for row in questions}
    missing = [case_id for case_id in ids if case_id not in by_id]
    if missing:
        raise ValueError(f"Unknown known IDs: {', '.join(missing)}")
    cases = [
        Case(
            id=case_id,
            question=str(by_id[case_id]["question"]),
            locale=str(by_id[case_id]["locale"]),
            mode=str(by_id[case_id].get("requested_mode", "auto")),
            context_record_id=_context_record_id(by_id[case_id]),
        )
        for case_id in ids
    ]
    for case in cases:
        if not case.question.strip():
            raise ValueError(f"Case {case.id} has an empty question")
        if case.locale not in ("ru", "en"):
            raise ValueError(f"Case {case.id} has an unsupported locale")
    return cases


def _canonical(value: Mapping[str, Any]) -> dict[str, object]:
    return {key: value[key] for key in sorted(value)}


def freeze(
    case: Case,
    payload: Mapping[str, object],
    evidence: Mapping[str, Any],
    scope: Any,
    *,
    system: str | None = None,
) -> Frozen:
    """Bind one prepared case to the bytes that every profile receives."""
    canonical = _canonical(payload)
    if system is None:
        system = prompt_for(prompt_version_for(canonical))
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return Frozen(
        id=case.id,
        prepared_sha256=digest(canonical),
        payload_sha256=hashlib.sha256(encoded).hexdigest(),
        system_sha256=digest(system),
        payload=canonical,
        evidence=dict(evidence),
        citations=tuple(getattr(scope, "record_ids", ()) or ()),
        scope=scope,
    )


def manifest_sha256(frozen: Sequence[Frozen], *, system: str = ANSWER_PROMPT) -> str:
    """System prompt plus every prepared request, as one frozen identity."""
    if all(item.system_sha256 == digest(system) for item in frozen):
        return digest(
            {"system_sha256": digest(system), "requests": {item.id: item.prepared_sha256 for item in frozen}}
        )
    return digest(
        {
            "schema_version": 2,
            "system_sha256": digest(system),
            "requests": {item.id: [item.prepared_sha256, item.system_sha256] for item in frozen},
        }
    )


def check_frozen(
    frozen: Sequence[Frozen], shared: Mapping[str, Frozen], *, inputs_sha256: str | None
) -> None:
    """Refuse a comparison whose inputs drifted from the shared freeze."""
    if set(shared) != {item.id for item in frozen}:
        raise FrozenInputError("The shared inputs do not cover exactly the selected cases")
    for item in frozen:
        peer = shared[item.id]
        if (peer.system_sha256, peer.payload_sha256) != (item.system_sha256, item.payload_sha256):
            raise FrozenInputError(f"Case {item.id} drifted from the frozen inputs")
    if inputs_sha256 is not None and manifest_sha256(frozen) != inputs_sha256:
        raise FrozenInputError("The frozen inputs differ from --inputs-sha256")


def _safe(value: object) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _value(value: object) -> str:
    if isinstance(value, dict):
        inner = cast(dict[str, Any], value)
        return ", ".join(f"{key}={_value(inner[key])}" for key in sorted(inner)) or "{}"
    if isinstance(value, list):
        return "[" + ", ".join(_value(item) for item in cast(list[object], value)) + "]"
    return str(value) if _safe(value) else type(value).__name__


def reasoning_effort(params: Mapping[str, Any]) -> str | None:
    """The requested reasoning level, in the field its protocol uses."""
    reasoning = params.get("reasoning")
    if isinstance(reasoning, dict) and "effort" in reasoning:
        return _value(cast(dict[str, Any], reasoning)["effort"])
    for name in ("reasoning_effort", "think"):
        if name in params:
            return _value(params[name])
    return None


def profile_view(profile: LLMProfile) -> dict[str, Any]:
    """The request shape as configured, without endpoint, key, proxy or header."""
    params = dict(profile.params)
    thinking = params.get("thinking")
    kind = thinking.get("type") if isinstance(thinking, dict) else None
    route = params.get("provider")
    view: dict[str, Any] = {
        "provider": profile.provider,
        "api_type": profile.api_type,
        "model": profile.model,
        "max_tokens": profile.max_tokens,
        "thinking": _value(kind) if kind is not None else "default",
        "reasoning_effort": reasoning_effort(params),
        "sampling": f"temperature={params['temperature']}" if "temperature" in params else "provider default",
        "settings": {name: _value(params.get(name, "default")) for name in SAFE_SETTINGS},
        "retry_json": profile.retry_json,
        "profile_sha256": digest(
            {
                "provider": profile.provider,
                "api_type": profile.api_type,
                "model": profile.model,
                "max_tokens": profile.max_tokens,
                "params": _canonical(params),
                "retry_json": profile.retry_json,
            }
        ),
    }
    if isinstance(route, dict):
        only = route.get("only")
        view["route"] = {
            "only": list(only) if isinstance(only, list) else _value(only),
            "allow_fallbacks": route.get("allow_fallbacks"),
            "require_parameters": route.get("require_parameters"),
        }
    return view


def guard_profile(profile: LLMProfile) -> None:
    """Reject a transport the provider does not implement or an unpinned route."""
    if not profile.model:
        raise ProfileGuardError("The selected profile has no model")
    allowed = FIXED_TRANSPORTS.get(profile.provider)
    if allowed is not None and profile.api_type not in allowed:
        raise ProfileGuardError(f"{profile.provider} must use {' or '.join(sorted(allowed))}")
    if profile.provider == "openrouter":
        route = profile.params.get("provider")
        if not isinstance(route, dict):
            raise ProfileGuardError("openrouter requires the OPENROUTER_ROUTE params")
        only = route.get("only")
        if not (isinstance(only, list) and len(only) == 1 and route.get("allow_fallbacks") is False):
            raise ProfileGuardError("openrouter requires OPENROUTER_ROUTE with allow_fallbacks=false")


def _reasoning_tokens(usage: Mapping[str, Any]) -> bool:
    details = usage.get("completion_tokens_details")
    tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return isinstance(tokens, int) and tokens > 0


def _safe_error(exc: BaseException) -> dict[str, Any]:
    """Public class and HTTP status for a failed call; never its message."""
    if isinstance(exc, LLMNotConfigured):
        status: int | None = getattr(exc, "status", None)
        if status is not None:
            return {"status": "error", "error": f"HTTP {status}", "error_class": "LLMUnavailable"}
        return {
            "status": "not_configured",
            "error": ERROR_CLASSES["not_configured"],
            "error_class": "LLMNotConfigured",
        }
    if isinstance(exc, AssistantUnavailable):
        status = getattr(exc, "status", None)
        if getattr(exc, "schema", False):
            return {"status": "schema", "error": ERROR_CLASSES["schema"], "error_class": "SchemaError"}
        kind = "error" if status is not None else "unfinished"
        text = f"HTTP {status}" if status is not None else ERROR_CLASSES["unfinished"]
        return {"status": kind, "error": text, "error_class": ERROR_CLASSES[kind]}
    return {"status": "error", "error": ERROR_CLASSES["error"], "error_class": "LLMUnavailable"}


def run_one(
    client: CompletionClient,
    case: Case,
    frozen: Frozen,
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    """One frozen answer call; returns the JSON checkpoint row.

    The model is asked exactly once, even when its reply is outside the schema:
    the row then says ``schema`` and keeps the usage the provider reported.
    """
    return asyncio.run(_run_one_async(client, case, frozen, deadline=deadline))


async def _run_one_async(
    client: CompletionClient,
    case: Case,
    frozen: Frozen,
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    """One frozen answer call on the shared loop; returns the JSON row."""
    if case.id != frozen.id:
        raise FrozenInputError(f"{case.id} does not match frozen case {frozen.id}")
    row: dict[str, Any] = {
        "id": case.id,
        "status": "error",
        "recording": "failed",
        "error": ERROR_CLASSES["error"],
        "error_class": "LLMUnavailable",
        "llm_ms": 0.0,
        "answer_mode": None,
        "coverage": None,
        "citations": list(frozen.citations),
        "payload_sha256": frozen.payload_sha256,
        "system_sha256": frozen.system_sha256,
        "provider": None,
        "api_type": None,
        "reported_model": None,
        "finish_reason": None,
        "reasoning_observed": False,
        "usage": {},
        "previous_usage": None,
        "attempts": 1,
    }
    started = time.perf_counter()
    try:
        result, completion = await asyncio.wait_for(
            _answer(client, case, frozen), timeout=deadline or assistant_deadline()
        )
    except FrozenInputError:
        raise
    except (asyncio.TimeoutError, TimeoutError):
        row.update(status="unfinished", error=ERROR_CLASSES["unfinished"], error_class="TimeoutError")
    except Exception as exc:  # noqa: BLE001 - reduced to a public class and status below
        failure = _safe_error(exc)
        row.update(failure)
        usage = getattr(exc, "usage", None)
        if isinstance(usage, dict) and usage:
            row.update(recording="answered", usage=usage, previous_usage=getattr(exc, "previous_usage", None))
        elif failure["status"] != "not_configured":
            # The request was sent: an HTTP 429 or a transport failure is still a call,
            # only its usage and therefore its cost are unknown.
            row["recording"] = "attempted"
    else:
        row.update(
            status="ok",
            recording="answered",
            error="",
            error_class="",
            answer_mode=result.get("mode"),
            coverage=result.get("coverage"),
            citations=[str(item.get("record_id")) for item in cast(list, result.get("sources", []))],
            provider=completion.provider,
            api_type=completion.api_type,
            reported_model=completion.model,
            reasoning_observed=_reasoning_tokens(completion.usage),
            usage=completion.usage,
            previous_usage=completion.previous_usage,
        )
    finally:
        row["llm_ms"] = round((time.perf_counter() - started) * 1000, 3)
    if row["previous_usage"] is not None:
        row["attempts"] = 2
    return row


async def _answer(client: CompletionClient, case: Case, frozen: Frozen) -> tuple[dict[str, Any], Completion]:
    """Send the frozen request once and render it on the frozen evidence."""
    version = prompt_version_for(frozen.payload)
    system = prompt_for(version)
    if digest(system) != frozen.system_sha256:
        raise FrozenInputError(f"Case {frozen.id} changed the system prompt")
    completion = await client.complete(system, dict(frozen.payload))
    try:
        reply = ModelReply.model_validate(completion.data)
    except ValueError as exc:
        raise _SchemaError(completion) from exc
    result = render(
        reply,
        reply.blocks,
        cast("Any", case.mode),
        case.locale,
        frozen.evidence,
        completion.model,
        question=case.question,
        article_scope=frozen.scope,
        prompt_version=version,
        provider=completion.provider,
        api_type=completion.api_type,
    )
    return result, completion


class _SchemaError(AssistantUnavailable):
    """A replied answer outside the production schema; its usage is kept."""

    def __init__(self, completion: Completion) -> None:
        super().__init__(ERROR_CLASSES["schema"], usage=completion.usage)
        self.schema = True


def usage_row(row: Mapping[str, Any]) -> dict[str, int]:
    """Prompt, completion, total, cache-hit and reasoning tokens of every attempt."""
    totals: Counter[str] = Counter()
    previous = row.get("previous_usage")
    usages = [row.get("usage") or {}] if not previous else [previous, row.get("usage") or {}]
    for usage in usages:
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens"):
            value = usage.get(name)
            if isinstance(value, int):
                totals[name] += value
        details = usage.get("completion_tokens_details")
        tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
        if isinstance(tokens, int):
            totals["reasoning_tokens"] += tokens
    return dict(totals)


def _cost(row: Mapping[str, Any], priced: Priced | None, *, api_type: str) -> float | None:
    if priced is None or row["recording"] != "answered":
        return None
    previous = row.get("previous_usage")
    usages = [row.get("usage") or {}] if not previous else [previous, row.get("usage") or {}]
    costs = [
        price(usage, priced.input_usd, priced.output_usd, priced.cached_input_usd, api_type=api_type)
        for usage in usages
    ]
    if not costs or any(cost is None for cost in costs):
        return None
    return round(sum(cast(float, cost) for cost in costs), 8)


def _cached(row: Mapping[str, Any]) -> int:
    total = 0
    previous = row.get("previous_usage")
    for usage in [row.get("usage") or {}] if not previous else [previous, row.get("usage") or {}]:
        for name in ("input_tokens_details", "prompt_tokens_details"):
            details = usage.get(name)
            value = details.get("cached_tokens") if isinstance(details, dict) else None
            if isinstance(value, int):
                total += value
    return total


def summarize(
    rows: Sequence[Mapping[str, Any]], profile: LLMProfile, *, priced: Priced | None = None
) -> dict[str, Any]:
    """Aggregate one profile; every selected row stays in the denominator.

    ``answered`` counts rows with an ``ok`` result and ``failed`` the rest, so
    both always sum to ``cases``. ``attempts`` counts every call that reached
    the provider, including an HTTP 429 or transport failure that reported no
    usage; only ``not_configured`` (refused before any request) is excluded.
    Cost is priced over every called attempt and never as zero for an unknown:
    an HTTP 429 or transport failure that reported no usage stays in
    ``unknown_rows`` and forces ``complete`` to false.
    """
    ok = [row for row in rows if row["status"] == "ok"]
    called = [row for row in rows if row["status"] != "not_configured"]
    costs = [_cost(row, priced, api_type=profile.api_type) for row in called]
    measured = [cost for cost in costs if cost is not None]
    return {
        "cases": len(rows),
        "answered": len(ok),
        "failed": len(rows) - len(ok),
        "attempts": sum(cast(int, row["attempts"]) for row in called),
        "attempt_denominator": len(rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "errors_by_class": dict(
            sorted(Counter(row["error_class"] for row in rows if row["error_class"]).items())
        ),
        "reported_models": dict(
            sorted(Counter(row["reported_model"] for row in rows if row["reported_model"]).items())
        ),
        "answers_by_mode": dict(
            sorted(Counter(row["answer_mode"] for row in ok if row["answer_mode"]).items())
        ),
        "answers_by_coverage": dict(
            sorted(Counter(row["coverage"] for row in ok if row["coverage"]).items())
        ),
        "citations": sum(len(row["citations"]) for row in ok),
        "reasoning_observed": sum(bool(row["reasoning_observed"]) for row in rows),
        "llm_p50_ms": percentile([float(row["llm_ms"]) for row in ok], 0.5),
        "llm_p95_ms": percentile([float(row["llm_ms"]) for row in ok], 0.95),
        "usage": _totals(rows),
        "cache": {
            "prompt_cache_hit_tokens": sum(usage_row(row).get("prompt_cache_hit_tokens", 0) for row in rows),
            "cached_input_tokens": sum(_cached(row) for row in rows if row["recording"] == "answered"),
        },
        "cost_usd": {
            "reported": round(sum(measured), 8) if measured else None,
            "rows_priced": len(measured),
            "unknown_rows": len(called) - len(measured),
            "complete": bool(called) and len(measured) == len(called),
        },
        "profile": {
            "provider": profile.provider,
            "api_type": profile.api_type,
            "model": profile.model,
            "max_tokens": profile.max_tokens,
        },
    }


def _totals(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for row in rows:
        for name, value in usage_row(row).items():
            totals[name] += value
    return dict(totals)


def provenance(
    profile: LLMProfile,
    cases: Sequence[Case],
    frozen: Sequence[Frozen],
    suite_digest: str,
) -> dict[str, Any]:
    """Inputs compared byte-for-byte before a checkpoint is reused."""
    versions = {item.id: prompt_version_for(item.payload) for item in frozen}
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "phase": PHASE,
        "prompt_version": PROMPT_VERSION,
        "system_sha256": digest(ANSWER_PROMPT),
        "suite_sha256": suite_digest,
        "index_sha256": index_manifest_sha256(data_directory()),
        "case_ids": [case.id for case in cases],
        "inputs_sha256": manifest_sha256(frozen),
        "profile_sha256": profile_view(profile)["profile_sha256"],
        "max_tokens": profile.max_tokens,
        "deadline_s": assistant_deadline(),
    }
    if any(v != PROMPT_VERSION for v in versions.values()):
        metadata.update(
            schema_version=2,
            prompt_version="per_case",
            system_sha256=None,
            case_prompts=versions,
            case_system_sha256={item.id: item.system_sha256 for item in frozen},
        )
    return metadata


def load_suite(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Read a question suite and its exact byte hash."""
    source = path.read_bytes()
    document = json.loads(source)
    questions = document.get("questions") if isinstance(document, dict) else None
    if not isinstance(questions, list):
        raise ValueError(f"{path} must contain a questions list")
    return [cast(dict[str, Any], row) for row in questions], suite_sha256(source)


async def prepare(cases: Sequence[Case]) -> list[Frozen]:
    """Pack the evidence of every case once with the production orchestration."""
    frozen: list[Frozen] = []
    for case in cases:
        context: dict[str, object] | None = (
            {"record_id": case.context_record_id} if case.context_record_id else None
        )
        payload, evidence, scope = await prepare_answer(
            case.question,
            cast("Any", case.mode),
            case.locale,
            context,
            require_semantic=True,
        )
        frozen.append(freeze(case, payload, evidence, scope))
    return frozen


def open_checkpoint(out: Path, inputs: Mapping[str, Any]) -> None:
    """Reuse a checkpoint built from the same inputs or refuse another one."""
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != _canonical(inputs):
            raise SystemExit(f"Checkpoint inputs differ: {manifest}. Use another --out directory.")
        return
    for stray in (*out.glob("*responses.jsonl"), *out.glob("*summary.json*")):
        if stray.exists() and stray.stat().st_size:
            raise SystemExit(f"Checkpoint manifest missing for {stray}. Use another --out directory.")
    write_json(manifest, _canonical(inputs))


async def run_profile(
    profile: LLMProfile,
    cases: Sequence[Case],
    frozen: Sequence[Frozen],
    *,
    suite_digest: str,
    out: Path,
    concurrency: int,
    priced: Priced | None = None,
    client: CompletionClient | None = None,
) -> dict[str, Any]:
    """Run one profile over the frozen inputs and write its public summary."""
    guard_profile(profile)
    by_id = {item.id: item for item in frozen}
    cases_by_id = {case.id: case for case in cases}
    if set(by_id) != set(cases_by_id):
        raise FrozenInputError("The frozen inputs do not cover exactly the selected cases")
    open_checkpoint(out, provenance(profile, cases, frozen, suite_digest))

    def checkpoint_key(row: dict[str, Any]) -> str:
        identity = str(row["id"])
        item = by_id.get(identity)
        if (
            item is None
            or row.get("payload_sha256") != item.payload_sha256
            or row.get("system_sha256") != item.system_sha256
            or row.get("profile_sha256") != profile_hash
        ):
            raise FrozenInputError("Checkpoint row differs from the frozen request or model")
        return identity

    profile_hash = profile_view(profile)["profile_sha256"]

    async def record(case_id: str) -> dict[str, Any]:
        row = await _run_one_async(caller, cases_by_id[case_id], by_id[case_id])
        return {**row, "profile_sha256": profile_hash}

    owned = client is None
    transport = build_transport(profile) if owned else None
    caller = client if client is not None else LLMClient(profile, transport=transport)
    try:
        rows = await run_batches(
            [case.id for case in cases],
            record,
            out / f"{profile.provider}-responses.jsonl",
            checkpoint_key,
            concurrency,
        )
    finally:
        if owned and transport is not None:
            transport.close_sync_clients()
            await transport.aclose()
    document = {
        "schema_version": SCHEMA_VERSION,
        "phase": PHASE,
        "settings": profile_view(profile),
        "inputs_sha256": manifest_sha256(frozen),
        "summary": summarize([rows[case.id] for case in cases], profile, priced=priced),
        "results": [rows[case.id] for case in cases],
    }
    write_json(out / f"{profile.provider}-summary.json", document)
    return document


async def run_from_env(
    *,
    questions: Sequence[Mapping[str, Any]],
    suite_digest: str,
    known: Sequence[str] | None,
    out: Path,
    concurrency: int = CONCURRENCY,
    priced: Priced | None = None,
    frozen: Sequence[Frozen] | None = None,
) -> dict[str, Any]:
    """Resolve the profile and cases from the environment, then run them."""
    profile = profile_from_env()
    guard_profile(profile)
    cases = known_cases(known, questions)
    prepared = list(frozen) if frozen is not None else await prepare(cases)
    return await run_profile(
        profile, cases, prepared, suite_digest=suite_digest, out=out, concurrency=concurrency, priced=priced
    )


def _priced(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Priced | None:
    rates = (args.input_usd, args.output_usd, args.cached_input_usd)
    if (args.input_usd is None) != (args.output_usd is None) or any(
        rate is not None and (not math.isfinite(rate) or rate < 0) for rate in rates
    ):
        parser.error("Provide both non-negative finite input and output prices")
    if args.input_usd is None:
        return None
    return Priced(args.input_usd, args.output_usd, args.cached_input_usd)


async def main_async(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate the CLI, run one profile and print its public summary."""
    load_env(args.env_file)
    try:
        questions, suite_digest = load_suite(args.suite)
        document = await run_from_env(
            questions=questions,
            suite_digest=suite_digest,
            known=args.known,
            out=args.out,
            concurrency=args.concurrency,
            priced=_priced(args, parser),
        )
    except (ProfileGuardError, FrozenInputError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"summary": document["summary"]}, ensure_ascii=False))


def entry_point() -> None:
    """Command line: one explicit profile, fixed public cases, one output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=tuple(FIXED_TRANSPORTS), help="ASSISTANT_PROVIDER for this run")
    parser.add_argument("--suite", type=Path, required=True, help="Public full suite (JSON)")
    parser.add_argument("--known", action="append", help="Known public case IDs; the order is kept")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="Checkpoint and summary directory")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--env-file", type=Path, help="Alternative .env loaded before settings")
    parser.add_argument("--input-usd", type=float, help="USD per million uncached input tokens")
    parser.add_argument("--output-usd", type=float, help="USD per million output tokens")
    parser.add_argument("--cached-input-usd", type=float, help="USD per million cached input tokens")
    args = parser.parse_args()
    if args.provider:
        os.environ["ASSISTANT_PROVIDER"] = args.provider
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    asyncio.run(main_async(args, parser))


__all__ = [
    "KNOWN_IDS",
    "PHASE",
    "SCHEMA_VERSION",
    "Case",
    "Frozen",
    "FrozenInputError",
    "Priced",
    "ProfileGuardError",
    "check_frozen",
    "entry_point",
    "freeze",
    "guard_profile",
    "known_cases",
    "load_suite",
    "manifest_sha256",
    "prepare",
    "profile_view",
    "provenance",
    "reasoning_effort",
    "run_from_env",
    "run_one",
    "run_profile",
    "summarize",
    "usage_row",
]


if __name__ == "__main__":
    entry_point()
