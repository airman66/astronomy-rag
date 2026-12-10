"""Run model reviews and independent verification over pending units."""

import json
import os
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from threading import Event
from typing import Any

from app.infra.json_types import object_list, object_mapping
from app.llm.client import decode_json, retryable
from app.llm.errors import LLMUnavailable
from app.llm.profiles import LLMProfile, ProviderSettingsError, local_profile, profile_from_env
from app.llm.transport import LLMTransport
from app.llm.wire import SyncWireProvider
from scripts.translation_review.collect import definition
from scripts.translation_review.common import (
    ISSUE_TYPES,
    REVIEW_PROMPT_VERSION,
    REVIEW_VERSIONS,
    VERDICTS,
    VERIFY_PROMPT_VERSION,
    VERIFY_VERSIONS,
    append_jsonl,
    latest,
    now,
    read_jsonl,
)
from scripts.translation_review.prompts import REVIEW_SYSTEM, VERIFY_SYSTEM
from scripts.translation_review.proposals import independent, latest_decisions, validate_verification
from scripts.translation_review.proposals import verification_item as verification_item
from scripts.translation_review.settings import AuditSettings

API_URL = "https://api.deepseek.com/chat/completions"


class AuditIncomplete(RuntimeError):
    """The audit stopped with fields that lack a durable checkpoint."""


def _process_batches(
    phase: str,
    batches: list[list[dict[str, Any]]],
    store: Callable[[list[dict[str, Any]]], int],
    workers: int,
    done: int,
    total: int,
) -> None:
    stopped = Event()

    def work(batch: list[dict[str, Any]]) -> int:
        last: Exception | None = None
        for attempt in range(4):
            if stopped.is_set():
                return 0
            try:
                return store(batch)
            except ProviderSettingsError as exc:
                stopped.set()
                raise AuditIncomplete(f"{phase}: {exc}") from exc
            except LLMUnavailable as exc:
                if not retryable(exc):
                    stopped.set()
                    raise AuditIncomplete(f"{phase}: {exc}") from exc
                last = exc
            except (OSError, ValueError) as exc:
                last = exc
            if attempt < 3:
                time.sleep(4 * 2**attempt)
        if len(batch) > 1:
            middle = len(batch) // 2
            return work(batch[:middle]) + work(batch[middle:])
        item = batch[0].get("unit", batch[0].get("id"))
        print(f"{phase} failed for unit {item}: {last}", flush=True)
        return 0

    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, batch) for batch in batches]
        try:
            for future in as_completed(futures):
                completed += future.result()
                print(f"{phase}: {done + completed}/{total}", flush=True)
        except AuditIncomplete:
            for future in futures:
                future.cancel()
            raise
    missing = sum(map(len, batches)) - completed
    if missing:
        raise AuditIncomplete(f"{phase}: {missing} fields have no checkpoint")


def _json_completion(profile: LLMProfile, system: str, payload: object) -> dict[str, Any]:
    with LLMTransport(
        provider=profile.provider,
        api_type=profile.api_type,
        read_timeout=profile.read_timeout,
        connect_timeout=profile.read_timeout,
    ) as transport:
        result = SyncWireProvider(profile, transport=transport).complete(
            system,
            json.dumps(payload, ensure_ascii=False),
            allow_missing_finish=profile.api_type == "ollama_chat",
        )
    decoded: object = decode_json(result.text, fenced=False)
    return object_mapping(decoded)


def complete(
    system: str,
    payload: dict[str, Any],
    model: str,
    key: str,
    backend: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Run one review request with the configured provider and audit budgets."""
    if backend == "deepseek":
        return deepseek(system, payload, model, key, max_tokens)
    if backend == "runpod":
        environment = dict(os.environ)
        environment.update(
            ASSISTANT_PROVIDER="runpod",
            RUNPOD_MODEL=model,
            RUNPOD_THINKING="disabled",
            RUNPOD_REASONING_EFFORT="none",
            ASSISTANT_MAX_OUTPUT_TOKENS="0",
        )
        profile = replace(profile_from_env(environment), max_tokens=max_tokens, read_timeout=300.0)
    elif backend == "ollama":
        profile = local_profile(
            provider="ollama",
            api_type="ollama_chat",
            endpoint="http://127.0.0.1:11434/api/chat",
            model=model,
            max_tokens=max_tokens,
            read_timeout=300.0,
            params={"format": "json", "think": False, "options": {"num_ctx": 16384, "temperature": 0}},
        )
    else:
        raise ValueError(f"Unknown audit backend: {backend}")
    return _json_completion(profile, system, payload)


def deepseek(system: str, payload: object, model: str, key: str, max_tokens: int = 16000) -> dict[str, Any]:
    """Use the audit's established DeepSeek Chat Completions settings."""
    profile = local_profile(
        provider="deepseek",
        api_type="openai_chat",
        endpoint=API_URL,
        model=model,
        api_key=key,
        max_tokens=max_tokens,
        read_timeout=600.0,
        params={"response_format": {"type": "json_object"}, "thinking": {"type": "enabled"}},
    )
    return _json_completion(profile, system, payload)


def review_batches(
    units: dict[str, dict[str, Any]], records: dict[str, dict[str, Any]], done: set[str], max_chars: int
) -> list[list[dict[str, Any]]]:
    """Group unreviewed units by record under a character budget."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units.values():
        if unit["id"] not in done:
            groups[unit["context_record"]].append(unit)
    order = sorted(groups, key=lambda rid: (0, int(rid[5:])) if rid.startswith("term:") else (1, rid))
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for record_id in order:
        for unit in groups[record_id]:
            length = len(unit["en"]) + len(unit["ru"]) + 200
            if current and size + length > max_chars:
                batches.append(current)
                current, size = [], 0
            current.append(unit)
            size += length
    if current:
        batches.append(current)
    return batches


def review_payload(batch: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Include canonical term context alongside each unit sent for review."""
    groups: dict[str, dict[str, Any]] = {}
    for unit in batch:
        record = records[unit["context_record"]]
        group = groups.setdefault(
            unit["context_record"],
            {
                "term_en": record["locales"]["en"]["title"],
                "term_ru": record["locales"]["ru"]["title"],
                "definition_en": definition(record, "en"),
                "items": [],
            },
        )
        entry = {"id": unit["id"][:16], "kind": "/".join(unit["kinds"]), "en": unit["en"], "ru": unit["ru"]}
        if unit.get("target_ru_title"):
            entry["target_en_title"] = unit["target_en_title"]
            entry["target_ru_title"] = unit["target_ru_title"]
        group["items"].append(entry)
    return {"groups": list(groups.values())}


def validate_review(result: dict[str, Any], batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Require a valid verdict for every requested review unit."""
    expected = {unit["id"][:16]: unit for unit in batch}
    items = object_list(result.get("items"))
    seen: dict[str, dict[str, Any]] = {}
    for raw_item in items:
        item = object_mapping(raw_item)
        identifier = item.get("id")
        if not isinstance(identifier, str) or identifier not in expected or identifier in seen:
            raise ValueError("unexpected or duplicate id")
        verdict = item.get("verdict")
        if not isinstance(verdict, str) or verdict not in VERDICTS:
            raise ValueError(f"bad verdict {verdict!r}")
        issues = [object_mapping(issue) for issue in object_list(item.get("issues") or [])]
        corrected = item.get("corrected_ru") or ""
        if not isinstance(corrected, str):
            raise ValueError("bad corrected_ru")
        unit = expected[identifier]
        if verdict == "fix" and (not corrected.strip() or corrected == unit["ru"]):
            verdict = "uncertain" if issues else "ok"
        seen[identifier] = {
            "unit": unit["id"],
            "verdict": verdict,
            "issues": [
                {
                    "type": issue.get("type") if issue.get("type") in ISSUE_TYPES else "other",
                    "note": str(issue.get("note", ""))[:600],
                }
                for issue in issues
            ][:8],
            "corrected_ru": corrected if verdict == "fix" else "",
            "note": str(item.get("note") or "")[:800],
        }
    if set(seen) != set(expected):
        raise ValueError(f"missing ids: {sorted(set(expected) - set(seen))[:5]}")
    return list(seen.values())


def run_review(
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    key: str,
    workers: int,
    max_chars: int,
    limit: int | None = None,
    *,
    settings: AuditSettings,
) -> None:
    """Review pending batches and checkpoint the successful responses."""
    done = {
        row["unit"]
        for row in read_jsonl(settings.journal("review.jsonl"))
        if row.get("prompt_version") in REVIEW_VERSIONS
    }
    batches = review_batches(units, records, done, max_chars)[:limit]
    print(
        f"review: units={len(units)} done={len(done)} batches={len(batches)} model={settings.review_model}",
        flush=True,
    )

    def store(batch: list[dict[str, Any]]) -> int:
        result = complete(
            REVIEW_SYSTEM,
            review_payload(batch, records),
            settings.review_model,
            key,
            settings.review_backend,
            16000,
        )
        rows = validate_review(result, batch)
        stamp = now()
        append_jsonl(
            settings.journal("review.jsonl"),
            [
                {
                    **row,
                    "model": settings.review_model,
                    "prompt_version": REVIEW_PROMPT_VERSION,
                    "reviewed_at": stamp,
                }
                for row in rows
            ],
        )
        return len(rows)

    _process_batches("review", batches, store, workers, len(done & units.keys()), len(units))


def run_verify(
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    key: str,
    workers: int,
    *,
    settings: AuditSettings,
) -> None:
    """Verify each pending proposal against its own snapshot, once per snapshot."""
    proposals = [
        row
        for unit_id, row in latest(read_jsonl(settings.journal("review.jsonl")), REVIEW_VERSIONS).items()
        if unit_id in units and row["verdict"] == "fix"
    ]
    verifications = latest_decisions(read_jsonl(settings.journal("verify.jsonl")), VERIFY_VERSIONS)
    pending: list[dict[str, Any]] = []
    for row in proposals:
        item = verification_item(row, units, records)
        decision = verifications.get((row["unit"], item["proposal_sha256"]), {})
        if not independent(decision, row):
            if settings.verify_model.strip().casefold() == str(row.get("model") or "").strip().casefold():
                raise ValueError("The verifier must use a different model from the reviewer")
            pending.append(row)
    covered = len(proposals) - len(pending)
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for row in pending:
        unit = units[row["unit"]]
        length = len(unit["en"]) + 2 * len(unit["ru"]) + 300
        if current and (size + length > 9000 or len(current) >= 12):
            batches.append(current)
            current, size = [], 0
        current.append(row)
        size += length
    if current:
        batches.append(current)
    print(
        f"verify: proposals={len(proposals)} done={covered} batches={len(batches)} model={settings.verify_model}",
        flush=True,
    )

    def store(batch: list[dict[str, Any]]) -> int:
        items = [verification_item(row, units, records) for row in batch]
        expected = {item["id"]: item["proposal_sha256"] for item in items}
        result = complete(
            VERIFY_SYSTEM, {"items": items}, settings.verify_model, key, settings.verify_backend, 12000
        )
        decisions = validate_verification(result.get("results"), expected)
        stamp = now()
        append_jsonl(
            settings.journal("verify.jsonl"),
            [
                {
                    "unit": row["unit"],
                    "proposal_sha256": item["proposal_sha256"],
                    "decision": decisions[item["id"]]["decision"],
                    "reason": str(decisions[item["id"]].get("reason") or "")[:800],
                    "model": settings.verify_model,
                    "prompt_version": VERIFY_PROMPT_VERSION,
                    "verified_at": stamp,
                }
                for row, item in zip(batch, items, strict=True)
            ],
        )
        return len(decisions)

    _process_batches("verify", batches, store, workers, covered, len(proposals))
