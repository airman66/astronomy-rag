"""Export and import batches for review outside the CLI."""

import json
from pathlib import Path
from typing import Any

from app.infra.json_types import object_list, object_mapping
from scripts.translation_review.common import (
    CODEX_REVIEW_VERSION,
    NL,
    REVIEW_VERSIONS,
    VERIFY_PROMPT_VERSION,
    VERIFY_VERSIONS,
    append_jsonl,
    latest,
    now,
    read_jsonl,
)
from scripts.translation_review.prompts import REVIEW_SYSTEM, VERIFY_SYSTEM
from scripts.translation_review.proposals import (
    independent,
    latest_decisions,
    validate_verification,
    verification_item,
)
from scripts.translation_review.review import review_batches, review_payload, validate_review
from scripts.translation_review.settings import AuditSettings


def export_verify(
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    out: Path,
    chunk: int,
    *,
    settings: AuditSettings,
) -> list[Path]:
    """Export the current unverified proposals in the online request format."""
    reviews = latest(read_jsonl(settings.journal("review.jsonl")), REVIEW_VERSIONS)
    decisions = latest_decisions(read_jsonl(settings.journal("verify.jsonl")), VERIFY_VERSIONS)
    items = [
        verification_item(row, units, records)
        for unit_id, row in reviews.items()
        if unit_id in units and row["verdict"] == "fix"
    ]
    pending = [
        item
        for item in items
        if not independent(decisions.get((item["id"], item["proposal_sha256"]), {}), reviews[item["id"]])
    ]
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(0, len(pending), chunk):
        path = out / f"verify-{index // chunk + 1:02d}.json"
        path.write_text(
            json.dumps(
                {"instructions": VERIFY_SYSTEM, "items": pending[index : index + chunk]},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
            newline=NL,
        )
        paths.append(path)
    print(f"export-verify: proposals={len(pending)} packages={len(paths)} dir={out}", flush=True)
    return paths


def _expected(
    request: Path,
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    reviews: dict[str, dict[str, Any]],
) -> dict[str, str]:
    items = json.loads(request.read_text(encoding="utf-8"))["items"]
    expected: dict[str, str] = {}
    for item in items:
        unit_id: str = item["id"]
        row = reviews.get(unit_id)
        if (
            row is None
            or row["verdict"] != "fix"
            or unit_id not in units
            or unit_id in expected
            or verification_item(row, units, records) != item
        ):
            raise ValueError(
                f"{request.name}: stale or invalid proposal {unit_id}; export the current proposals"
            )
        expected[unit_id] = item["proposal_sha256"]
    return expected


def import_verify(
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    files: list[Path],
    model: str,
    *,
    requests: list[Path],
    settings: AuditSettings,
) -> int:
    """Import complete verifier responses paired with their original request files."""
    if not model.strip() or not files or len(files) != len(requests):
        raise ValueError("Provide the verification model and one --requests file per --files response")
    reviews = latest(read_jsonl(settings.journal("review.jsonl")), REVIEW_VERSIONS)
    rows: list[dict[str, Any]] = []
    stamp = now()
    for path, request in zip(files, requests, strict=True):
        expected = _expected(request, units, records, reviews)
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = validate_verification(payload.get("results"), expected)
        for unit_id, item in results.items():
            decision = {
                "unit": unit_id,
                "proposal_sha256": expected[unit_id],
                "decision": item["decision"],
                "reason": str(item.get("reason") or "")[:800],
                "model": model,
                "prompt_version": VERIFY_PROMPT_VERSION,
                "verified_at": stamp,
            }
            if not independent(decision, reviews[unit_id]):
                raise ValueError(f"{path.name}: the verifier must use a different model for {unit_id}")
            rows.append(decision)
    append_jsonl(settings.journal("verify.jsonl"), rows)
    print(f"import-verify: {len(rows)} decisions from {len(files)} files", flush=True)
    return len(rows)


def export_review(
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    out: Path,
    max_chars: int,
    *,
    settings: AuditSettings,
) -> list[Path]:
    """Units without a review as self-contained packages in the reviewer's input format."""
    done = {
        row["unit"]
        for row in read_jsonl(settings.journal("review.jsonl"))
        if row.get("prompt_version") in REVIEW_VERSIONS
    }
    batches = review_batches(units, records, done, max_chars)
    out.mkdir(parents=True, exist_ok=True)
    packages: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for batch in batches:
        length = sum(len(unit["en"]) + len(unit["ru"]) + 200 for unit in batch)
        if current and size + length > 10 * max_chars:
            packages.append(current)
            current, size = [], 0
        current.extend(batch)
        size += length
    if current:
        packages.append(current)
    paths: list[Path] = []
    for index, package in enumerate(packages, 1):
        path = out / f"review-{index:02d}.json"
        path.write_text(
            json.dumps(
                {"instructions": REVIEW_SYSTEM, **review_payload(package, records)},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
            newline=NL,
        )
        paths.append(path)
    print(f"export-review: units={sum(len(p) for p in packages)} packages={len(paths)} dir={out}", flush=True)
    return paths


def import_review(
    units: dict[str, dict[str, Any]], files: list[Path], model: str, *, settings: AuditSettings
) -> int:
    """Import the review."""
    by_prefix = {unit_id[:16]: unit for unit_id, unit in units.items()}
    rows: list[dict[str, Any]] = []
    skipped = 0
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stamp = now()
        for raw_item in object_list(payload.get("items", [])):
            try:
                item = object_mapping(raw_item)
            except ValueError:
                skipped += 1
                continue
            identifier = item.get("id")
            unit = by_prefix.get(identifier) if isinstance(identifier, str) else None
            if unit is None:
                skipped += 1
                continue
            try:  # each item is validated on its own: one malformed answer does not discard the package
                accepted = validate_review({"items": [item]}, [unit])
            except ValueError:
                skipped += 1
                continue
            rows.extend(
                {**row, "model": model, "prompt_version": CODEX_REVIEW_VERSION, "reviewed_at": stamp}
                for row in accepted
            )
    append_jsonl(settings.journal("review.jsonl"), rows)
    print(f"import-review: {len(rows)} reviews from {len(files)} files, skipped {skipped}", flush=True)
    return len(rows)
