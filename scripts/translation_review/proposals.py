"""Identity and lookup of independently verified translation proposals."""

import hashlib
import json
from typing import Any

SNAPSHOT_SCHEMA = "review-verify-snapshot/1"
DECISIONS = {"accept", "reject", "uncertain"}


def verification_item(
    review: dict[str, Any],
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build and hash the exact proposed text and verifier context."""
    unit_id: str = review["unit"]
    unit = units[unit_id]
    record = records[unit["context_record"]]
    item: dict[str, Any] = {
        "id": unit_id,
        "kind": "/".join(unit.get("kinds", ())),
        "term_en": record["locales"]["en"]["title"],
        "en": unit["en"],
        "ru_current": unit["ru"],
        "ru_proposed": review["corrected_ru"],
        "reviewer_issues": review["issues"],
        "target_ru_title": unit.get("target_ru_title"),
    }
    snapshot = {"schema": SNAPSHOT_SCHEMA, "unit": unit_id, **item}
    encoded = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {**item, "proposal_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def latest_decisions(
    rows: list[dict[str, Any]], versions: set[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index decisions carrying a compatible version and an explicit proposal ID."""
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        unit_id: object = row.get("unit")
        proposal_id: object = row.get("proposal_sha256")
        if (
            row.get("prompt_version") in versions
            and isinstance(unit_id, str)
            and isinstance(proposal_id, str)
            and row.get("decision") in DECISIONS
        ):
            result[unit_id, proposal_id] = row
    return result


def independent(decision: dict[str, Any], review: dict[str, Any]) -> bool:
    """Require both model identities and compare their normalized names."""
    reviewer = str(review.get("model") or "").strip().casefold()
    verifier = str(decision.get("model") or "").strip().casefold()
    return bool(reviewer and verifier and reviewer != verifier)


def validate_verification(
    results: object, expected: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Accept exactly one verified decision for every requested proposal."""
    if not isinstance(results, list):
        raise ValueError("Verification results must be a list")
    decisions: dict[str, dict[str, Any]] = {}
    for entry in results:
        if not isinstance(entry, dict):
            raise ValueError("Verification result must be an object")
        item: dict[str, Any] = entry
        identifier: object = item.get("id")
        if not isinstance(identifier, str) or identifier not in expected or identifier in decisions:
            raise ValueError("Unknown or duplicate verification ID")
        if item.get("proposal_sha256") != expected[identifier] or item.get("decision") not in DECISIONS:
            raise ValueError("Verification result does not match the requested proposal")
        decisions[identifier] = item
    if decisions.keys() != expected.keys():
        raise ValueError("Missing verification results")
    return decisions
