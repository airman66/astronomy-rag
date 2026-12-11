"""Apply checked QA corrections to the cache and matching draft record fields."""

from __future__ import annotations

import json
import re
from copy import deepcopy

from app.corpus.workspace import file_lock
from app.pipeline.transactions import Replacement, canonical_commit
from app.pipeline.translation_fields import fields as translation_fields
from app.pipeline.translation_fields import set_path
from scripts.translation_review.common import (
    DATA,
    TERMS,
    digest,
    legacy_translation_input,
)
from scripts.translation_review.legacy.common import CACHE, DECISIONS, RESOLUTIONS

NUMBERS = re.compile(r"(?<!\d)\d+(?:[.,]\d+)*(?!\d)")
EAST_ASIAN = re.compile(r"[一-龯ぁ-んァ-ン가-힣]")


def numeric_sequence(value: str) -> list[str]:
    return [match.replace(",", ".") for match in NUMBERS.findall(value)]


def main() -> None:
    with file_lock(CACHE.with_suffix(".lock")), canonical_commit(DATA) as transaction:
        replacements, selected, fields, touched, rejected = _prepare()
        transaction.write(replacements)
    print(f"applied_unique={selected} applied_fields={fields} touched_records={touched} rejected={rejected}")


def _prepare() -> tuple[list[Replacement], int, int, int, int]:
    cache = json.loads(CACHE.read_text())
    old_cache = dict(cache)
    resolutions = json.loads(legacy_translation_input(DATA, RESOLUTIONS.name).read_text())["results"]
    selected: dict[str, tuple[str, str]] = {}
    rejected: list[dict] = []
    for source, current in cache.items():
        identifier = digest(source, current)
        result = resolutions.get(identifier)
        if not result or not result["valid"] or result["corrected_ru"] == current:
            continue
        proposal = result["corrected_ru"]
        reason = None
        if not proposal.strip():
            reason = "empty"
        elif len(proposal) < 0.5 * len(current):
            reason = "truncated"
        elif len(proposal) > 2.0 * len(current) and not EAST_ASIAN.search(source):
            reason = "inflated"
        elif numeric_sequence(source) != numeric_sequence(proposal):
            reason = "numbers_changed"
        elif len(source) > 800 and abs(len(proposal) - len(current)) > max(400, 0.35 * len(current)):
            reason = "large_rewrite"
        if reason:
            rejected.append(
                {
                    "id": identifier,
                    "reason": reason,
                    "source": source,
                    "current_ru": current,
                    "proposed_ru": proposal,
                }
            )
        else:
            selected[source] = (current, proposal)
    replacements: list[Replacement] = []
    fields = 0
    for path in sorted(TERMS.glob("*.json")):
        before = json.loads(path.read_text())
        record = deepcopy(before)
        if record.get("review", {}).get("status") == "reviewed":
            continue
        changed = False
        for field in translation_fields(record):
            if field.get("media_reviewed"):
                continue
            correction = selected.get(field["en"])
            if correction and field["ru"] == correction[0]:
                set_path(record, field["ru_path"], correction[1])
                fields += 1
                changed = True
        if changed:
            replacements.append(Replacement(path, record["id"], before, record))
    for source, (_, proposal) in selected.items():
        cache[source] = proposal
    touched = len(replacements)
    previous = json.loads(DECISIONS.read_text()) if DECISIONS.exists() else None
    replacements.extend(
        [
            Replacement(CACHE, "legacy translation cache", old_cache, cache),
            Replacement(
                DECISIONS,
                "legacy translation decisions",
                previous,
                {
                    "applied_unique": len(selected),
                    "applied_fields": fields,
                    "touched_records": touched,
                    "rejected": rejected,
                },
            ),
        ]
    )
    return (
        [item for item in replacements if item.old != item.new],
        len(selected),
        fields,
        touched,
        len(rejected),
    )
