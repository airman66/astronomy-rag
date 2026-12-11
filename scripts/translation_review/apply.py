"""Protect editorial edits and apply independently verified corrections."""

import json
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from app.pipeline.transactions import CanonicalCommit, Replacement, canonical_commit
from app.pipeline.translate import protected_tokens
from app.pipeline.translation_fields import TERM_LINK, fields, get_path, set_editorial_path
from scripts.translation_review.common import (
    REVIEW_VERSIONS,
    VERIFY_VERSIONS,
    digest,
    latest,
    legacy_translation_input,
    manual_definition_edits,
    manual_media_edits,
    manual_page_edits,
    now,
    read_jsonl,
    record_path,
    terms_by_number,
)
from scripts.translation_review.proposals import independent, latest_decisions, verification_item
from scripts.translation_review.settings import AuditSettings

HEADING_PREFIX = "Термин глоссария: "
URL = re.compile(r"https?://\S+")


def _current_records(
    records: dict[str, dict[str, Any]], settings: AuditSettings
) -> dict[str, dict[str, Any]]:
    current: dict[str, dict[str, Any]] = {}
    for record_id, record in records.items():
        path = record_path(record, settings)
        current[record_id] = json.loads(path.read_text(encoding="utf-8"))
    return current


def _load_history(path: Path, key: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return previous, deepcopy(previous) if previous is not None else {key: []}


def sync_editorial(records: dict[str, dict[str, Any]], settings: AuditSettings) -> list[dict[str, Any]]:
    """Propagate manual edits and publish their protection ledger together."""
    with canonical_commit(settings.data) as transaction:
        transaction.require_available([record_path(record, settings) for record in records.values()])
        current = _current_records(records, settings)
        updated = deepcopy(current)
        changes = _sync_editorial(updated)
        if changes:
            previous, history = _load_history(settings.journal("editorial_sync.json"), "changes")
            stamp = now()
            history["changes"].extend(
                {**change, "synced_at": stamp, "operation_id": transaction.operation_id} for change in changes
            )
            replacements = [
                Replacement(record_path(updated[key], settings), key, before, updated[key])
                for key, before in current.items()
                if before != updated[key]
            ]
            replacements.append(
                Replacement(
                    settings.journal("editorial_sync.json"), "editorial history", previous, history, indent=1
                )
            )
            transaction.write(replacements)
        records.update(updated)
    print(f"sync-editorial: fields={len(changes)}", flush=True)
    return changes


def _sync_editorial(records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Propagate manual edits made only in sections[].*_ru to locales.ru.blocks.

    Earlier QA passes always updated both copies to the same value, so a section text that
    differs from its block copy is a later manual edit. The Russian title follows an edited
    "Термин глоссария: …" heading, so related-term links can be synchronised afterwards.
    """
    changes: list[dict[str, Any]] = []
    for record_id, record in records.items():
        if record.get("review", {}).get("status") == "reviewed":
            continue
        ru = record["locales"]["ru"]
        for index, section in enumerate(record["sections"]):
            block = ru["blocks"].get(section["id"])
            if block is None:
                continue
            for field in ("heading", "body"):
                edited, copy = section.get(f"{field}_ru"), block.get(field)
                if section.get(field) and edited and copy and edited != copy:
                    changes.append(
                        {
                            "record_id": record_id,
                            "path": f"/locales/ru/blocks/{section['id']}/{field}",
                            "old": copy,
                            "new": edited,
                            "evidence": f"/sections/{index}/{field}_ru",
                        }
                    )
                    block[field] = edited
                    if (
                        section["type"] == "definition"
                        and field == "heading"
                        and edited.startswith(HEADING_PREFIX)
                    ):
                        term = edited[len(HEADING_PREFIX) :].strip()
                        title = term[:1].upper() + term[1:]
                        if title.casefold() != ru["title"].casefold():
                            changes.append(
                                {
                                    "record_id": record_id,
                                    "path": "/locales/ru/title",
                                    "old": ru["title"],
                                    "new": title,
                                    "evidence": f"/sections/{index}/heading_ru",
                                }
                            )
                            ru["title"] = title
    return changes


def previous_edits(settings: AuditSettings) -> tuple[set[str], set[str], set[str]]:
    """Earlier edits: manual texts (never auto-replaced) and what earlier QA fixes replaced.

    Earlier automatic QA corrections may be refined further, but a proposal must not restore
    the text they replaced: such a revert is identified by digest(en, proposal) of a valid
    resolution or by the "old" side of a numeric patch.
    """
    manual: set[str] = set()
    editorial = settings.journal("editorial_sync.json")
    if editorial.exists():
        manual.update(
            change["new"].strip() for change in json.loads(editorial.read_text(encoding="utf-8"))["changes"]
        )
    replaced_digests: set[str] = set()
    replaced_texts: set[str] = set()
    resolutions = legacy_translation_input(settings.data, "translation_resolutions.json")
    if resolutions.exists():
        for identifier, row in json.loads(resolutions.read_text(encoding="utf-8")).get("results", {}).items():
            if row.get("valid") and row.get("corrected_ru"):
                replaced_digests.add(identifier)
    patches = legacy_translation_input(settings.data, "numeric_patches.json")
    if patches.exists():
        for row in json.loads(patches.read_text(encoding="utf-8")):
            if row.get("valid") and row.get("old") and row.get("old") != row.get("new"):
                replaced_texts.add(row["old"].strip())
    return manual, replaced_digests, replaced_texts


def guard(unit: dict[str, Any], proposed: str) -> str | None:
    """Deterministic rejection reasons for an otherwise accepted proposal."""
    source, current = unit["en"], unit["ru"]
    source_tokens, current_tokens, proposed_tokens = (
        protected_tokens(source),
        protected_tokens(current),
        protected_tokens(proposed),
    )
    if proposed_tokens != source_tokens and current_tokens == source_tokens:
        return "numbers_or_units_changed"
    if len(current) > 40 and not 0.5 <= len(proposed) / max(1, len(current)) <= 2.0:
        return "length_changed_too_much"
    if current.count("\n") != proposed.count("\n") and len(current) > 120:
        return "line_structure_changed"
    if set(URL.findall(current)) - set(URL.findall(proposed)):
        return "url_lost"
    if not proposed.strip():
        return "empty"
    return None


def run_apply(
    units: dict[str, dict[str, Any]], records: dict[str, dict[str, Any]], settings: AuditSettings
) -> dict[str, Any]:
    """Recover pending writes and apply only decisions for the exact current proposal."""
    with canonical_commit(settings.data) as transaction:
        transaction.require_available([record_path(record, settings) for record in records.values()])
        current = _current_records(records, settings)
        result = _apply(units, current, transaction, settings)
        records.update(current)
    return result


def _apply(
    units: dict[str, dict[str, Any]],
    records: dict[str, dict[str, Any]],
    transaction: CanonicalCommit,
    settings: AuditSettings,
) -> dict[str, Any]:
    original = deepcopy(records)
    reviews = latest(read_jsonl(settings.journal("review.jsonl")), REVIEW_VERSIONS)
    verifications = latest_decisions(read_jsonl(settings.journal("verify.jsonl")), VERIFY_VERSIONS)
    manual, replaced_digests, replaced_texts = previous_edits(settings)
    manual_paths = {(record_id, path) for record_id, path, _, _ in manual_definition_edits(records, settings)}
    manual_paths.update((record_id, path) for record_id, path, _ in manual_media_edits(records, settings))
    manual_paths.update((record_id, path) for record_id, path, _ in manual_page_edits(records, settings))
    previous, history = _load_history(settings.journal("applied.json"), "runs")
    prior_versions: dict[tuple[str, str], set[str]] = defaultdict(set)
    for run in history["runs"]:
        for edit in run["applied"]:
            prior_versions[(edit["record_id"], edit["path"])].add(edit["old"].strip())
    applied: list[dict[str, Any]] = []
    disputed: list[dict[str, Any]] = []
    changed: set[str] = set()
    current_fields = {
        record_id: {field["ru_path"]: field for field in fields(record)}
        for record_id, record in records.items()
    }
    for unit_id, review in reviews.items():
        unit = units.get(unit_id)
        if not unit or review["verdict"] != "fix":
            continue
        item = verification_item(review, units, records)
        proposal_id: str = item["proposal_sha256"]
        verification = verifications.get((unit_id, proposal_id), {})
        decision = verification.get("decision")
        proposal = review["corrected_ru"]
        reason = None
        if decision != "accept":
            reason = f"verifier_{decision or 'missing'}"
        elif not independent(verification, review):
            reason = "verifier_not_independent"
        elif unit["ru"].strip() in manual:
            reason = "manual_editorial_edit"
        elif digest(unit["en"], proposal) in replaced_digests or proposal.strip() in replaced_texts:
            reason = "reverts_earlier_fix"
        else:
            reason = guard(unit, proposal)
        for record_id, ru_path in unit["occurrences"]:
            record = records.get(record_id)
            if record is None:
                continue
            entry = {
                "record_id": record_id,
                "path": ru_path,
                "unit": unit_id,
                "proposal_sha256": proposal_id,
                "old": unit["ru"],
                "new": proposal,
            }
            if reason:
                disputed.append(
                    {
                        **entry,
                        "reason": reason,
                        "verifier_reason": verification.get("reason", ""),
                    }
                )
                continue
            if (record_id, ru_path) in manual_paths:
                disputed.append({**entry, "reason": "manual_source_review"})
                continue
            if record.get("review", {}).get("status") == "reviewed":
                disputed.append({**entry, "reason": "record_already_reviewed"})
                continue
            field = current_fields[record_id].get(ru_path)
            if field is None or field["en"] != unit["en"]:
                disputed.append({**entry, "reason": "source_changed_since_review"})
                continue
            if field.get("media_reviewed"):
                disputed.append({**entry, "reason": "media_already_reviewed"})
                continue
            if not field["ru"]:
                disputed.append({**entry, "reason": "changed_since_review"})
                continue
            current = get_path(record, ru_path)
            if current == proposal:
                continue  # applied in an earlier run
            if current != unit["ru"]:
                disputed.append({**entry, "reason": "changed_since_review"})
                continue
            if proposal.strip() in prior_versions.get((record_id, ru_path), ()):
                disputed.append({**entry, "reason": "reverts_earlier_fix"})
                continue
            set_editorial_path(record, ru_path, proposal)
            applied.append(
                {
                    **entry,
                    "source": "review",
                    "types": [issue["type"] for issue in review["issues"]],
                    "verification": "accepted_by_verifier",
                }
            )
            changed.add(record_id)
    # Related-term links must name their target with its final Russian title.
    by_number = terms_by_number(records, settings)
    for record_id, record in records.items():
        if record.get("review", {}).get("status") == "reviewed":
            continue
        sections: list[dict[str, Any]] = record["sections"]
        for index, section in enumerate(sections):
            links: list[dict[str, Any]] = section.get("links", [])
            for link_index, link in enumerate(links):
                match = TERM_LINK.search(link.get("url", ""))
                target = by_number.get(int(match.group(1))) if match else None
                if not target or not link.get("text"):
                    continue
                if link["text"].strip().casefold() != target["locales"]["en"]["title"].strip().casefold():
                    continue
                title_ru = target["locales"]["ru"]["title"]
                current = link.get("text_ru") or ""
                if current != title_ru and current.strip() not in manual and title_ru:
                    path = f"/sections/{index}/links/{link_index}/text_ru"
                    if (record_id, path) in manual_paths:
                        continue
                    if title_ru.strip() in prior_versions.get((record_id, path), ()):
                        continue
                    applied.append(
                        {
                            "record_id": record_id,
                            "path": path,
                            "unit": None,
                            "old": current,
                            "new": title_ru,
                            "source": "link_sync",
                            "types": ["link"],
                        }
                    )
                    link["text_ru"] = title_ru
                    changed.add(record_id)
    replacements = [
        Replacement(record_path(records[key], settings), key, original[key], records[key])
        for key in sorted(changed)
    ]
    result = {
        "operation_id": transaction.operation_id,
        "applied_at": now(),
        "applied": applied,
        "disputed": disputed,
        "touched_records": len(changed),
    }
    if applied or (disputed and (not history["runs"] or history["runs"][-1].get("disputed") != disputed)):
        history["runs"].append(result)
        replacements.append(
            Replacement(settings.journal("applied.json"), "applied history", previous, history, indent=1)
        )
    transaction.write(replacements)
    print(f"apply: fields={len(applied)} disputed={len(disputed)} records={len(changed)}", flush=True)
    return result
