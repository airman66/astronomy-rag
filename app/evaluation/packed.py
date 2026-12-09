"""Stable evidence serialization for frozen benchmark requests."""

from collections.abc import Sequence
from typing import Any, cast

from app.assistant.retrieval import Evidence, EvidenceKind, EvidenceReference, image_for
from app.catalog import storage


class PackedEvidence(EvidenceReference):
    """Evidence fields stored in versioned benchmark input snapshots."""

    id: str
    kind: EvidenceKind
    title: str
    heading: str
    text: str
    url: str
    canonical_definition: str | None
    review_status: str


def evidence_row(key: str, item: Evidence) -> PackedEvidence:
    """Freeze a packed fragment with the fields used for deterministic rendering."""
    return {
        "id": key,
        **item.reference(),
        "kind": item.kind,
        "title": item.title,
        "heading": item.heading,
        "text": item.text,
        "url": item.url,
        "canonical_definition": item.canonical_definition,
        "review_status": item.review_status,
    }


def hydrate(packed: Sequence[PackedEvidence], *, locale: str | None = None) -> dict[str, Evidence]:
    """Resolve frozen references and optional media from the current catalogue snapshot."""
    evidence: dict[str, Evidence] = {}
    if not packed:
        return evidence
    with storage.snapshot():
        return _hydrate(packed, locale)


def _hydrate(packed: Sequence[PackedEvidence], locale: str | None) -> dict[str, Evidence]:
    evidence: dict[str, Evidence] = {}
    for row in packed:
        rid = row["record_id"]
        record = storage.get_record(rid)
        if record is None:
            raise ValueError(f"Evidence record missing from catalogue: {rid}")
        sid = row["section_id"]
        section = next((s for s in record["sections"] if s["id"] == sid), None)
        if section is None:
            section = {"id": sid, "type": "caption", "media_ids": [sid]}
        record_data = cast(dict[str, Any], record)
        section_data = cast(dict[str, Any], section)
        evidence[row["id"]] = Evidence(
            record_data,
            section_data,
            row["kind"],
            row["title"],
            row["heading"],
            row["text"],
            row["canonical_definition"],
            row["url"],
            row["review_status"],
            row["chunk_id"],
            image_for(record_data, section_data, locale) if locale is not None else None,
        )
    return evidence
