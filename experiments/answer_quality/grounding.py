"""Combine a blind per-part review with mechanical checks on a frozen answer."""

from collections.abc import Mapping, Sequence
from typing import Any

from app.evaluation.evidence import matches_source, passage_rank
from app.evaluation.response import evaluate_response


def score_review(
    case: Mapping[str, Any],
    answer: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    review: Mapping[str, Any],
) -> dict[str, Any]:
    """Require one zero-based block witness per ordered answerable part.

    The reviewer sees numbered blocks, never the experiment arm. A missing
    source scenario has no answerable parts and must explicitly expect a
    refusal. The model cannot waive a missing passage or change a denominator.
    """
    checks = evaluate_response(case, answer, evidence)
    parts = case["parts"]
    blocks = answer["blocks"]
    reviewed = review.get("parts")
    # A model may hallucinate the status or call a required refusal false.
    # Record disagreements separately. Never silently turn them into a pass.
    conflict = (review.get("false_complete") is True and answer["coverage"] != "complete") or (
        review.get("false_refusal") is True and case.get("expected_coverages") == ["insufficient"]
    )
    verdict = (
        review.get("adequate") is True
        and review.get("unsupported") is False
        and review.get("false_complete") is False
        and review.get("false_refusal") is False
    )
    complete = isinstance(reviewed, list) and len(reviewed) == len(parts)
    witnesses: list[bool] = []
    for i, part in enumerate(parts):
        entry = reviewed[i] if isinstance(reviewed, list) and complete else None
        index = entry.get("block") if isinstance(entry, dict) else None
        ok = (
            checks["source_valid"]
            and type(index) is int
            and 0 <= index < len(blocks)
            and bool(blocks[index]["text"].strip())
            and blocks[index]["text"] in answer["answer"]
            and (bool(part.get("source")) or answer["grounding"] == "model")
            and isinstance(entry, dict)
            and entry.get("correct") is True
        )
        if ok and part.get("source"):
            linked = [answer["sources"][j] for j in blocks[index]["source_indices"]]
            keys = {(s["record_id"], s["section_id"], s.get("chunk_id")) for s in linked}
            rows = [
                row for row in evidence if (row["record_id"], row["section_id"], row.get("chunk_id")) in keys
            ]
            ok = any(matches_source(row, part["source"]) for row in rows)
            if part.get("quote"):
                ok = ok and passage_rank(part, rows) is not None
        witnesses.append(ok)
    refusal = (
        not parts
        and answer["coverage"] == "insufficient"
        and case.get("expected_coverages") == ["insufficient"]
    )
    supported = complete and (all(witnesses) if parts else refusal)
    return {
        "mechanical": checks,
        "review_ok": verdict,
        "review_conflict": conflict,
        "unexpected_complete": answer["coverage"] == "complete" and not checks["coverage_correct"],
        "parts_supported": witnesses,
        "passed": checks["passed"] and supported and verdict,
    }
