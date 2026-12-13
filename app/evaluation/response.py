"""Evaluate answer modes, fact patterns and citations using the selected rubric."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from app.evaluation.evidence import covers, passage_rank, valid_sources


def evaluate_response(
    case: Mapping[str, Any],
    result: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score one rendered answer against the case's expected modes, facts and sources.

    Fact patterns are lexical cues combined with the fact's own citation groups;
    ``passed`` requires every structural check, every fact and no forbidden hit.
    """
    sources = result["sources"]
    blocks: Sequence[Mapping[str, Any]] = result["blocks"]
    valid = valid_sources(result, evidence)
    # Resolve text from the frozen snapshot, never from model-supplied sources.
    by_key = {(row["record_id"], row["section_id"], row.get("chunk_id")): row for row in evidence}
    cited: list[Mapping[str, Any]] = (
        [by_key[(source["record_id"], source["section_id"], source.get("chunk_id"))] for source in sources]
        if valid
        else []
    )

    def quotes_match(rule: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bool:
        return all(passage_rank(passage, rows) is not None for passage in rule.get("passages", []))

    facts: dict[str, bool] = {}
    for entry in case.get("facts", []):
        fact: dict[str, Any] = entry
        groups: list[list[str]] = list(fact.get("evidence") or [])
        patterns: list[str] = list(fact["patterns"])
        facts[str(fact["id"])] = False
        for block in blocks if valid else ():
            linked: list[Mapping[str, Any]] = [cited[i] for i in block["source_indices"]]
            if (
                covers(groups, linked)
                and quotes_match(fact, linked)
                and all(re.search(pattern, block["text"], re.IGNORECASE | re.DOTALL) for pattern in patterns)
            ):
                facts[str(fact["id"])] = True
                break
    forbidden = [
        pattern for pattern in case.get("forbidden", []) if re.search(pattern, result["answer"], re.I)
    ]
    checks = {
        "mode_correct": result["mode"] in case["expected_modes"],
        "coverage_correct": result["coverage"] in case.get("expected_coverages", ["complete"]),
        "source_valid": valid,
        "required_passages": quotes_match(case, cited),
        "required_sources": covers(case.get("evidence", []), sources),
    }
    return {
        **checks,
        "facts": facts,
        "forbidden_hits": forbidden,
        "passed": all(checks.values()) and all(facts.values()) and not forbidden,
    }
