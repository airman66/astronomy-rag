"""Evaluate answer modes, fact patterns and citations using the selected rubric."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from app.evaluation.evidence import covers, valid_sources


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
    blocks = result["blocks"]
    facts: dict[str, bool] = {}
    for entry in case.get("facts", []):
        fact: dict[str, Any] = entry
        groups: list[list[str]] = list(fact.get("evidence") or [])
        patterns: list[str] = list(fact["patterns"])
        facts[str(fact["id"])] = any(
            all(re.search(pattern, block["text"], re.IGNORECASE | re.DOTALL) for pattern in patterns)
            and covers(groups, [sources[i] for i in block["source_indices"] if 0 <= i < len(sources)])
            for block in blocks
        )
    forbidden = [
        pattern for pattern in case.get("forbidden", []) if re.search(pattern, result["answer"], re.I)
    ]
    checks = {
        "mode_correct": result["mode"] in case["expected_modes"],
        "coverage_correct": result["coverage"] in case.get("expected_coverages", ["complete"]),
        "source_valid": valid_sources(result, evidence),
        "required_sources": covers(case.get("evidence", []), sources),
    }
    return {
        **checks,
        "facts": facts,
        "forbidden_hits": forbidden,
        "passed": all(checks.values()) and all(facts.values()) and not forbidden,
    }
