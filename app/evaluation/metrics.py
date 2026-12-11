"""Aggregates over per-case values, identical in every benchmark."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from app.infra.json_types import object_mapping


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Nearest-rank percentile rounded to milliseconds precision.

    The rank is ``ceil(fraction * n)`` with a one-based floor of one, so the
    values of a report keep the exact numbers earlier experiments published.
    An empty sequence has no percentile.
    """
    if not values:
        return None
    return round(sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)], 3)


def usage_totals(usages: Iterable[Mapping[str, object]]) -> dict[str, int]:
    """Sum reported token counters using the established Chat Completions fields."""
    totals: Counter[str] = Counter()
    for usage in usages:
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens"):
            value = usage.get(name)
            if isinstance(value, int):
                totals[name] += value
        raw_details = usage.get("completion_tokens_details")
        details = object_mapping(raw_details) if raw_details is not None else {}
        reasoning = details.get("reasoning_tokens")
        if isinstance(reasoning, int):
            totals["reasoning_tokens"] += reasoning
    return dict(totals)
