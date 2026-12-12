"""Check an aggregate blind comparison before recommending an assistant release."""

import argparse
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.evaluation import read_json_object

ERRORS = ("material_error", "false_attribution", "unsupported", "false_refusal", "unjustified_complete")
CELLS = ("both", "only_baseline", "only_candidate", "neither")


def _count(row: Mapping[str, Any], key: str, limit: int | None = None) -> int:
    value = row[key]
    if type(value) is not int or value < 0 or (limit is not None and value > limit):
        raise ValueError(f"invalid count {key}")
    return value


def _check(report: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    n = _count(report, "n")
    if n == 0:
        return ["empty experiment"]
    review = report["review"]
    for field in ("p_pairs", "q_pairs"):
        if _count(review, field, n) != n:
            reasons.append(f"incomplete review {field}")

    arms = report["variants"]
    for side in ("baseline", "candidate"):
        arm = arms[side]
        success = _count(arm, "success", n)
        if success != n:
            reasons.append(f"{side} has {n - success} failed attempts")
        if _count(arm, "strict", success) > _count(arm, "grounded", success):
            reasons.append(f"{side} strict exceeds grounded")
    for field in ERRORS:
        before, after = (_count(arms[side], field, n) for side in ("baseline", "candidate"))
        if after > before:
            reasons.append(f"{field} increased from {before} to {after}")

    for metric, table in (("strict", report), ("grounded", report["grounded"])):
        if _count(table, "n") != n or sum(_count(table, key, n) for key in CELLS) != n:
            reasons.append(f"{metric} incomplete paired table")
        for side in ("baseline", "candidate"):
            if table["both"] + table[f"only_{side}"] != arms[side][metric]:
                reasons.append(f"{metric} inconsistent {side} total")
        interval = table["interval"]
        lo, hi = interval["lower_pp"], interval["upper_pp"]
        if (
            not all(type(x) in (float, int) and math.isfinite(x) for x in (lo, hi))
            or not -100 <= lo <= hi <= 100
        ):
            raise ValueError(f"invalid {metric} interval")
        if lo <= 0 or table["only_candidate"] <= table["only_baseline"]:
            reasons.append(f"{metric} improvement not established")
    return reasons


def blockers(report: Mapping[str, Any]) -> list[str]:
    """Fail closed on missing judgments, inconsistent margins or an increase in any harm."""
    try:
        return _check(report)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return [f"invalid aggregate {exc}"]


def main() -> int:
    """Return a nonzero exit status whenever the blind result blocks promotion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    failures = blockers(read_json_object(parser.parse_args().report))
    print("\n".join(failures) if failures else "PASS")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
