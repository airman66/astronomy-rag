"""Verify blind semantic reviews and aggregate strictly paired verdicts."""

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

from app.evaluation.artifacts import frozen_digest as digest
from app.evaluation.artifacts import read_json
from app.infra.files import checksum, write_json
from experiments.gigachat4.grade import Grade
from experiments.qwen4.audit import paired, passes


def summarize_review(out: Path, manual_file: Path) -> dict[str, Any]:
    """Summarize the review."""
    packets = read_json(out / "blind-packet.json")
    keys = read_json(out / "blind-key.json")
    manual = read_json(manual_file)
    grades = manual["grades"]
    if not manual["reviewer"] or not grades or not grades.keys() <= packets.keys():
        raise ValueError("Invalid reviewer or unknown blind labels")
    per_profile: dict[str, dict[str, Any]] = {}
    outcomes: dict[str, dict[Any, bool]] = {}
    for label, item in grades.items():
        packet = packets[label]
        key = keys[label]
        if (
            digest(packet) != item["answer_sha256"]
            or digest(packet) != key["answer_sha256"]
        ):
            raise ValueError(f"{label}: stale review")
        grade = Grade.model_validate(item["grade"])
        if len(grade.facts) != len(packet["rubric"]["facts"]):
            raise ValueError(f"{label}: wrong number of fact verdicts")
        strict = (
            passes(key)
            and all(fact.correct and fact.supported for fact in grade.facts)
            and grade.language_ok
            and not grade.material_error
            and grade.note_met
        )
        profile = key["profile"]
        row = per_profile.setdefault(
            profile,
            {
                "reviewed": 0,
                "strict": 0,
                "material_errors": 0,
                "correct_facts": 0,
                "supported_facts": 0,
                "facts": 0,
            },
        )
        row["reviewed"] += 1
        row["strict"] += strict
        row["material_errors"] += grade.material_error
        row["facts"] += len(grade.facts)
        row["correct_facts"] += sum(fact.correct for fact in grade.facts)
        row["supported_facts"] += sum(fact.supported for fact in grade.facts)
        outcomes.setdefault(profile, {})[key["id"], key["replicate"]] = strict
    return {
        "reviewer": manual["reviewer"],
        "reviews_sha256": checksum(manual_file),
        "reviewed": len(grades),
        "profiles": per_profile,
        "pairs": {
            f"{left}/{right}": paired(outcomes[left], outcomes[right])
            for left, right in combinations(sorted(outcomes), 2)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manual", type=Path, required=True)
    args = parser.parse_args()
    report = summarize_review(args.out, args.manual)
    write_json(args.out / "review-summary.json", report)
    print(f"{report['reviewed']} blind reviews aggregated")
