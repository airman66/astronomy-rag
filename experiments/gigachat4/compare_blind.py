"""Summarize one frozen blind baseline/candidate comparison without exposing cases."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def quality_pass(row: dict) -> bool:
    grade = row.get("grade")
    if not grade or row.get("error"):
        return False
    return (
        all(fact["correct"] and fact["supported"] for fact in grade["facts"])
        and grade["language_ok"]
        and grade["note_met"]
        and not grade["material_error"]
    )


def coverage_from_facts(row: dict) -> str:
    """Estimate coverage from the blinded fact review; citations remain separate."""
    grade = row.get("grade")
    if not grade or row.get("error"):
        return "unscored"
    facts = grade["facts"]
    correct = sum(fact["correct"] for fact in facts)
    if not facts or correct == 0:
        return "insufficient"
    if correct == len(facts):
        return "complete"
    return "partial"


def strict_score(model: dict) -> int | None:
    if model["strict_scored"] != model["attempted"]:
        return None
    return model["strict_pass"]


def profiles_match(baseline: dict, candidate: dict) -> bool:
    return baseline == candidate


def paired_input_checks(baseline: dict, candidate: dict) -> dict[str, bool]:
    """Prompt and retrieval code may differ; the questions and source snapshot must match."""
    return {
        key: baseline.get(key) == candidate.get(key)
        for key in ("questions_sha256", "corpus_sha256", "index_sha256")
    }


def summarize_run(report: dict) -> dict:
    rows = report["results"]
    model = report["models"]["deepseek"]
    by_category: dict[str, Counter] = defaultdict(Counter)
    by_locale: dict[str, Counter] = defaultdict(Counter)
    quality_count = 0
    coverage_matches = 0
    coverage_scored = 0
    coverage_proxy_counts = Counter()
    mode_counts = Counter()
    coverage_counts = Counter()
    for row in rows:
        passed = quality_pass(row)
        quality_count += passed
        by_category[row["category"]]["pass"] += passed
        by_category[row["category"]]["total"] += 1
        by_locale[row["locale"]]["pass"] += passed
        by_locale[row["locale"]]["total"] += 1
        inferred = coverage_from_facts(row)
        coverage_proxy_counts[inferred] += 1
        if inferred != "unscored":
            coverage_scored += 1
            coverage_matches += row.get("result_coverage") == inferred
        mode_counts[row.get("result_mode", "missing")] += 1
        coverage_counts[row.get("result_coverage", "missing")] += 1
    return {
        "attempted": model["attempted"],
        "valid_schema": model["valid_schema"],
        "errors": model["errors"],
        "manual_quality_pass": quality_count,
        "manual_quality_pass_upper_bound_for_strict": quality_count,
        "facts": {
            "correct": model["correct_facts"],
            "supported": model["supported_facts"],
            "total": model["graded_facts"],
        },
        "material_errors": model["material_errors"],
        "quality_pass_by_category": {
            key: dict(value) for key, value in sorted(by_category.items())
        },
        "quality_pass_by_locale": {
            key: dict(value) for key, value in sorted(by_locale.items())
        },
        "citation_checks": {
            key: {"passed": value, "scored": model["checks_scored"][key]}
            for key, value in model["checks_passed"].items()
            if key
            in (
                "raw_citation_ids",
                "citation_integrity",
                "source_kind",
                "expected_citations",
            )
        },
        "retrieval": {
            key: value for key, value in report["retrieval"].items() if key != "results"
        },
        "result_mode_counts": dict(sorted(mode_counts.items())),
        "result_coverage_counts": dict(sorted(coverage_counts.items())),
        "coverage_fact_proxy": {
            "derived_counts": dict(sorted(coverage_proxy_counts.items())),
            "matches": coverage_matches,
            "scored": coverage_scored,
            "attempted": len(rows),
        },
        "mode_alignment": {
            "matched": model["checks_passed"]["mode"],
            "scored": model["checks_scored"]["mode"],
            "total": model["attempted"],
            "status": (
                "scored against the frozen expected API mode"
                if model["checks_scored"]["mode"] == model["attempted"]
                else "partially unscorable: rubric lacks an expected API mode for some cases"
            ),
        },
        "coverage_alignment": {
            "matched": model["checks_passed"]["coverage"],
            "scored": model["checks_scored"]["coverage"],
            "total": model["attempted"],
            "status": (
                "scored against the frozen expected API coverage"
                if model["checks_scored"]["coverage"] == model["attempted"]
                else "partially unscorable: rubric lacks expected API coverage for some cases"
            ),
        },
        "strict_score": strict_score(model),
        "strict_scored": model["strict_scored"],
        "latency_ms": {"p50": model["llm_p50_ms"], "p95": model["llm_p95_ms"]},
        "usage": model["usage"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline-dir", default="baseline-production")
    parser.add_argument("--candidate-dir", default="candidate-low")
    parser.add_argument("--expected-cases", type=int, default=100)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    runs = (args.baseline_dir, args.candidate_dir)
    reports = {
        run: json.loads((root / run / "report.json").read_text()) for run in runs
    }
    inputs = {
        run: json.loads((root / run / "inputs.json").read_text())["configuration"]
        for run in runs
    }
    profiles = {}
    for run in runs:
        config = json.loads((root / run / "deepseek-configuration.json").read_text())[
            "configuration"
        ]
        request = config["request"]
        profiles[run] = {
            "request": request,
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "thinking": request.get("thinking"),
            "reasoning_effort": request.get("reasoning_effort"),
            "timeout_s": config["timeout_s"],
            "concurrency_per_provider": config["concurrency_per_provider"],
        }
    expected_ids = [row["id"] for row in reports[runs[0]]["results"]]
    for run in runs:
        ids = [row["id"] for row in reports[run]["results"]]
        if (
            set(ids) != set(expected_ids)
            or len(ids) != args.expected_cases
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(
                f"{run}: reports do not cover the same {args.expected_cases} unique cases"
            )
    common_inputs = paired_input_checks(inputs[runs[0]], inputs[runs[1]])
    if not all(common_inputs.values()):
        raise ValueError(f"Questions, corpus or index differ: {common_inputs}")
    if not profiles_match(profiles[runs[0]], profiles[runs[1]]):
        raise ValueError("Baseline and candidate use different model profiles")

    baseline_rows = {row["id"]: row for row in reports[runs[0]]["results"]}
    candidate_rows = {row["id"]: row for row in reports[runs[1]]["results"]}
    paired = Counter()
    for case_id in expected_ids:
        baseline_pass = quality_pass(baseline_rows[case_id])
        candidate_pass = quality_pass(candidate_rows[case_id])
        key = (
            "both_pass"
            if baseline_pass and candidate_pass
            else "both_fail"
            if not baseline_pass and not candidate_pass
            else "candidate_only"
            if candidate_pass
            else "baseline_only"
        )
        paired[key] += 1

    manifest = json.loads((root / "manifest.json").read_text())
    question_sha = hashlib.sha256((root / "questions.json").read_bytes()).hexdigest()
    rubric_sha = hashlib.sha256((root / "rubric.json").read_bytes()).hexdigest()
    if manifest.get("question_count", args.expected_cases) != args.expected_cases:
        raise ValueError(
            "Manifest question count does not match the requested comparison size"
        )
    if manifest.get("questions_sha256", manifest.get("question_sha256")) not in (
        None,
        question_sha,
    ):
        raise ValueError("Manifest question hash does not match questions.json")
    if manifest.get("rubric_sha256") not in (None, rubric_sha):
        raise ValueError("Manifest rubric hash does not match rubric.json")
    for run in runs:
        if inputs[run].get("questions_sha256") != question_sha:
            raise ValueError(f"{run}: frozen inputs do not match questions.json")
        if reports[run]["configuration"].get("rubric_sha256") != rubric_sha:
            raise ValueError(f"{run}: blind grades do not match rubric.json")
    baseline_model = reports[runs[0]]["models"]["deepseek"]
    candidate_model = reports[runs[1]]["models"]["deepseek"]
    strict_scored = all(
        model["strict_scored"] == model["attempted"]
        for model in (baseline_model, candidate_model)
    )
    summary = {
        "frozen_suite": {
            "freeze_date": manifest.get("freeze_date", manifest.get("date")),
            "questions": manifest.get("question_count", args.expected_cases),
            "real": manifest.get("real_question_count", manifest.get("real_count")),
            "synthetic": manifest.get(
                "synthetic_question_count",
                manifest.get(
                    "synthetic_count", manifest.get("composed_question_count")
                ),
            ),
            "languages": manifest.get("language_counts", manifest.get("locale_counts")),
            "categories": manifest.get(
                "category_counts", manifest.get("category_distribution")
            ),
            "questions_sha256": question_sha,
            "rubric_sha256": rubric_sha,
        },
        "paired_inputs_match": common_inputs,
        "prompt_match": inputs[runs[0]].get("prompt_sha256")
        == inputs[runs[1]].get("prompt_sha256"),
        "component_versions": {
            run: {
                key: inputs[run].get(key)
                for key in (
                    "prompt_version",
                    "prompt_sha256",
                    "source_policy_version",
                    "packing_version",
                    "corpus_sha256",
                    "index_sha256",
                )
            }
            for run in runs
        },
        "profiles": profiles,
        "baseline": summarize_run(reports[runs[0]]),
        "candidate": summarize_run(reports[runs[1]]),
        "paired_manual_quality": {**dict(paired), "total": len(expected_ids)},
        "scoring_limit": (
            "Strict scores use the expected API mode, expected coverage, citation checks and blind grades."
            if strict_scored
            else "Strict scores are unavailable for cases without compatible expected API mode or coverage; "
            "the manual quality pass count is an upper bound on strict pass."
        ),
    }
    output = (
        args.out.expanduser().resolve()
        if args.out
        else root / "comparison-summary.json"
    )
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
