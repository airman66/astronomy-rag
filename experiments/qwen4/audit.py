"""Verify paired requests, score available contracts, and export blind review packets."""

import argparse
import json
import math
import secrets
from collections import Counter
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from app.evaluation import covers, percentile, valid_sources
from app.evaluation.artifacts import frozen_digest as digest
from app.evaluation.artifacts import read_json
from app.evaluation.response import evaluate_response
from app.infra.files import checksum, write_json
from experiments.gigachat4.grade import REVIEW_GUIDE, citation_checks, first_rank
from experiments.gigachat4.run import EVAL
from experiments.qwen4.run import CONNECT_ERRORS, PROFILE_NAMES, REPLAY_ERRORS
from experiments.qwen4.suite import SCHEMA_VERSION, SUITES

SCORING_POLICIES = ("current", "legacy-v1")
MECHANICAL_SCHEMA_VERSION = {"current": SCHEMA_VERSION, "legacy-v1": 1}
ASTRONOMY_RUBRIC_SHA256 = (
    "88ffad3d7b45f17d630b9a20959239d5d931b54e2be0b67aab41aaea380594b2"
)
HISTORICAL_V1 = {
    "methodology": "v1",
    "mechanical_schema_version": 1,
    "date_local": "2026-12-05",
    "base_commit": "1700c6df4fb4f0ec6f37c87755bb6532b6a71025",
    "frozen_inputs_sha256": "3cc64d598874948120ce1e42c0cfea24e68bce1f385bfad7402bac1de8bb6183",
    "prompt_version": "2026-11-25.5",
    "packing_version": "2026-11-25.3",
    "index_manifest_sha256": "2df889f02ed2461d05e3538be0dcc34b9e29bbd0ee5976cb68e19993ba1f309e",
    "holdout_rubric_sha256": "839fc5680c75436659d62968ea58fa1582e90e5abfcb8b0d5210cc371327d873",
    "astronomy_rubric_sha256": ASTRONOMY_RUBRIC_SHA256,
    "encoder": "Qwen/Qwen3-Embedding-8B-GGUF",
    "encoder_dimension": 4096,
    "index_schema_version": 1,
    "rerank_enabled": False,
}


def verify_inputs(
    policy: str,
    configuration: Mapping[str, Any],
    inputs_sha: str,
    astronomy_sha: str,
    holdout_sha: str | None,
) -> None:
    """Verify the inputs."""
    production: Mapping[str, Any] = dict(configuration or {}).get("production") or {}
    rubrics: Mapping[str, Any] = dict(configuration or {}).get("rubrics") or {}
    if policy == "legacy-v1":
        if inputs_sha != HISTORICAL_V1["frozen_inputs_sha256"]:
            raise ValueError("legacy-v1 requires the 2026-12-05 frozen inputs")
        if holdout_sha != HISTORICAL_V1["holdout_rubric_sha256"]:
            raise ValueError("legacy-v1 requires the pinned closed holdout rubric")
        if astronomy_sha != ASTRONOMY_RUBRIC_SHA256:
            raise ValueError("legacy-v1 requires the pinned astronomy rubric")
        return
    if inputs_sha == HISTORICAL_V1["frozen_inputs_sha256"]:
        raise ValueError(
            "these inputs are the frozen 2026-12-05 v1 archive; "
            "pass --scoring-policy legacy-v1 to reproduce it"
        )
    if (
        production.get("mechanical_schema_version")
        != MECHANICAL_SCHEMA_VERSION["current"]
    ):
        raise ValueError("current scoring requires freshly frozen, versioned inputs")
    if astronomy_sha != rubrics.get("astronomy"):
        raise ValueError("astronomy rubric differs from the frozen inputs")


def load_rules(
    provenance: Mapping[str, Any],
    holdout_rubric: Path | None,
    astronomy_sha: str,
    holdout_sha: str | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str | None]]:
    """Load the rules."""
    sources: dict[str, Path] = {
        "astronomy": EVAL / "astronomy_v1_rubric.json",
        **{k: v for k, v in SUITES.items() if k != "astronomy"},
    }
    rules: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str | None] = {}
    questions: Mapping[str, Any] = provenance.get("questions") or {}
    for suite, path in sources.items():
        question_sha = checksum(SUITES[suite])
        frozen_sha = questions.get(suite)
        if frozen_sha is None or question_sha != frozen_sha:
            raise ValueError(f"{suite}: suite changed after freeze")
        hashes[suite] = astronomy_sha if suite == "astronomy" else question_sha
        rows: list[dict[str, Any]] = read_json(
            path
        )["rubric" if suite == "astronomy" else "questions"]
        for row in rows:
            rules[f"{suite}/{row['id']}"] = row
    if "holdout" in questions:
        if holdout_rubric is None:
            raise ValueError("Provide --holdout-rubric for the closed suite")
        hashes["holdout"] = holdout_sha
        for line in holdout_rubric.read_text().splitlines():
            holdout_row: dict[str, Any] = json.loads(line)
            rules[f"holdout/{holdout_row['id']}"] = holdout_row
    return rules, hashes


def astronomy_rule(
    suite: str, rule: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the astronomy rule for the current audit operation."""
    if suite == "astronomy":
        return dict(rule)
    if suite == "ab":
        return {**rule, "note": rule["expected"], "category": rule["kind"]}
    return {
        **rule,
        "category": "exact_passage",
        "expected_modes": ["article", "explain"],
        "facts": [
            {
                "claim": "Answer the question accurately with support from this passage.",
                "sources": [passage],
            }
            for passage in rule["passages"]
        ],
    }


def selectors(rule: Mapping[str, Any]) -> list[list[str]]:
    """Return the selectors for the current audit operation."""
    groups: list[list[str]] = list(rule.get("evidence") or [])
    facts: list[Mapping[str, Any]] = rule.get("facts") or []
    for fact in facts:
        groups.extend(fact.get("evidence") or [])
    return groups


def expected_retrieval(
    suite: str, rule: Mapping[str, Any], snapshot: Mapping[str, Any]
) -> bool | None:
    """Return the expected retrieval for the current audit operation."""
    evidence: list[dict[str, Any]] = snapshot["evidence"]
    if suite in ("astronomy", "ab", "oae"):
        facts: list[dict[str, Any]] = astronomy_rule(suite, rule)["facts"]
        ranks = [
            first_rank(evidence, fact["sources"]) for fact in facts if fact["sources"]
        ]
        return all(rank is not None for rank in ranks) if ranks else None
    if suite == "legacy":
        records = rule["expected_record_ids"]
        return covers([records], evidence) if records else None
    if suite in ("full", "article"):
        groups = selectors(rule)
        return covers(groups, evidence) if groups else None
    return None


def check(
    suite: str,
    rule: Mapping[str, Any],
    row: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    policy: str = "current",
) -> tuple[dict[str, bool], dict[str, Any] | None]:
    """Return the check for the current audit operation."""
    if "result" not in row:
        return {}, None
    result = row["result"]
    evidence = snapshot["evidence"]
    proposed = row["proposed"]
    proposed_ids = {
        item for block in proposed["blocks"] for item in block["evidence_ids"]
    }
    if proposed["definition_id"]:
        proposed_ids.add(proposed["definition_id"])
    checks = {
        "retrieved_ids": proposed_ids <= {item["id"] for item in evidence},
        "citation_integrity": valid_sources(result, evidence),
    }
    if suite in ("full", "article"):
        score = evaluate_response(rule, result, evidence)
        checks["rubric_patterns"] = score["passed"]
        return checks, None
    if suite == "legacy":
        expected = rule["expected_record_ids"]
        checks.update(
            mode=result["mode"] == rule["expected_mode"],
            required_sources=not expected or covers([expected], result["sources"]),
        )
        return checks, None
    if suite == "holdout":
        diagnostics = rule["diagnostic"]
        allowed: dict[tuple[str, str | None], set[str]] = {}
        for item in rule["allowed_sources"]:
            key = item["record_id"], item["section_id"]
            allowed.setdefault(key, set()).update(item["chunk_ids"])
        checks.update(
            diagnostic_mode=result["mode"] in diagnostics["expected_modes"],
            allowed_sources=all(
                (chunks := allowed.get((item["record_id"], item["section_id"])))
                is not None
                and (
                    not chunks or item["chunk_id"] is None or item["chunk_id"] in chunks
                )
                for item in result["sources"]
            ),
        )
        coverage_ok = result["coverage"] in diagnostics["expected_coverages"]
        if policy == "legacy-v1":
            checks["diagnostic_coverage"] = coverage_ok
        else:
            checks["coverage"] = coverage_ok
        _, blocks = citation_checks(result, evidence, {"facts": []})
        review_rule = {
            "facts": [item["criterion"] for item in rule["atomic_criteria"]],
            "fact_evidence": [item["evidence"] for item in rule["atomic_criteria"]],
            "strict_pass": rule["strict_pass"],
            "required_caveats": rule["required_caveats"],
            "material_errors": rule["material_errors"],
            "note": diagnostics.get("note"),
        }
    else:
        rubric = astronomy_rule(suite, rule)
        modes = [rubric["mode"]] if "mode" in rubric else rubric["expected_modes"]
        checks["mode"] = result["mode"] in modes
        coverage = rubric.get("coverage", rubric.get("expected_coverage"))
        if coverage is not None:
            checks["coverage"] = result["coverage"] == coverage
        citations, blocks = citation_checks(result, evidence, rubric)
        checks.update(citations)
        review_rule = {key: rubric[key] for key in ("facts", "note") if key in rubric}
    blind = {
        "question": snapshot["payload"]["question"],
        "locale": snapshot["payload"]["locale"],
        "rubric": review_rule,
        "answer": {
            "mode": result["mode"],
            "coverage": result["coverage"],
            "text": result["answer"],
            "blocks": blocks,
        },
    }
    return checks, blind


def metrics(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the metrics for the current audit operation."""
    readable = [row for row in rows if row["checks"]]
    states = Counter(row["error"] or "ok" for row in rows)
    usages: list[Mapping[str, Any]] = [row["usage"] for row in rows]
    completion = [usage.get("completion_tokens") for usage in usages]
    prompt = [usage.get("prompt_tokens") for usage in usages]
    costs = [usage.get("cost") for usage in usages]
    measured = [cost for cost in costs if isinstance(cost, (int, float))]
    timing = [row["llm_ms"] / 1000 for row in rows]
    readable_timing = [row["llm_ms"] / 1000 for row in readable]
    details: list[Mapping[str, Any]] = [
        usage.get("completion_tokens_details") or {} for usage in usages
    ]
    reasoning = [
        details_value
        for detail in details
        if type(details_value := detail.get("reasoning_tokens")) is int
    ]
    reasoning_chars = [
        row["reasoning_chars"] for row in rows if type(row["reasoning_chars"]) is int
    ]
    return {
        "attempted": len(rows),
        "readable": len(readable),
        "mechanical_pass": sum(passes(row) for row in readable),
        "failed_checks": dict(
            Counter(
                key for row in readable for key, ok in row["checks"].items() if not ok
            )
        ),
        "reasoning_observed": sum(row["reasoning_observed"] is True for row in rows),
        "reasoning_unknown": sum(row["reasoning_observed"] is None for row in rows),
        "p50_s": percentile(timing, 0.50),
        "p95_s": percentile(timing, 0.95),
        "readable_p50_s": percentile(readable_timing, 0.50),
        "readable_p95_s": percentile(readable_timing, 0.95),
        "reasoning_tokens_p50": percentile(reasoning, 0.50),
        "reasoning_tokens_p95": percentile(reasoning, 0.95),
        "reasoning_tokens_rows": len(reasoning),
        "reasoning_chars_p50": percentile(reasoning_chars, 0.50),
        "reasoning_chars_p95": percentile(reasoning_chars, 0.95),
        "prompt_tokens": sum(int(x) for x in prompt if isinstance(x, int)),
        "completion_tokens": sum(int(x) for x in completion if isinstance(x, int)),

        "token_usage_rows": sum(type(x) is int for x in completion),
        "cost_usd_reported": round(sum(measured), 8) if measured else None,
        "cost_rows": len(measured),
        "transport_retries": sum(len(row.get("attempts") or []) for row in rows),
        "worker_counts": dict(Counter(str(row["family_workers"]) for row in rows)),
        "states": dict(states),
        "models": dict(
            Counter(row["reported_model"] for row in rows if row["reported_model"])
        ),
        "providers": dict(
            Counter(
                row["reported_provider"] for row in rows if row["reported_provider"]
            )
        ),
    }


def passes(row: Mapping[str, Any]) -> bool:
    """Return the passes for the current audit operation."""
    live = [
        passed
        for key, passed in row["checks"].items()
        if not key.startswith("diagnostic_")
    ]
    return bool(live) and all(live)


def repeat_stability(
    rows: list[dict[str, Any]], repeated: set[str]
) -> dict[str, int]:
    """Return the repeat stability for the current audit operation."""
    outcomes: dict[str, list[bool]] = {case_id: [] for case_id in repeated}
    for row in rows:
        if row["id"] in outcomes:
            outcomes[row["id"]].append(passes(row))
    complete = [values for values in outcomes.values() if len(values) == 3]
    return {
        "complete_triplets": len(complete),
        "passed_3_of_3": sum(all(values) for values in complete),
        "passed_0_of_3": sum(not any(values) for values in complete),
        "unstable": sum(any(values) and not all(values) for values in complete),
    }


def paired(before: Mapping[str, bool], after: Mapping[str, bool]) -> dict[str, int | float]:
    """Return the paired for the current audit operation."""
    both = before.keys() & after.keys()
    before_wins = sum(before[key] and not after[key] for key in both)
    after_wins = sum(after[key] and not before[key] for key in both)
    n = before_wins + after_wins
    p = min(
        1.0,
        sum(math.comb(n, k) for k in range(min(before_wins, after_wins) + 1))
        / 2**n
        * 2,
    )
    return {
        "pairs": len(both),
        "before_wins": before_wins,
        "after_wins": after_wins,
        "ties": len(both) - n,
        "mcnemar_exact_p": round(p, 6),
    }


def checkpoint_rows(
    path: Path, partial: bool
) -> dict[tuple[str, int], dict[str, Any]]:
    """Return the checkpoint rows for the current audit operation."""
    content = path.read_bytes()
    if partial and content and not content.endswith(b"\n"):
        content = content.rpartition(b"\n")[0]
    rows = [json.loads(line) for line in content.splitlines()]
    by_key = {(row["id"], row["replicate"]): row for row in rows}
    if len(by_key) != len(rows):
        raise ValueError(f"{path.name}: duplicate generation keys")
    return by_key


def with_retries(
    rows: dict[tuple[str, int], dict[str, Any]],
    path: Path,
    partial: bool,
    errors: set[str] = CONNECT_ERRORS,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Return the with retries for the current audit operation."""
    if not path.exists():
        return rows
    for key, replay in checkpoint_rows(path, partial).items():
        initial = rows.get(key, {})
        if (
            initial.get("error") not in errors
            or initial["request_sha256"] != replay["request_sha256"]
        ):
            raise ValueError(
                f"{path.name}: replay does not match an initial rejected request"
            )
        rows[key] = {
            **replay,
            "llm_ms": initial["llm_ms"] + replay["llm_ms"],
            "attempts": (initial.get("attempts") or [])
            + (replay.get("attempts") or []),
        }
    return rows


def run(
    out: Path,
    holdout_rubric: Path | None,
    partial: bool,
    policy: str = "current",
) -> None:
    """Return the run for the current audit operation."""
    if policy not in SCORING_POLICIES:
        raise ValueError(f"unknown scoring policy {policy!r}")
    inputs = out / "inputs.json"
    frozen = read_json(inputs)
    inputs_sha = checksum(inputs)
    astronomy_path = EVAL / "astronomy_v1_rubric.json"
    astronomy_sha = checksum(astronomy_path)
    holdout_sha = checksum(holdout_rubric) if holdout_rubric else None
    configuration: dict[str, Any] = frozen.get("configuration") or {}
    verify_inputs(policy, configuration, inputs_sha, astronomy_sha, holdout_sha)
    rules, hashes = load_rules(
        configuration, holdout_rubric, astronomy_sha, holdout_sha
    )
    rules_by_request: dict[
        tuple[str, int], list[tuple[str, str, dict[str, Any]]]
    ] = {}
    retrieval: dict[str, bool | None] = {}
    for case in frozen["cases"]:
        case_id, request_id, replicate = case["id"], case["request"], case["replicate"]
        snapshot = frozen["requests"][request_id]
        suite = case_id.partition("/")[0]
        rule = rules[case_id]
        rules_by_request.setdefault((request_id, replicate), []).append(
            (case_id, suite, rule)
        )
        if replicate == 0:
            retrieval[case_id] = expected_retrieval(suite, rule, snapshot)
    primary: set[str] = {
        aliases[0][0]
        for (_, replicate), aliases in rules_by_request.items()
        if replicate == 0
    }
    repeated = {case["id"] for case in frozen["cases"] if case["replicate"] > 0}
    blind_key_path = out / "blind-seed.json"
    if not blind_key_path.is_file():
        write_json(blind_key_path, {"salt": secrets.token_hex(16)})
    salt: str = read_json(blind_key_path)["salt"]
    grading: dict[str, dict[str, Any]] = {}
    blind: dict[str, dict[str, Any]] = {}
    all_rows: dict[str, list[dict[str, Any]]] = {}
    configs: dict[str, dict[str, Any]] = {}
    for profile in PROFILE_NAMES:
        results = out / f"{profile}-answers.jsonl"
        if not results.exists():
            if not partial:
                raise ValueError(f"{profile}: missing results")
            continue
        config = read_json(out / f"{profile}-configuration.json")
        if config["configuration"]["inputs_sha256"] != inputs_sha:
            raise ValueError(f"{profile}: checkpoint references different inputs")
        configs[profile] = config
        rows = checkpoint_rows(results, partial)
        for suffix, errors in REPLAY_ERRORS.items():
            rows = with_retries(
                rows, out / f"{profile}-{suffix}-retries.jsonl", partial, errors
            )
        keys = rows.keys()
        if not keys <= rules_by_request.keys():
            raise ValueError(f"{profile}: unknown generation keys")
        if not partial and keys != rules_by_request.keys():
            raise ValueError(
                f"{profile}: incomplete results: {len(keys)} of {len(rules_by_request)}"
            )
        all_rows[profile] = []
        for row in rows.values():
            request_id, replicate = row["id"], row["replicate"]
            snapshot = frozen["requests"][request_id]
            if row["request_sha256"] != digest([frozen["system"], snapshot["payload"]]):
                raise ValueError(f"{profile}: request checksum mismatch")
            aliases: list[tuple[str, str, dict[str, Any]]] = rules_by_request[
                request_id, replicate
            ]
            for case_id, suite, rule in aliases:
                checks, packet = check(suite, rule, row, snapshot, policy)
                detail: dict[str, Any] = {
                    "id": case_id,
                    "suite": suite,
                    "replicate": replicate,
                    "checks": checks,
                    "locale": snapshot["payload"]["locale"],
                    "category": rule.get("category") or rule.get("kind") or suite,
                    **{
                        key: row.get(key)
                        for key in (
                            "reasoning_observed",
                            "reasoning_chars",
                            "llm_ms",
                            "error",
                            "reported_model",
                            "reported_provider",
                            "attempts",
                        )
                    },
                    "usage": row.get("usage") or {},
                    "family_workers": row.get(
                        "family_workers",
                        config["configuration"].get("family_concurrency"),
                    ),
                }
                all_rows[profile].append(detail)
                if packet is not None:
                    label = digest([salt, profile, case_id, replicate])[:20]
                    blind[label] = packet
                    grading[label] = {
                        "profile": profile,
                        "id": case_id,
                        "replicate": replicate,
                        "answer_sha256": digest(packet),
                        "checks": checks,
                    }
    by_suite: dict[str, dict[str, Any]] = {}
    winners: dict[str, dict[str, bool]] = {}
    for profile, rows in all_rows.items():
        winners[profile] = {
            row["id"]: passes(row)
            for row in rows
            if row["replicate"] == 0 and row["id"] in primary
        }
        by_suite[profile] = {
            "unique_first_calls": metrics(
                [r for r in rows if r["replicate"] == 0 and r["id"] in primary]
            ),
            "repeat_calls": metrics([r for r in rows if r["replicate"] > 0]),
            "repeat_stability": repeat_stability(rows, repeated),
            "suites": {
                suite: metrics(
                    [r for r in rows if r["suite"] == suite and r["replicate"] == 0]
                )
                for suite in sorted({r["suite"] for r in rows})
            },
            "locales": {
                locale: metrics(
                    [
                        r
                        for r in rows
                        if r["locale"] == locale
                        and r["replicate"] == 0
                        and r["id"] in primary
                    ]
                )
                for locale in ("en", "ru")
            },
            "categories": {
                name: metrics(
                    [
                        r
                        for r in rows
                        if r["category"] == name
                        and r["replicate"] == 0
                        and r["id"] in primary
                    ]
                )
                for name in sorted({r["category"] for r in rows})
            },
        }
    summary: dict[str, Any] = {
        "inputs_sha256": inputs_sha,
        "scoring_policy": policy,
        "mechanical_schema_version": MECHANICAL_SCHEMA_VERSION[policy],
        "methodology": "v1" if policy == "legacy-v1" else "current",
        "holdout_coverage_mechanical": policy == "current",
        "holdout_mode_diagnostic": True,
        "historical_v1": HISTORICAL_V1 if policy == "legacy-v1" else None,
        "rubric_checksums": hashes,
        "configuration": configs,
        "cases": len(retrieval),
        "unique_first_calls": len(primary),
        "total_jobs_per_profile": len(rules_by_request),
        "retrieval": {
            suite: dict(
                Counter(
                    str(status)
                    for case, status in retrieval.items()
                    if case.partition("/")[0] == suite
                )
            )
            for suite in sorted({case.partition("/")[0] for case in retrieval})
        },
        "profiles": by_suite,
        "pairs": {
            f"{left}/{right}": paired(winners[left], winners[right])
            for left, right in combinations(winners, 2)
        },
    }
    write_json(out / "audit.json", all_rows)
    write_json(out / "summary.json", summary)
    write_json(out / "blind-key.json", grading)
    write_json(
        out / "blind-packet.json", {label: blind[label] for label in sorted(blind)}
    )
    (out / "review-instructions.txt").write_text(REVIEW_GUIDE)
    print(f"{len(all_rows)} profiles audited, {len(blind)} review items", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout-rubric", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument(
        "--scoring-policy",
        choices=SCORING_POLICIES,
        default="current",
        help=(
            "current: holdout coverage is mechanical; "
            "legacy-v1: reproduce the 2026-12-05 archive exactly"
        ),
    )
    args = parser.parse_args()
    run(args.out, args.holdout_rubric, args.partial, args.scoring_policy)
