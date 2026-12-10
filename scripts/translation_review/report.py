"""Build the field-level audit report and Markdown summary."""

import json
from collections import Counter, defaultdict
from typing import Any

from app.pipeline.translate import protected_tokens
from app.pipeline.translation_fields import fields
from scripts.translation_review.common import (
    REVIEW_PROMPT_VERSION,
    REVIEW_VERSIONS,
    VERIFY_PROMPT_VERSION,
    VERIFY_VERSIONS,
    latest,
    manual_definition_edits,
    manual_media_edits,
    manual_page_edits,
    now,
    read_jsonl,
    write_json,
)
from scripts.translation_review.proposals import independent, latest_decisions, verification_item
from scripts.translation_review.settings import AuditSettings


def run_report(
    records: dict[str, dict[str, Any]], units_payload: dict[str, Any], settings: AuditSettings
) -> dict[str, Any]:
    """Summarize review decisions and canonical edits for every record."""
    units: dict[str, dict[str, Any]] = units_payload["units"]
    reviews = latest(read_jsonl(settings.journal("review.jsonl")), REVIEW_VERSIONS)
    verifier_rows = read_jsonl(settings.journal("verify.jsonl"))
    bound = latest_decisions(verifier_rows, VERIFY_VERSIONS)
    current_decisions: dict[tuple[str, str], dict[str, Any]] = {}
    for unit_id, review in reviews.items():
        unit = units.get(unit_id)
        if not unit or unit["context_record"] not in records or review["verdict"] != "fix":
            continue
        proposal = verification_item(review, units, records)
        key = (unit_id, proposal["proposal_sha256"])
        if key in bound and independent(bound[key], review):
            current_decisions[key] = bound[key]
    historical = latest(
        [row for row in verifier_rows if not row.get("proposal_sha256") and isinstance(row.get("unit"), str)],
        VERIFY_VERSIONS,
    )
    historical_verifications = [
        *historical.values(),
        *(row for key, row in bound.items() if key not in current_decisions),
    ]
    applied_path = settings.journal("applied.json")
    runs: list[dict[str, Any]] = (
        json.loads(applied_path.read_text(encoding="utf-8"))["runs"] if applied_path.exists() else []
    )
    applied_by_field: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:  # later runs refine earlier fixes of the same field; keep the original "old"
        for row in run["applied"]:
            key = (row["record_id"], row["path"])
            applied_by_field[key] = (
                {**row, "old": applied_by_field[key]["old"]} if key in applied_by_field else row
            )
    for record_id, path, current, definition in manual_definition_edits(records, settings):
        key = (record_id, path)
        applied_by_field[key] = {
            "old": applied_by_field.get(key, {}).get("old", definition["previous_ru"]),
            "new": current,
            "source": "manual_review",
            "types": definition["types"],
            "verification": "compared_to_primary_source" if definition["sources"] else "compared_to_original",
        }
    manual = {
        (record_id, path): current
        for edits in (manual_media_edits(records, settings), manual_page_edits(records, settings))
        for record_id, path, current in edits
    }
    for key, current in manual.items():
        prior = applied_by_field.get(key)
        if prior and prior["new"] != current:
            applied_by_field[key] = {
                **prior,
                "new": current,
                "source": "manual_review",
                "verification": "compared_to_original",
            }
    disputed_by_field: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    disputes: list[dict[str, Any]] = runs[-1]["disputed"] if runs else []
    for row in disputes:
        if row["unit"] in units:
            disputed_by_field[(row["record_id"], row["path"])].append(row)
    unit_of_field: dict[tuple[str, str], dict[str, Any]] = {}
    for unit in units.values():
        for record_id, ru_path in unit["occurrences"]:
            unit_of_field[(record_id, ru_path)] = unit
    # Deterministic checks on the reviewed snapshot.
    variants: dict[tuple[str, str], set[str]] = defaultdict(set)
    for unit in units.values():
        for kind in unit["kinds"]:
            if kind in ("category", "link", "heading") and len(unit["en"]) <= 80:
                variants[(kind, unit["en"])].add(unit["ru"])
    report_records: dict[str, Any] = {}
    totals: Counter[str] = Counter()
    for record_id, record in records.items():
        checked: list[list[str | None]] = []
        issues: list[dict[str, object]] = []
        fixed: list[dict[str, object]] = []
        disputed: list[dict[str, object]] = []
        source_errors: list[dict[str, object]] = []
        deterministic: list[dict[str, object]] = []
        for field in fields(record):
            key = (record_id, field["ru_path"])
            unit = unit_of_field.get(key)
            if unit is None or unit["en"] != field["en"] or unit["ru"] != field["ru"]:
                checked.append([field["ru_path"], None, "not_covered"])
                totals["not_covered"] += 1
                continue
            review = reviews.get(unit["id"])
            verdict = review["verdict"] if review else "pending"
            if key in manual:
                review = None
                verdict = "manual_ok"
            checked.append([field["ru_path"], unit["id"][:16], verdict])
            totals[f"verdict_{verdict}"] += 1
            if review and review["issues"]:
                issues.append(
                    {
                        "path": field["ru_path"],
                        "types": sorted({issue["type"] for issue in review["issues"]}),
                        "notes": [issue["note"] for issue in review["issues"]],
                        "verdict": verdict,
                    }
                )
            if review and verdict == "source_error":
                source_errors.append(
                    {
                        "path": field["en_path"],
                        "note": review.get("note") or "; ".join(issue["note"] for issue in review["issues"]),
                    }
                )
            if review and verdict == "uncertain":
                disputed.append(
                    {"path": field["ru_path"], "reason": "reviewer_uncertain", "note": review.get("note", "")}
                )
            for row in disputed_by_field.get(key, []):
                disputed.append(
                    {
                        "path": field["ru_path"],
                        "reason": row["reason"],
                        "proposal": row["new"],
                        "note": row.get("verifier_reason", ""),
                    }
                )
            if key in applied_by_field:
                row = applied_by_field[key]
                fixed.append(
                    {
                        "path": field["ru_path"],
                        "old": row["old"],
                        "new": row["new"],
                        "source": row["source"],
                        "types": row["types"],
                        "verification": row.get("verification", "accepted_by_verifier"),
                    }
                )
            source_tokens = protected_tokens(unit["en"])
            translated_tokens = protected_tokens(unit["ru"])
            if source_tokens != translated_tokens:
                deterministic.append(
                    {
                        "check": "numbers_units",
                        "path": field["ru_path"],
                        "en": source_tokens,
                        "ru": translated_tokens,
                    }
                )
            for kind in unit["kinds"]:
                if len(variants.get((kind, unit["en"]), ())) > 1:
                    deterministic.append(
                        {
                            "check": "inconsistent_translation",
                            "path": field["ru_path"],
                            "variants": sorted(variants[(kind, unit["en"])]),
                        }
                    )
                    break
        for (rid, path), row in applied_by_field.items():
            if (
                rid == record_id
                and row["source"] == "link_sync"
                and not any(item["path"] == path for item in fixed)
            ):
                fixed.append(
                    {
                        "path": path,
                        "old": row["old"],
                        "new": row["new"],
                        "source": "link_sync",
                        "types": ["link"],
                    }
                )
        blocks = record["locales"]["ru"]["blocks"]
        for index, section in enumerate(record["sections"]):
            for field_name in ("heading", "body"):
                if section.get(field_name) and section.get(f"{field_name}_ru") != blocks.get(
                    section["id"], {}
                ).get(field_name):
                    deterministic.append(
                        {"check": "section_block_mismatch", "path": f"/sections/{index}/{field_name}_ru"}
                    )
        totals["fixed_without_verification"] += sum(
            1 for item in fixed if item.get("verification") == "applied_without_verification"
        )
        totals["fields"] += len(checked)
        totals["fixed"] += len(fixed)
        totals["disputed"] += len(disputed)
        totals["source_errors"] += len(source_errors)
        report_records[record_id] = {
            "review_status": record["review"]["status"],
            "fields_checked": checked,
            "issues": issues,
            "fixed": fixed,
            "disputed": disputed,
            "source_errors": source_errors,
            "deterministic": deterministic,
        }
    review_models = Counter(row.get("model", "?") for row in reviews.values())
    verify_models = Counter(row.get("model", "?") for row in current_decisions.values())
    for counter in ("fields", "fixed", "disputed", "source_errors"):
        totals.setdefault(counter, 0)
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": now(),
        "method": (
            "В отчёте учтены ручная сверка, вердикты прежних автоматических проверок и "
            "детерминированные проверки. Ручная сверка подтверждается контрольными суммами "
            "пары EN/RU и отмечается как manual_ok. Статусы review записей не меняются."
            if settings.review_corpus
            else "Автоматическое ревью: рецензент-модель проверяет каждое поле в контексте записи, каждое предложенное исправление независимо проверяет другая модель, затем детерминированные проверки. Не является подтверждением человеком; статусы review записей не меняются."
        ),
        "models": {"review": settings.review_model, "verify": settings.verify_model},
        "models_used": {
            "review_units_by_model": dict(review_models),
            "verified_proposals_by_model": dict(verify_models),
            "historical_verifications_by_model": dict(
                Counter(row.get("model", "?") for row in historical_verifications)
            ),
        },
        "prompt_versions": {"review": REVIEW_PROMPT_VERSION, "verify": VERIFY_PROMPT_VERSION},
        "field_columns": ["ru_path", "review_unit", "verdict"],
        "totals": dict(totals)
        | {
            "records": len(report_records),
            "review_units": len(units),
            "verified_proposals": len(current_decisions),
            "historical_verifications": len(historical_verifications),
        },
        "records": report_records,
    }
    write_json(settings.journal("report.json"), report)
    write_summary(report, settings)
    print(json.dumps(report["totals"], ensure_ascii=False), flush=True)
    return report


def write_summary(report: dict[str, Any], settings: AuditSettings) -> None:
    """Render the machine-readable review report as editorial Markdown."""
    totals = report["totals"]
    types: Counter[str] = Counter()
    for record in report["records"].values():
        for item in record["fixed"]:
            types.update(item["types"])
    lines = [
        "# Ревью переводов OAE Reviews" if settings.review_corpus else "# Ревью переводов глоссария",
        "",
        report["method"],
        "",
        f"- Учтено {totals['records']} записей, {totals['fields']} полей и {totals['review_units']} уникальных пар EN/RU.",
        f"- Вердикты по полям: сверено вручную {totals.get('verdict_manual_ok', 0)}, ok {totals.get('verdict_ok', 0)}, исправить {totals.get('verdict_fix', 0)}, ошибка оригинала {totals.get('verdict_source_error', 0)}, спорно {totals.get('verdict_uncertain', 0)}, не проверено {totals.get('verdict_pending', 0) + totals.get('not_covered', 0)}.",
        f"- Исправлено полей: {totals['fixed']}, из них без независимой проверки (решение заказчика, второй проход рецензента): {totals.get('fixed_without_verification', 0)}; спорных мест: {totals['disputed']}; замечаний к английскому оригиналу: {totals['source_errors']}.",
        f"- Актуальных решений независимой проверки — {totals['verified_proposals']}. Исторических решений — {totals['historical_verifications']}.",
        "- Типы исправлений: " + ", ".join(f"{name} {count}" for name, count in types.most_common()) + ".",
        "",
        "Модели по фактическим записям журналов: рецензент — "
        + ", ".join(
            f"`{name}` ({count})" for name, count in report["models_used"]["review_units_by_model"].items()
        )
        + "; проверка исправлений — "
        + ", ".join(
            f"`{name}` ({count})"
            for name, count in report["models_used"]["verified_proposals_by_model"].items()
        )
        + ". Полный отчёт по каждому ID: `report.json`.",
        "",
        "## Ошибки английского оригинала",
        "",
    ]
    for record_id, record in report["records"].items():
        seen: set[str] = set()
        for item in record["source_errors"]:
            if item["note"] in seen:
                continue  # the same English text is stored in several fields of one record
            seen.add(item["note"])
            lines.append(f"- `{record_id}` `{item['path']}`: {item['note']}")
    settings.journal("summary.md").write_text(
        "\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n"
    )
