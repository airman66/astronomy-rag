"""Full field-by-field EN→RU audit of every canonical glossary record.

Phases, each resumable from append-only JSONL checkpoints in data/eval/translation_audit/:

  collect  enumerate every non-empty translatable field of every record; identical EN/RU pairs
           form one review unit (deterministic, no network);
  review   reviewer model checks each unit in the context of its term;
  verify   an independent model re-checks every proposed correction;
  apply    writes verified corrections that pass deterministic guards into data/processed/terms,
           never touching reviewed records/media or earlier editorial edits, then synchronises
           related-term link texts with the final Russian titles;
  report   writes the per-record machine-checkable report (report.json + summary.md).

Automatic review is not a human confirmation: review.status of records is never changed here.
Usage: python -m scripts.translation_audit all --workers 8
"""

import argparse
import json
import os
from pathlib import Path

from app.infra.config import load_env
from app.pipeline.transactions import CommitConflict, recover_corpus
from scripts.translation_review.apply import run_apply, sync_editorial
from scripts.translation_review.collect import collect
from scripts.translation_review.common import load_records
from scripts.translation_review.packages import (
    export_review,
    export_verify,
    import_review,
    import_verify,
)
from scripts.translation_review.report import run_report
from scripts.translation_review.review import AuditIncomplete, run_review, run_verify
from scripts.translation_review.settings import AuditSettings


def main() -> None:
    """Parse options and run the cli command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "phase",
        choices=[
            "recover",
            "sync-editorial",
            "collect",
            "review",
            "verify",
            "export-review",
            "import-review",
            "export-verify",
            "import-verify",
            "apply",
            "report",
            "all",
        ],
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--corpus", choices=("terms", "reviews"))
    parser.add_argument("--review-model")
    parser.add_argument("--verify-model")
    parser.add_argument("--chunk", type=int, default=80)
    parser.add_argument("--files", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--requests",
        type=Path,
        nargs="*",
        default=[],
        help="Exported verify packages paired with --files responses",
    )
    parser.add_argument("--model", default="gpt-6-astra (Codex CLI)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=9000)
    parser.add_argument(
        "--limit-batches", type=int, default=None, help="pilot: review only the first N pending packages"
    )
    args = parser.parse_args()
    load_env(args.env_file)
    settings = AuditSettings.from_env(
        args.data_dir,
        corpus=args.corpus,
        review_model=args.review_model,
        verify_model=args.verify_model,
    )
    out = args.out or settings.output / "packages"
    units_path = settings.journal("units.json")
    if args.phase == "recover":
        try:
            recover_corpus(settings.data)
        except CommitConflict as exc:
            parser.exit(1, f"{exc}\n")
        return
    records = load_records(settings)
    if args.phase in ("sync-editorial", "all"):
        if sync_editorial(records, settings):
            records = load_records(settings)
        if args.phase == "sync-editorial":
            return
    if args.phase in ("collect", "all") or not units_path.exists():
        payload = collect(records, settings)
        print(
            f"collect: records={payload['records']} fields={payload['occurrences']} units={len(payload['units'])}",
            flush=True,
        )
    else:
        payload = json.loads(units_path.read_text(encoding="utf-8"))
    units = payload["units"]
    if args.phase == "export-review":
        export_review(units, records, out, args.max_chars, settings=settings)
        return
    if args.phase == "import-review":
        import_review(units, args.files, args.model, settings=settings)
        return
    if args.phase == "export-verify":
        export_verify(units, records, out, args.chunk, settings=settings)
        return
    if args.phase == "import-verify":
        try:
            import_verify(units, records, args.files, args.model, requests=args.requests, settings=settings)
        except ValueError as exc:
            parser.error(str(exc))
        return
    key = os.getenv("DEEPSEEK_API_KEY", "")
    for phase in ("review", "verify"):
        if args.phase not in (phase, "all"):
            continue
        backend = settings.review_backend if phase == "review" else settings.verify_backend
        if backend == "deepseek" and not key:
            raise SystemExit("DEEPSEEK_API_KEY missing")
        if backend == "runpod" and not (os.getenv("RUNPOD_API_KEY") and os.getenv("RUNPOD_ENDPOINT_ID")):
            raise SystemExit("RUNPOD_API_KEY and RUNPOD_ENDPOINT_ID required")
        if backend not in ("deepseek", "runpod", "ollama"):
            raise SystemExit(f"Unknown audit backend: {backend}")
    try:
        if args.phase in ("review", "all"):
            run_review(
                units, records, key, args.workers, args.max_chars, args.limit_batches, settings=settings
            )
        if args.phase in ("verify", "all"):
            run_verify(units, records, key, args.workers, settings=settings)
    except AuditIncomplete as exc:
        parser.exit(1, f"{exc}\n")
    if args.phase in ("apply", "all"):
        run_apply(units, records, settings)
        records = load_records(settings)
    if args.phase in ("report", "all"):
        run_report(records, payload, settings)
