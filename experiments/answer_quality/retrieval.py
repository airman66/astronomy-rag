# --- experiments/answer_quality/retrieval.py ---
"""Run one answer-quality capture: one --label, explicit --output, optional --check gate.

Every number here comes from one warmup plus one measured pass per case over the
current working tree. Three case sets are measured, each once per label:

* ``oae`` (+ ``auto``) — the 48 ordinary OAE passage questions, run with the
  suite's ``requested_mode`` and again with ``auto``.
* ``full`` (34), ``scoped`` (4), ``v1`` (79) — the remaining public suites.
* ``template-a`` / ``template-b`` — 40 generated cases each (20 RU + 20 EN),
  built from unique article title pairs of the live catalogue with one and two
  article cues in the query.

The report carries snapshot fingerprints taken before and after the pass, the
legacy ``missing_requirements`` / ``first_rank`` audit per case, the first rank
at which each pipeline stage satisfies the case (FTS excerpts, dense, fusion, packing,
final), and p50/p95 wall-clock retrieval speed. Nothing is written unless
``--output`` names a path, and that path is replaced atomically.

Usage:
    python -m experiments.answer_quality.retrieval --label before --output /tmp/before.json
    python -m experiments.answer_quality.retrieval --label after --output /tmp/after.json --check
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from app.assistant import retrieval as retrieval_module
from app.assistant.service import prepare_answer
from app.catalog import bge, search, storage, vector
from app.catalog.index import ARTIFACT_HASH_FIELDS, MANIFEST_NAME
from app.evaluation import evidence_rows
from app.infra.files import checksum
from experiments.bge_m3_migration.retrieval import (
    load_questions,
    missing_requirements,
    source_groups,
)
from experiments.gigachat4.grade import first_rank

ROOT = Path(os.getenv("ANSWER_QUALITY_ROOT") or Path(__file__).resolve().parents[2])
INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "data" / "eval" / "assistant"
PYCACHE = "__pycache__"

OAE_TOTAL = 48
AUTO_TOTAL = 48
FULL_TOTAL = 34
SCOPED_TOTAL = 4
V1_TOTAL = 79
V1_COMPARISON_TOTAL = 14
V1_DEFINITIONS_TOTAL = 16
TEMPLATE_TOTAL = 40

GATE = {
    "oae": OAE_TOTAL,
    "auto": AUTO_TOTAL,
    "full": FULL_TOTAL,
    "scoped": SCOPED_TOTAL,
    "v1": V1_TOTAL,
    "v1_comparison": V1_COMPARISON_TOTAL,
    "v1_definitions": V1_DEFINITIONS_TOTAL,
    "template_a": TEMPLATE_TOTAL,
    "template_b": TEMPLATE_TOTAL,
}

# Stage keys captured through the production call chain, in packing order.
# ``rank`` keeps every dense call (global and in-article); ``rrf`` keeps every
# fusion; ``final`` is the packed evidence the model would have seen.
STAGES = ("fts", "rank", "rrf", "payload", "final")
TIMED = ("rank", "rrf", "fts", "payload", "final", "bge")


class CaptureError(RuntimeError):
    """The capture cannot produce a comparable report."""


# --------------------------------------------------------------------------- #
# Fingerprints
# --------------------------------------------------------------------------- #


def _tree_sha256(root: Path) -> tuple[str, int]:
    """sha256 over a sorted ``relpath\0size\0sha256`` listing, __pycache__ excluded."""
    digest = hashlib.sha256()
    count = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        parts = set(path.relative_to(root).parts)
        if PYCACHE in parts or path.suffix in {".pyc", ".pyo"}:
            continue
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode())
        digest.update(b"\0")
        digest.update(checksum(path).encode())
        digest.update(b"\0")
        count += 1
    return digest.hexdigest(), count


def _file_sha256(path: Path) -> str | None:
    return checksum(path) if path.is_file() else None


def _manifest_files(directory: Path) -> list[str]:
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_bytes())
    return sorted(k for k in manifest if k.endswith("_sha256"))


def snapshot_fingerprints() -> dict[str, Any]:
    """Content hashes of everything the capture reads, for before/after comparison.

    Index artifacts are hashed by the exact file names the current manifest
    declares in ``ARTIFACT_HASH_FIELDS``; a declared artifact that is missing is
    reported as ``None`` and never replaced by the manifest's own value, so a
    comparison cannot pass by echoing what it was supposed to verify.
    """
    manifest_path = INDEX_DIR / MANIFEST_NAME
    if not manifest_path.is_file():
        raise CaptureError(f"missing index manifest {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    declared = {
        filename: manifest.get(field) for filename, field in ARTIFACT_HASH_FIELDS.items() if field in manifest
    }
    if not declared:
        raise CaptureError("index manifest declares no artifact hashes")
    files = {filename: _file_sha256(INDEX_DIR / filename) for filename in sorted(declared)}
    absent = sorted(name for name, value in files.items() if value is None)
    mismatched = sorted(
        name for name, value in files.items() if value is not None and value != declared[name]
    )
    tree_sha, tree_count = _tree_sha256(INDEX_DIR)
    corpus = None
    try:
        corpus = storage.corpus_version()
    except Exception as exc:  # noqa: BLE001 - fingerprint must not abort the capture
        corpus = f"error:{type(exc).__name__}"
    datasets = {
        path.name: _file_sha256(path)
        for path in sorted(EVAL_DIR.glob("*.json"))
        if path.stem.endswith(("_questions", "_rubric"))
    }
    sources = {
        str(path.relative_to(ROOT)): _file_sha256(path)
        for path in sorted((ROOT / "app").rglob("*.py"))
        if PYCACHE not in path.parts
    }
    return {
        "index_catalog_sha256": tree_sha,
        "index_catalog_files": tree_count,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_files": _manifest_files(INDEX_DIR),
        "manifest_corpus_sha256": manifest.get("corpus_sha256"),
        "index_files": files,
        "index_files_absent": absent,
        "index_files_mismatched": mismatched,
        "corpus_sha256": corpus,
        "datasets": datasets,
        "app_sources": sources,
        "app_sources_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
    }


def compare_fingerprints(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """Human-readable differences between two snapshots, empty when stable."""
    drift: list[str] = []
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            drift.append(f"{key}: {before.get(key)!r} -> {after.get(key)!r}")
    return drift


def _validate_snapshot(snapshot: Mapping[str, Any]) -> None:
    """Fail closed on a missing or mismatched index artifact before any request.

    An absent artifact is not obtainable from the manifest's own declaration,
    and a mismatched artifact means the tree does not match what the manifest
    claims. The manifest's ``corpus_sha256`` must equal the catalogue's actual
    corpus version; any error reading either fails the capture rather than
    pretending the search ran.
    """
    absent = sorted(snapshot.get("index_files_absent", ()))
    if absent:
        raise CaptureError(f"index artifacts absent before capture: {absent}")
    mismatched = sorted(snapshot.get("index_files_mismatched", ()))
    if mismatched:
        raise CaptureError(f"index artifacts do not match the manifest: {mismatched}")
    manifest_corpus = snapshot.get("manifest_corpus_sha256")
    live_corpus = snapshot.get("corpus_sha256")
    if live_corpus is None or str(live_corpus).startswith("error:"):
        raise CaptureError("catalogue corpus version is unavailable")
    if manifest_corpus is None or manifest_corpus != live_corpus:
        raise CaptureError(
            f"index manifest corpus {manifest_corpus!r} does not match the live {live_corpus!r}"
        )


# --------------------------------------------------------------------------- #
# Case selection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Case:
    """One measured question plus the legacy audit inputs it was built from."""

    id: str
    kind: str
    case: dict[str, Any]
    scope: tuple[str, ...] = ()
    group: str | None = None

    @property
    def question(self) -> str:
        """The measured query: the case question followed by its scope selectors."""
        parts = [str(self.case["question"])]
        parts.extend(self.scope)
        return " ".join(part for part in parts if part)

    @property
    def requested_mode(self) -> str:
        """The retrieval mode the case asks for, defaulting to ``auto``."""
        return str(self.case.get("requested_mode", "auto"))

    @property
    def locale(self) -> str:
        """The case locale, always present in the source datasets."""
        return str(self.case["locale"])

    @property
    def category(self) -> str | None:
        """The rubric category when the case carries a rubric, else ``None``."""
        rubric = self.case.get("rubric")
        if isinstance(rubric, Mapping):
            value = rubric.get("category")
            return str(value) if value else None
        return None


def _unique(cases: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for case in cases:
        key = str(case["id"])
        if key in seen:
            raise CaptureError(f"duplicate case ID {key}")
        seen.add(key)
        result.append(dict(case))
    return result


def _scope_of(case: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the sorted unique source-part prefixes named by the case groups."""
    return tuple(
        sorted({selector.partition("#")[0] for group in source_groups(dict(case)) for selector in group})
    )


def load_rubric() -> dict[str, dict[str, Any]]:
    """Load ``astronomy_v1_rubric.json`` as an id -> entry mapping."""
    path = EVAL_DIR / "astronomy_v1_rubric.json"
    payload = json.loads(path.read_bytes())
    return {str(row["id"]): dict(row) for row in payload["rubric"]}


def load_public_cases() -> dict[str, list[Case]]:
    """The 165 ordinary cases plus the two 40-case template suites."""
    oae_cases, _ = load_questions("oae_passage_questions", "full_questions")
    oae_pool = _unique(
        case
        for case in oae_cases
        if (case.get("passages") or source_groups(case)) and case.get("requested_mode") != "general"
    )
    oae = [Case(str(c["id"]), "oae", c) for c in oae_pool if c.get("passages")]
    # The 48 ordinary OAE passage questions are the ones carrying passages.
    auto = [
        Case(str(c["id"]), "auto", {**c, "requested_mode": "auto"}) for c in oae_pool if c.get("passages")
    ]
    full = [Case(str(c["id"]), "full", c) for c in oae_pool if not c.get("passages")]

    scoped_cases, _ = load_questions("article_questions")
    scoped = [
        Case(str(c["id"]), "scoped", c, _scope_of(c)) for c in _unique(scoped_cases) if source_groups(c)
    ]

    rubric = load_rubric()
    v1_cases, _ = load_questions("astronomy_v1_questions")
    v1: list[Case] = []
    if len(rubric) != 100 or set(rubric) != {str(case["id"]) for case in _unique(v1_cases)}:
        raise CaptureError("Astronomy v1 questions and rubric must have the same 100 IDs")
    for case in _unique(v1_cases):
        entry = rubric.get(str(case["id"]))
        if not entry:
            continue
        if not any(fact.get("sources") for fact in entry.get("facts", [])):
            continue
        v1.append(Case(str(case["id"]), "v1", {**case, "rubric": entry}, group=str(entry["category"])))

    total = len(oae) + len(full) + len(scoped) + len(v1)
    if total != 165:
        raise CaptureError(f"expected 165 public cases, got {total}")
    if len(oae) != OAE_TOTAL:
        raise CaptureError(f"expected {OAE_TOTAL} oae cases, got {len(oae)}")
    if len(auto) != AUTO_TOTAL:
        raise CaptureError(f"expected {AUTO_TOTAL} auto cases, got {len(auto)}")
    if len(full) != FULL_TOTAL:
        raise CaptureError(f"expected {FULL_TOTAL} full cases, got {len(full)}")
    if len(scoped) != SCOPED_TOTAL:
        raise CaptureError(f"expected {SCOPED_TOTAL} scoped cases, got {len(scoped)}")
    if len(v1) != V1_TOTAL:
        raise CaptureError(f"expected {V1_TOTAL} v1 cases, got {len(v1)}")

    return {
        "oae": oae,
        "auto": auto,
        "full": full,
        "scoped": scoped,
        "v1": v1,
    }


def build_templates(count_per_locale: int = 20) -> dict[str, list[Case]]:
    """Generate the same article pairs in two phrasings for each locale."""
    from itertools import combinations, islice

    with storage.snapshot() as snapshot:
        rows = sorted(snapshot.article_titles())

    templates: dict[str, list[Case]] = {"template_a": [], "template_b": []}
    for loc in ("en", "ru"):
        idx = 1 if loc == "en" else 2
        for left, right in islice(combinations(rows, 2), count_per_locale):
            a, b = left[idx], right[idx]
            for variant in (1, 2):
                if loc == "en":
                    question = (
                        f"Use the articles “{a}” and “{b}” to compare them"
                        if variant == 1
                        else f"Use the article “{a}” and the article “{b}” to compare them"
                    )
                else:
                    question = (
                        f"По статьям «{a}» и «{b}» сравни их"
                        if variant == 1
                        else f"По статье «{a}» и статье «{b}» сравни их"
                    )
                case_id = f"article-{loc}-{variant}-{left[0]}-{right[0]}"
                cohort = "template_a" if variant == 1 else "template_b"
                templates[cohort].append(
                    Case(
                        case_id,
                        cohort,
                        {
                            "id": case_id,
                            "pair": f"{loc}-{left[0]}-{right[0]}",
                            "question": question,
                            "locale": loc,
                            "requested_mode": "article",
                            "expected_scope": [left[0], right[0]],
                            "evidence": [[left[0]], [right[0]]],
                        },
                    )
                )
    return templates


def legacy_pass(case: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bool:
    """Return the historical verdict for one case, unchanged from the capture baseline."""
    rubric = case.get("rubric")
    if isinstance(rubric, Mapping):
        facts = [f for f in rubric.get("facts", []) if f.get("sources")]
        if not facts:
            return False
        row_dicts = [dict(row) for row in rows]
        return all(first_rank(row_dicts, f["sources"]) for f in facts)
    if not (case.get("passages") or source_groups(dict(case))):
        return False
    return not any(legacy_missing(case, rows).values())


def legacy_missing(case: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the historical missing-requirement report: rubric ranks or group gaps."""
    rubric = case.get("rubric")
    if isinstance(rubric, Mapping):
        row_dicts = [dict(row) for row in rows]
        ranks = {
            str(fact.get("id", index)): first_rank(row_dicts, fact["sources"])
            for index, fact in enumerate(rubric.get("facts", []))
            if fact.get("sources")
        }
        return {"ranks": ranks}
    return missing_requirements(dict(case), [dict(row) for row in rows])


@dataclass
class Stage:
    """One stage call: its order, raw rows, first passing rank and the time it took."""

    key: str
    order: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    first_pass: int | None = None
    elapsed_ms: float = 0.0


def _raw_row(row: Mapping[str, Any], position: int) -> dict[str, Any]:
    """Keep one candidate as the shared evaluator reads it.

    ``record_id``, ``section_id`` and ``text`` are the names
    ``app.evaluation.matches_source`` and ``passage_rank`` consume, so the
    stored row can be scored by the same functions as production evidence.
    FTS candidates only expose the first 400 characters of their section.
    A missing quote at that stage does not imply a missing section.
    """
    return {
        "position": position,
        "score": row.get("score"),
        "record_id": row.get("record_id"),
        "section_id": row.get("section_id"),
        "chunk_id": row.get("chunk_id"),
        "text": row.get("evidence_text") or row.get("text") or row.get("excerpt") or "",
    }


@dataclass
class Collector:
    """Calls and timings for one case; reset before every measured call.

    Every call is appended in order. Nothing replaces a previous call, so two
    dense ranks (global plus in-article) both stay visible, and a timing is
    attached to the call that produced it instead of being added twice.
    """

    case: Case | None = None
    calls: list[Stage] = field(default_factory=list)
    sequence: int = 0
    query: str | None = None

    def reset(self, case: Case) -> None:
        """Start a fresh capture for ``case``."""
        self.case = case
        self.calls = []
        self.sequence = 0
        self.query = None

    def begin(self, key: str) -> Stage:
        """Open one call record before the wrapped function runs."""
        self.sequence += 1
        stage = Stage(key, self.sequence)
        self.calls.append(stage)
        return stage

    def finish(self, stage: Stage, seconds: float) -> None:
        """Attach this call's own elapsed time once, never accumulating."""
        stage.elapsed_ms = round(seconds * 1000.0, 3)

    def rows(self, stage: Stage, rows: Sequence[Mapping[str, Any]]) -> None:
        """Store the raw rows of one call and its first passing rank."""
        stage.rows = [_raw_row(row, index) for index, row in enumerate(rows, 1)]
        if self.case is not None and stage.first_pass is None:
            stage.first_pass = next(
                (
                    index + 1
                    for index in range(len(stage.rows))
                    if legacy_pass(self.case.case, stage.rows[: index + 1])
                ),
                None,
            )

    def stage(self, key: str) -> Stage | None:
        """The last call of ``key``, for the cohort-level summary."""
        return next((call for call in reversed(self.calls) if call.key == key), None)

    def timings(self) -> dict[str, float]:
        """Sum each stage's own elapsed time across its calls."""
        totals: dict[str, float] = {}
        for call in self.calls:
            totals[call.key] = round(totals.get(call.key, 0.0) + call.elapsed_ms, 3)
        return totals

    def report(self, final_rows: Sequence[Mapping[str, Any]], *, elapsed: float = 0.0) -> dict[str, Any]:
        """Timings, per-stage calls in order, and the rewritten query for the case."""
        if self.case is None:
            raise CaptureError("collector has no case")
        # The final stage covers prepare_answer, including scope and image resolution.
        final = self.begin("final")
        self.finish(final, elapsed)
        self.rows(final, final_rows)
        return {
            "timings_ms": self.timings(),
            "stages": {
                key: {
                    "rows": len(stage.rows),
                    "first_rank": stage.first_pass,
                    "ms": stage.elapsed_ms,
                }
                for key in TIMED
                if (stage := self.stage(key)) is not None
            },
            "calls": [
                {
                    "order": call.order,
                    "key": call.key,
                    "rows": len(call.rows),
                    "first_rank": call.first_pass,
                    "ms": call.elapsed_ms,
                    "items": call.rows,
                }
                for call in self.calls
            ],
            "query": self.query,
        }


COLLECTOR = Collector()


def _install_hooks() -> Callable[[], None]:
    """Patch the stage functions through their real modules and return a restore call.

    Each hook opens its own call record before delegating, so calls are counted
    and ordered even when a stage runs more than once for one case.
    """
    originals: list[tuple[ModuleType, str, Any]] = []

    def patch(target: ModuleType, attr: str, replacement: Any) -> None:
        originals.append((target, attr, getattr(target, attr)))
        setattr(target, attr, replacement)

    def hook(key: str, original: Callable[..., Any], keep: bool = False) -> Callable[..., Any]:
        def captured(*args: Any, **kwargs: Any) -> Any:
            stage = COLLECTOR.begin(key)
            started = time.perf_counter()
            try:
                result = original(*args, **kwargs)
            finally:
                COLLECTOR.finish(stage, time.perf_counter() - started)
            if keep:
                COLLECTOR.rows(stage, cast(Sequence[Mapping[str, Any]], result))
            elif key == "payload":
                COLLECTOR.rows(stage, evidence_rows(result))
            elif key == "fts":
                # ``lexical_search_snapshot`` returns ``(hits, version)``; record
                # the hits (the first element), one call per original invocation.
                COLLECTOR.rows(stage, cast(Sequence[Mapping[str, Any]], result[0]))
            return result

        return captured

    patch(bge, "encode_with", hook("bge", cast(Callable[..., Any], bge.encode_with)))
    patch(vector, "rank", hook("rank", cast(Callable[..., Any], vector.rank), keep=True))
    patch(search, "_fuse", hook("rrf", cast(Callable[..., Any], search._fuse), keep=True))
    patch(
        storage,
        "lexical_search_snapshot",
        hook("fts", cast(Callable[..., Any], storage.lexical_search_snapshot)),
    )
    patch(
        retrieval_module,
        "_pack_context",
        hook("payload", cast(Callable[..., Any], retrieval_module._pack_context)),
    )

    def restore() -> None:
        for target, attr, value in reversed(originals):
            setattr(target, attr, value)

    return restore


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #


def _p50(values: Sequence[float]) -> float | None:
    return _percentile(values, 0.50)


def _p95(values: Sequence[float]) -> float | None:
    return _percentile(values, 0.95)


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1)))))
    return round(ordered[rank], 3)


async def measure(case: Case) -> dict[str, Any]:
    """Run one warm call chain for ``case`` and return its comparable row."""
    COLLECTOR.reset(case)
    trace: dict[str, Any] = {}
    context = {"record_id": case.case["context_record_id"]} if case.case.get("context_record_id") else None
    started = time.perf_counter()
    payload, evidence, scope = await prepare_answer(
        case.question,
        cast(Any, case.requested_mode),
        case.locale,
        context,
        trace=trace,
        require_semantic=True,
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    offline_mode = None
    if trace.get("search_mode") == "lexical":
        offline_mode = "lexical"
    elif case.requested_mode == "general" and not trace.get("search_mode") and not evidence:
        offline_mode = "general"
    elif not trace.get("search_mode") and not evidence:
        offline_mode = "none"
    if case.requested_mode != "general":
        if trace.get("search_mode") != "hybrid":
            raise CaptureError(
                f"{case.id}: expected hybrid retrieval, got {trace.get('search_mode')!r} "
                f"(offline {offline_mode!r})"
            )
    rows = evidence_rows(evidence)
    captured = COLLECTOR.report(rows, elapsed=elapsed)
    retrieved = {f"{item.record['id']}#{item.section['id']}" for item in evidence.values()}
    resolved = list(scope.record_ids) if scope else []
    return {
        **row_identity(case),
        "pair": case.case.get("pair"),
        "group": case.group,
        "locale": case.locale,
        "mode": case.requested_mode,
        "resolved_mode": str(trace.get("search_mode", "")),
        "offline_mode": offline_mode,
        "questions": 1,
        "scope": {
            "expected": list(case.scope),
            "resolved": resolved,
            "retrieved": sorted({rid for rid in (r.partition("#")[0] for r in retrieved)}),
            "matched": list(case.scope) == resolved == sorted({rid.partition("#")[0] for rid in retrieved}),
        }
        if case.scope
        else None,
        "evidence": [
            {"source": item["record_id"], "section": item["section_id"], "hash": text_sha256(item["text"])}
            for item in rows
        ],
        "payload_evidence": len(cast(Sequence[Any], payload.get("evidence", []))),
        "ids": sorted(retrieved),
        "passed": legacy_pass(case.case, rows)
        and (
            not case.case.get("expected_scope")
            or bool(scope and not scope.unresolved and resolved == case.case["expected_scope"])
        ),
        "missing": legacy_missing(case.case, rows),
        "retrieval_ms": round(elapsed, 3),
        "timings_ms": captured["timings_ms"],
        "stages": captured["stages"],
        "calls": captured["calls"],
        "query": captured["query"],
    }


def text_sha256(text: str) -> str:
    """Content hash of one evidence fragment, so reports stay comparable."""
    return hashlib.sha256(" ".join(str(text).split()).encode("utf-8")).hexdigest()


PACKAGE = "answer-quality/case-identity/1"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def case_hash(case: Case) -> str:
    """Stable hash of everything that makes two rows compare as the same input.

    A later run may only be diffed against an earlier one when this hash is
    equal; an OAE ``auto`` case hashes the same ``question`` as its source case
    and differs only in ``mode``, so a rewritten question cannot pass silently.
    """
    context = None
    if isinstance(case.case.get("context_record_id"), str):
        context = str(case.case["context_record_id"])
    groups = source_groups(case.case)
    payload = {
        "package": PACKAGE,
        "kind": case.kind,
        "id": case.id,
        "locale": case.locale,
        "question": str(case.case["question"]),
        "mode": case.requested_mode,
        "context": context,
        "groups": groups,
        "scope": list(case.scope),
        "passages": case.case.get("passages"),
        "rubric": _rubric_or_none(case.case),
        "expected_scope": case.case.get("expected_scope"),
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _rubric_or_none(case: Mapping[str, Any]) -> Any:
    """The rubric content, or ``None`` for a case that carries no rubric."""
    rubric = case.get("rubric")
    return rubric if isinstance(rubric, Mapping) else None


def row_identity(case: Case) -> dict[str, Any]:
    """The ``(kind, id)`` key plus the identity hash a row is filed under."""
    return {"kind": case.kind, "id": case.id, "hash": case_hash(case)}


def _assert_identity(cases: Sequence[Case], expected: int, name: str) -> None:
    """Reject unknown kinds, repeated ``(kind, id)`` and a wrong suite size."""
    if name not in GATE:
        raise CaptureError(f"unknown suite {name!r}")
    seen: set[tuple[str, str]] = set()
    duplicates: list[str] = []
    for case in cases:
        if case.kind not in GATE:
            raise CaptureError(f"{name}: unknown kind {case.kind!r} for {case.id}")
        key = case.kind, case.id
        if key in seen:
            duplicates.append(f"{key[0]}:{key[1]}")
        seen.add(key)
    if duplicates:
        raise CaptureError(f"{name}: duplicate case keys {sorted(duplicates)}")
    if len(cases) != expected:
        raise CaptureError(f"{name}: expected {expected} cases, got {len(cases)}")
    if expected != GATE[name]:
        raise CaptureError(f"{name}: suite declares {expected}, gate fixes {GATE[name]}")


def assert_unique_rows(rows: Sequence[Mapping[str, Any]], expected: int | None = None) -> None:
    """Reject a row set with a repeated ``(kind, id)`` or, when given, a wrong size."""
    seen: set[tuple[str, str]] = set()
    duplicates: list[str] = []
    for row in rows:
        kind, test_id = str(row["kind"]), str(row["id"])
        if kind not in GATE:
            raise CaptureError(f"row {test_id}: unknown kind {kind!r}")
        if (kind, test_id) in seen:
            duplicates.append(f"{kind}:{test_id}")
        seen.add((kind, test_id))
    if duplicates:
        raise CaptureError(f"duplicate rows {sorted(duplicates)}")
    if expected is not None and len(rows) != expected:
        raise CaptureError(f"expected {expected} rows, got {len(rows)}")


def assert_variants(rows: Sequence[Mapping[str, Any]]) -> None:
    """A template pair must contribute its two variants and nothing else."""
    variants: dict[str, list[str]] = {}
    for row in rows:
        kind = str(row["kind"])
        if kind not in {"template_a", "template_b"}:
            continue
        pair = row.get("pair")
        if not isinstance(pair, str) or not pair:
            raise CaptureError(f"template {row['id']} has no pair")
        variants.setdefault(pair, []).append(kind)
    incomplete = sorted(
        pair for pair, kinds in variants.items() if sorted(kinds) != ["template_a", "template_b"]
    )
    if incomplete:
        raise CaptureError(f"template variant incomplete {incomplete}")


def _score(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])
    return {"passed": passed, "total": total}


def _stage_rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Share of rows whose ranked stage already satisfied the case.

    Only stages that keep candidate rows can report a rank; timings-only stages
    are skipped instead of being counted as a permanent zero.
    """
    return {
        stage: sum(1 for row in rows if row["stages"].get(stage, {}).get("first_rank") is not None)
        for stage in STAGES
    }


def _dense_cutoffs(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Score only single searches. Ranks from independent article lists are incomparable."""
    ranks: list[int | None] = []
    for row in rows:
        dense = [call for call in row.get("calls", []) if call["key"] == "rank"]
        if len(dense) == 1:
            ranks.append(dense[0]["first_rank"])
    return {
        "single_searches": len(ranks),
        "passed_at_20": sum(rank is not None and rank <= 20 for rank in ranks),
        "passed_at_40": sum(rank is not None and rank <= 40 for rank in ranks),
    }


def _speeds(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [float(row["retrieval_ms"]) for row in rows]
    return {
        "n": len(values),
        "p50_ms": _p50(values),
        "p95_ms": _p95(values),
        "mean_ms": round(sum(values) / len(values), 3) if values else None,
    }


def summarize_suites(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-kind score, locale split, stage rates, speed and failures."""
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_kind.setdefault(str(row["kind"]), []).append(dict(row))
    summary: dict[str, Any] = {}
    for kind, entries in sorted(by_kind.items()):
        summary[kind] = {
            **_score(entries),
            "locales": {
                locale: _score([r for r in entries if r["locale"] == locale])
                for locale in sorted({str(r["locale"]) for r in entries})
            },
            "stages": _stage_rates(entries),
            "dense": _dense_cutoffs(entries),
            "speed": _speeds(entries),
            "failed": sorted(str(r["id"]) for r in entries if not r["passed"]),
        }
    return summary


def summarize_v1(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """V1 score with its category split, comparison and definitions subsets."""
    entries = [dict(row) for row in rows if row["kind"] == "v1"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in entries:
        groups.setdefault(str(row["group"]), []).append(row)
    comparison = groups.get("cross_source", [])
    definitions = groups.get("definition", [])
    return {
        **_score(entries),
        "categories": {name: _score(values) for name, values in sorted(groups.items())},
        "comparison": _score(comparison),
        "definitions": _score(definitions),
        "speed": _speeds(entries),
        "stages": _stage_rates(entries),
        "failed": sorted(str(r["id"]) for r in entries if not r["passed"]),
    }


def gate_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check exact suite totals and minimum results for every open cohort."""
    observed_floor = {
        "oae": 42,
        "auto": 42,
        "v1": 69,
        "v1_comparison": 11,
    }

    def _suite(kind: str) -> dict[str, Any]:
        entries = [dict(row) for row in rows if str(row["kind"]) == kind]
        return _score(entries)

    def _v1() -> dict[str, Any]:
        entries = [dict(row) for row in rows if str(row["kind"]) == "v1"]
        comparison = [row for row in entries if row.get("group") == "cross_source"]
        definitions = [row for row in entries if row.get("group") == "definition"]
        return {
            **_score(entries),
            "comparison": _score(comparison),
            "definitions": _score(definitions),
        }

    suites = {
        "oae": _suite("oae"),
        "auto": _suite("auto"),
        "full": _suite("full"),
        "scoped": _suite("scoped"),
        "template_a": _suite("template_a"),
        "template_b": _suite("template_b"),
    }
    v1 = _v1()

    observed = {
        "oae": suites["oae"]["passed"],
        "auto": suites["auto"]["passed"],
        "full": suites["full"]["passed"],
        "scoped": suites["scoped"]["passed"],
        "v1": v1["passed"],
        "v1_comparison": v1["comparison"]["passed"],
        "v1_definitions": v1["definitions"]["passed"],
        "template_a": suites["template_a"]["passed"],
        "template_b": suites["template_b"]["passed"],
    }
    totals = {
        "oae": suites["oae"]["total"],
        "auto": suites["auto"]["total"],
        "full": suites["full"]["total"],
        "scoped": suites["scoped"]["total"],
        "v1": v1["total"],
        "v1_comparison": v1["comparison"]["total"],
        "v1_definitions": v1["definitions"]["total"],
        "template_a": suites["template_a"]["total"],
        "template_b": suites["template_b"]["total"],
    }
    required = {key: observed_floor.get(key, GATE[key]) for key in GATE}

    checks: dict[str, Any] = {}
    for key in GATE:
        actual = observed.get(key, 0)
        req = required[key]
        checks[key] = {
            "actual": actual,
            "required": req,
            "ok": totals[key] == GATE[key] and actual >= req,
        }

    seen: dict[str, set[str]] = {}
    duplicates: list[str] = []
    for row in rows:
        kind = str(row["kind"])
        test_id = str(row["id"])
        bucket = seen.setdefault(kind, set())
        if test_id in bucket:
            duplicates.append(f"{kind}:{test_id}")
        bucket.add(test_id)
    if duplicates:
        checks["duplicate_ids"] = {
            "actual": len(duplicates),
            "required": 0,
            "ok": False,
        }

    return {
        "checks": checks,
        "ok": all(check["ok"] for check in checks.values()),
        "totals": totals,
    }


async def capture(label: str) -> dict[str, Any]:
    """Warm up once, then measure every suite once at this label.

    ``v1_comparison`` and ``v1_definitions`` in ``GATE`` are statistical views
    over the 79 ``v1`` rows, never suites of their own: they are not loaded,
    not measured and not summed into the row denominator.
    """
    suite_names = ("oae", "auto", "full", "scoped", "v1", "template_a", "template_b")
    suites = load_public_cases()
    suites.update(build_templates())
    if set(suites) != set(suite_names):
        raise CaptureError(f"suites {sorted(suites)} do not match {sorted(suite_names)}")
    ordered: list[Case] = []
    for name in suite_names:
        _assert_identity(suites[name], GATE[name], name)
        ordered.extend(suites[name])
    expected_rows = sum(GATE[name] for name in suite_names)
    if len(ordered) != expected_rows:
        raise CaptureError(f"expected {expected_rows} cases, got {len(ordered)}")
    assert_unique_rows([row_identity(case) for case in ordered], expected_rows)
    assert_variants(
        [
            {"kind": case.kind, "id": case.id, "pair": case.case.get("pair")}
            for case in [*suites["template_a"], *suites["template_b"]]
        ]
    )

    before = snapshot_fingerprints()
    _validate_snapshot(before)
    restore = _install_hooks()
    rows: list[dict[str, Any]] = []
    try:
        if ordered:
            await measure(ordered[0])  # warmup, discarded
        for case in ordered:
            rows.append(await measure(case))
    finally:
        restore()
    assert_unique_rows(rows, expected_rows)
    after = snapshot_fingerprints()
    drift = compare_fingerprints(before, after)
    if drift:
        raise CaptureError("snapshot changed during capture: " + "; ".join(drift))

    report = {
        "label": label,
        "cases": len(rows),
        "identity": {
            "package": PACKAGE,
            "rows": {f"{row['kind']}:{row['id']}": row["hash"] for row in rows},
        },
        "fingerprints": {"before": before, "after": after, "stable": True},
        "suites": summarize_suites(rows),
        "v1": summarize_v1(rows),
        "gate": gate_report(rows),
        "speed": _speeds(rows),
        "rows": rows,
    }
    return report


def compare_identity(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, list[str]]:
    """Compare two reports row by row on ``(kind, id)`` and the identity hash."""
    old = dict(before.get("identity", {}).get("rows", {}))
    new = dict(after.get("identity", {}).get("rows", {}))
    missing = sorted(set(old) - set(new))
    added = sorted(set(new) - set(old))
    changed = sorted(key for key in set(old) & set(new) if old[key] != new[key])
    return {"missing": missing, "added": added, "changed": changed}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def write_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as JSON to ``path`` via fsync + atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: capture one label, write the report, apply ``--check``."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", required=True, help="single label for this run")
    parser.add_argument("--output", required=True, type=Path, help="destination report path")
    parser.add_argument("--check", action="store_true", help="enforce the gate thresholds")
    args = parser.parse_args(argv)

    try:
        report = asyncio.run(capture(args.label))
    except CaptureError as exc:
        print(f"capture failed: {exc}", file=sys.stderr)
        return 2

    write_atomic(args.output, report)
    gate = report["gate"]
    print(
        json.dumps(
            {
                "label": args.label,
                "output": str(args.output),
                "cases": report["cases"],
                "oae": report["suites"]["oae"]["passed"],
                "auto": report["suites"]["auto"]["passed"],
                "full": report["suites"]["full"]["passed"],
                "scoped": report["suites"]["scoped"]["passed"],
                "v1": report["v1"]["passed"],
                "comparison": report["v1"]["comparison"]["passed"],
                "definitions": report["v1"]["definitions"]["passed"],
                "template_a": report["suites"]["template_a"]["passed"],
                "template_b": report["suites"]["template_b"]["passed"],
                "p50_ms": report["speed"]["p50_ms"],
                "p95_ms": report["speed"]["p95_ms"],
                "gate_ok": gate["ok"],
            },
            ensure_ascii=False,
        )
    )
    if args.check and not gate["ok"]:
        failed = [k for k, v in gate["checks"].items() if not v["ok"]]
        print(f"gate failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
