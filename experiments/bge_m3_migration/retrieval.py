"""Measure retrieval through the production assistant on the matched corpus."""

import argparse
import asyncio
import json
import os
import platform
import resource
import sqlite3
import sys
import time
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from unittest.mock import patch

from app.assistant.service import prepare_answer
from app.catalog import reader, storage
from app.infra import metrics
from app.infra.config import ROOT
from app.infra.files import checksum
from app.evaluation import matches_source, percentile


def load_questions(*suites: str) -> tuple[list[dict], dict[str, str]]:
    directory = Path(os.getenv("BGE_EVAL_DIR") or ROOT / "data/eval/assistant")
    paths = [directory / f"{name}.json" for name in suites]
    cases = [
        case for path in paths for case in json.loads(path.read_bytes())["questions"]
    ]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate questions")
    return cases, {path.name: checksum(path) for path in paths}


def source_groups(case: dict) -> list[list[str]]:
    groups = list(case.get("evidence", []))
    for fact in case.get("facts", []):
        groups.extend(fact.get("evidence", []))
    return [list(group) for group in dict.fromkeys(map(tuple, groups))]


def missing_requirements(case: dict, evidence: list[dict]) -> dict:
    def contains_quote(row: dict, passage: dict) -> bool:
        quote = " ".join(passage["quote"].split()).casefold()
        body = " ".join(row["text"].split()).casefold()
        return bool(quote and quote in body and matches_source(row, passage["source"]))

    groups = source_groups(case)
    passages = case.get("passages", [])
    return {
        "passages": None
        if not passages
        else [
            p["source"]
            for p in passages
            if not any(contains_quote(row, p) for row in evidence)
        ],
        "sources": None
        if not groups
        else [
            group
            for group in groups
            if not any(
                matches_source(row, selector) for row in evidence for selector in group
            )
        ],
    }


def summarize(rows: list[dict]) -> dict:
    measurements = {
        metric: [
            row["missing"][metric] for row in rows if row["missing"][metric] is not None
        ]
        for metric in ("passages", "sources")
    }
    times = [row["retrieval_ms"] for row in rows]
    return {
        "questions": len(rows),
        "locales": dict(Counter(row["locale"] for row in rows)),
        "search_modes": dict(Counter(row["search_mode"] for row in rows)),
        **{
            metric: {"passed": sum(not value for value in checks), "total": len(checks)}
            for metric, checks in measurements.items()
        },
        "p50_ms": percentile(times, 0.50),
        "p95_ms": percentile(times, 0.95),
    }


@contextmanager
def search_variant(variant: str):
    original_snapshot = storage.lexical_search_snapshot

    def exact_only(query, locale, _limit, *, record_id=None, include_exact=False):
        with storage.snapshot() as snapshot:
            return (
                snapshot.exact_terms(query, locale)
                if include_exact and record_id is None
                else []
            ), snapshot.corpus

    with ExitStack() as stack:
        if variant == "no-global-bm25":

            def no_global(query, locale, limit, *, record_id=None, include_exact=False):
                if record_id is not None:
                    return original_snapshot(
                        query,
                        locale,
                        limit,
                        record_id=record_id,
                        include_exact=include_exact,
                    )
                return exact_only(query, locale, limit, include_exact=include_exact)

            stack.enter_context(
                patch.object(storage, "lexical_search_snapshot", no_global)
            )
        elif variant == "no-fts":
            from app.catalog import vector

            directory = stack.enter_context(TemporaryDirectory())
            catalogue = Path(directory) / "no-fts.db"
            with (
                closing(storage.connection()) as source,
                closing(sqlite3.connect(catalogue)) as copy,
            ):
                source.backup(copy)
                copy.execute("DROP TABLE search_fts")
                copy.commit()
                copy.execute("VACUUM")
            stack.enter_context(patch.object(storage, "DB", catalogue))
            stack.enter_context(patch.object(storage, "READ_ONLY", True))

            def no_fts_ready_corpus(db):
                compatible = db.execute(
                    "SELECT 1 FROM meta WHERE key='schema_version' AND value=? "
                    "AND EXISTS (SELECT 1 FROM terms)",
                    (storage.SCHEMA_VERSION,),
                ).fetchone()
                return reader._stored_corpus(db) if compatible else None

            stack.enter_context(
                patch.object(reader, "_ready_corpus", no_fts_ready_corpus)
            )

            original_encode = vector.encode_query
            original_rank = vector.rank
            query_state = local()

            def capture_embedding(*args, **kwargs):
                query_state.result = None
                query_state.result = original_encode(*args, **kwargs)
                return query_state.result

            def distinct_sections(
                loaded, query_vector, locale, limit, threshold, *, record_id=None
            ):
                if record_id is None:
                    return original_rank(loaded, query_vector, locale, limit, threshold)
                candidates = original_rank(
                    loaded,
                    query_vector,
                    locale,
                    loaded.index.ntotal,
                    threshold,
                    record_id=record_id,
                )
                seen = set()
                best, siblings = [], []
                for hit in candidates:
                    if hit["section_id"] in seen:
                        siblings.append(hit)
                    else:
                        best.append(hit)
                        seen.add(hit["section_id"])
                return (best + siblings)[:limit]

            def dense_section_supplement(_snapshot, _query, locale, limit, *, record_id=None):
                result = getattr(query_state, "result", None)
                if record_id is None or result is None:
                    return []
                loaded, query_vector = result
                return distinct_sections(
                    loaded, query_vector, locale, limit, -1.0, record_id=record_id
                )

            stack.enter_context(patch.object(vector, "encode_query", capture_embedding))
            stack.enter_context(patch.object(vector, "rank", distinct_sections))
            stack.enter_context(
                patch.object(storage, "lexical_search_snapshot", exact_only)
            )
            stack.enter_context(
                patch.object(reader.Reader, "lexical", dense_section_supplement)
            )
        yield


async def evaluate(variant: str, check_public: bool) -> dict:
    cases, suites = load_questions("oae_passage_questions", "full_questions")
    scoped, scoped_suites = load_questions("article_questions")
    ordinary = [
        case
        for case in cases
        if (case.get("passages") or source_groups(case))
        and case.get("requested_mode") != "general"
    ]
    if len(ordinary) != 82 or len(scoped) != 4:
        raise ValueError(
            f"Expected 82 benchmark questions and 4 scoped cases, got {len(ordinary)} and {len(scoped)}"
        )
    manifest_path = storage.DATA / "index" / "index-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    storage.ensure_database()
    corpus = storage.corpus_version()
    if not corpus or manifest["corpus_sha256"] != corpus:
        raise ValueError("Index and SQLite corpus differ")

    rows = []
    public = None
    with search_variant(variant):
        sqlite_bytes = storage.DB.stat().st_size
        for index, case in enumerate([ordinary[0], *ordinary, *scoped]):
            trace = {}
            context = (
                {"record_id": case["context_record_id"]}
                if case.get("context_record_id")
                else None
            )
            scopes = (
                sorted(
                    {
                        source.partition("#")[0]
                        for group in source_groups(case)
                        for source in group
                    }
                )
                if case in scoped
                else []
            )
            question = " ".join([case["question"], *scopes])
            _, evidence, scope = await prepare_answer(
                question,
                case.get("requested_mode", "auto"),
                case["locale"],
                context,
                trace=trace,
            )
            if trace["search_mode"] == "lexical":
                raise ValueError(f"{case['id']}: semantic search did not run")
            if index == 0:
                continue
            wanted = list(scope.record_ids) if scope else []
            actual = sorted({item.record["id"] for item in evidence.values()})
            rows.append(
                {
                    "id": case["id"],
                    "locale": case["locale"],
                    "article_scope": {
                        "expected": scopes,
                        "resolved": wanted,
                        "retrieved": actual,
                    }
                    if scopes
                    else None,
                    "missing": missing_requirements(case, trace["evidence"]),
                    **trace,
                }
            )

        if check_public:
            from app.api.routes.search import search
            from app.api.schemas.search import SearchResponse
            from app.catalog import vector
            from public_search import evaluate_held_out

            checked = float("-inf")

            def refresh_probe():
                nonlocal checked
                if time.monotonic() - checked >= vector.PROBE_INTERVAL:
                    vector.probe(corpus)
                    checked = time.monotonic()

            def lookup(query, locale):
                result = search(q=query, locale=locale, page=1, page_size=5)
                if not isinstance(result, SearchResponse):
                    raise ValueError(
                        f"Public search returned HTTP {result.status_code} for {query!r}"
                    )
                return result.model_dump()

            public = evaluate_held_out(lookup, before_lookup=refresh_probe)

    tokens = [
        line.split()
        for line in metrics.render().splitlines()
        if not line.startswith("#")
    ]
    counters = {
        name: float(value)
        for name, value in tokens
        if "rerank" in name or "embedding" in name
    }

    return {
        "variant": variant,
        "config": {
            "platform": platform.system() + "/" + platform.machine(),
            "model": manifest.get("model") or manifest["encoding"]["model"],
            "revision": manifest.get("model_revision")
            or manifest["encoding"]["revision"],
            "corpus_sha256": corpus,
            "manifest_sha256": checksum(manifest_path),
            "index_sha256": manifest["index_sha256"],
            "fixtures_sha256": suites | scoped_suites,
            "sqlite_bytes": sqlite_bytes,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1024 if sys.platform == "linux" else 1),
        },
        "main": summarize(rows[: len(ordinary)]),
        "explicit_articles": {
            **summarize(rows[len(ordinary) :]),
            "scope_correct": sum(
                row["article_scope"]["expected"]
                == row["article_scope"]["resolved"]
                == row["article_scope"]["retrieved"]
                for row in rows[len(ordinary) :]
            ),
        },
        "public_route": public,
        "service_counters_including_warmup": counters,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("production", "no-global-bm25", "no-fts"),
        default="production",
    )
    parser.add_argument(
        "--check-public",
        action="store_true",
        help="Also exercise the route in the same process",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(evaluate(args.variant, args.check_public)), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
