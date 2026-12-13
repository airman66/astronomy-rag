import asyncio
import json
import os
import re
import subprocess
import sys
import unittest
from collections import Counter
from unittest.mock import patch

import httpx

from app.catalog import storage
from app.catalog.corpus import corpus_digest
from app.infra.config import ROOT
from app.infra.files import checksum, write_json
from app.llm.transport import LLMTransport
from experiments.answer_quality.grounding import score_review
from experiments.bge_m3_migration.retrieval import load_questions
from scripts.catalog_release import publish
from scripts.evaluation import scope
from scripts.evaluation.retrieval import (
    evaluate_response,
    evaluate_retrieval,
    main,
    passage_rank,
    price,
    summarize,
)
from tests.catalog.fixtures import bind_vector_index, seed_vector_index
from tests.support.catalog import make_term, temporary_dir, write_term


class AssistantEvaluationReportTests(unittest.TestCase):
    def test_scope_eval_uses_the_configured_provider_and_closes_its_transport(self):
        astronomy = "Why do planets orbit?"
        other = "Tell me a recipe."
        configurations = (
            ({"DEEPSEEK_API_KEY": "fixture"}, "https://api.deepseek.com/responses"),
            (
                {"ASSISTANT_PROVIDER": "ollama", "OLLAMA_API_KEY": "fixture"},
                "https://ollama.com/v1/responses",
            ),
        )
        for env, endpoint in configurations:
            seen_questions: list[str] = []

            def handle(request: httpx.Request) -> httpx.Response:
                self.assertEqual(str(request.url), endpoint)
                question = json.loads(json.loads(request.content)["input"])["question"]
                seen_questions.append(question)
                in_scope = question == astronomy
                reply = {
                    "mode": "general" if in_scope else "out_of_scope",
                    "coverage": "complete",
                    "article_fallback": "default",
                    "article_reference": None,
                    "definition_id": None,
                    "blocks": [{"text": "Gravity keeps planets in orbit.", "evidence_ids": []}]
                    if in_scope
                    else [],
                }
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "content": [{"type": "output_text", "text": json.dumps(reply)}],
                            }
                        ],
                    },
                )

            http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
            with (
                self.subTest(endpoint=endpoint),
                patch.dict(os.environ, env, clear=True),
                patch.object(LLMTransport, "_new_async_client", return_value=http) as create_http,
                patch("builtins.print") as output,
            ):
                asyncio.run(scope.run(in_scope=[astronomy], out_of_scope=[other], output=output))
                output.assert_called_once_with("Scope evaluation: 2/2 correct")
                create_http.assert_called_once()
                self.assertCountEqual(seen_questions, [astronomy, other])
                self.assertTrue(http.is_closed)

    def test_historical_report_still_describes_the_original_questions(self):
        directory = ROOT / "data/eval/assistant"
        questions = json.loads((directory / "questions.json").read_text(encoding="utf-8"))["questions"]
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["question_count"], len(questions))
        results = [{key: result[key] for key in questions[0]} for result in report["results"]]
        self.assertEqual(results, questions)

    def test_bilingual_suite_references_existing_records_and_sections(self):
        data = ROOT / "data"
        cases = json.loads((data / "eval/assistant/full_questions.json").read_text())["questions"]
        self.assertEqual(len({item["id"] for item in cases}), len(cases))
        self.assertEqual(Counter(item["locale"] for item in cases), {"ru": 25, "en": 25})
        records = {}
        for folder in ("articles", "terms"):
            for path in (data / "processed" / folder).glob("*.json"):
                item = json.loads(path.read_text())
                records[item["id"]] = {section["id"] for section in item["sections"]}
        for case in cases:
            groups = case.get("evidence", [])
            for fact in case.get("facts", []):
                for pattern in fact["patterns"]:
                    re.compile(pattern)
                groups = [*groups, *fact.get("evidence", [])]
            for group in groups:
                for selector in group:
                    identifier, _, section = selector.partition("#")
                    self.assertIn(identifier, records)
                    self.assertIn(section, records[identifier])

    def test_passage_must_be_in_the_cited_chunk_of_the_correct_block(self):
        src = {"record_id": "article:a", "section_id": "p", "url": "/a"}
        a, b = [{**src, "chunk_id": value} for value in ("a", "b")]
        rows = [{**a, "text": "first\n fact"}, {**b, "text": "second fact"}]
        first = {"source": "article:a#p", "quote": "first fact"}
        second = {"source": "article:a#p", "quote": "second fact"}
        case = {
            "expected_modes": ["article"],
            "passages": [first, second],
            "facts": [
                {"id": "a", "patterns": ["one"], "passages": [first]},
                {"id": "b", "patterns": ["two"], "passages": [second]},
            ],
        }
        blocks = [{"text": "one", "source_indices": [0]}, {"text": "two", "source_indices": [1]}]
        answer = {
            "mode": "article",
            "coverage": "complete",
            "grounding": "knowledge_base",
            "primary_url": "/a",
            "answer": "one two",
            "images": [],
            "blocks": blocks,
            "sources": [a, b],
        }
        self.assertTrue(evaluate_response(case, answer, rows)["passed"])
        rubric = {**case, "parts": [first, second]}
        ok = {"block": 0, "correct": True}
        review = {
            "parts": [ok, {**ok, "block": 1}],
            "adequate": True,
            "unsupported": False,
            "false_complete": False,
            "false_refusal": False,
        }
        self.assertTrue(score_review(rubric, answer, rows, review)["passed"])
        for bad in ([ok], [ok, ok], [ok, {**ok, "block": True}], [ok, {**ok, "block": -1}]):
            self.assertFalse(score_review(rubric, answer, rows, {**review, "parts": bad})["passed"])
        for flag in ("unsupported", "false_complete", "false_refusal"):
            self.assertFalse(score_review(rubric, answer, rows, {**review, flag: True})["passed"])
        self.assertFalse(score_review(rubric, {**answer, "coverage": "partial"}, rows, review)["passed"])
        duplicate = evaluate_response(case, {**answer, "sources": [a, a]}, rows)
        self.assertFalse(duplicate["source_valid"])
        swapped = evaluate_response(case, {**answer, "sources": [b, a]}, rows)
        self.assertTrue(swapped["required_passages"])
        self.assertEqual(swapped["facts"], {"a": False, "b": False})
        self.assertFalse(swapped["passed"])
        missing = {**answer, "blocks": blocks[:1], "sources": [{**a, "text": "first fact second fact"}]}
        self.assertFalse(evaluate_response(case, missing, rows)["required_passages"])
        self.assertFalse(evaluate_response(case, answer, [*rows, {**a, "text": "other"}])["passed"])
        for bad in (False, 0.0, -1, 2):
            with self.subTest(bad=bad):
                invalid = [{**blocks[0], "source_indices": [bad]}, blocks[1]]
                self.assertFalse(evaluate_response(case, {**answer, "blocks": invalid}, rows)["passed"])

        partial = {**answer, "coverage": "partial"}
        conflict = score_review(rubric, partial, rows, {**review, "false_complete": True})
        self.assertTrue(conflict["review_conflict"])
        self.assertFalse(conflict["unexpected_complete"])
        self.assertFalse(conflict["passed"])
        self.assertTrue(
            score_review({**rubric, "expected_coverages": ["partial"]}, answer, rows, review)[
                "unexpected_complete"
            ]
        )
        self.assertFalse(score_review(rubric, {**answer, "answer": "one"}, rows, review)["passed"])

    def test_valid_existing_citation_to_the_wrong_section_fails_fact_coverage(self):
        case = {
            "expected_modes": ["explain"],
            "evidence": [["term:2#definition"]],
            "facts": [{"id": "distance", "patterns": [r"10 парсек"], "evidence": [["term:2#definition"]]}],
        }
        evidence = {"record_id": "term:2", "section_id": "other", "chunk_id": None, "url": "/api/v1/terms/2"}
        result = {
            "mode": "explain",
            "coverage": "complete",
            "grounding": "knowledge_base",
            "answer": "10 парсек",
            "primary_url": evidence["url"],
            "images": [],
            "sources": [evidence],
            "blocks": [{"text": "10 парсек", "source_indices": [0]}],
        }
        metrics = evaluate_response(case, result, [evidence])
        self.assertTrue(metrics["source_valid"])
        self.assertFalse(metrics["facts"]["distance"])
        self.assertFalse(metrics["passed"])

        other_url = "/api/v1/terms/3"
        result["primary_url"] = other_url
        result["sources"] = [{**evidence, "url": other_url}]
        self.assertFalse(evaluate_response(case, result, [evidence])["source_valid"])

    def test_price_includes_failed_billable_answers_in_denominator(self):
        bill = price(
            {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 200},
            },
            1,
            2,
            0.1,
        )
        rows = [
            {"latency_ms": t, "passed": ok, "estimated_cost_usd": bill, "expected_modes": ["term"]}
            for t, ok in [(300, True), (900, False)]
        ]
        summary = summarize(rows)
        self.assertEqual(summary["p95_ms"], 900)
        self.assertAlmostEqual(summary["estimated_usd_per_1000_valid"], 2.44)

    def test_price_prioritizes_reported_cache_hits_and_rejects_invalid_usage(self):
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "prompt_cache_hit_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 100},
        }
        self.assertEqual(price(usage, 1, 2, 0.1), 0.00113)
        self.assertEqual(price({**usage, "prompt_cache_hit_tokens": 2000}, 1, 2, 0.1), 0.0014)
        self.assertEqual(price({**usage, "prompt_cache_hit_tokens": None}, 1, 2, 0.1), 0.0014)
        self.assertEqual(price(usage, 1, 2, None), 0.0014)
        self.assertIsNone(price({"prompt_tokens": -1, "completion_tokens": 5}, 1, 2, 0.1))

    def test_price_handles_messages_cache_usage_without_assuming_a_write_rate(self):
        usage = {"input_tokens": 700, "output_tokens": 200, "cache_read_input_tokens": 300}
        self.assertEqual(price(usage, 1, 2, 0.1, api_type="anthropic_messages"), 0.00113)
        self.assertIsNone(
            price({**usage, "cache_creation_input_tokens": 300}, 1, 2, 0.1, api_type="anthropic_messages")
        )

    def test_live_eval_uses_production_profiles_and_prices_all_attempts(self):
        directory = temporary_dir(self)
        suite = directory / "questions.json"
        output = directory / "report.json"
        write_json(
            suite,
            {
                "questions": [
                    {
                        "id": "orbit",
                        "question": "Why do planets orbit?",
                        "locale": "en",
                        "requested_mode": "general",
                        "expected_modes": ["general"],
                    },
                ]
            },
        )
        cli = [
            "evaluate",
            "--check",
            "--suite",
            str(suite),
            "--output",
            str(output),
            "--input-usd",
            "1",
            "--output-usd",
            "2",
            "--cached-input-usd",
            "0.1",
        ]
        answer = json.dumps(
            {
                "mode": "general",
                "coverage": "complete",
                "article_fallback": "default",
                "article_reference": None,
                "definition_id": None,
                "blocks": [{"text": "Gravity keeps planets in orbit.", "evidence_ids": []}],
            }
        )
        cases = (
            (
                {"DEEPSEEK_API_KEY": "fixture"},
                "deepseek",
                "openai_responses",
                "https://api.deepseek.com/responses",
                0.00122,
                1,
            ),
            (
                {
                    "ASSISTANT_PROVIDER": "ollama",
                    "OLLAMA_API_KEY": "fixture",
                    "OLLAMA_API_TYPE": "ollama_chat",
                },
                "ollama",
                "ollama_chat",
                "https://ollama.com/api/chat",
                0.00244,
                2,
            ),
        )
        for env, provider, api_type, endpoint, expected_cost, attempts in cases:
            requests: list[httpx.Request] = []

            def handle(request: httpx.Request) -> httpx.Response:
                requests.append(request)
                self.assertEqual(str(request.url), endpoint)
                if api_type == "openai_responses":
                    self.assertEqual(json.loads(request.content)["text"], {"format": {"type": "json_object"}})
                    return httpx.Response(
                        200,
                        json={
                            "status": "completed",
                            "model": "reported-model",
                            "output": [
                                {"type": "message", "content": [{"type": "output_text", "text": answer}]}
                            ],
                            "usage": {
                                "input_tokens": 1000,
                                "output_tokens": 200,
                                "input_tokens_details": {"cached_tokens": 200},
                            },
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "model": "reported-model",
                        "done": True,
                        "done_reason": "stop",
                        "message": {"content": "" if len(requests) == 1 else answer},
                        "prompt_eval_count": 1000,
                        "prompt_eval_cached_count": 200,
                        "eval_count": 200,
                    },
                )

            http = httpx.AsyncClient(transport=httpx.MockTransport(handle))
            with (
                self.subTest(provider=provider),
                patch.object(sys, "argv", cli),
                patch.dict(os.environ, env, clear=True),
                patch("scripts.evaluation.retrieval.load_env"),
                patch("builtins.print"),
                patch.object(LLMTransport, "_new_async_client", return_value=http),
            ):
                asyncio.run(main())
                report = json.loads(output.read_bytes())
                (row,) = report["results"]
                self.assertEqual(len(requests), attempts)
                self.assertEqual(report["provider"], provider)
                self.assertEqual(report["api_type"], api_type)
                self.assertEqual(row["result"]["diagnostics"]["model"], "reported-model")
                self.assertEqual(row["result"]["diagnostics"]["api_type"], api_type)
                self.assertEqual("previous_usage" in row, attempts > 1)
                self.assertAlmostEqual(row["estimated_cost_usd"], expected_cost)
                self.assertTrue(http.is_closed)

    def test_retrieval_checks_fact_only_sources_and_uses_explicit_mode(self):
        case = {
            "id": "fact-only",
            "requested_mode": "article",
            "locale": "ru",
            "question": "Объясни",
            "facts": [{"evidence": [["article:stellar-magnitudes#absolute"]]}],
        }
        with patch("scripts.evaluation.retrieval.evidence_for", return_value={}) as retrieve:
            result = evaluate_retrieval(case)
        assert result is not None
        self.assertFalse(result["all_expected"])
        self.assertEqual(result["missing_groups"], [["article:stellar-magnitudes#absolute"]])
        retrieve.assert_called_once_with(
            "Объясни", "ru", prefer_article=True, context_record_id=None, trace={}
        )

    def test_required_hybrid_rejects_fallback_without_expected_evidence(self):
        directory = temporary_dir(self)
        suite = directory / "questions.json"
        output = directory / "report.json"
        write_json(
            suite,
            {
                "questions": [
                    {"id": "scope", "question": "Sports", "locale": "en"},
                    {"id": "general", "question": "Sports", "locale": "en", "requested_mode": "general"},
                ]
            },
        )

        def lexical_fallback(*args, trace, **kwargs):
            trace.update(search_mode="lexical", vector_hits=0)
            return {}

        cli = [
            "evaluate",
            "--retrieval-only",
            "--check",
            "--require-search-mode",
            "hybrid",
            "--suite",
            str(suite),
            "--output",
            str(output),
        ]
        with (
            patch.object(sys, "argv", cli),
            patch("builtins.print"),
            patch("scripts.evaluation.retrieval.load_env"),
            patch("scripts.evaluation.retrieval.evidence_for", side_effect=lexical_fallback) as retrieve,
        ):
            with self.assertRaisesRegex(SystemExit, "Required hybrid search"):
                asyncio.run(main())
        retrieve.assert_called_once()
        report = json.loads(output.read_bytes())
        self.assertEqual(report["metrics"]["search_modes"], {"lexical": 1})
        self.assertEqual(report["metrics"]["evidence_cases"], 0)
        self.assertEqual(report["metrics"]["with_all_evidence"], 0)
        (row,) = report["results"]
        self.assertEqual(row["id"], "scope")
        self.assertIsNone(row["all_expected"])

    def test_release_eval_reads_default_suite_and_writes_report_in_workspace(self):
        root = temporary_dir(self)
        source = root / "source"
        write_term(source, make_term(1, "Sun", "Солнце", "A star.", "Звезда."))
        seed_vector_index(source)
        bind_vector_index(source, corpus_digest(source))
        release = publish(source, root / "releases")
        workspace = root / "workspace"
        evaluation = workspace / "eval/assistant"
        write_json(
            evaluation / "full_questions.json",
            {
                "questions": [
                    {"id": "sun", "question": "Sun", "locale": "en", "evidence": [["term:1#definition"]]},
                ]
            },
        )

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.evaluate",
                "--retrieval-only",
                "--check",
                "--require-search-mode",
                "lexical",
            ],
            cwd=ROOT,
            env={**os.environ, "DATA_DIR": str(workspace), "DATA_RELEASE": str(release)},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((evaluation / "full_retrieval_report.json").read_bytes())
        self.assertEqual(report["index_sha256"], checksum(release / "index/index-manifest.json"))
        self.assertEqual(report["metrics"]["with_all_evidence"], 1)
        self.assertFalse((release / "eval").exists())
        with (
            patch.object(storage, "DATA", release),
            patch.dict(os.environ, {"BGE_EVAL_DIR": str(evaluation)}),
        ):
            questions, checksums = load_questions("full_questions")
        self.assertEqual([case["id"] for case in questions], ["sun"])
        self.assertEqual(checksums, {"full_questions.json": checksum(evaluation / "full_questions.json")})

    def test_matching_article_without_the_passage_does_not_pass(self):
        source = {"record_id": "article:review", "section_id": "page-2"}
        passage = {"source": "article:review#page-2", "quote": "a specific passage"}
        self.assertIsNone(
            passage_rank(
                passage,
                [
                    {**source, "text": "an unrelated paragraph"},
                    {**source, "section_id": "page-3", "text": "a specific passage"},
                ],
            )
        )
        self.assertEqual(passage_rank(passage, [{**source, "text": "a specific\n passage"}]), 1)

    def test_oae_suite_covers_both_languages_for_every_rechunked_article(self):
        data = ROOT / "data"
        cases = json.loads((data / "eval/assistant/oae_passage_questions.json").read_text())["questions"]
        self.assertEqual(len({item["id"] for item in cases}), 48)
        groups = Counter()
        for case in cases:
            (passage,) = case["passages"]
            record, _, section = passage["source"].partition("#")
            locale = case["locale"]
            source = data / "processed" / "articles" / (record.removeprefix("article:") + ".json")
            text = json.loads(source.read_text())["locales"][locale]["blocks"][section]["body"]
            self.assertIn(passage["quote"], " ".join(text.split()))
            groups[record, locale] += 1
        self.assertEqual(len({record for record, _ in groups}), 24)
        self.assertTrue(all(groups[record, "en"] == groups[record, "ru"] == 1 for record, _ in groups))
