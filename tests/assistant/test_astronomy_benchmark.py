import json
import unittest

import httpx

from experiments.gigachat4.grade import (
    expected_answer_mode,
    expected_coverage_status,
    retrieval_row,
    source_kind_matches,
    summarize,
    validate_suite,
)
from experiments.gigachat4.compare_blind import (
    coverage_from_facts,
    paired_input_checks,
    profiles_match,
    quality_pass,
    strict_score,
)
from experiments.gigachat4.providers import DEEPSEEK, GIGACHAT, Candidate
from experiments.gigachat4.run import digest, generate


class AstronomyBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    def test_unscorable_rubric_labels_are_not_treated_as_api_expectations(self) -> None:
        self.assertIsNone(expected_answer_mode({"mode": "synthesis"}))
        self.assertIsNone(
            expected_coverage_status({"coverage": {"required_fact_ids": ["f1"]}})
        )
        self.assertEqual(
            expected_answer_mode({"expected_mode": "article", "mode": "synthesis"}),
            "article",
        )
        self.assertEqual(
            expected_answer_mode({"task_kind": "article", "expected_mode": "article"}),
            "article",
        )
        self.assertIsNone(
            expected_answer_mode({"task_kind": "article", "mode": "article"})
        )
        self.assertEqual(
            expected_coverage_status({"expected_coverage": "partial", "coverage": {}}),
            "partial",
        )

    def test_source_kind_labels_map_to_catalogue_record_ids(self) -> None:
        self.assertTrue(source_kind_matches("glossary", [{"record_id": "term:3"}]))
        self.assertTrue(
            source_kind_matches("article", [{"record_id": "article:earth"}])
        )
        self.assertTrue(
            source_kind_matches(
                "mixed", [{"record_id": "article:earth"}, {"record_id": "term:3"}]
            )
        )
        self.assertFalse(source_kind_matches("mixed", [{"record_id": "term:3"}]))
        self.assertFalse(source_kind_matches("article", [{"record_id": "term:3"}]))
        self.assertTrue(source_kind_matches(None, []))

    def test_ungraded_answers_do_not_count_as_quality_or_coverage_passes(self) -> None:
        row = {"result_coverage": "insufficient", "error": "timeout"}
        self.assertFalse(quality_pass(row))
        self.assertEqual(coverage_from_facts(row), "unscored")

    def test_api_errors_count_as_strict_failures_when_contract_is_scored(self) -> None:
        report = summarize(
            [{"id": "blind001", "retrieved_all": None}],
            {
                "label": {
                    "id": "blind001",
                    "provider": "deepseek",
                    "category": "definitions",
                    "locale": "en",
                    "expected_mode": "term",
                    "expected_coverage": "complete",
                    "requested_mode": "auto",
                    "error": "timeout",
                    "usage": None,
                    "reported_model": None,
                    "reasoning_observed": False,
                }
            },
            {},
            {"providers": ["deepseek"], "judge": {"reviewer": "test"}},
        )
        metrics = report["models"]["deepseek"]
        self.assertEqual(metrics["strict_scored"], 1)
        self.assertEqual(metrics["strict_pass"], 0)

    def test_blind_quality_and_fact_coverage_are_separate(self) -> None:
        row = {
            "grade": {
                "facts": [
                    {"correct": True, "supported": True},
                    {"correct": True, "supported": False},
                ],
                "language_ok": True,
                "note_met": True,
                "material_error": False,
            },
            "result_coverage": "complete",
        }
        self.assertFalse(quality_pass(row))
        self.assertEqual(coverage_from_facts(row), "complete")
        row["grade"]["facts"][1]["correct"] = False
        self.assertFalse(quality_pass(row))
        self.assertEqual(coverage_from_facts(row), "partial")

    def test_pairing_allows_different_prompts_but_requires_same_source_snapshot(
        self,
    ) -> None:
        baseline = {
            "questions_sha256": "questions",
            "prompt_sha256": "old-prompt",
            "corpus_sha256": "corpus",
            "index_sha256": "index",
        }
        candidate = {
            **baseline,
            "prompt_sha256": "new-prompt",
            "source_policy_version": "new-source-policy",
        }
        self.assertEqual(
            paired_input_checks(baseline, candidate),
            {"questions_sha256": True, "corpus_sha256": True, "index_sha256": True},
        )
        candidate["index_sha256"] = "different-index"
        self.assertFalse(paired_input_checks(baseline, candidate)["index_sha256"])

    def test_final_pair_requires_the_same_model_profile(self) -> None:
        profile = {
            "request": {"model": "deepseek-flash", "max_tokens": 768},
            "timeout_s": 45,
            "concurrency_per_provider": 2,
        }
        self.assertTrue(profiles_match(profile, dict(profile)))
        self.assertFalse(profiles_match(profile, {**profile, "timeout_s": 60}))

    def test_strict_score_is_reported_only_when_every_case_is_scored(self) -> None:
        self.assertEqual(
            strict_score({"attempted": 100, "strict_scored": 100, "strict_pass": 91}),
            91,
        )
        self.assertIsNone(
            strict_score({"attempted": 100, "strict_scored": 0, "strict_pass": 0})
        )

    def test_deepseek_profiles_match_production_and_experiment_requests(self) -> None:
        production = Candidate("deepseek", 768, "test", "production").configuration()
        low = Candidate("deepseek", 8192, "test", "low").configuration()
        maximum = Candidate("deepseek", 8192, "test").configuration()

        self.assertEqual(production["max_tokens"], 768)
        self.assertEqual(production["thinking"], {"type": "disabled"})
        self.assertNotIn("reasoning_effort", production)
        self.assertEqual(low["reasoning_effort"], "low")
        self.assertEqual(maximum["reasoning_effort"], "max")

    def test_suite_and_exact_passage(self) -> None:
        questions, rules = validate_suite()
        self.assertEqual(questions.keys(), rules.keys())
        candidate_source = {
            "record_id": "article:sample",
            "section_id": "p1",
            "text": "Other passage in the same section",
        }
        snapshot = {
            "id": "test",
            "evidence": [candidate_source],
            "search_mode": "hybrid",
            "retrieval_ms": 1.0,
            "vector_hits": 1,
        }
        rule = {
            "category": "article",
            "facts": [
                {
                    "sources": [
                        {"source": "article:sample#p1", "quote": "required phrase"}
                    ]
                },
            ],
        }
        self.assertFalse(retrieval_row(snapshot, rule)["retrieved_all"])
        snapshot["evidence"].append(
            {**candidate_source, "text": "Contains the required phrase"}
        )
        self.assertEqual(retrieval_row(snapshot, rule)["expected_fact_ranks"], [2])
        wrapped = {
            "id": "wrapped",
            "evidence": [
                {
                    "record_id": "article:sample",
                    "section_id": "p1",
                    "text": "Learners use different per- ception channels.",
                }
            ],
            "search_mode": "hybrid",
            "retrieval_ms": 1.0,
            "vector_hits": 1,
        }
        wrapped_rule = {
            "category": "article",
            "facts": [
                {
                    "sources": [
                        {
                            "source": "article:sample#p1",
                            "quote": "different perception channels",
                        }
                    ]
                }
            ],
        }
        self.assertEqual(
            retrieval_row(wrapped, wrapped_rule)["expected_fact_ranks"], [1]
        )

    async def test_candidates_get_the_same_production_messages(self) -> None:
        requests = []

        def completion(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            requests.append(body)
            reply = {
                "mode": "out_of_scope",
                "coverage": "complete",
                "article_fallback": "default",
                "article_reference": None,
                "definition_id": None,
                "blocks": [],
            }
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "usage": {"completion_tokens_details": {"reasoning_tokens": 7}},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                (
                                    "reasoning"
                                    if body["model"].startswith("GigaChat/")
                                    else "reasoning_content"
                                ): "not part of the benchmark result",
                                "content": json.dumps(reply),
                            },
                        }
                    ],
                },
            )

        system = "Production prompt"
        payload = {
            "question": "Give me a recipe",
            "requested_mode": "auto",
            "locale": "en",
            "evidence": [],
            "page_evidence_ids": [],
        }
        snapshot = {
            "id": "test",
            "scope": None,
            "payload": payload,
            "evidence": [],
            "rubric": {"expected_mode": "out_of_scope", "private": "answer key"},
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(completion)) as http:
            for name in (DEEPSEEK, GIGACHAT):
                result = await generate(
                    system, snapshot, Candidate(name, 8192, "test"), http, 15
                )
                self.assertEqual(result["request_sha256"], digest([system, payload]))
                self.assertEqual(result["result"]["mode"], "out_of_scope")
                self.assertTrue(result["reasoning_observed"])
                self.assertNotIn("not part of the benchmark result", str(result))
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])
        self.assertEqual(json.loads(requests[0]["messages"][1]["content"]), payload)
        self.assertEqual(requests[0]["max_tokens"], requests[1]["max_tokens"])
        self.assertEqual(requests[0]["reasoning_effort"], "max")
        self.assertEqual(requests[1]["reasoning_effort"], "high")
