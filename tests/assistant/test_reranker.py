import json
import os
import unittest
from unittest.mock import patch

import httpx

from app.assistant import reranker, retrieval
from app.assistant.source_policy import ArticleScope
from app.catalog import storage
from tests.support.catalog import make_term, seed_star, use_catalog, write_term


class RerankerProtocolTests(unittest.TestCase):
    URL = "http://127.0.0.1:8083/rerank"

    def call_with_response(self, response: httpx.Response):
        client_type = httpx.Client

        def make_client(*, timeout, trust_env):
            return client_type(
                transport=httpx.MockTransport(lambda request: response),
                timeout=timeout,
                trust_env=trust_env,
            )

        with (
            patch.dict(
                os.environ,
                {reranker.RERANKER_URL_ENV: self.URL},
                clear=True,
            ),
            patch.object(reranker.httpx, "Client", side_effect=make_client),
        ):
            return reranker.score_documents("query", ["one", "two"])

    def test_posts_the_exact_query_and_documents_with_bounded_timeout(self):
        client_type = httpx.Client
        requests = []

        def handle(request):
            requests.append(request)
            return httpx.Response(200, json={"scores": [-0.25, 1.75]})

        def make_client(*, timeout, trust_env):
            self.assertEqual(timeout, 2.5)
            self.assertFalse(trust_env)
            return client_type(
                transport=httpx.MockTransport(handle),
                timeout=timeout,
                trust_env=trust_env,
            )

        with (
            patch.dict(
                os.environ,
                {
                    reranker.RERANKER_URL_ENV: self.URL,
                    reranker.RERANKER_TIMEOUT_ENV: "2.5",
                },
                clear=True,
            ),
            patch.object(reranker.httpx, "Client", side_effect=make_client),
        ):
            result = reranker.score_documents("query", ["title one", "title two"])

        self.assertEqual(result, reranker.RerankResult("applied", (-0.25, 1.75)))
        self.assertEqual(len(requests), 1)
        self.assertEqual(str(requests[0].url), self.URL)
        self.assertEqual(
            json.loads(requests[0].content),
            {"query": "query", "documents": ["title one", "title two"]},
        )

    def test_uses_four_second_default_timeout(self):
        client_type = httpx.Client

        def make_client(*, timeout, trust_env):
            self.assertEqual(timeout, 4.0)
            self.assertFalse(trust_env)
            return client_type(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, json={"scores": [0.0, 1.0]})
                ),
                timeout=timeout,
                trust_env=trust_env,
            )

        with (
            patch.dict(
                os.environ,
                {reranker.RERANKER_URL_ENV: self.URL},
                clear=True,
            ),
            patch.object(reranker.httpx, "Client", side_effect=make_client),
        ):
            result = reranker.score_documents("query", ["one", "two"])

        self.assertEqual(result.status, "applied")

    def test_disabled_reranker_does_not_create_a_client(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(
                reranker.httpx,
                "Client",
                side_effect=AssertionError("disabled sidecar must not be called"),
            ),
        ):
            result = reranker.score_documents("query", ["one", "two"])

        self.assertEqual(result, reranker.RerankResult("bypassed", reason="disabled"))

    def test_non_success_status_and_invalid_score_responses_fail_open(self):
        responses = (
            httpx.Response(503),
            httpx.Response(200, json={"scores": [0.1]}),
            httpx.Response(200, json={"scores": ["0.1", 0.2]}),
            httpx.Response(200, json={"scores": [True, 0.2]}),
            httpx.Response(200, content=b'{"scores":[NaN,0.2]}'),
            httpx.Response(200, content=b'{"scores":[Infinity,0.2]}'),
            httpx.Response(200, json={"scores": [10**400, 0.2]}),
        )
        for response in responses:
            with self.subTest(response=response):
                result = self.call_with_response(response)
                self.assertEqual(result.status, "fallback")

    def test_invalid_timeout_fails_open(self):
        with (
            patch.dict(
                os.environ,
                {
                    reranker.RERANKER_URL_ENV: self.URL,
                    reranker.RERANKER_TIMEOUT_ENV: "nan",
                },
                clear=True,
            ),
            patch.object(
                reranker.httpx,
                "Client",
                side_effect=AssertionError("invalid timeout must not make a request"),
            ),
        ):
            result = reranker.score_documents("query", ["one", "two"])

        self.assertEqual(result, reranker.RerankResult("fallback", reason="invalid_timeout"))


class RerankerRetrievalTests(unittest.TestCase):
    URL = "http://127.0.0.1:8083/rerank"

    def setUp(self):
        self.root = use_catalog(self)
        seed_star(self.root)

    def test_valid_sidecar_scores_reorder_the_normal_evidence_path(self):
        second = make_term(
            2,
            "Red Supergiant",
            "Красный сверхгигант",
            "A large red star.",
            "Большая красная звезда.",
        )
        write_term(self.root, second)
        storage.rebuild_database()
        hits = [
            {
                "record_id": "term:1",
                "section_id": "definition",
                "chunk_id": "star-1",
                "evidence_text": "A hot star.",
                "score": 0.016,
            },
            {
                "record_id": "term:2",
                "section_id": "definition",
                "chunk_id": "star-2",
                "evidence_text": "A large red star.",
                "score": 0.015,
            },
        ]
        requests = []
        client_type = httpx.Client

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"scores": [0.1, 0.9]})

        with (
            patch.dict(
                os.environ,
                {reranker.RERANKER_URL_ENV: self.URL},
                clear=True,
            ),
            patch.object(
                retrieval,
                "search_with_mode",
                return_value=(hits, "hybrid"),
            ),
            patch.object(
                reranker.httpx,
                "Client",
                side_effect=lambda **kwargs: client_type(
                    transport=httpx.MockTransport(handle), **kwargs
                ),
            ),
        ):
            trace = {}
            evidence = retrieval.evidence_for(
                "Explain how stellar evolution changes late stages.",
                "en",
                trace=trace,
            )

        self.assertEqual(
            [item.record["id"] for item in evidence.values()],
            ["term:2", "term:1"],
        )
        self.assertEqual(trace["reranker"], {"status": "applied"})
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0]["documents"],
            ["A-type Star\nA hot star.", "Red Supergiant\nA large red star."],
        )
        self.assertEqual([hit["score"] for hit in hits], [0.016, 0.015])

    def test_unscoped_article_request_keeps_passages_from_both_leaders(self):
        original = "article:measurement"
        promoted = "article:survey"
        trailing = "article:outlook"
        records = {}
        hits = [
            {
                "record_id": "article:stale",
                "section_id": "page-1",
                "chunk_id": "article:stale-1",
                "evidence_text": "Stale summary.",
            },
            {
                "record_id": original,
                "section_id": "page-missing",
                "chunk_id": f"{original}-9",
                "evidence_text": "Missing section.",
            },
        ]
        for record_id, bodies in (
            (original, ["Measurement caveats.", "Equipment notes."]),
            (promoted, ["Survey overview.", "Survey results.", "Survey instruments."]),
            (trailing, ["Outlook summary.", "Outlook caveats."]),
        ):
            blocks = {}
            for index, body in enumerate(bodies, 1):
                section_id = f"page-{index}"
                blocks[section_id] = {"body": body}
                hits.append(
                    {
                        "record_id": record_id,
                        "section_id": section_id,
                        "chunk_id": f"{record_id}-{index}",
                        "evidence_text": body,
                    }
                )
            records[record_id] = {
                "id": record_id,
                "review": {"status": "reviewed"},
                "sections": [
                    {"id": section_id, "type": "article_body"} for section_id in blocks
                ],
                "locales": {"en": {"title": record_id, "blocks": blocks}},
            }

        def pack(*, configured, scores):
            with (
                patch.object(
                    retrieval, "search_with_mode", return_value=(list(hits), "hybrid")
                ),
                patch.object(storage, "get_record", side_effect=records.get),
                patch.object(storage, "lexical_search", return_value=[]),
                patch.object(reranker, "is_configured", return_value=configured),
                patch.object(
                    reranker,
                    "score_documents",
                    return_value=reranker.RerankResult("applied", scores),
                ) as score_documents,
            ):
                evidence = retrieval.evidence_for(
                    "How is the speed of a star measured?", "en", prefer_article=True
                )
            if not configured:
                score_documents.assert_not_called()
            return [item.record["id"] for item in evidence.values()]

        disabled = pack(configured=False, scores=())
        self.assertEqual(disabled[:4], [original, original, promoted, trailing])
        self.assertEqual(
            pack(configured=True, scores=tuple(-float(index) for index in range(len(hits)))),
            disabled,
        )
        lead = pack(
            configured=True,
            scores=tuple(1.0 if hit["record_id"] == promoted else 0.0 for hit in hits),
        )
        self.assertEqual(lead[:4], [promoted, promoted, original, original])

        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(storage, "get_record", side_effect=records.get),
            patch.object(storage, "lexical_search", return_value=[]),
            patch.object(reranker, "is_configured", return_value=True),
            patch.object(
                reranker,
                "score_documents",
                side_effect=lambda question, documents: reranker.RerankResult(
                    "applied",
                    tuple(
                        1.0 if hit["record_id"] == promoted else 0.0 for hit in hits
                    ),
                ),
            ),
        ):
            evidence = retrieval.evidence_for(
                "How is the speed of a star measured?", "en", prefer_article=True
            )

        lead = list(evidence.values())[:4]
        self.assertEqual(
            [item.record["id"] for item in lead], [promoted, promoted, original, original]
        )
        self.assertEqual(
            [item.chunk_id for item in lead[2:]], [f"{original}-1", f"{original}-2"]
        )
        self.assertEqual(lead[2].text, "Measurement caveats.")
        self.assertEqual(lead[3].text, "Equipment notes.")

    def test_explicit_source_scope_ignores_a_competing_article_without_scope(self):
        selected = "article:measurement"
        other = "article:survey"
        records = {
            record_id: {
                "id": record_id,
                "review": {"status": "reviewed"},
                "sections": [
                    {"id": f"page-{index}", "type": "article_body"}
                    for index in (1, 2, 3)
                ],
                "locales": {
                    "en": {
                        "title": record_id,
                        "blocks": {
                            f"page-{index}": {"body": f"{record_id} body {index}."}
                            for index in (1, 2, 3)
                        },
                    }
                },
            }
            for record_id in (selected, other)
        }
        hits = [
            {
                "record_id": record_id,
                "section_id": f"page-{index}",
                "chunk_id": f"{record_id}-{index}",
                "evidence_text": f"{record_id} body {index}.",
            }
            for record_id in (selected, other)
            for index in (1, 2, 3)
        ]

        def pack(article_scope):
            with (
                patch.object(
                    retrieval, "search_with_mode", return_value=(list(hits), "hybrid")
                ),
                patch.object(storage, "get_record", side_effect=records.get),
                patch.object(storage, "lexical_search", return_value=[]),
                patch.object(reranker, "is_configured", return_value=True),
                patch.object(
                    reranker,
                    "score_documents",
                    side_effect=lambda question, documents: reranker.RerankResult(
                        "applied",
                        tuple(
                            1.0 if hit["record_id"] == other else 0.0 for hit in hits
                        ),
                    ),
                ),
            ):
                evidence = retrieval.evidence_for(
                    "How is the speed of a star measured?",
                    "en",
                    prefer_article=True,
                    article_scope=article_scope,
                )
            return [
                (item.record["id"], item.section["id"]) for item in evidence.values()
            ]

        explicit = pack(ArticleScope((selected,)))
        self.assertEqual([record for record, _ in explicit], [selected] * len(explicit))
        self.assertEqual(
            pack(ArticleScope())[:3],
            [(other, "page-1"), (other, "page-2"), (selected, "page-1")],
        )

    def test_http_failure_keeps_original_evidence_order(self):
        second = make_term(
            2,
            "Red Supergiant",
            "Красный сверхгигант",
            "A large red star.",
            "Большая красная звезда.",
        )
        write_term(self.root, second)
        storage.rebuild_database()
        hits = [
            {"record_id": "term:1", "section_id": "definition"},
            {"record_id": "term:2", "section_id": "definition"},
        ]
        client_type = httpx.Client

        with (
            patch.dict(
                os.environ,
                {reranker.RERANKER_URL_ENV: self.URL},
                clear=True,
            ),
            patch.object(
                retrieval,
                "search_with_mode",
                return_value=(hits, "hybrid"),
            ),
            patch.object(
                reranker.httpx,
                "Client",
                side_effect=lambda **kwargs: client_type(
                    transport=httpx.MockTransport(
                        lambda request: httpx.Response(503)
                    ),
                    **kwargs,
                ),
            ),
        ):
            trace = {}
            evidence = retrieval.evidence_for(
                "Explain stellar evolution and its stages.", "en", trace=trace
            )

        self.assertEqual(
            [item.record["id"] for item in evidence.values()],
            ["term:1", "term:2"],
        )
        self.assertEqual(
            trace["reranker"], {"status": "fallback", "reason": "request_failed"}
        )

    def test_exact_term_and_explicit_glossary_bypass_the_reranker(self):
        cases = (
            ("What is an A-type Star?", {"status": "bypassed", "reason": "exact_term"}),
            (
                "Use the glossary to explain a star.",
                {"status": "bypassed", "reason": "explicit_glossary"},
            ),
        )
        hit = {"record_id": "term:1", "section_id": "definition"}
        with (
            patch.dict(
                os.environ,
                {reranker.RERANKER_URL_ENV: self.URL},
                clear=True,
            ),
            patch.object(
                retrieval,
                "search_with_mode",
                return_value=([hit], "hybrid"),
            ),
            patch.object(
                reranker,
                "score_documents",
                side_effect=AssertionError("exact glossary lookups must be pinned"),
            ),
        ):
            for question, expected_trace in cases:
                with self.subTest(question=question):
                    trace = {}
                    evidence = retrieval.evidence_for(question, "en", trace=trace)
                    self.assertEqual(list(evidence.values())[0].record["id"], "term:1")
                    self.assertEqual(trace["reranker"], expected_trace)

    def test_only_first_twenty_hits_are_reordered_and_ties_are_stable(self):
        hits = [
            {"record_id": f"term:{number}", "section_id": "definition", "score": 1 / number}
            for number in range(1, 24)
        ]
        scores = tuple([0.5] * 20)
        with (
            patch.object(reranker, "is_configured", return_value=True),
            patch.object(
                retrieval,
                "_reranker_documents",
                side_effect=lambda candidates, locale: [
                    hit["record_id"] for hit in candidates
                ],
            ),
            patch.object(
                reranker,
                "score_documents",
                return_value=reranker.RerankResult("applied", scores),
            ) as score_documents,
        ):
            ranked = retrieval._rerank_hits("query", "en", hits, {})

        self.assertEqual(score_documents.call_args.args[1], [f"term:{n}" for n in range(1, 21)])
        self.assertEqual(
            [hit["record_id"] for hit in ranked],
            [f"term:{n}" for n in range(1, 24)],
        )
        self.assertEqual([hit["score"] for hit in ranked], [hit["score"] for hit in hits])

    def test_named_article_scope_reranks_only_allowed_hits_and_keeps_page_pin(self):
        article_id = "article:allowed"
        article = {
            "id": article_id,
            "kind": "article",
            "source": {"url": "https://example.test/report"},
            "sections": [
                {"id": "page-1", "type": "article_body", "heading": "Page one"},
                {"id": "page-2", "type": "article_body", "heading": "Page two"},
            ],
            "locales": {
                "en": {
                    "title": "Scope report",
                    "blocks": {
                        "page-1": {"heading": "Page one", "body": "Text page one."},
                        "page-2": {"heading": "Page two", "body": "Text page two."},
                    },
                }
            },
            "review": {"status": "reviewed"},
        }
        hits = [
            {
                "record_id": article_id,
                "section_id": "page-1",
                "chunk_id": "page-one",
                "evidence_text": "Text page one.",
                "score": 0.02,
            },
            {
                "record_id": "article:outside",
                "section_id": "page-9",
                "chunk_id": "outside",
                "evidence_text": "Out of scope text.",
                "score": 0.019,
            },
            {
                "record_id": article_id,
                "section_id": "page-2",
                "chunk_id": "page-two",
                "evidence_text": "Text page two.",
                "score": 0.018,
            },
        ]
        requests = []
        client_type = httpx.Client
        search_calls = 0

        def search(*args, **kwargs):
            nonlocal search_calls
            search_calls += 1
            return (hits, "hybrid") if search_calls == 1 else ([], "hybrid")

        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"scores": [0.1, 0.9]})

        with (
            patch.dict(
                os.environ,
                {reranker.RERANKER_URL_ENV: self.URL},
                clear=True,
            ),
            patch.object(retrieval, "search_with_mode", side_effect=search),
            patch.object(storage, "get_record", side_effect=lambda key: article if key == article_id else None),
            patch.object(storage, "get_article", return_value=article),
            patch.object(storage, "lexical_search", return_value=[]),
            patch.object(
                reranker.httpx,
                "Client",
                side_effect=lambda **kwargs: client_type(
                    transport=httpx.MockTransport(handle), **kwargs
                ),
            ),
        ):
            trace = {}
            evidence = retrieval.evidence_for(
                "From PDF \"Scope report\", section page-1: what does it say?",
                "en",
                trace=trace,
                article_scope=ArticleScope((article_id,)),
            )

        self.assertEqual(len(requests), 1)
        self.assertEqual(len(requests[0]["documents"]), 2)
        self.assertTrue(
            all("Out of scope text." not in document for document in requests[0]["documents"])
        )
        self.assertEqual(trace["reranker"], {"status": "applied"})
        self.assertGreaterEqual(search_calls, 2)
        self.assertEqual(
            [item.record["id"] for item in evidence.values()], [article_id] * len(evidence)
        )
        self.assertEqual(list(evidence.values())[0].section["id"], "page-1")


if __name__ == "__main__":
    unittest.main()
