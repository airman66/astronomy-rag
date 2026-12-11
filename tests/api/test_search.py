import sqlite3
from unittest.mock import patch

from app.catalog import storage, vector
from tests.support.api import ANSWER_PATH, ApiCase
from tests.support.catalog import make_term, seed_search_terms, write_term


class SearchTests(ApiCase):
    def setUp(self) -> None:
        super().setUp()
        seed_search_terms(self.root)

    def test_bilingual_exact_search_and_openapi(self):
        with patch.object(vector, "search", return_value=[]):
            for query, locale in (("чёрная дыра", "ru"), ("Black Hole", "en")):
                with self.subTest(locale=locale):
                    result = self.client.get("/api/v1/search", params={"q": query, "locale": locale}).json()
                    self.assertEqual(result["mode"], "hybrid")
                    self.assertEqual(result["items"][0]["record_id"], "term:1")
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/api/v1/assistant/answer", schema["paths"])
        self.assertIn("AnswerResponse", schema["components"]["schemas"])

    def test_exact_alias_and_abbreviation_survive_low_semantic_score(self):
        term = make_term(4, "Hertzsprung–Russell diagram", "Диаграмма Герцшпрунга — Рассела", "", "")
        term["locales"]["ru"]["aliases"] = ["Диаграмма ГР"]
        term["locales"]["en"]["aliases"] = ["HRD"]
        write_term(self.root, term)
        storage.rebuild_database()
        with patch.object(vector, "search", return_value=[]):
            for query, locale in (("Диаграмма ГР", "ru"), ("HRD", "en")):
                with self.subTest(locale=locale):
                    result = self.client.get("/api/v1/search", params={"q": query, "locale": locale}).json()
                    self.assertEqual(result["items"][0]["record_id"], "term:4")

    def test_search_is_unavailable_when_embeddings_fail(self):
        with patch.object(vector, "search", side_effect=ConnectionError("embedding server down")):
            response = self.client.get("/api/v1/search", params={"q": "дыра", "locale": "ru"})
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["code"], "search_unavailable")
        self.assertNotIn("Retry-After", response.headers)
        problem = self.client.get("/openapi.json").json()["paths"]["/api/v1/search"]["get"]["responses"][
            "503"
        ]
        self.assertNotIn("Retry-After", problem.get("headers", {}))
        self.assertEqual(
            problem["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/ErrorResponse",
        )

    def test_unavailable_sqlite_has_search_error_for_public_search_and_assistant(self):
        with patch.object(
            storage, "lexical_search_snapshot", side_effect=sqlite3.OperationalError("corrupt FTS")
        ):
            search = self.client.get("/api/v1/search", params={"q": "дыра", "locale": "ru"})
            answer = self.client.post(
                ANSWER_PATH, json={"question": "Что такое чёрная дыра?", "locale": "ru"}
            )
        for response in (search, answer):
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["code"], "search_unavailable")

    def test_term_listing_ignores_case_yo_and_word_forms(self):
        self.assertEqual(self.client.get("/api/v1/terms", params={"q": "звезды"}).json()["total"], 1)
        self.assertEqual(self.client.get("/api/v1/terms", params={"q": "ЧЕРНАЯ"}).json()["total"], 1)

    def test_bm25_only_hits_do_not_leak_into_off_topic_search(self):
        with patch.object(vector, "search", return_value=[]):
            result = self.client.get(
                "/api/v1/search",
                params={"q": "Звёзды гостиницы и газовая плита", "locale": "ru"},
            ).json()
        self.assertEqual(result["mode"], "hybrid")
        self.assertEqual(result["items"], [])

    def test_pagination_never_reuses_previous_results_during_embeddings_failure(self):
        with patch.object(
            vector, "search", side_effect=[[], ConnectionError("embedding server down")]
        ) as embed:
            first = self.client.get("/api/v1/search", params={"q": "black hole", "locale": "en", "page": 1})
            second = self.client.get("/api/v1/search", params={"q": "black  hole", "locale": "en", "page": 2})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 503)
        self.assertEqual(embed.call_count, 2)
