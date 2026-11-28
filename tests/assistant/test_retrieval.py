import unittest
from copy import deepcopy
from unittest.mock import patch

from app.assistant import retrieval
from app.assistant.source_policy import ArticleScope
from app.catalog import storage
from tests.support.catalog import seed_star, use_catalog


class AssistantRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = use_catalog(self)
        seed_star(self.root)

    def test_canonical_definition_survives_a_non_definition_hit(self):
        hit = {"record_id": "term:1", "section_id": "section_4"}
        with patch.object(
            retrieval, "search_with_mode", return_value=([hit], "lexical")
        ):
            fragments = retrieval.evidence_for("Что такое звезда?", "ru")
        self.assertEqual(fragments["e1"].section["id"], "definition")
        self.assertEqual(fragments["e1"].canonical_definition, "Горячая звезда.")

    def test_explicit_glossary_request_filters_to_prioritized_definitions(self):
        hits = [
            {"record_id": "article:example", "section_id": "page-1"},
            {"record_id": "term:1", "section_id": "definition", "chunk_id": "term-1"},
        ]
        with patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")):
            fragments = retrieval.evidence_for(
                "Use the glossary to explain a star.", "ru"
            )
        self.assertEqual([item.record["id"] for item in fragments.values()], ["term:1"])
        self.assertEqual([item.kind for item in fragments.values()], ["term"])

    def test_quoted_glossary_title_is_pinned_before_hybrid_search(self):
        with patch.object(retrieval, "search_with_mode", return_value=([], "hybrid")):
            fragments = retrieval.evidence_for(
                "Explain “A-type Star” using the glossary.", "en"
            )

        self.assertEqual(list(fragments.values())[0].record["id"], "term:1")
        self.assertEqual(list(fragments.values())[0].section["id"], "definition")

    def test_redirected_glossary_hits_use_the_canonical_record(self):
        target = storage.get_term(1)
        assert target is not None
        redirect = deepcopy(target)
        redirect["id"] = "term:2"
        redirect["source"]["term_number"] = 2
        redirect["metadata"]["redirect_term_number"] = 1
        redirect["locales"]["en"]["title"] = "Legacy Star Name"
        records = {1: target, 2: redirect}
        hits = [
            {"record_id": "term:2", "section_id": "definition"},
            {"record_id": "term:1", "section_id": "definition"},
        ]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(
                storage, "get_term", side_effect=lambda number: records.get(number)
            ),
        ):
            fragments = retrieval.evidence_for("What is this star?", "en")

        self.assertEqual(len(fragments), 1)
        evidence = fragments["e1"]
        self.assertEqual(evidence.record["id"], "term:1")
        self.assertEqual(evidence.title, "A-type Star")
        self.assertEqual(evidence.url, "/api/v1/terms/1")

    def test_explicit_page_hint_is_pinned_inside_requested_article(self):
        article_id = "article:sample"
        article = {
            "id": article_id,
            "sections": [
                {"id": "page-1", "type": "article_body"},
                {"id": "page-2", "type": "article_body"},
            ],
        }
        scope = ArticleScope((article_id,))
        with (
            patch.object(retrieval, "search_with_mode", return_value=([], "hybrid")),
            patch.object(storage, "get_article", return_value=article),
            patch.object(storage, "lexical_search", return_value=[]),
        ):
            selected = retrieval._scoped_hits(
                [],
                "From PDF “Sample report”, section page-2: what does it state?",
                "en",
                scope,
            )

        self.assertEqual(selected[0]["section_id"], "page-2")

    def test_scoped_search_keeps_the_highest_ranked_chunk_for_a_page(self):
        article_id = "article:sample"
        title = "Sample report"
        question = f"Use “{title}” to identify the result."
        title_start = question.index(title)
        hits = [
            {
                "record_id": article_id,
                "section_id": "page-6",
                "chunk_id": "best-ranked",
                "evidence_text": "Equipment includes weather sensors.",
            },
            {
                "record_id": article_id,
                "section_id": "page-6",
                "chunk_id": "lower-ranked",
                "evidence_text": "References and bibliography.",
            },
        ]
        with (
            patch.object(retrieval, "search_with_mode", return_value=([], "hybrid")),
            patch.object(storage, "lexical_search", return_value=[]),
        ):
            selected = retrieval._scoped_hits(
                hits,
                question,
                "en",
                ArticleScope(
                    (article_id,),
                    title_spans=((title_start, title_start + len(title)),),
                ),
            )

        self.assertEqual(selected[0]["chunk_id"], "best-ranked")

    def test_context_applies_fragment_and_character_limits(self):
        record = storage.get_term(1)
        assert record is not None
        hits = []
        for i in range(9):
            section_id = f"section-{i}"
            record["sections"].append({"id": section_id, "type": "source_block"})
            hits.append({"record_id": "term:1", "section_id": section_id})
        for size, expected in ((80, 8), (1300, 7)):
            with self.subTest(size=size):
                for hit in hits:
                    record["locales"]["ru"]["blocks"][hit["section_id"]] = {
                        "body": "а" * size
                    }
                with (
                    patch.object(
                        retrieval, "search_with_mode", return_value=(hits, "hybrid")
                    ),
                    patch.object(storage, "get_term", return_value=record),
                ):
                    fragments = retrieval.evidence_for("Как светят звёзды?", "ru")
                self.assertEqual(
                    list(fragments), [f"e{i}" for i in range(1, expected + 1)]
                )
                self.assertLessEqual(
                    sum(
                        len(item.text) + len(item.title) + len(item.heading)
                        for item in fragments.values()
                    ),
                    8500,
                )

    def test_article_context_keeps_a_glossary_fragment_when_article_passages_fill_the_budget(
        self,
    ):
        term = storage.get_term(1)
        assert term is not None
        term["locales"]["ru"]["blocks"]["definition"]["body"] = "звезда " * 180
        article_id = "article:sample"
        pages = [f"page-{i}" for i in range(1, 4)]
        article = {
            "id": article_id,
            "review": {"status": "reviewed"},
            "sections": [{"id": page, "type": "article_body"} for page in pages],
            "locales": {
                "ru": {
                    "title": "Статья",
                    "blocks": {page: {"body": "текст " * 425} for page in pages},
                }
            },
        }
        article_hits = [{"record_id": article_id, "section_id": page} for page in pages]
        hits = [*article_hits, {"record_id": "term:1", "section_id": "definition"}]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(
                storage,
                "get_record",
                side_effect={article_id: article, "term:1": term}.__getitem__,
            ),
            patch.object(storage, "lexical_search", return_value=article_hits),
        ):
            fragments = retrieval.evidence_for(
                "Есть статья о звезде?", "ru", prefer_article=True
            )
        self.assertEqual(
            [item.kind for item in fragments.values()], ["article", "term", "article"]
        )
        self.assertEqual(fragments["e1"].section["id"], "page-1")

    def test_article_mode_preserves_semantic_chunk_order_before_packing(self):
        article_id = "article:sample"
        pages = [f"page-{i}" for i in range(1, 4)]
        article = {
            "id": article_id,
            "review": {"status": "reviewed"},
            "sections": [{"id": page, "type": "article_body"} for page in pages],
            "locales": {
                "en": {
                    "title": "Sample",
                    "blocks": {
                        page: {"body": f"Evidence from {page}."} for page in pages
                    },
                }
            },
        }
        hits = [
            {
                "record_id": article_id,
                "section_id": page,
                "chunk_id": page,
                "evidence_text": f"Evidence from {page}.",
            }
            for page in pages
        ]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(storage, "get_record", return_value=article),
            patch.object(
                storage,
                "lexical_search",
                return_value=[hits[2], hits[1], hits[0]],
            ),
        ):
            fragments = retrieval.evidence_for(
                "Use the article to explain this", "en", prefer_article=True
            )

        self.assertEqual([item.section["id"] for item in fragments.values()], pages)

    def test_retrieval_preserves_the_exact_chunk_and_ignores_activities(self):
        record = storage.get_term(1)
        assert record is not None
        for key, heading, body in (
            ("spectra", "Spectra", "Ранний абзац. Поздний найденный фрагмент."),
            ("activities", "Educational activities", "Учебные активности."),
        ):
            record["sections"].append(
                {"id": key, "type": "source_block", "heading": heading}
            )
            record["locales"]["ru"]["blocks"][key] = {"heading": heading, "body": body}
        hit = {
            "record_id": "term:1",
            "section_id": "spectra",
            "chunk_id": "late",
            "evidence_text": "Поздний найденный фрагмент.",
        }
        activities = {"record_id": "term:1", "section_id": "activities"}
        with (
            patch.object(
                retrieval,
                "search_with_mode",
                return_value=([activities, hit], "hybrid"),
            ),
            patch.object(storage, "get_term", return_value=record),
        ):
            fragments = retrieval.evidence_for("Почему голубой свет?", "ru")
        self.assertEqual(
            [item.section["id"] for item in fragments.values()],
            ["definition", "spectra"],
        )
        self.assertEqual(fragments["e2"].text, hit["evidence_text"])
        self.assertEqual(fragments["e2"].chunk_id, "late")

    def test_named_comparison_searches_each_question_clause_within_each_article(self):
        first_id = "article:citizen-science"
        second_id = "article:authentic-data"
        first_title = "Citizen Science: Mini-Review"
        second_title = "Astronomy education with authentic data: Mini-Review"
        question = (
            f"Compare “{first_title}” with “{second_title}”. "
            "What do Zooniverse volunteers do at scale and what kind of data access "
            "does NITARP give teachers?"
        )
        scope = ArticleScope(
            (first_id, second_id),
            title_spans=(
                (
                    question.index(first_title),
                    question.index(first_title) + len(first_title),
                ),
                (
                    question.index(second_title),
                    question.index(second_title) + len(second_title),
                ),
            ),
        )
        calls = []
        subqueries = []

        def local_search(query, locale, limit, *, record_id=None):
            calls.append((query, record_id))
            lowered = query.casefold()
            if record_id == first_id and "zooniverse" in lowered:
                return [{"record_id": first_id, "section_id": "scale"}]
            if record_id == second_id and "nitarp" in lowered:
                return [{"record_id": second_id, "section_id": "teacher-access"}]
            return []

        def semantic_search(query, locale, limit=80, **kwargs):
            subqueries.append(query)
            return [], "hybrid"

        with (
            patch.object(storage, "lexical_search", side_effect=local_search),
            patch.object(retrieval, "search_with_mode", side_effect=semantic_search),
        ):
            selected = retrieval._scoped_hits([], question, "en", scope)

        self.assertIn(
            (first_id, "scale"),
            [(hit["record_id"], hit["section_id"]) for hit in selected],
        )
        self.assertIn(
            (second_id, "teacher-access"),
            [(hit["record_id"], hit["section_id"]) for hit in selected],
        )
        first_queries = [
            query.casefold() for query, record_id in calls if record_id == first_id
        ]
        second_queries = [
            query.casefold() for query, record_id in calls if record_id == second_id
        ]
        self.assertTrue(any("zooniverse" in query for query in first_queries))
        self.assertTrue(any("nitarp" in query for query in second_queries))
        self.assertTrue(all(first_title.casefold() not in query for query, _ in calls))
        self.assertTrue(all(second_title.casefold() not in query for query, _ in calls))
        self.assertTrue(any("zooniverse" in query.casefold() for query in subqueries))
        self.assertTrue(any("nitarp" in query.casefold() for query in subqueries))

    def test_scoped_search_keeps_lexical_only_subquery_hits(self):
        record_id = "article:example"
        hit = {"record_id": record_id, "section_id": "page-2"}
        with (
            patch.object(storage, "lexical_search", return_value=[]),
            patch.object(retrieval, "search_with_mode", return_value=([hit], "hybrid")),
        ):
            selected = retrieval._scoped_hits(
                [], "What does the astronomy review explain?", "en",
                ArticleScope((record_id,)),
            )

        self.assertEqual(selected, [hit])

    def test_scoped_chunk_overlap_prefers_distinctive_query_terms(self):
        chunks = [
            {
                "chunk_id": "target",
                "evidence_text": "Provide multiple means of representation through different perception channels.",
            },
            {
                "chunk_id": "neighbor",
                "evidence_text": "Provide multiple means for taking action and expression.",
            },
        ]
        scores = retrieval._chunk_overlap_scores(
            "why recommend several means of representation even for the same lesson content",
            chunks,
            "en",
        )
        self.assertGreater(scores["target"], scores["neighbor"])
        count_question_scores = retrieval._chunk_overlap_scores(
            "which two images does Mike Simmons cite as examples",
            [
                {
                    "chunk_id": "photos",
                    "evidence_text": "Two images show photographs taken by Apollo and Voyager.",
                },
                {
                    "chunk_id": "speaker",
                    "evidence_text": "Speaker Mike Simmons describes the overview effect.",
                },
            ],
            "en",
        )
        self.assertGreater(
            count_question_scores["photos"], count_question_scores["speaker"]
        )

    def test_scoped_queries_expand_common_education_and_equipment_terms(self):
        self.assertIn(
            "perception channels",
            retrieval._expand_scoped_query("why use multiple means of representation"),
        )
        self.assertIn(
            "оборудование телескоп камера",
            retrieval._expand_scoped_query("какая аппаратура нужна для изображений"),
        )
        self.assertIn(
            "online data archive",
            retrieval._expand_scoped_query("what kind of data access do teachers get"),
        )
        self.assertIn(
            "изменение восприятия",
            retrieval._expand_scoped_query("какие снимки показывают смену перспективы"),
        )

    def test_assistant_can_show_record_image_when_definition_has_no_media(self):
        record = storage.get_term(1)
        assert record is not None
        record["sections"][0]["media_ids"] = []
        image = retrieval.image_for(record, record["sections"][0], "ru")
        assert image is not None
        self.assertEqual(image["url"], "/api/v1/media/media:example/file?locale=ru")

    def test_reduced_fragment_does_not_claim_the_full_chunk(self):
        record = storage.get_term(1)
        assert record is not None
        section = {"id": "spectra", "type": "source_block"}
        canonical = "Первый абзац.\n\n" + ("Второй абзац. " * 160).strip()
        record["sections"].append(section)
        record["locales"]["ru"]["blocks"]["spectra"] = {"body": canonical}
        hit = {
            "record_id": "term:1",
            "section_id": "spectra",
            "chunk_id": "long",
            "evidence_text": canonical,
        }
        with (
            patch.object(retrieval, "search_with_mode", return_value=([hit], "hybrid")),
            patch.object(storage, "get_term", return_value=record),
        ):
            fragments = retrieval.evidence_for("Спектр", "ru")
        self.assertEqual(fragments["e2"].text, "Первый абзац.")
        self.assertIsNone(fragments["e2"].chunk_id)

    def test_caption_uses_its_media_without_falling_back_to_a_cover(self):
        record = storage.get_term(1)
        assert record is not None
        record["illustration"] = {"url": "/api/v1/terms/1/illustration"}
        section = {
            "id": "media:example",
            "type": "caption",
            "media_ids": ["media:example"],
        }
        with patch.object(
            storage,
            "get_illustration",
            side_effect=AssertionError("caption uses source media"),
        ):
            image = retrieval.image_for(record, section, "ru")
        assert image is not None
        self.assertEqual(image["url"], "/api/v1/media/media:example/file?locale=ru")
        section["media_ids"] = ["media:missing"]
        self.assertIsNone(retrieval.image_for(record, section, "ru"))

    def test_page_hint_provides_real_definition_without_lexical_matches(self):
        with patch.object(retrieval, "search_with_mode", return_value=([], "lexical")):
            fragments = retrieval.evidence_for(
                "Объясни это", "ru", context_record_id="term:1"
            )
        self.assertEqual(list(fragments), ["e1"])
        self.assertEqual(fragments["e1"].record["id"], "term:1")
        self.assertEqual(fragments["e1"].canonical_definition, "Горячая звезда.")

    def test_invalid_or_missing_page_hint_is_not_used_as_evidence(self):
        with patch.object(retrieval, "search_with_mode", return_value=([], "lexical")):
            for invalid in (
                "term:999999999999999999999",
                "article:../../secret",
                "term:xyz",
                "article:missing",
            ):
                with self.subTest(hint=invalid):
                    self.assertEqual(
                        retrieval.evidence_for("this", "en", context_record_id=invalid),
                        {},
                    )
