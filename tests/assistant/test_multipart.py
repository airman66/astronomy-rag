"""Regression cases for multipart grounding and PDF page boundaries."""

import asyncio
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, patch

from app.assistant import retrieval, service
from app.assistant.prompts import FACT_PROMPT, FACT_PROMPT_VERSION, PROMPT_VERSION
from app.assistant.source_policy import ArticleScope, ordered_pair, question_parts
from tests.assistant.test_answer_retry import article, completion, reply
from tests.assistant.test_context_packing import _item, _record, _section


class PageContextTests(unittest.TestCase):
    def pages(self, left="Alpha.\n\nThis observatory has\n\n7", right="a large telescope.\n\nOther data."):
        record = _record("article:example")
        for page, body in (("page-7", left), ("page-8", right)):
            _section(record, page, body)["type"] = "article_body"
        return _item(record, "page-7", left, chunk_id="left"), _item(
            record, "page-8", right, chunk_id="right"
        )

    def test_missing_neighbour_is_a_distinct_canonical_excerpt_in_both_directions(self):
        left, right = self.pages()
        pair = retrieval._page_context([right], "ru")
        self.assertEqual([x.chunk_id for x in pair], [None, "right"])
        self.assertEqual(pair[0].section["id"], "page-7")
        self.assertEqual(pair[0].text, "This observatory has")
        pair = retrieval._page_context([left], "ru")
        self.assertEqual([x.chunk_id for x in pair], ["left", None])
        self.assertEqual(pair[1].section["id"], "page-8")
        self.assertEqual(pair[1].text, "a large telescope.")

    def test_ranked_neighbour_keeps_exact_id_once_and_in_reading_order(self):
        left, right = self.pages()
        self.assertEqual(retrieval._page_context([right, left], "ru"), [left, right])

    def test_never_attach_unrelated_page_or_interior_chunk(self):
        for left, right in (self.pages("A complete sentence."), self.pages(right="New section.")):
            self.assertEqual(retrieval._page_context([left], "ru"), [left])
            self.assertEqual(retrieval._page_context([right], "ru"), [right])
        left, _ = self.pages()
        interior = replace(left, text="Alpha.", chunk_id="left-0")
        self.assertEqual(retrieval._page_context([interior], "ru"), [interior])

    def test_equal_page_number_in_another_article_is_not_a_neighbour(self):
        left, right = self.pages()
        foreign = replace(right, record={**right.record, "id": "article:other"})
        result = retrieval._page_context([left, foreign], "ru")
        self.assertEqual(
            [x.record["id"] for x in result], ["article:example", "article:example", "article:other"]
        )
        self.assertIsNone(result[1].chunk_id)


class FactTests(unittest.TestCase):
    query = "Use article “A?” for the first question and article “B” for the second. What size? Which year?"
    scope = ArticleScope(("article:a", "article:b"))

    def setUp(self):
        self.items = {
            "e1": article("article:a", "The size is 20 cm."),
            "e2": article("article:b", "It opened in 1990."),
        }
        self.blocks = [
            dict(part=1, text="20 cm", quote="The size is 20 cm.", evidence_ids=["e1"]),
            dict(part=2, text="1990", quote="It opened in 1990.", evidence_ids=["e2"]),
        ]

    def test_parts_and_source_order(self):
        self.assertEqual(question_parts(self.query), ("What size?", "Which year?"))
        self.assertTrue(ordered_pair(self.query, self.scope))
        self.assertFalse(ordered_pair("Compare articles A and B. What size? Which year?", self.scope))
        self.assertEqual(question_parts("Что такое «Кто?»?!"), ())
        self.assertEqual(question_parts("Где? Сколько? Когда? Чем? Зачем?"), ())
        self.assertEqual(question_parts("Где? Когда?"), ("Где?", "Когда?"))

    def test_conjunction_alone_does_not_change_the_prompt(self):
        self.assertEqual(question_parts("Какая скорость и куда направлен вектор?"), ())
        self.assertEqual(question_parts("Where and when?"), ())
        self.assertEqual(question_parts("Is the phrase “where and when does it move” used?"), ())
        self.assertIsNotNone(service._MISSING_REPORT.search("В примере объект не назван."))
        self.assertIsNone(service._MISSING_REPORT.search("В примере объект не светится."))

    def test_punctuation_runs_are_single_boundaries_only_before_whitespace_or_end(self):
        run = "?" * 30000
        self.assertEqual(question_parts(f"Почему{run}так? Когда?!"), (f"Почему{run}так?", "Когда?!"))
        self.assertEqual(question_parts("Где!? Сколько???"), ("Где!?", "Сколько???"))
        self.assertEqual(question_parts("Где! Сколько?"), ())

    def render(self, blocks):
        model = service.ModelReply.model_validate(reply(blocks=blocks))
        return service.render(
            model,
            model.blocks,
            "auto",
            "en",
            self.items,
            "test",
            question=self.query,
            article_scope=self.scope,
            prompt_version=FACT_PROMPT_VERSION,
        )

    def test_duplicate_missing_swapped_or_invented_support_cannot_complete(self):
        first, second = self.blocks
        for changes in (
            dict(part=None),
            dict(part=1),
            dict(text="20 cm"),
            dict(quote="It opened in 2010."),
            dict(quote=first["quote"]),
        ):
            self.assertEqual(self.render([first, {**second, **changes}])["coverage"], "partial")
        self.assertEqual(self.render([{**second, "part": 1}, {**first, "part": 2}])["coverage"], "partial")
        self.assertEqual(self.render([first])["coverage"], "partial")

    def test_missing_second_part_same_article_is_partial(self):
        self.scope = ArticleScope(("article:a",))
        self.assertEqual(self.render(self.blocks[:1])["coverage"], "partial")

    def test_production_answer_uses_one_call_and_no_private_fields_escape(self):
        client = AsyncMock()
        client.complete.return_value = completion(reply(blocks=self.blocks))
        with patch.object(service, "_resolve_with_one_snapshot", return_value=(self.scope, self.items)):
            result = asyncio.run(service.answer(self.query, "auto", "en", None, client))
        client.complete.assert_awaited_once()
        system, payload = client.complete.await_args.args
        self.assertEqual(system, FACT_PROMPT)
        self.assertEqual(payload["question_parts"], ["What size?", "Which year?"])
        self.assertEqual(result["coverage"], "complete")
        self.assertEqual(result["diagnostics"]["prompt_version"], FACT_PROMPT_VERSION)
        self.assertEqual(result["blocks"][1], {"text": "1990", "source_indices": [1]})

    def test_other_branches_stay_on_original_prompt(self):
        for q, mode, scope in [
            (self.query, "general", None),
            ("Only one?", "auto", self.scope),
            (self.query, "auto", None),
        ]:
            payload = service.answer_payload(q, mode, "en", self.items, None, article_scope=scope)
            self.assertEqual(service.prompt_version_for(payload), PROMPT_VERSION)
            self.assertNotIn("question_parts", payload)
