"""Cross-language checks for explicit restrictions and quoted counterexamples."""

import unittest

from app.assistant.source_policy import ArticleScope, explicit_articles, passage_query, proposed_article
from app.catalog import storage


class TestScopePrecision(unittest.TestCase):
    def test_title_pairs_and_counterexamples(self) -> None:
        with storage.snapshot() as catalog:
            titles = sorted(catalog.article_titles())
            self.assertGreaterEqual(len(titles), 40)
            for left, right in zip(titles[:20], reversed(titles[-20:]), strict=True):
                pair = (left[0], right[0])
                for i, formats in enumerate(
                    (
                        (
                            "Compare “{}” and “{}”.",
                            "Do not use the articles “{}” and “{}”.",
                            "Explain the phrase “use the article «{}»” in plain words.",
                            "A student wrote “{}” and “{}” in a notebook.",
                        ),
                        (
                            "Сравни «{}» и «{}».",
                            "Не используй статьи «{}» и «{}».",
                            "Объясни смысл фразы “используй статью «{}»”.",
                            "Ученик записал «{}» и «{}» в тетради.",
                        ),
                    ),
                    start=1,
                ):
                    expected = (
                        ArticleScope(pair),
                        ArticleScope(excluded_ids=pair),
                        ArticleScope(),
                        ArticleScope(),
                    )
                    for template, scope in zip(formats, expected, strict=True):
                        question = template.format(left[i], right[i])
                        with self.subTest(question=question):
                            self.assertEqual(explicit_articles(question, None, catalog), scope)

    def test_topic_must_identify_a_single_review(self) -> None:
        titles = [("article:first", "Orbits of comets: Mini-Review")]
        question = "What does the comet mini-review explain?"
        for text, strict, options, expected in (
            (question, False, titles, ArticleScope(("article:first",))),
            (question, True, titles, ArticleScope(unresolved=True)),
            ("Use “comet mini-review”.", False, titles, ArticleScope(unresolved=True)),
            ("According to comet mini-review, why?", False, titles, ArticleScope(unresolved=True)),
            (
                question,
                False,
                titles + [("article:second", "Comet tails: Mini-Review")],
                ArticleScope(unresolved=True),
            ),
            (question, False, [("article:second", "Comet tails")], ArticleScope(unresolved=True)),
        ):
            with self.subTest(text=text, strict=strict):
                self.assertEqual(
                    proposed_article(text, "comet mini-review", options, require_match=strict), expected
                )

    def test_query_keeps_quoted_facts_but_drops_resolved_titles(self) -> None:
        with storage.snapshot() as catalog:
            left, right = sorted(catalog.article_titles())[:2]
            question = f"Compare “{left[1]}” with “{right[1]}” about “light”."
            self.assertEqual(explicit_articles(question, None, catalog).record_ids, (left[0], right[0]))
            self.assertEqual(
                passage_query(question, [left[0], right[0]], catalog), "Compare with about “light”."
            )
            self.assertEqual(
                explicit_articles("Use article “article:a”.", None, catalog), ArticleScope(("article:a",))
            )
            self.assertEqual(
                explicit_articles("Do not use “article:a”.", None, catalog),
                ArticleScope(excluded_ids=("article:a",)),
            )
