# --- tests/assistant/test_source_recognition.py ---
"""Recognition of explicit article sources and glossary fallbacks in questions."""

import unittest
from typing import cast

from app.assistant import source_policy
from app.catalog.corpus import Catalogue

Q057 = (
    "Сопоставь, что указывают статьи «Эффект Доплера в астрономии» "
    "и «Как астрономы находят экзопланеты»: какой компонент скорости сдвигает линии "
    "и почему у звезды с планетой это повторяется?"
)
Q073 = (
    "Если в справочнике нет статьи «Карта долгопериодических приливов Луны», "
    "можешь взять глоссарий. Почему Луна примерно одной стороной к Земле?"
)

ARTICLES = [
    ("article:doppler-effect", "Doppler effect in astronomy", "Эффект Доплера в астрономии"),
    ("article:exoplanet-detection", "How astronomers find exoplanets", "Как астрономы находят экзопланеты"),
    ("article:oae-radial-velocity", "OAE radial velocity", "OAE радиальные скорости"),
    ("article:lunar-tides", "Long-period lunar tide chart", "Карта долгопериодических приливов Луны"),
]


class FakeCatalogue:
    """Minimal catalogue snapshot: only article titles matter for source resolution."""

    corpus = "test"

    def __init__(self, titles: list[tuple[str, str, str]]) -> None:
        self._titles = titles

    def article_titles(self) -> list[tuple[str, str, str]]:
        return list(self._titles)

    def close(self) -> None:
        return None


class ExplicitArticlesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.catalogue = cast(Catalogue, FakeCatalogue(ARTICLES))

    def test_source_phrases_and_implicit_titles_resolve_only_exact_catalogue_entries(self) -> None:
        for question in (
            "In “Doppler effect in astronomy”, which lines move?",
            "Based on “Doppler effect in astronomy”, how do we measure speed?",
            "В «Эффект Доплера в астрономии» есть формула?",
            "Из публикации «Эффект Доплера в астрономии» приведи пример.",
        ):
            with self.subTest(question=question):
                scope = source_policy.explicit_articles(question, None, self.catalogue)
                self.assertEqual(scope.record_ids, ("article:doppler-effect",))
                self.assertFalse(scope.unresolved)
        unknown = source_policy.explicit_articles(
            "From the paper “Doppler effect in astronomy 2045”, what changed?", None, self.catalogue
        )
        self.assertTrue(unknown.unresolved)
        self.assertFalse(unknown.record_ids)
        for q in ("What does the word in “blue shift” mean?", "В «яркости» сколько букв?"):
            self.assertFalse(source_policy.explicit_articles(q, None, self.catalogue))

    def test_q057_resolves_both_quoted_titles_in_order(self) -> None:
        scope = source_policy.explicit_articles(Q057, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:doppler-effect", "article:exoplanet-detection"),
        )
        self.assertFalse(scope.unresolved)

    def test_cue_covers_unlabelled_second_quote(self) -> None:
        question = "Согласно статье «Эффект Доплера в астрономии» и «Как астрономы находят экзопланеты» объясни сдвиг."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:doppler-effect", "article:exoplanet-detection"),
        )
        self.assertFalse(scope.unresolved)

    def test_unknown_quoted_title_is_unresolved_without_ids(self) -> None:
        question = "Сравни статью «Неизвестный заголовок о протуберанцах» и глоссарий."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ())
        self.assertTrue(scope.unresolved)

    def test_unknown_second_quote_keeps_known_id_and_marks_unresolved(self) -> None:
        question = "Сопоставь статьи «Эффект Доплера в астрономии» и «Неизвестный заголовок»."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertTrue(scope.unresolved)

    def test_explicit_ids_are_kept_verbatim(self) -> None:
        question = "Use article:doppler-effect and article:exoplanet-detection only."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:doppler-effect", "article:exoplanet-detection"),
        )
        self.assertFalse(scope.unresolved)

    def test_unquoted_cue_still_resolves(self) -> None:
        question = "According to the article Doppler effect in astronomy, why do lines shift?"
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))

    def test_this_article_uses_one_earlier_title_only_without_a_page(self) -> None:
        for question in (
            "I read “Doppler effect in astronomy”. What does this article say?",
            "Читаю «Эффект Доплера в астрономии». Как в этой статье объясняют сдвиг?",
            "Use the article “Doppler effect in astronomy”. Summarize this article.",
        ):
            with self.subTest(question=question):
                scope = source_policy.explicit_articles(question, None, self.catalogue)
                self.assertEqual(scope, source_policy.ArticleScope(("article:doppler-effect",)))
        q = "I read “Doppler effect in astronomy”. Explain this article."
        opened = source_policy.explicit_articles(q, "article:lunar-tides", self.catalogue)
        self.assertEqual(opened, source_policy.ArticleScope(("article:lunar-tides",)))
        for question in (
            "I read “Doppler effect in astronomy 2045”. Explain this article.",
            "I read “Doppler effect in astronomy” and “Other”. Explain this article.",
            "Do not cite “Doppler effect in astronomy”. Explain this article.",
            "The example mentions “Doppler effect in astronomy”. Explain this article.",
            "Do not read “Doppler effect in astronomy”. Explain this article.",
            "Я не читал «Эффект Доплера в астрономии». Что в этой статье?",
            "В этой статье есть формула?",
        ):
            with self.subTest(question=question):
                scope = source_policy.explicit_articles(question, None, self.catalogue)
                self.assertTrue(scope.unresolved)
                self.assertFalse(scope.record_ids)

    def test_comparison_does_not_bind_missing_page_to_first_title(self) -> None:
        scope = source_policy.explicit_articles(
            "Compare the article “Doppler effect in astronomy” with this article.", None, self.catalogue
        )
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertTrue(scope.unresolved)

    def test_open_article_uses_page(self) -> None:
        scope = source_policy.explicit_articles(
            "Explain this article in one paragraph.",
            "article:doppler-effect",
            self.catalogue,
        )
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertFalse(scope.unresolved)

    def test_topic_mention_is_not_a_source(self) -> None:
        question = "Расскажи про статью о протуберанцах и солнечных вспышках."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ())
        self.assertFalse(scope.unresolved)

    def test_second_article_of_another_topic_is_not_absorbed(self) -> None:
        question = "В статье «Эффект Доплера в астрономии» почему термин «максимум» так назван?"
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertFalse(scope.unresolved)

    def test_separator_text_does_not_absorb_following_quote(self) -> None:
        question = "Статья «Эффект Доплера в астрономии», объясни термин «максимум»."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertFalse(scope.unresolved)

    def test_list_stops_at_sentence_end(self) -> None:
        question = "Согласно статье «Эффект Доплера в астрономии», объясни сдвиг. «Как астрономы находят экзопланеты» — потом."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertFalse(scope.unresolved)

    def test_comma_list_resolves_in_order(self) -> None:
        question = "Согласно статье «Эффект Доплера в астрономии», «Как астрономы находят экзопланеты» объясни сдвиг."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:doppler-effect", "article:exoplanet-detection"),
        )
        self.assertFalse(scope.unresolved)

    def test_vs_list_resolves_in_order(self) -> None:
        question = "Сравни статью «Эффект Доплера в астрономии» vs «Как астрономы находят экзопланеты»."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:doppler-effect", "article:exoplanet-detection"),
        )
        self.assertFalse(scope.unresolved)

    def test_ids_are_sorted_by_position_not_mention_of_explicit_id(self) -> None:
        question = "Согласно статье «Как астрономы находят экзопланеты» и article:doppler-effect объясни."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:exoplanet-detection", "article:doppler-effect"),
        )
        self.assertFalse(scope.unresolved)

    def test_repeated_id_uses_first_position(self) -> None:
        question = "article:doppler-effect и article:exoplanet-detection, затем article:doppler-effect снова."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(
            scope.record_ids,
            ("article:doppler-effect", "article:exoplanet-detection"),
        )

    def test_named_absent_id_is_kept_and_marked_absent(self) -> None:
        question = "Согласно статье «Древние затмения» объясни цикл."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ())
        self.assertTrue(scope.unresolved)

    def test_explicit_id_missing_from_catalogue_is_kept(self) -> None:
        question = "Use article:absent-title only."
        scope = source_policy.explicit_articles(question, None, self.catalogue)
        self.assertEqual(scope.record_ids, ("article:absent-title",))
        self.assertFalse(scope.unresolved)


class ExcludedSourceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.catalogue = cast(Catalogue, FakeCatalogue(ARTICLES))

    def resolve(self, question: str) -> source_policy.ArticleScope:
        return source_policy.explicit_articles(question, None, self.catalogue)

    def test_scope_keeps_legacy_positional_form_and_ignores_exclusions_in_bool(self) -> None:
        legacy = source_policy.ArticleScope(("article:doppler-effect",), False)
        self.assertEqual(legacy.excluded_ids, ())
        self.assertTrue(legacy)
        self.assertFalse(source_policy.ArticleScope((), False, ("article:doppler-effect",)))

    def test_negative_id_is_excluded_from_both_lists(self) -> None:
        scope = self.resolve("Do not cite article:doppler-effect. Why do lines shift?")
        self.assertEqual(scope.excluded_ids, ("article:doppler-effect",))
        self.assertEqual(scope.record_ids, ())
        self.assertFalse(scope.unresolved)
        self.assertFalse(scope)

    def test_negative_quoted_title_is_excluded_and_kept_by_positive_cue(self) -> None:
        question = (
            "Do not use the article “Doppler effect in astronomy”; "
            "use the article “How astronomers find exoplanets”."
        )
        scope = self.resolve(question)
        self.assertEqual(scope.excluded_ids, ("article:doppler-effect",))
        self.assertEqual(scope.record_ids, ("article:exoplanet-detection",))
        self.assertFalse(scope.unresolved)

    def test_positive_russian_imperative_is_not_an_exclusion(self) -> None:
        for question in (
            "Используй статью «Эффект Доплера в астрономии» и объясни сдвиг линий.",
            "Используйте статью «Как астрономы находят экзопланеты».",
            "Цитируй статью «Эффект Доплера в астрономии».",
        ):
            with self.subTest(question=question):
                scope = self.resolve(question)
                self.assertEqual(scope.excluded_ids, ())
                self.assertTrue(scope.record_ids)
                self.assertFalse(scope.unresolved)

    def test_russian_negative_order_excludes_the_named_title(self) -> None:
        question = "Не используй статью «Эффект Доплера в астрономии». Объясни сдвиг линий."
        scope = self.resolve(question)
        self.assertEqual(scope.excluded_ids, ("article:doppler-effect",))
        self.assertFalse(scope.record_ids)
        self.assertFalse(scope.unresolved)

    def test_unknown_negative_title_does_not_mark_unresolved(self) -> None:
        question = "Не цитируй статью «Неизвестный справочник по кометам». Расскажи про затмения."
        scope = self.resolve(question)
        self.assertEqual(scope.excluded_ids, ())
        self.assertFalse(scope.record_ids)
        self.assertFalse(scope.unresolved)


class GlossaryTest(unittest.TestCase):
    def test_q073_fallback_is_allowed(self) -> None:
        self.assertTrue(source_policy.allows_glossary(Q073))
        self.assertFalse(source_policy.requires_article(Q073, requested_article=False))
        self.assertFalse(source_policy.glossary_only(Q073, requested_article=False))

    def test_q073_glossary_only_without_article_request(self) -> None:
        question = "Можешь взять глоссарий: почему Луна примерно одной стороной к Земле?"
        self.assertFalse(source_policy.allows_glossary(question))
        self.assertFalse(source_policy.glossary_only(question, requested_article=False))

    def test_only_glossary_is_recognised_without_allows_glossary(self) -> None:
        for question in (
            "Only the glossary for this one.",
            "Use exclusively the glossary.",
            "Только глоссарий: откуда берётся лимб?",
            "Исключительно справочник, почему небо синее?",
        ):
            with self.subTest(question=question):
                self.assertTrue(source_policy.glossary_only(question, requested_article=False))

    def test_only_glossary_rejected_when_article_requested(self) -> None:
        self.assertFalse(source_policy.glossary_only("Only the glossary.", requested_article=True))

    def test_forbidden_glossary_is_rejected(self) -> None:
        question = "Не используй глоссарий, только статья «How astronomers find exoplanets»."
        self.assertFalse(source_policy.allows_glossary(question))
        self.assertTrue(source_policy.requires_article(question, requested_article=True))

    def test_english_forbidden_glossary_is_rejected(self) -> None:
        question = "Do not use the glossary; cite only the article Doppler effect in astronomy."
        self.assertFalse(source_policy.allows_glossary(question))
        self.assertTrue(source_policy.requires_article(question, requested_article=True))

    def test_baseline_glossary_exception_is_allowed(self) -> None:
        question = (
            "Не используй глоссарий, если только статья «Карта долгопериодических приливов Луны» недоступна."
        )
        self.assertTrue(source_policy.allows_glossary(question))

    def test_no_permission_without_cue(self) -> None:
        question = "Почему Луна примерно одной стороной к Земле?"
        self.assertFalse(source_policy.allows_glossary(question))
        self.assertFalse(source_policy.glossary_only(question, requested_article=False))


class ProposedArticleTest(unittest.TestCase):
    def test_non_topical_title_matches_catalogue(self) -> None:
        scope = source_policy.proposed_article(
            Q057,
            "Эффект Доплера в астрономии",
            [("article:doppler-effect", "Эффект Доплера в астрономии")],
            require_match=True,
        )
        self.assertIsNotNone(scope)
        assert scope is not None
        self.assertEqual(scope.record_ids, ("article:doppler-effect",))
        self.assertFalse(scope.unresolved)

    def test_topic_span_is_rejected(self) -> None:
        scope = source_policy.proposed_article(
            "Расскажи про статью о протуберанцах.",
            "протуберанцах",
            [("article:doppler-effect", "Эффект Доплера в астрономии")],
            require_match=True,
        )
        self.assertIsNone(scope)

    def test_absent_title_is_unresolved_when_required(self) -> None:
        scope = source_policy.proposed_article(
            "Сравни с работой о затмениях.",
            "работе о затмениях",
            [("article:doppler-effect", "Эффект Доплера в астрономии")],
            require_match=True,
        )
        self.assertIsNotNone(scope)
        assert scope is not None
        self.assertEqual(scope.record_ids, ())
        self.assertTrue(scope.unresolved)


if __name__ == "__main__":
    unittest.main()
