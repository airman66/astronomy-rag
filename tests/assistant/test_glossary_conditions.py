"""Exercise fallback permissions across language, polarity and clause order."""

import itertools
import unittest
from unittest.mock import patch

from app.assistant import retrieval
from app.assistant import source_policy as policy


def examples():
    for intro, conditions, uses, bans, other in (
        (
            "Use the article “A missing record”. ",
            [
                "if the article is missing",
                "if the article is unavailable",
                "if no article is available",
                "if you cannot find the article",
            ],
            [
                "use the glossary",
                "consult the glossary",
                "answer from the glossary",
                "you may use the glossary",
                "the glossary is fine",
            ],
            [
                "do not use the glossary",
                "never cite the glossary",
                "use another article",
                "the glossary is forbidden",
                "wait until I approve the glossary",
            ],
            [
                "if the article is missing a date",
                "if the article is missing and I agree",
                "if the author is unavailable",
                "if the article is too long",
                "if the editor says the article is unavailable",
            ],
        ),
        (
            "Используй статью «Несуществующая статья». ",
            [
                "если статьи нет",
                "если статья недоступна",
                "если статья не найдена",
                "если не найдётся отдельной статьи",
            ],
            [
                "используй глоссарий",
                "ответь по справочнику",
                "можно использовать глоссарий",
                "объясни по глоссарию",
                "подойдёт справочник",
            ],
            [
                "не используй глоссарий",
                "не отвечай по справочнику",
                "приведи другую статью",
                "глоссарий запрещён",
                "дождись разрешения на справочник",
            ],
            [
                "если в статье нет даты",
                "если статьи нет и я дам согласие",
                "если автор недоступен",
                "если статья слишком длинная",
                "если в статье нет подписи",
            ],
        ),
    ):
        for condition, action in itertools.product(conditions, uses):
            for form in ("{}, {}.", "{1}, {0}."):
                yield intro + form.format(condition, action), True
            yield intro + "“" + condition + ", " + action + "”.", False
        for cond, action in itertools.product(conditions, bans):
            for form in ("{}, {}.", "{1}, {0}."):
                yield intro + form.format(cond, action), False
        for cond, action in itertools.product(other, uses):
            for form in ("{}, {}.", "{1}, {0}."):
                yield intro + form.format(cond, action), False


class GlossaryConditionsTests(unittest.TestCase):
    def test_explicit_and_unrelated_conditions(self):
        for question, expected in examples():
            with self.subTest(question=question):
                self.assertEqual(policy.allows_glossary(question), expected)

    def test_record_qualifiers(self):
        for question in (
            "Если нужной статьи в базе не найдено, используй справочник.",
            "Если этой статьи в нашем каталоге нет, используй справочник.",
            "Если запрошенная статья по тёмной материи в подборке отсутствует, используй глоссарий.",
            "Use the glossary if the article is not available right now.",
        ):
            with self.subTest(question=question):
                self.assertTrue(policy.allows_glossary(question))

    def test_term_focus(self):
        self.assertEqual(policy.requested_term("Объясни термин «Зенит»."), "Зенит")
        self.assertEqual(policy.requested_term("From article “X”, define the term “Zenith”."), "Zenith")
        self.assertIsNone(policy.requested_term("Compare the term “Zenith” with the term “Nadir”."))
        self.assertIsNone(policy.requested_term("Use the article “Term references”."))

    def test_only_authorized_fallback_searches_for_the_term(self):
        for clause, allowed in (
            ("Use the glossary if the article is missing.", True),
            ("If the article is missing a date, use the glossary.", False),
            ("If the article is missing, never use the glossary.", False),
        ):
            question = f"Use the article “No such record”. {clause} Explain the term “Zenith”."
            with (
                self.subTest(clause=clause),
                patch.object(retrieval, "search_with_mode", return_value=([], "hybrid")) as search,
            ):
                retrieval.evidence_for(question, "en", require_semantic=True)
                search.assert_called_once()
                self.assertEqual(search.call_args.args[0], "Zenith" if allowed else question)
                self.assertEqual(search.call_args.kwargs["include_glossary"], allowed)

    def test_follow_up_questions_and_qualifications(self):
        for clause, permitted in (
            ("Should the article be missing, consult the glossary to explain how tides work.", True),
            ("When the article is missing, consult the glossary only after my approval.", False),
            ("If the article is missing, use the glossary, but do not answer from it.", False),
            ("Если статьи не будет, объясни по справочнику, как возникают приливы.", True),
            ("Если статьи не будет, объясни по справочнику только после согласования.", False),
            ("При отсутствии даты статьи используй глоссарий.", False),
            ("Когда статьи нет, ответь не по справочнику.", False),
            ("Если статьи нет, ответь по справочнику. Не объясняй этот факт по справочнику.", False),
        ):
            with self.subTest(clause=clause):
                self.assertEqual(policy.allows_glossary(clause), permitted)

    def test_pronoun_needs_an_article_antecedent(self):
        for lead, condition, permitted in (
            ("Consult the article “A”.", "If you cannot locate it, use the glossary.", True),
            ("Find a diagram in article “A”. Check its date.", "If it is missing, use the glossary.", False),
            ("Возьми статью «А».", "Если её нет, пользуйся справочником.", True),
            ("Прочитай статью «А». Найди дату.", "Если её нет, пользуйся справочником.", False),
        ):
            with self.subTest(lead=lead):
                self.assertEqual(policy.allows_glossary(f"{lead} {condition}"), permitted)
