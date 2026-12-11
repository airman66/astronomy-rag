"""The translation audit report must describe every field of every canonical record (machine check)."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from app.corpus.workspace import CONFLICTS
from app.pipeline import transactions
from scripts.translation_review import apply, common, packages, report
from scripts.translation_review.common import (
    REVIEW_PROMPT_VERSION,
    VERIFY_PROMPT_VERSION,
)
from scripts.translation_review.proposals import verification_item
from scripts.translation_review.settings import AuditSettings


class TranslationAuditApplyTests(unittest.TestCase):
    def test_current_manual_article_review_protects_both_copies_and_links(self):
        data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = AuditSettings(data)
        ledger = settings.review_ledger("manual_pages.json")
        ledger.parent.mkdir(parents=True)
        record_id = "article:review"
        link = {"url": "https://example.org/a", "text": "Resource", "text_ru": "Материал"}
        section = {
            "id": "intro",
            "heading": "Introduction",
            "heading_ru": "Введение",
            "body": "Source text",
            "body_ru": "Проверенный текст",
            "links": [link],
        }
        record = {
            "id": record_id,
            "sections": [section],
            "locales": {
                "en": {"blocks": {"intro": {"heading": section["heading"], "body": section["body"]}}},
                "ru": {"blocks": {"intro": {"heading": section["heading_ru"], "body": section["body_ru"]}}},
            },
            "review": {"status": "draft"},
        }
        records = {record_id: record}
        ledger.write_text(
            json.dumps(
                {
                    "records": {
                        record_id: {
                            "intro": {
                                "en_sha256": sha256(section["body"].encode()).hexdigest(),
                                "ru_sha256": sha256(section["body_ru"].encode()).hexdigest(),
                                "heading_links_en_sha256": sha256(
                                    b'["Introduction",[["https://example.org/a","Resource"]]]'
                                ).hexdigest(),
                                "heading_links_ru_sha256": sha256(
                                    '["Введение",[["https://example.org/a","Материал"]]]'.encode()
                                ).hexdigest(),
                            }
                        }
                    }
                }
            )
        )
        expected = {
            "/sections/0/heading_ru": "Введение",
            "/locales/ru/blocks/intro/heading": "Введение",
            "/sections/0/body_ru": "Проверенный текст",
            "/locales/ru/blocks/intro/body": "Проверенный текст",
            "/sections/0/links/0/text_ru": "Материал",
        }

        self.assertEqual(
            {path: value for _, path, value in common.manual_page_edits(records, settings)}, expected
        )
        link["url"] = "https://example.org/b"
        self.assertEqual(
            {path for _, path, _ in common.manual_page_edits(records, settings)},
            {"/sections/0/body_ru", "/locales/ru/blocks/intro/body"},
        )
        section["body"] = "New source text"
        self.assertEqual(list(common.manual_page_edits(records, settings)), [])

    def test_previous_edits_survive_the_legacy_reports_move(self):
        data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        eval_dir = data / "eval"
        legacy = eval_dir / "translation_legacy"
        legacy.mkdir(parents=True)
        resolutions = eval_dir / "translation_resolutions.json"
        numeric = eval_dir / "numeric_patches.json"
        resolutions.write_text(
            json.dumps({"results": {"original-pair": {"valid": True, "corrected_ru": "Текст"}}})
        )
        numeric.write_text(json.dumps([{"valid": True, "old": "100", "new": "10"}]))

        expected = (set(), {"original-pair"}, {"100"})
        settings = AuditSettings(data)
        self.assertEqual(apply.previous_edits(settings), expected)
        resolutions.rename(legacy / resolutions.name)
        numeric.rename(legacy / numeric.name)
        self.assertEqual(apply.previous_edits(settings), expected)

    def test_requires_verification_and_preserves_earlier_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            settings = AuditSettings(data)
            settings.output.mkdir(parents=True)
            settings.terms.mkdir(parents=True)
            journal = settings.journal("applied.json")
            review = settings.journal("review.jsonl")
            verify = settings.journal("verify.jsonl")
            editorial = settings.journal("editorial_sync.json")
            title = "/locales/ru/title"
            journal.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "applied": [
                                    {
                                        "record_id": "term:2",
                                        "path": title,
                                        "old": "Старая версия",
                                        "new": "Исправлено",
                                    },
                                ]
                            }
                        ]
                    }
                )
            )
            editorial.write_text(json.dumps({"changes": [{"new": "Редактура"}]}))
            inputs = [
                ("Оригинал 1", "Черновик", "Без проверки"),
                ("Оригинал 2", "Исправлено", "Старая версия"),
                ("Оригинал 3", "Редактура", "Замена"),
                ("Оригинал 4", "Старый вариант", "Подтверждено"),
            ]
            records = {}
            units = {}
            reviews = []
            verifications = []
            for number, (source, current, proposal) in enumerate(inputs, 1):
                record_id = f"term:{number}"
                unit = str(number)
                records[record_id] = {
                    "id": record_id,
                    "source": {"term_number": number},
                    "locales": {"en": {"title": source}, "ru": {"title": current}},
                    "sections": [],
                    "review": {"status": "draft"},
                }
                units[unit] = {
                    "en": source,
                    "ru": current,
                    "context_record": record_id,
                    "occurrences": [(record_id, title)],
                }
                reviews.append(
                    {
                        "unit": unit,
                        "verdict": "fix",
                        "corrected_ru": proposal,
                        "model": "reviewer",
                        "issues": [],
                        "prompt_version": REVIEW_PROMPT_VERSION,
                    }
                )
                if number != 1:
                    verifications.append(
                        {
                            "unit": unit,
                            "decision": "accept",
                            "model": "verifier",
                            "proposal_sha256": verification_item(reviews[-1], units, records)[
                                "proposal_sha256"
                            ],
                            "prompt_version": VERIFY_PROMPT_VERSION,
                        }
                    )
            for number, record in enumerate(records.values(), 1):
                (settings.terms / f"{number}.json").write_text(json.dumps(record))
            for path, rows in ((review, reviews), (verify, verifications)):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = apply.run_apply(units, records, settings)
            repeated = apply.run_apply(units, records, settings)
            self.assertEqual([row["record_id"] for row in result["applied"]], ["term:4"])
            self.assertEqual(
                [row["reason"] for row in result["disputed"]],
                ["verifier_missing", "reverts_earlier_fix", "manual_editorial_edit"],
            )
            self.assertEqual(repeated["applied"], [])
            self.assertEqual(json.loads((settings.terms / "4.json").read_text())["review"]["status"], "draft")


class CanonicalRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = AuditSettings(self.data)
        self.settings.output.mkdir(parents=True)
        self.settings.terms.mkdir(parents=True)
        self.path = self.settings.terms / "1.json"
        self.history = self.settings.journal("applied.json")
        self.editorial = self.settings.journal("editorial_sync.json")
        self.review = self.settings.journal("review.jsonl")
        self.verify = self.settings.journal("verify.jsonl")
        self.record = {
            "id": "term:1",
            "source": {"term_number": 1},
            "locales": {
                "en": {"title": "Star"},
                "ru": {"title": "Стар", "blocks": {"definition": {"body": "Черновик"}}},
            },
            "sections": [
                {"id": "definition", "type": "definition", "body": "A star", "body_ru": "Редактура"},
            ],
            "review": {"status": "draft"},
        }
        self.records = {"term:1": self.record}
        self.units = {
            "unit": {
                "en": "Star",
                "ru": "Стар",
                "context_record": "term:1",
                "kinds": ["title"],
                "occurrences": [("term:1", "/locales/ru/title")],
            }
        }
        self.path.write_text(json.dumps(self.record))

    def proposal(self, text):
        review = {
            "unit": "unit",
            "verdict": "fix",
            "issues": [],
            "corrected_ru": text,
            "model": "reviewer",
            "prompt_version": REVIEW_PROMPT_VERSION,
        }
        self.review.write_text(json.dumps(review) + "\n")
        return verification_item(review, self.units, self.records)["proposal_sha256"]

    def approve(self, proposal_id, model="verifier"):
        self.verify.write_text(
            json.dumps(
                {
                    "unit": "unit",
                    "proposal_sha256": proposal_id,
                    "decision": "accept",
                    "model": model,
                    "prompt_version": VERIFY_PROMPT_VERSION,
                }
            )
            + "\n"
        )

    def fail_before_ledger(self, ledger):
        original = transactions._write_json

        def write(path, value, indent=2, **options):
            if path == ledger.resolve():
                raise OSError("simulated write failure")
            original(path, value, indent, **options)

        return patch.object(transactions, "_write_json", side_effect=write)

    def test_stale_and_unbound_acceptance_are_not_applied(self):
        first = self.proposal("Звезда")
        self.approve(first)
        new = self.proposal("Светило")
        self.assertNotEqual(first, new)
        self.assertEqual(apply.run_apply(self.units, self.records, self.settings)["applied"], [])
        self.approve(None)
        self.assertEqual(apply.run_apply(self.units, self.records, self.settings)["applied"], [])
        self.approve(new, model="reviewer")
        self.assertEqual(apply.run_apply(self.units, self.records, self.settings)["applied"], [])
        self.approve(new)
        self.assertEqual(len(apply.run_apply(self.units, self.records, self.settings)["applied"]), 1)

    def test_removed_media_becomes_a_dispute(self):
        self.units["unit"]["occurrences"] = [("term:1", "/media/0/caption_ru")]
        self.record["media"] = []
        self.path.write_text(json.dumps(self.record))
        self.approve(self.proposal("Звезда"))
        result = apply.run_apply(self.units, self.records, self.settings)
        self.assertFalse(result["applied"])
        self.assertEqual(result["disputed"][0]["reason"], "source_changed_since_review")

    def test_report_counts_only_current_independent_decisions(self):
        self.units["unit"]["id"] = "unit"
        old = self.proposal("Светило")
        self.approve(old)
        previous = self.verify.read_text()
        self.approve(self.proposal("Звезда"), model="current verifier")
        self.verify.write_text(previous + self.verify.read_text())
        result = report.run_report(self.records, {"units": self.units}, self.settings)
        self.assertEqual(result["totals"]["verified_proposals"], 1)
        self.assertEqual(result["totals"]["historical_verifications"], 1)
        self.assertEqual(result["models_used"]["verified_proposals_by_model"], {"current verifier": 1})

    def test_append_recovers_torn_and_unterminated_rows(self):
        first = {"unit": "first"}
        self.review.write_bytes(b'{"unit":"first"}\n{"unit":"\xd0')
        common.append_jsonl(self.review, [{"unit": "second"}])
        self.assertEqual(common.read_jsonl(self.review), [first, {"unit": "second"}])
        self.review.write_bytes(b'{"unit":"first"}')
        common.append_jsonl(self.review, [{"unit": "second"}])
        self.assertEqual(common.read_jsonl(self.review), [first, {"unit": "second"}])

    def test_import_only_accepts_a_full_current_package(self):
        first = self.proposal("Звезда")
        (request,) = packages.export_verify(
            self.units,
            self.records,
            self.data / "requests",
            3,
            settings=self.settings,
        )
        response = self.data / "response.json"
        response.write_text(
            json.dumps(
                {
                    "results": [{"id": "unit", "proposal_sha256": first, "decision": "accept"}],
                }
            )
        )
        self.proposal("Светило")
        with self.assertRaisesRegex(ValueError, "stale"):
            packages.import_verify(
                self.units,
                self.records,
                [response],
                "verifier",
                requests=[request],
                settings=self.settings,
            )
        self.assertFalse(self.verify.exists())
        self.proposal("Звезда")
        self.assertEqual(
            packages.import_verify(
                self.units,
                self.records,
                [response],
                "verifier",
                requests=[request],
                settings=self.settings,
            ),
            1,
        )
        self.assertEqual(len(apply.run_apply(self.units, self.records, self.settings)["applied"]), 1)

    def test_apply_recovers_history_once(self):
        self.approve(self.proposal("Звезда"))
        with self.fail_before_ledger(self.history), self.assertRaises(OSError):
            apply.run_apply(self.units, self.records, self.settings)
        self.assertEqual(json.loads(self.path.read_text())["locales"]["ru"]["title"], "Звезда")
        self.assertFalse(self.history.exists())
        pending = json.loads((self.data / transactions.INTENT_FILE).read_text())
        self.assertEqual(apply.run_apply(self.units, self.records, self.settings)["applied"], [])
        runs = json.loads(self.history.read_text())["runs"]
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["operation_id"], pending["id"])
        self.assertEqual(len(runs[0]["applied"]), 1)

    def test_editorial_sync_recovers_and_keeps_manual_text(self):
        with self.fail_before_ledger(self.editorial), self.assertRaises(OSError):
            apply.sync_editorial(self.records, self.settings)
        self.assertEqual(apply.sync_editorial(self.records, self.settings), [])
        changes = json.loads(self.editorial.read_text())["changes"]
        self.assertEqual([change["new"] for change in changes], ["Редактура"])
        self.assertEqual(
            json.loads(self.path.read_text())["locales"]["ru"]["blocks"]["definition"]["body"],
            "Редактура",
        )

    def test_conflict_retains_manual_edit_and_both_intended_versions(self):
        with self.fail_before_ledger(self.editorial), self.assertRaises(OSError):
            apply.sync_editorial(self.records, self.settings)
        record = json.loads(self.path.read_text())
        record["locales"]["ru"]["blocks"]["definition"]["body"] = "Новая ручная правка"
        self.path.write_text(json.dumps(record))
        with self.assertRaisesRegex(transactions.CommitConflict, r"term:1"):
            apply.sync_editorial(self.records, self.settings)
        (archived,) = (self.data / CONFLICTS).glob("*.json")
        pending = json.loads(archived.read_text())
        self.assertEqual(json.loads(self.path.read_text()), record)
        self.assertEqual(pending["entries"][0]["record_id"], "term:1")
        self.assertFalse(self.editorial.exists())

    def test_parked_conflict_allows_unrelated_writes_but_blocks_publication(self):
        from app.corpus.workspace import corpus_snapshot

        with self.fail_before_ledger(self.editorial), self.assertRaises(OSError):
            apply.sync_editorial(self.records, self.settings)
        edited = json.loads(self.path.read_text())
        edited["review"]["notes"] = "Editor"
        self.path.write_text(json.dumps(edited))
        other = self.data / "unrelated.json"
        with transactions.canonical_commit(self.data) as transaction:
            transaction.write([transactions.Replacement(other, "unrelated", None, {"created": True})])
        self.assertTrue(other.is_file())
        self.assertEqual(json.loads(self.path.read_text()), edited)
        with self.assertRaisesRegex(ValueError, "Unfinished canonical writes"), corpus_snapshot(self.data):
            self.fail("partial revision became visible to publication")
        with self.assertRaises(transactions.CommitConflict):
            transactions.recover_corpus(self.data)
        (archived,) = (self.data / CONFLICTS).glob("*.json")
        pending = json.loads(archived.read_text())
        self.path.write_text(json.dumps(pending["entries"][0]["new"]))
        transactions.recover_corpus(self.data)
        with corpus_snapshot(self.data):
            self.assertTrue(self.editorial.exists())

    def test_atomic_editor_save_after_check_is_kept_on_disk(self):
        self.approve(self.proposal("Звезда"))
        editor_version = json.loads(self.path.read_text())
        editor_version["locales"]["ru"]["title"] = "Ручной перевод"
        temporary = self.path.with_suffix(".editing")
        temporary.write_text(json.dumps(editor_version))
        exchange = transactions._exchange_paths

        def race(staged, actual):
            if temporary.exists():
                temporary.replace(actual)
            exchange(staged, actual)

        with (
            patch.object(transactions, "_exchange_paths", side_effect=race),
            self.assertRaisesRegex(transactions.CommitConflict, "changed during replacement"),
        ):
            apply.run_apply(self.units, self.records, self.settings)
        self.assertEqual(json.loads(self.path.read_text()), editor_version)
        self.assertTrue((self.data / transactions.INTENT_FILE).exists())
        self.assertFalse(self.history.exists())

    def test_recovery_keeps_a_displaced_editor_save_after_interrupted_exchange(self):
        self.approve(self.proposal("Звезда"))
        editor_version = json.loads(self.path.read_text())
        editor_version["locales"]["ru"]["title"] = "Ручной перевод"
        exchange = transactions._exchange_paths

        def interrupt_after_exchange(staged, actual):
            other = actual.with_suffix(".editing")
            other.write_text(json.dumps(editor_version))
            other.replace(actual)
            exchange(staged, actual)
            raise OSError("interrupted exchange")

        with (
            patch.object(transactions, "_exchange_paths", side_effect=interrupt_after_exchange),
            self.assertRaisesRegex(OSError, "interrupted exchange"),
        ):
            apply.run_apply(self.units, self.records, self.settings)
        with self.assertRaisesRegex(transactions.CommitConflict, "changed during replacement"):
            apply.run_apply(self.units, self.records, self.settings)
        self.assertEqual(json.loads(self.path.read_text()), editor_version)
        self.assertFalse(self.history.exists())
