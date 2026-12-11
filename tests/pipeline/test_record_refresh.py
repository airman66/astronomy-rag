import json
import shutil
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from app.pipeline import importer, transactions
from app.pipeline.records import TermSources, normalize_media
from scripts.translation_review.apply import sync_editorial
from scripts.translation_review.settings import AuditSettings
from tests.pipeline.fixtures import ImporterCase
from tests.support.catalog import make_term, write_term


class RecordRefreshTests(ImporterCase):
    def test_missing_or_invalid_source_id_is_rejected(self):
        for kind, item in (("media", {}), ("diagram", {}), ("diagram", {"diagram_slug": 1})):
            with self.subTest(kind=kind, item=item), self.assertRaisesRegex(ValueError, "stable identifier"):
                normalize_media(item, kind)

    def reimport_snapshot(self, number: int) -> tuple[dict, dict]:
        data = Path(__file__).resolve().parents[2] / "data"
        relative_files = (
            f"raw/terms/{number}.json",
            f"raw/pages/{number}.html",
            f"raw/multimedia/{number}.json",
            f"raw/diagrams/{number}.json",
            f"processed/terms/{number}.json",
        )
        for relative in relative_files:
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(data / relative, destination)
        path = self.root / relative_files[-1]
        previous = json.loads(path.read_bytes())
        with patch.object(importer, "fetch", side_effect=AssertionError("use the saved snapshots")):
            self.assertEqual(importer.import_term(number), (number, "imported"))
        return previous, json.loads(path.read_bytes())

    def test_reimport_keeps_numeric_term_metadata(self):
        previous, current = self.reimport_snapshot(115)
        for key in ("category_ids", "related_term_numbers"):
            with self.subTest(key=key):
                expected = previous["metadata"][key]
                self.assertTrue(expected)
                self.assertEqual(current["metadata"][key], expected)

    def test_reimport_keeps_media_and_diagram_term_numbers_and_credits(self):
        previous, current = self.reimport_snapshot(1)
        self.assertEqual(
            [item["kind"] for item in previous["media"]],
            ["media", "diagram"],
        )
        self.assertEqual(
            [(item["id"], item["term_numbers"], item["credit"]) for item in current["media"]],
            [(item["id"], item["term_numbers"], item["credit"]) for item in previous["media"]],
        )

    def test_reimport_recovers_editorial_write_before_merging(self):
        settings = AuditSettings(self.root)
        record = make_term(1, "Star", "Звезда", "A star.", "Черновик.")
        record["sections"][0]["body_ru"] = "Правка редактора."
        write_term(self.root, record)
        path = settings.terms / "1.json"
        source = TermSources(
            {"term_name": "Star"}, record["source"]["url"], deepcopy(record["sections"]), [], [], "fixture"
        )
        original_write = transactions._write_json

        def interrupt_record_write(destination, value, indent=2, **options):
            if destination == path.resolve():
                raise OSError("interrupted editorial write")
            original_write(destination, value, indent, **options)

        with (
            patch.object(transactions, "_write_json", side_effect=interrupt_record_write),
            self.assertRaisesRegex(OSError, "interrupted editorial write"),
        ):
            sync_editorial({record["id"]: record}, settings)

        with patch.object(importer, "load_term_sources", return_value=source):
            self.assertEqual(importer.import_term(1), (1, "imported"))
        updated = json.loads(path.read_text())
        self.assertEqual(updated["locales"]["ru"]["blocks"]["definition"]["body"], "Правка редактора.")
        journal = json.loads(settings.journal("editorial_sync.json").read_text())
        self.assertEqual(len(journal["changes"]), 1)
        self.assertFalse((self.root / transactions.INTENT_FILE).exists())

    def test_removed_section_and_media_reset_review_without_losing_translation(self):
        raw_term = self.root / "raw/terms/1.json"
        raw_page = self.root / "raw/pages/1.html"
        raw_media = self.root / "raw/multimedia/1.json"
        raw_diagrams = self.root / "raw/diagrams/1.json"
        for path in (raw_term, raw_page, raw_media, raw_diagrams):
            path.parent.mkdir(parents=True, exist_ok=True)
        raw_term.write_text(
            json.dumps(
                {"results": [{"term_number": 1, "term_name": "Star", "categories": [], "linked_terms": []}]}
            )
        )
        raw_page.write_text(
            '<div class="main"><section><h2 class="module-title">Glossary term</h2><p>Description: A star.</p></section></div>'
        )
        raw_media.write_text('{"results": []}')
        raw_diagrams.write_text('{"results": []}')
        processed = self.root / "processed/terms/1.json"
        prior = make_term(1, "Star", "Звезда", "A star.", "Звезда.", categories=())
        prior["source"]["fetched_at"] = "2026-11-14T00:00:00Z"
        prior["review"] = {"status": "reviewed", "reviewer": "editor"}
        prior["sections"][0]["heading"] = "Glossary term"
        prior["sections"].append(
            {
                "id": "details",
                "type": "source_block",
                "heading": "Details",
                "heading_ru": "Подробности",
                "body": "Old text",
                "body_ru": "Старый текст",
                "media_ids": [],
                "links": [],
            }
        )
        prior["locales"]["en"]["blocks"]["definition"]["heading"] = "Glossary term"
        prior["locales"]["ru"]["blocks"]["definition"]["heading"] = "Термин"
        prior["locales"]["en"]["blocks"]["details"] = {"heading": "Details", "body": "Old text"}
        prior["locales"]["ru"]["blocks"]["details"] = {"heading": "Подробности", "body": "Старый текст"}
        prior["media"].append(
            {
                "id": "media:old",
                "title_en": "Old image",
                "title_ru": "Старое изображение",
                "caption_en": "Old caption",
                "caption_ru": "Старая подпись",
            }
        )
        write_term(self.root, prior)
        importer.import_term(1)
        result = json.loads(processed.read_text())
        self.assertEqual(result["review"]["status"], "draft")
        self.assertEqual(result["source"]["fetched_at"], "2026-11-14T00:00:00Z")
        self.assertEqual([section["id"] for section in result["sections"]], ["definition"])
        self.assertEqual(result["media"], [])
        stale = [entry["previous_ru"] for entry in result["stale_translations"]]
        self.assertIn("Старый текст", stale)
        self.assertIn("Старая подпись", stale)
