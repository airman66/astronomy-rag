"""A localization registration records its journal before switching canonical links."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from app.corpus.workspace import CONFLICTS
from app.pipeline import transactions
from scripts.media import edits


class LocalizationRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory())) / "data"
        self.terms = self.data / "processed" / "terms"
        self.original = self.data / "media" / "original"
        self.russian = self.data / "media" / "ru"
        for directory in (self.terms, self.original, self.russian):
            directory.mkdir(parents=True)
        self.journal = self.data / "image_edits.json"
        self.record_one = self.terms / "1.json"
        self.record_two = self.terms / "2.json"
        (self.original / "diagram_ABC.png").write_bytes(b"source image")
        (self.russian / "diagram_ABC.png").write_bytes(b"localized image")
        shared = {
            "id": "diagram:ABC",
            "source_url": "https://example.test/diagram_ABC.png",
            "original_path": "data/media/original/diagram_ABC.png",
            "ru_path": None,
            "ru_sha256": None,
        }
        for path, number in ((self.record_one, 1), (self.record_two, 2)):
            path.write_text(
                json.dumps(
                    {
                        "id": f"term:{number}",
                        "source": {"term_number": number},
                        "media": [dict(shared)],
                        "review": {"status": "reviewed", "reviewer": "editor"},
                    }
                )
            )
        self.enterContext(
            patch.multiple(
                edits,
                DATA=self.data,
                JOURNAL=self.journal,
                labels=lambda _path, _language: ["label"],
            )
        )

    def register(self) -> dict:
        return edits.register()

    def fail_before_links(self):
        original = transactions._write_json

        def write(path, value, indent=2, **options):
            if path not in (self.journal.resolve(), self.data.resolve() / transactions.INTENT_FILE):
                raise OSError("simulated interruption")
            original(path, value, indent, **options)

        return patch.object(transactions, "_write_json", side_effect=write)

    def test_journal_is_written_before_links(self):
        with self.fail_before_links(), self.assertRaises(OSError):
            self.register()
        entries = json.loads(self.journal.read_text())["items"]
        self.assertEqual([item["media_id"] for item in entries], ["diagram:ABC"])
        self.assertEqual(entries[0]["record_ids"], ["term:1", "term:2"])
        self.assertIsNone(json.loads(self.record_one.read_text())["media"][0]["ru_path"])
        pending = json.loads((self.data / transactions.INTENT_FILE).read_text())
        self.assertEqual(
            [entry["record_id"] for entry in pending["entries"]], ["localization journal", "term:1", "term:2"]
        )

    def test_retry_completes_once_and_keeps_journal(self):
        with self.fail_before_links(), self.assertRaises(OSError):
            self.register()
        first = json.loads(self.journal.read_text())
        self.assertEqual(
            [item["media_id"] for item in json.loads(self.journal.read_text())["items"]], ["diagram:ABC"]
        )
        operation = pending_operation(self.data)
        self.assertEqual(self.register()["journal"], 1)
        for path in (self.record_one, self.record_two):
            media = json.loads(path.read_text())["media"][0]
            self.assertEqual(media["ru_path"], "data/media/ru/diagram_ABC.png")
            self.assertEqual(media["ru_sha256"], entries_digest(self.data))
        second = json.loads(self.journal.read_text())
        self.assertEqual(len(second["items"]), 1)
        self.assertEqual(second["items"][0]["media_id"], first["items"][0]["media_id"])
        self.assertEqual(second["items"][0]["operation_id"], operation)
        self.assertEqual(second["items"][0]["edited_at"], first["items"][0]["edited_at"])
        self.assertFalse((self.data / transactions.INTENT_FILE).exists())
        self.assertEqual(self.register()["linked"], 0)

    def test_retry_after_links_keeps_one_history_entry(self):
        self.assertEqual(self.register()["linked"], 2)
        journal = json.loads(self.journal.read_text())
        operation = journal["items"][0]["operation_id"]
        self.assertEqual(self.register()["linked"], 0)
        self.assertEqual(json.loads(self.journal.read_text())["items"][0]["operation_id"], operation)

    def test_reregister_preserves_reviewed_labels_of_unchanged_files(self):
        self.register()
        journal = json.loads(self.journal.read_text())
        item = journal["items"][0]
        item["source_labels"] = ["Reviewed source label"]
        item["ru_labels"] = ["Вычитанная подпись"]
        self.journal.write_text(json.dumps(journal))
        before = self.journal.read_bytes()

        with patch.object(edits, "labels", side_effect=AssertionError("unchanged image must not use OCR")):
            self.assertEqual(self.register()["linked"], 0)
        self.assertEqual(self.journal.read_bytes(), before)

        (self.russian / "diagram_ABC.png").write_bytes(b"new localized image")
        with patch.object(edits, "labels", return_value=["Новая подпись"]) as scan:
            self.assertEqual(self.register()["linked"], 2)
        scan.assert_called_once_with(self.russian / "diagram_ABC.png", "rus+eng")
        updated = json.loads(self.journal.read_text())["items"][0]
        self.assertEqual(updated["source_labels"], ["Reviewed source label"])
        self.assertEqual(updated["ru_labels"], ["Новая подпись"])

    def test_external_edit_stops_without_overwriting(self):
        with self.fail_before_links(), self.assertRaises(OSError):
            self.register()
        record = json.loads(self.record_one.read_text())
        record["media"][0]["review"] = {"status": "reviewed", "reviewer": "second editor"}
        self.record_one.write_text(json.dumps(record))
        with self.assertRaisesRegex(transactions.CommitConflict, "term:1"):
            self.register()
        self.assertEqual(json.loads(self.record_one.read_text()), record)
        self.assertFalse((self.data / transactions.INTENT_FILE).exists())
        self.assertEqual(len(list((self.data / CONFLICTS).glob("*.json"))), 1)

    def test_editor_save_between_replacements_keeps_the_intent(self):
        edited = json.loads(self.record_two.read_text())
        edited["review"]["notes"] = "Added by the editor"
        original = transactions._write_json

        def write(path, value, indent=2, **options):
            original(path, value, indent, **options)
            if path == self.record_one.resolve():
                self.record_two.write_text(json.dumps(edited))

        with patch.object(transactions, "_write_json", side_effect=write):
            with self.assertRaisesRegex(transactions.CommitConflict, "term:2"):
                self.register()

        self.assertIsNotNone(json.loads(self.record_one.read_text())["media"][0]["ru_path"])
        self.assertEqual(json.loads(self.record_two.read_text()), edited)
        operation = pending_operation(self.data)
        with self.assertRaisesRegex(transactions.CommitConflict, f"{operation}: term:2"):
            self.register()
        self.assertEqual(json.loads(self.record_two.read_text()), edited)

    def test_missing_original_is_reported(self):
        (self.original / "diagram_ABC.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "diagram_ABC"):
            self.register()
        self.assertFalse(self.journal.exists())

    def test_registration_uses_canonical_version_after_original_refresh(self):
        self.register()
        previous = json.loads(self.journal.read_text())["items"][0]
        newer = self.original / "diagram_ABC.version.png"
        newer.write_bytes(b"new source")
        for path in (self.record_one, self.record_two):
            record = json.loads(path.read_text())
            record["media"][0].update(
                original_path="media/original/diagram_ABC.version.png",
                sha256=sha256(b"new source").hexdigest(),
                ru_path=None,
                ru_sha256=None,
            )
            path.write_text(json.dumps(record))

        self.assertEqual(self.register()["linked"], 0)
        self.assertEqual(json.loads(self.journal.read_text())["items"][0], previous)
        (self.russian / "diagram_ABC.png").write_bytes(b"new localization")
        self.assertEqual(self.register()["linked"], 2)
        item = json.loads(self.journal.read_text())["items"][0]
        self.assertEqual(item["original_path"], "data/media/original/diagram_ABC.version.png")
        self.assertEqual(item["original_sha256"], sha256(b"new source").hexdigest())


def pending_operation(root: Path) -> str:
    return json.loads((root / transactions.INTENT_FILE).read_text())["id"]


def entries_digest(root: Path) -> str:
    from app.infra.files import checksum

    return checksum(root / "media" / "ru" / "diagram_ABC.png")
