"""Regression tests for source identity, atomic publication and shared media."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from app.catalog.corpus import corpus_digest
from app.pipeline import importer, reviews
from app.pipeline.records import TermSources
from app.pipeline.snapshots import digest, save_snapshot
from app.pipeline.transactions import CommitConflict
from tests.pipeline.fixtures import ImporterCase

PAGE = (
    b'<div class="main"><section><h2 class="module-title">Glossary term: Star</h2>'
    b"<p>Description: A star.</p></section></div>"
)


class GlossaryPublicationTests(ImporterCase):
    def setUp(self):
        super().setUp()
        self.term = self.root / "processed/terms/1.json"
        self.article = self.root / "processed/articles/example.json"
        self.original = self.root / "media/original/media_shared.png"
        self.localized = self.root / "media/ru/media_shared.png"
        for path in (self.term, self.article, self.original, self.localized):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.original.write_bytes(b"old original")
        self.localized.write_bytes(b"localized")
        self.old_asset = {
            "id": "media:shared",
            "kind": "media",
            "file_type": "img",
            "source_url": "https://example.test/old.png",
            "original_path": "media/original/media_shared.png",
            "sha256": digest(b"old original"),
            "ru_path": "media/ru/media_shared.png",
            "ru_sha256": digest(b"localized"),
            "review": {"status": "reviewed"},
        }

    def write_record(self, path, identifier, media):
        title = {"en": {"title": "Original", "blocks": {}}, "ru": {"title": "Перевод", "blocks": {}}}
        source = {"term_number": 1} if identifier == "term:1" else {}
        path.write_text(
            json.dumps(
                {
                    "id": identifier,
                    "source": source,
                    "metadata": {},
                    "sections": [],
                    "locales": title,
                    "media": [media],
                    "review": {"status": "reviewed"},
                }
            )
        )

    def asset(self, path):
        return json.loads(path.read_text())["media"][0]

    def source(self, url):
        raw = {
            "id": "media:shared",
            "kind": "media",
            "file_type": "img",
            "source_url": url,
            "ru_path": None,
            "review": {"status": "draft", "reviewer": None},
        }
        term = {"term_name": "Original", "alternate_terms": [], "categories": []}
        return TermSources(term, "https://example.test/term", [], [raw], [], "raw-digest")

    def test_batch_keeps_canonical_records_if_a_new_original_cannot_be_fetched(self):
        self.write_record(self.term, "term:1", self.old_asset)
        self.write_record(self.article, "article:example", self.old_asset)
        before = corpus_digest(self.root)
        with (
            patch.object(sys, "argv", ["importer", "--refresh", "--ids", "1"]),
            patch.object(
                importer, "load_term_sources", return_value=self.source("https://example.test/new.png")
            ),
            patch.object(importer, "fetch", side_effect=OSError("download interrupted")),
            self.assertRaises(SystemExit) as exc,
        ):
            importer.main()
        self.assertEqual(exc.exception.code, 1)
        self.assertEqual(corpus_digest(self.root), before)

    def test_batch_publishes_the_same_original_for_term_and_article(self):
        self.write_record(self.term, "term:1", self.old_asset)
        self.write_record(self.article, "article:example", self.old_asset)
        with (
            patch.object(sys, "argv", ["importer", "--refresh", "--ids", "1"]),
            patch.object(
                importer, "load_term_sources", return_value=self.source("https://example.test/new.png")
            ),
            patch.object(importer, "fetch", return_value=b"new original"),
        ):
            importer.main()
        for path in (self.term, self.article):
            item = self.asset(path)
            self.assertEqual(item["sha256"], digest(b"new original"))
            self.assertIsNone(item["ru_path"])
            self.assertEqual((self.root / item["original_path"]).read_bytes(), b"new original")
        self.assertEqual(self.original.read_bytes(), b"old original")
        self.assertEqual(self.localized.read_bytes(), b"localized")

    def test_new_term_inherits_existing_localization(self):
        self.write_record(self.article, "article:example", self.old_asset)
        with patch.object(
            importer, "load_term_sources", return_value=self.source(self.old_asset["source_url"])
        ):
            self.assertEqual(importer.import_term(1), (1, "imported"))
        self.assertEqual(self.asset(self.term)["ru_sha256"], self.old_asset["ru_sha256"])
        self.assertEqual(self.asset(self.term)["ru_path"], self.old_asset["ru_path"])

    def test_partial_run_does_not_discover_or_require_the_full_catalogue(self):
        with (
            patch.object(sys, "argv", ["importer", "--max-id", "1"]),
            patch.object(importer, "discover_max_id", side_effect=AssertionError("partial import")),
            patch.object(
                importer, "load_term_sources", return_value=self.source(self.old_asset["source_url"])
            ) as load,
        ):
            importer.main()
        load.assert_called_once_with(1, refresh=False)
        self.assertTrue(self.term.exists())

    def test_identical_refresh_keeps_the_corpus_digest(self):
        with patch.object(
            importer, "load_term_sources", side_effect=lambda *a, **k: self.source("https://example.test/a")
        ):
            importer.import_term(1, refresh=True)
            before = corpus_digest(self.root)
            with patch("app.pipeline.records.now", return_value="2099-01-01T00:00:00+00:00"):
                importer.import_term(1, refresh=True)
        self.assertEqual(corpus_digest(self.root), before)

    def test_competing_imports_of_one_term_are_ordered_before_fetch(self):
        first_entered, second_attempted, second_entered, release = (Event() for _ in range(4))

        def load(_number, **_options):
            if not first_entered.is_set():
                first_entered.set()
                if not release.wait(5):
                    raise AssertionError("timed out waiting for second import")
                return self.source("https://example.test/first.png")
            second_entered.set()
            return self.source("https://example.test/second.png")

        def second():
            second_attempted.set()
            return importer.import_term(1)

        with patch.object(importer, "load_term_sources", side_effect=load), ThreadPoolExecutor(2) as pool:
            first = pool.submit(importer.import_term, 1)
            try:
                self.assertTrue(first_entered.wait(5))
                other = pool.submit(second)
                self.assertTrue(second_attempted.wait(5))
                self.assertFalse(second_entered.wait(0.1))
            finally:
                release.set()
            self.assertEqual(first.result(), (1, "imported"))
            self.assertEqual(other.result(), (1, "imported"))
        self.assertEqual(self.asset(self.term)["source_url"], "https://example.test/second.png")

    def test_oae_import_detects_an_external_save_during_normalization(self):
        self.write_record(self.article, "article:example", self.old_asset)
        previous = json.loads(self.article.read_text())
        previous["locales"]["ru"]["title"] = "Свежая правка"
        normalize = reviews.record

        def concurrent_edit(*args, **kwargs):
            result = normalize(*args, **kwargs)
            staged = self.article.with_suffix(".editing")
            staged.write_text(json.dumps(previous))
            staged.replace(self.article)
            return result

        with patch.object(reviews, "record", side_effect=concurrent_edit), self.assertRaises(CommitConflict):
            reviews.write_record(self.article.parent, "example", "Original", {"sha256": "new"}, {}, [], [])
        self.assertEqual(json.loads(self.article.read_text()), previous)


class SourceIdentityTests(ImporterCase):
    def test_provenance_keeps_the_snapshot_used_to_decode_the_term(self):
        term = self.root / "raw/terms/1.json"
        save_snapshot(term, b'{"results":[{"term_number":1,"term_name":"A"}]}')

        def fetch(url, **_options):
            if "glossary/term" in url:
                save_snapshot(term, b'{"results":[{"term_number":1,"term_name":"B"}]}')
                return PAGE
            return b'{"results":[],"next":null}'

        with patch.object(importer, "fetch", side_effect=fetch):
            self.assertEqual(importer.import_term(1), (1, "imported"))
        record = json.loads((self.root / "processed/terms/1.json").read_text())
        self.assertEqual(record["locales"]["en"]["title"], "A")
        self.assertEqual(record["source"]["raw_snapshots"][0], term.as_posix())
        self.assertIn(b'"B"', importer.current_snapshot(term).read_bytes())

    def test_invalid_media_envelope_keeps_the_previous_raw_and_canonical_records(self):
        responses = [
            b'{"results":[{"term_number":1,"term_name":"Star"}]}',
            PAGE,
            b'{"results":[{"record_url":"https://example.test/resources/media/example/"}],"count":1}',
            b'{"results":[],"next":null}',
        ]
        with patch.object(importer, "fetch", side_effect=responses):
            self.assertEqual(importer.import_term(1, refresh=True), (1, "imported"))
        before = corpus_digest(self.root)
        responses[2] = b'{"detail":"upstream temporarily unavailable"}'
        with (
            patch.object(importer, "fetch", side_effect=responses),
            self.assertRaisesRegex(ValueError, "envelope"),
        ):
            importer.import_term(1, refresh=True)
        self.assertEqual(corpus_digest(self.root), before)
        media = self.root / "raw/multimedia/1.json"
        self.assertEqual(importer.current_snapshot(media), media)

    def test_definition_section_can_have_no_description(self):
        page = PAGE.replace(b"<p>Description: A star.</p>", b"")
        responses = [
            b'{"results":[{"term_number":1,"term_name":"Star"}]}',
            page,
            b'{"results":[]}',
            b'{"results":[]}',
        ]
        with patch.object(importer, "fetch", side_effect=responses):
            result = importer.load_term_sources(1, refresh=True)
        assert result is not None
        self.assertEqual(result.sections[0]["body"], "")

        responses[1] = b'<div class="main"></div>'
        with (
            patch.object(importer, "fetch", side_effect=responses),
            self.assertRaisesRegex(ValueError, "definition section"),
        ):
            importer.load_term_sources(1, refresh=True)
        self.assertEqual((self.root / "raw/pages/1.html").read_bytes(), page)

    def test_paginated_media_uses_every_snapshot(self):
        first = b'{"results":[{"record_url":"https://example.test/resources/media/a/"}],"count":2,"next":"page=2"}'

        def fetch(url, **_options):
            if "glossary-terms/" in url:
                return b'{"results":[{"term_number":1,"term_name":"Star"}]}'
            if "glossary/term/" in url:
                return PAGE
            if "/diagrams/" in url:
                return b'{"results":[]}'
            if "page=2" in url:
                return b'{"results":[{"record_url":"https://example.test/resources/media/b/"}],"count":2}'
            return first

        with patch.object(importer, "fetch", side_effect=fetch):
            self.assertEqual(importer.import_term(1, refresh=True), (1, "imported"))
        record = json.loads((self.root / "processed/terms/1.json").read_text())
        self.assertEqual([item["id"] for item in record["media"]], ["media:a", "media:b"])
        self.assertTrue(any("1.page-2.json" in path for path in record["source"]["raw_snapshots"]))
