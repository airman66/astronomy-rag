import json
import os
import sqlite3
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, get_ident
from unittest.mock import patch

from app.catalog import storage
from app.catalog.corpus import stemmer_for
from scripts.catalog_release import prepare_catalog
from tests.support.catalog import make_term, use_catalog, write_term


class CatalogStemmingTests(unittest.TestCase):
    def test_snowball_engine_is_local_to_each_worker(self):
        started = Barrier(2)

        class WorkerStemmer:
            def __init__(self, _algorithm):
                self.owner = get_ident()

            def stemWord(self, word):
                if get_ident() != self.owner:
                    raise AssertionError("Snowball engine was shared across threads")
                return word

        def stem_in_worker(stem: Callable[[str], str], word: str) -> str:
            started.wait(timeout=5)
            return stem(word)

        stemmer_for.cache_clear()
        self.addCleanup(stemmer_for.cache_clear)
        with patch("snowballstemmer.stemmer", WorkerStemmer), ThreadPoolExecutor(max_workers=2) as pool:
            stem = stemmer_for("en")
            assert stem is not None
            results = [pool.submit(stem_in_worker, stem, word) for word in ("star", "nebula")]
            self.assertEqual([result.result() for result in results], ["star", "nebula"])


class CatalogRebuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = use_catalog(self)
        self.term = make_term(1, "Star", "Звезда", "Hot.", "Горячая.")
        write_term(self.root, self.term)
        self.record = self.root / "processed/terms/1.json"

    def test_invalid_update_keeps_catalog_and_retries_after_interval(self):
        storage.ensure_database()
        self.record.write_text("{")
        storage._checked[str(storage.DB)] -= storage.RECHECK_SECONDS
        with (
            patch.object(storage, "rebuild_database", wraps=storage.rebuild_database) as rebuild,
            self.assertLogs(storage.log, "ERROR"),
        ):
            self.assertEqual(storage.get_term(1), self.term)
            self.assertEqual(storage.get_term(1), self.term)
            rebuild.assert_called_once()

        self.term["locales"]["ru"]["title"] = "Звезда (исправлено)"
        write_term(self.root, self.term)
        storage._checked[str(storage.DB)] -= storage.RECHECK_SECONDS
        self.assertEqual(storage.get_term(1), self.term)
        self.assertEqual(list(self.root.glob("*.building")), [])

    def test_invalid_initial_catalog_fails_without_leaving_temporary_database(self):
        self.record.write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            storage.ensure_database()
        self.assertFalse(storage.DB.exists())
        self.assertEqual(list(self.root.glob("*.building")), [])

    def test_prepare_fails_on_invalid_update_and_recovers_on_retry(self):
        prepare_catalog()
        original = storage.DB.read_bytes()
        self.record.write_text("{")

        with self.assertRaises(json.JSONDecodeError):
            prepare_catalog()
        self.assertEqual(storage.DB.read_bytes(), original)

        self.term["locales"]["ru"]["title"] = "Новая звезда"
        write_term(self.root, self.term)
        prepare_catalog()
        with patch.object(storage, "READ_ONLY", True):
            self.assertEqual(storage.get_term(1), self.term)

    def test_prepare_detects_replacement_with_same_size_and_mtime(self):
        prepare_catalog()
        original = self.record.stat()
        replacement = self.record.with_suffix(".tmp")
        replacement.write_bytes(self.record.read_bytes().replace(b"Hot.", b"New."))
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(self.record)
        self.assertEqual(self.record.stat().st_mtime_ns, original.st_mtime_ns)
        self.assertEqual(self.record.stat().st_size, original.st_size)

        prepare_catalog()
        term = storage.get_term(1)
        assert term is not None
        self.assertEqual(term["locales"]["en"].get("blocks", {}).get("definition", {}).get("body"), "New.")

    def test_empty_update_keeps_catalog(self):
        storage.ensure_database()
        self.record.unlink()

        with self.assertLogs(storage.log, "ERROR"):
            storage.ensure_database(force_check=True)

        self.assertEqual(storage.get_term(1), self.term)
        self.assertEqual(list(self.root.glob("*.building")), [])

    def test_empty_initial_catalog_fails_without_creating_database(self):
        self.record.unlink()

        with self.assertRaisesRegex(ValueError, "No canonical term records"):
            storage.ensure_database(force_check=True)

        self.assertFalse(storage.DB.exists())
        self.assertEqual(list(self.root.glob("*.building")), [])

    def test_existing_empty_database_is_not_accepted_at_startup(self):
        storage.ensure_database()
        with closing(sqlite3.connect(storage.DB)) as db, db:
            self.record.unlink()
            db.execute("DELETE FROM terms")
            db.execute("UPDATE meta SET value=? WHERE key='fingerprint'", (storage.fingerprint(),))

        with self.assertRaisesRegex(ValueError, "No canonical term records"):
            storage.ensure_database(force_check=True)

    def test_category_filter_is_exact_even_for_sql_wildcards(self):
        self.term["metadata"]["categories"] = ["Star%Class", "Solar_System"]
        write_term(self.root, self.term)
        storage.rebuild_database()

        def total(category: str) -> int:
            return storage.list_records("term", page=1, page_size=10, locale="en", category=category)[1]

        self.assertEqual(total("Star%Class"), 1)
        self.assertEqual(total("Solar_System"), 1)
        self.assertEqual(total("StarXClass"), 0)
        self.assertEqual(total("SolarXSystem"), 0)

    def test_title_and_alias_filters_treat_wildcards_as_text(self):
        self.term["locales"]["en"]["title"] = "A%Star"
        self.term["locales"]["en"]["aliases"] = ["Bright_Sky"]
        write_term(self.root, self.term)
        storage.rebuild_database()

        def total(query: str) -> int:
            return storage.list_records("term", page=1, page_size=10, locale="en", query=query)[1]

        self.assertEqual(total("A%Star"), 1)
        self.assertEqual(total("Bright_Sky"), 1)
        self.assertEqual(total("AXStar"), 0)
        self.assertEqual(total("BrightXSky"), 0)


class SnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = use_catalog(self)
        self.term = make_term(1, "Star", "Звезда", "Hot.", "Горячая.")
        write_term(self.root, self.term)
        storage.ensure_database()

    def build_replacement(self) -> Path:
        replacement_term = make_term(1, "Star", "Звезда новая", "Hot.", "Новая горячая.")
        write_term(self.root, replacement_term)
        replacement = self.root / "replacement.db"
        storage.build_database(self.root, replacement)
        return replacement

    def test_replacement_between_phases_keeps_one_generation(self):
        replacement = self.build_replacement()
        with storage.snapshot() as current:
            version = current.corpus
            before = current.record("term:1")
            initialization = current.article_titles()
            replacement.replace(storage.DB)
            self.assertEqual(current.corpus, version)
            self.assertEqual(current.record("term:1"), before)
            self.assertEqual(current.article_titles(), initialization)
        with storage.snapshot() as next_generation:
            self.assertNotEqual(next_generation.corpus, version)
            record = next_generation.record("term:1")
            assert record is not None
            self.assertEqual(
                record["locales"]["ru"].get("blocks", {}).get("definition", {}).get("body"), "Новая горячая."
            )

    def test_unusable_replacement_fails_cleanly_on_the_next_read(self):
        replacement = self.root / "broken.db"
        replacement.write_bytes(b"not a database")
        replacement.replace(storage.DB)
        with self.assertRaisesRegex(ValueError, "missing or incompatible"):
            storage.get_term(1)
