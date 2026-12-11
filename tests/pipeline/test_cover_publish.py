"""A cover switch is staged by digest and published only after validation."""

import hashlib
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.infra.files import checksum
from scripts.catalog_release import copy_media
from scripts.covers import importers
from scripts.covers import manifest as cover_manifest
from scripts.covers.manifest import Manifest


def webp_bytes(seed: int) -> bytes:
    """Return a distinct lossless WebP carrying a minimal 2x2 VP8L image."""
    bits = (1) | (1 << 14)
    body = b"\x2f" + bits.to_bytes(4, "little") + bytes([seed % 256]) * (16 + seed)
    chunk = b"VP8L" + len(body).to_bytes(4, "little") + body + bytes((len(body) % 2))
    return b"RIFF" + (len(chunk) + 4).to_bytes(4, "little") + b"WEBP" + chunk


class CoverPublishTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory())) / "data"
        self.files = self.data / "media" / "illustrations"
        self.files.mkdir(parents=True)
        self.reports = self.data / "illustrations" / "reports"
        self.manifest = self.data / "illustrations" / "manifest.json"
        self.reports.mkdir(parents=True)
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        self.enterContext(patch.multiple(importers, DATA=self.data, MANIFEST=self.manifest, FILES=self.files))
        self.terms = self.data / "processed/terms"
        self.terms.mkdir(parents=True)
        self.enterContext(
            patch.multiple(
                cover_manifest, DATA=self.data, MANIFEST=self.manifest, FILES=self.files, TERMS=self.terms
            )
        )

    def write_term(self, title: str) -> None:
        (self.terms / "7.json").write_text(
            json.dumps(
                {
                    "id": "term:7",
                    "source": {"term_number": 7},
                    "locales": {"en": {"title": title}, "ru": {"title": "Звезда"}},
                    "metadata": {},
                }
            )
        )

    def install(self, number: int, content: bytes) -> dict:
        path = self.files / f"{number}-{hashlib.sha256(content).hexdigest()}.webp"
        path.write_bytes(content)
        return {
            "term_number": number,
            "status": "generated",
            "path": path.relative_to(self.data).as_posix(),
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
            "width": 2,
            "height": 2,
            "alt_ru": "Обложка",
            "generated_at": f"2026-01-01T00:00:0{(content[26] % 5) + 1}+00:00",
        }

    def test_new_version_is_staged_before_the_manifest_switches(self):
        old = self.install(7, webp_bytes(1))
        manifest: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(manifest))
        staged = self.data / "staged.webp"
        staged.write_bytes(webp_bytes(2))

        with (
            patch.object(importers, "DATA", self.data),
            patch.object(importers, "FILES", self.files),
            patch.object(importers, "MANIFEST", self.manifest),
            patch.object(importers, "REPORTS", self.reports),
        ):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            self.assertFalse((self.files / prepared.path.name).exists())
            updated = json.loads(self.manifest.read_text())["items"][0]
            self.assertEqual(updated["path"], old["path"])
            importers.publish_manifest(manifest, items=[{**old, **importers.cover_metadata(prepared)}])

        written = json.loads(self.manifest.read_text())["items"][0]
        self.assertNotEqual(written["sha256"], old["sha256"])
        self.assertEqual(checksum(self.data / written["path"]), written["sha256"])
        self.assertEqual((self.data / old["path"]).read_bytes(), webp_bytes(1))
        self.assertFalse((self.files / "7.webp").exists())

    def test_interruption_keeps_old_cover_and_manifest_consistent(self):
        self.write_term("Star")
        old = self.install(7, webp_bytes(1))
        manifest: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(manifest))
        staged = self.data / "staged.webp"
        staged.write_bytes(webp_bytes(2))
        original_write = importers.write_json

        def fail_on_manifest(path, value, **options):
            if Path(path) == self.manifest:
                raise OSError("simulated interruption")
            original_write(path, value)

        with (
            patch.object(importers, "DATA", self.data),
            patch.object(importers, "FILES", self.files),
            patch.object(importers, "MANIFEST", self.manifest),
            patch.object(importers, "REPORTS", self.reports),
            patch.object(importers, "write_json", side_effect=fail_on_manifest),
        ):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            with self.assertRaises(OSError):
                importers.publish_manifest(manifest, items=[{**old, **importers.cover_metadata(prepared)}])

        self.assertEqual(json.loads(self.manifest.read_text())["items"], [old])
        self.assertEqual((self.data / old["path"]).read_bytes(), webp_bytes(1))
        self.assertEqual(cover_manifest.verify(complete=True), 0)
        retry = {**old, **importers.cover_metadata(prepared)}
        with (
            patch.object(importers, "DATA", self.data),
            patch.object(importers, "FILES", self.files),
            patch.object(importers, "MANIFEST", self.manifest),
            patch.object(importers, "REPORTS", self.reports),
        ):
            importers.publish_manifest(manifest, items=[retry])
        self.assertEqual(json.loads(self.manifest.read_text())["items"][0]["sha256"], retry["sha256"])
        self.assertEqual(cover_manifest.verify(complete=True), 0)

    def test_invalid_staged_version_never_reaches_the_manifest(self):
        old = self.install(7, webp_bytes(1))
        manifest: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(manifest))
        broken = {**old, "sha256": "0" * 64, "generated_at": "2026-01-02T00:00:00+00:00"}
        with patch.object(importers, "DATA", self.data), patch.object(importers, "REPORTS", self.reports):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                importers.publish_manifest(manifest, items=[broken])
        self.assertEqual(json.loads(self.manifest.read_text())["items"], [old])

    def test_two_cover_versions_remain_readable(self):
        first = self.install(7, webp_bytes(1))
        second = self.install(7, webp_bytes(2))
        self.assertNotEqual(first["path"], second["path"])
        self.assertEqual(checksum(self.data / first["path"]), first["sha256"])
        self.assertEqual(checksum(self.data / second["path"]), second["sha256"])

    def test_repeated_publication_preserves_history_and_passes_verification(self):
        first, second, third = (self.install(7, webp_bytes(seed)) for seed in (1, 2, 3))
        # Older manifests can have a single previous cover instead of a list.
        current: Manifest = {"schema_version": 1, "items": [{**second, "previous": first}]}
        self.manifest.write_text(json.dumps(current))
        self.write_term("Star")

        # CLI importers update entries in place before publication.
        current["items"][0].update(third)
        importers.publish_manifest(current, items=current["items"])
        self.assertEqual(current["items"][0]["previous"], [second, first])
        importers.publish_manifest(current, items=current["items"])
        rebuilt = cover_manifest.build_manifest()
        self.assertEqual(rebuilt["items"][0]["previous"], [second, first])
        self.assertEqual(cover_manifest.verify(complete=True), 0)

    def test_pending_cover_does_not_block_partial_import(self):
        pending = {"term_number": 7, "status": "pending", "path": None}
        other = {"term_number": 8, "status": "pending", "path": None}
        current: Manifest = {"schema_version": 1, "items": [pending, other]}
        self.manifest.write_text(json.dumps(current))
        selected = self.install(7, webp_bytes(1))
        importers.publish_manifest(current, items=[selected, other])
        self.assertEqual(json.loads(self.manifest.read_text())["items"], [selected, other])

    def test_repeated_import_cannot_replace_a_published_version(self):
        staged = self.data / "staged.webp"
        staged.write_bytes(webp_bytes(3))
        with patch.object(importers, "FILES", self.files):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            first = export_attempt(prepared.path, webp_bytes(4))
            repeated = importers.publish_cover(staged, self.files / "7.webp")
        self.assertEqual(repeated.sha256, prepared.sha256)
        self.assertEqual(prepared.path.read_bytes(), webp_bytes(3))
        self.assertFalse(first)

    def test_corrupted_version_is_rejected_on_retry(self):
        staged = self.data / "staged.webp"
        staged.write_bytes(webp_bytes(5))
        with patch.object(importers, "FILES", self.files):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            prepared.path.write_bytes(webp_bytes(6))
            with self.assertRaisesRegex(ValueError, "cover_version_mismatch"):
                importers.publish_cover(staged, self.files / "7.webp")

    def test_stale_manifest_does_not_roll_back_a_newer_entry(self):
        self.write_term("Star")
        candidate = importers.store_candidate(7, webp_bytes(1), 2, 2)
        old = {
            **importers.cover_metadata(candidate),
            "term_number": 7,
            "generated_at": "2026-01-01T00:00:01+00:00",
        }
        newer = self.install(7, webp_bytes(2))
        self.manifest.write_text(json.dumps({"schema_version": 1, "items": [newer]}))
        stale: Manifest = {"schema_version": 1, "items": [old]}
        importers.publish_manifest(stale, items=[old])
        self.assertEqual(json.loads(self.manifest.read_text())["items"], [newer])
        self.assertFalse((self.data / old["path"]).exists())
        self.assertEqual(cover_manifest.verify(complete=True), 0)

    def test_import_keeps_current_canonical_metadata(self):
        first = {**self.install(7, webp_bytes(1)), "title_en": "Old"}
        self.manifest.write_text(json.dumps({"schema_version": 1, "items": [first]}))
        self.write_term("New")
        cover_manifest.build_manifest()
        replacement = {**first, **self.install(7, webp_bytes(2))}
        old_snapshot: Manifest = {"schema_version": 1, "items": [replacement]}
        importers.publish_manifest(old_snapshot, items=old_snapshot["items"])
        self.assertEqual(old_snapshot["items"][0]["title_en"], "New")
        self.assertEqual(old_snapshot["items"][0]["sha256"], replacement["sha256"])

    def test_verification_retries_when_a_cover_is_published_during_the_scan(self):
        self.write_term("Star")
        previous = self.install(7, webp_bytes(1))
        current: Manifest = {"schema_version": 1, "items": [previous]}
        self.manifest.write_text(json.dumps(current))
        candidate = importers.store_candidate(7, webp_bytes(2), 2, 2)
        updated = {**previous, **importers.cover_metadata(candidate)}
        read_manifest = cover_manifest.load_manifest

        def finish_publication(**options):
            snapshot = read_manifest(**options)
            if candidate.path.exists():
                importers.publish_manifest(current, items=[updated])
            return snapshot

        with patch.object(cover_manifest, "load_manifest", side_effect=finish_publication):
            self.assertEqual(cover_manifest.verify(complete=True), 0)

    def test_next_publication_removes_interrupted_links_but_keeps_retryable_bytes(self):
        old = self.install(7, webp_bytes(1))
        current: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(current))
        failed = importers.store_candidate(7, webp_bytes(2), 2, 2)
        replacement = importers.store_candidate(7, webp_bytes(3), 2, 2)
        with patch.object(importers, "write_json", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                importers.publish_manifest(current, items=[{**old, **importers.cover_metadata(failed)}])
        target = self.files / failed.path.name
        self.assertTrue(target.samefile(failed.path))

        importers.publish_manifest(current, items=[{**old, **importers.cover_metadata(replacement)}])
        self.assertFalse(target.exists())
        self.assertEqual(checksum(failed.path), failed.sha256)
        self.assertEqual(current["items"][0]["previous"], [old])

    def test_verification_ignores_an_unpublished_link_removed_during_recovery(self):
        self.write_term("Star")
        old = self.install(7, webp_bytes(1))
        current: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(current))
        failed = importers.store_candidate(7, webp_bytes(2), 2, 2)
        with patch.object(importers, "write_json", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                importers.publish_manifest(current, items=[{**old, **importers.cover_metadata(failed)}])

        target = self.files / failed.path.name
        is_staged = cover_manifest.has_staged_link

        def finish_recovery(path, *, identity=None):
            if path == target:
                with cover_manifest.manifest_lock(self.manifest):
                    importers.recover_staging(current["items"])
            return is_staged(path, identity=identity)

        with patch.object(cover_manifest, "has_staged_link", side_effect=finish_recovery):
            self.assertEqual(cover_manifest.verify(complete=True), 0)
        self.assertFalse(target.exists())
        self.assertEqual(checksum(failed.path), failed.sha256)

    def test_release_copies_only_referenced_cover_versions(self):
        old, active = (self.install(7, webp_bytes(seed)) for seed in (1, 2))
        unreferenced = self.install(7, webp_bytes(3))
        staged = importers.store_candidate(7, webp_bytes(4), 2, 2)
        self.manifest.write_text(json.dumps({"schema_version": 1, "items": [{**active, "previous": [old]}]}))
        (self.data / "media" / "other.png").write_bytes(b"other media")
        release = self.data.parent / "release"
        copy_media(self.data, release)

        for cover in (old, active):
            self.assertEqual(checksum(release / cover["path"]), cover["sha256"])
        self.assertFalse((release / unreferenced["path"]).exists())
        self.assertFalse((release / staged.path.relative_to(self.data)).exists())
        self.assertTrue((release / "media" / "other.png").is_file())

    def test_manifest_lock_serializes_publication(self):
        commits = self.data / "commits"
        commits.mkdir()
        writer = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[4])\n"
            "from scripts.covers.manifest import manifest_lock\n"
            "manifest, directory = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "with manifest_lock(manifest):\n"
            "    (directory / f'{sys.argv[3]}-enter').touch()\n"
            "    time.sleep(0.4)\n"
            "    (directory / f'{sys.argv[3]}-exit').touch()\n"
        )
        script = self.data / "writer.py"
        script.write_text(writer)
        root = Path(__file__).resolve().parents[2]
        with cover_manifest.manifest_lock(self.manifest):
            others = [
                subprocess.Popen(
                    [sys.executable, str(script), str(self.manifest), str(commits), str(index), str(root)],
                    cwd=root,
                )
                for index in range(2)
            ]
            time.sleep(0.3)
            self.assertEqual(list(commits.iterdir()), [])
        for process in others:
            self.assertEqual(process.wait(timeout=15), 0, process.args)
        self.assertEqual(len(list(commits.glob("*-enter"))), 2)
        self.assertEqual(len(list(commits.glob("*-exit"))), 2)


def export_attempt(path: Path, content: bytes) -> bool:
    """Return whether a second writer managed to replace an immutable version."""
    import os

    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(content)
    try:
        os.link(temporary, path)
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)
    return True
