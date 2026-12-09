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
from scripts.covers import importers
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
            "generated_at": f"2026-01-01T00:00:0{(content[26] % 5) + 1}+00:00",
        }

    def test_new_version_is_staged_before_the_manifest_switches(self):
        old = self.install(7, webp_bytes(1))
        manifest: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(manifest))
        staged = self.files / "staged.webp"
        staged.write_bytes(webp_bytes(2))

        with (
            patch.object(importers, "DATA", self.data),
            patch.object(importers, "FILES", self.files),
            patch.object(importers, "MANIFEST", self.manifest),
            patch.object(importers, "REPORTS", self.reports),
        ):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            updated = json.loads(self.manifest.read_text())["items"][0]
            self.assertEqual(updated["path"], old["path"])
            importers.publish_manifest(manifest, items=[{**old, **importers.cover_metadata(prepared)}])

        written = json.loads(self.manifest.read_text())["items"][0]
        self.assertNotEqual(written["sha256"], old["sha256"])
        self.assertEqual(checksum(self.data / written["path"]), written["sha256"])
        self.assertEqual((self.data / old["path"]).read_bytes(), webp_bytes(1))
        self.assertFalse((self.files / "7.webp").exists())

    def test_interruption_keeps_old_cover_and_manifest_consistent(self):
        old = self.install(7, webp_bytes(1))
        manifest: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(manifest))
        staged = self.files / "staged.webp"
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
        retry = {**old, **importers.cover_metadata(prepared)}
        with (
            patch.object(importers, "DATA", self.data),
            patch.object(importers, "FILES", self.files),
            patch.object(importers, "MANIFEST", self.manifest),
            patch.object(importers, "REPORTS", self.reports),
        ):
            importers.publish_manifest(manifest, items=[retry])
        self.assertEqual(json.loads(self.manifest.read_text())["items"][0]["sha256"], retry["sha256"])

    def test_invalid_staged_version_never_reaches_the_manifest(self):
        old = self.install(7, webp_bytes(1))
        manifest: Manifest = {"schema_version": 1, "items": [old]}
        self.manifest.write_text(json.dumps(manifest))
        broken = {**old, "sha256": "0" * 64}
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

    def test_retired_version_is_kept_when_entry_is_replaced(self):
        old = self.install(7, webp_bytes(1))
        entry = {**old, "path": "media/illustrations/7-new.webp", "sha256": "1" * 64}
        importers.retire_previous(entry, old)
        self.assertEqual(
            entry["previous"], {key: old[key] for key in ("path", "sha256", "bytes", "width", "height")}
        )
        importers.retire_previous(entry, entry)
        self.assertEqual(entry["previous"]["sha256"], old["sha256"])

    def test_repeated_import_cannot_replace_a_published_version(self):
        staged = self.files / "staged.webp"
        staged.write_bytes(webp_bytes(3))
        with patch.object(importers, "FILES", self.files):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            first = export_attempt(prepared.path, webp_bytes(4))
            repeated = importers.publish_cover(staged, self.files / "7.webp")
        self.assertEqual(repeated.sha256, prepared.sha256)
        self.assertEqual(prepared.path.read_bytes(), webp_bytes(3))
        self.assertFalse(first)

    def test_corrupted_version_is_rejected_on_retry(self):
        staged = self.files / "staged.webp"
        staged.write_bytes(webp_bytes(5))
        with patch.object(importers, "FILES", self.files):
            prepared = importers.publish_cover(staged, self.files / "7.webp")
            prepared.path.write_bytes(webp_bytes(6))
            with self.assertRaisesRegex(ValueError, "cover_version_mismatch"):
                importers.publish_cover(staged, self.files / "7.webp")

    def test_stale_manifest_does_not_roll_back_a_newer_entry(self):
        old = self.install(7, webp_bytes(1))
        newer = self.install(7, webp_bytes(2))
        self.manifest.write_text(json.dumps({"schema_version": 1, "items": [newer]}))
        with (
            patch.object(importers, "DATA", self.data),
            patch.object(importers, "MANIFEST", self.manifest),
            patch.object(importers, "MANIFEST_LOCK", self.data / "manifest.lock"),
        ):
            stale: Manifest = {"schema_version": 1, "items": [old]}
            importers.publish_manifest(stale, items=[old])
        self.assertEqual(json.loads(self.manifest.read_text())["items"], [newer])

    def test_manifest_lock_serializes_publication(self):
        commits = self.data / "commits"
        commits.mkdir()
        writer = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[4])\n"
            "from scripts.covers import importers\n"
            "lock, directory = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "importers.MANIFEST_LOCK = lock\n"
            "with importers.manifest_lock():\n"
            "    (directory / f'{sys.argv[3]}-enter').touch()\n"
            "    time.sleep(0.4)\n"
            "    (directory / f'{sys.argv[3]}-exit').touch()\n"
        )
        script = self.data / "writer.py"
        script.write_text(writer)
        lock = self.data / "manifest.lock"
        self.enterContext(patch.multiple(importers, MANIFEST_LOCK=lock, MANIFEST=self.manifest))
        root = Path(__file__).resolve().parents[2]
        with importers.manifest_lock():
            others = [
                subprocess.Popen(
                    [sys.executable, str(script), str(lock), str(commits), str(index), str(root)],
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
