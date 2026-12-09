"""Validate the immutable artifacts selected for this process."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from app.catalog import storage
from app.catalog.corpus import corpus_digest
from app.catalog.index import ARTIFACT_HASH_FIELDS, INDEX_FILES, check_chunk_manifest, read_manifest
from app.catalog.media import cover_file, cover_versions, inspect_media_files, review_pdf
from app.infra.files import checksum

RELEASE_MANIFEST = "release-manifest.json"
RELEASE_SCHEMA_VERSION = 4


def _illustrations_digest(root: Path) -> str | None:
    manifest = root / "illustrations" / "manifest.json"
    try:
        content = manifest.read_bytes()
    except FileNotFoundError:
        return None

    for item in json.loads(content).get("items", []):
        for cover in cover_versions(item):
            path = cover_file(root, cover.get("path"))
            number = item["term_number"]
            if path is None:
                raise ValueError(f"Published cover for term {number} is missing")
            if checksum(path) != cover.get("sha256"):
                raise ValueError(f"Published cover for term {number} has a checksum mismatch")
    return hashlib.sha256(content).hexdigest()


def _review_pdf_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for file in sorted((root / "processed" / "articles").glob("*.json")):
        record = json.loads(file.read_bytes())
        if record["source"].get("type") != "oae_review_document":
            continue
        for locale in ("en", "ru"):
            path = review_pdf(root, record, locale)
            if path is None:
                raise ValueError(f"Published PDF {locale} for {record['id']} is missing")
            digest = checksum(path)
            if locale == "en" and digest != record["source"].get("sha256"):
                raise ValueError(f"Published PDF en for {record['id']} has a checksum mismatch")
            digests[path.relative_to(root).as_posix()] = digest
    return digests


def _index_digests(root: Path, corpus: str) -> dict[str, str]:
    index_root = root / "index"
    index = read_manifest(index_root)
    check_chunk_manifest(index_root, index)
    if index["corpus_sha256"] != corpus:
        raise ValueError("Release catalogue and index must match the canonical corpus")
    digests = {name: checksum(index_root / name) for name in INDEX_FILES}
    for name, field in ARTIFACT_HASH_FIELDS.items():
        if digests[name] != index[field]:
            raise ValueError(f"Index file checksum mismatch: {name}")
    return digests


def _catalog_manifest(root: Path, schema_version: int) -> dict[str, Any]:
    digest = corpus_digest(root)
    if storage.database_corpus(root / "glossary.db") != digest:
        raise ValueError("Release catalogue must match the canonical corpus")
    manifest = {
        "schema_version": schema_version,
        "corpus_sha256": digest,
        "illustrations_sha256": _illustrations_digest(root),
        "review_pdf_sha256": _review_pdf_digests(root),
        "catalog_sha256": checksum(root / "glossary.db"),
    }
    if schema_version == 3:
        models = os.readlink(root / "models")
        if Path(models).is_absolute():
            raise ValueError("Release model link must be relative")
        manifest["models_path"] = models
    return manifest


def release_manifest(root: Path, *, schema_version: int = RELEASE_SCHEMA_VERSION) -> dict[str, Any]:
    """Describe the files and hashes of a ready-to-publish release."""
    root = root.resolve()
    manifest = _catalog_manifest(root, schema_version)
    manifest["index_sha256"] = _index_digests(root, manifest["corpus_sha256"])
    return manifest


def verify_release(
    root: Path, *, expected_id: str | None = None, allow_unavailable_index: bool = False
) -> bool:
    """Verify release identity, catalogue integrity, and linked artifacts."""
    root = root.resolve(strict=True)
    content = (root / RELEASE_MANIFEST).read_bytes()
    expected = json.loads(content)
    version = expected.get("schema_version")
    if version not in (2, 3, RELEASE_SCHEMA_VERSION):
        raise ValueError("Unsupported data release manifest version; publish a new release")
    expected_index = expected.pop("index_sha256", None)
    actual = _catalog_manifest(root, version)
    if actual["review_pdf_sha256"] != expected.get("review_pdf_sha256"):
        raise ValueError("Published PDF checksums do not match the release manifest")
    if expected != actual:
        raise ValueError("Published data release does not match its manifest")
    if expected_id is None and re.fullmatch(r"[0-9a-f]{64}", root.name):
        expected_id = root.name
    if expected_id is not None and hashlib.sha256(content).hexdigest() != expected_id:
        raise ValueError("Published manifest does not match its release ID")
    verify_media_files(root)
    try:
        if _index_digests(root, actual["corpus_sha256"]) != expected_index:
            raise ValueError("Published data release does not match its manifest")
    except (OSError, ValueError, KeyError, TypeError):
        if not allow_unavailable_index:
            raise
        return False
    return True


def verify_media_files(root: Path) -> None:
    """Check that each released media path exists and matches its recorded digest."""
    report = inspect_media_files(root, require_hashes=True)
    if report["missing"]:
        raise ValueError(f"Published media file is missing: {report['missing'][0]['path']}")
    if report["invalid"]:
        raise ValueError(
            f"Published media file has a missing or incorrect checksum: {report['invalid'][0]['path']}"
        )
