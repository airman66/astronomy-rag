"""Reuse glossary media or mirror the originals linked from an OAE review."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, Tag

from app.catalog.media import IMAGE_SUFFIXES, local_file
from app.pipeline.records import BASE, normalize_media
from app.pipeline.snapshots import Snapshot, digest, fetch, source_bytes

RESOURCE = re.compile(r"^/resources/(media|diagram)/([A-Za-z0-9_-]+)/?$")
INLINE_IMAGE = 'img[src^="/media/astroedu/images/"], img[src^="/media/headshots/"]'
MediaRow = dict[str, Any]


def _fetch(path: Path, url: str) -> Snapshot:
    return source_bytes(path, lambda: fetch(url, binary=True))


def label_text(root: Tag, name: str) -> str:
    """Return the label text for the current review media operation."""
    label = root.find("b", string=re.compile(rf"^(?:Image|Diagram|Video) {name}:$", re.I))
    if not label:
        return ""
    parts: list[str] = []
    for node in label.next_siblings:
        if isinstance(node, Tag) and (node.name in ("b", "p") or str(node.get("href", "")).startswith("#")):
            break
        if isinstance(node, Tag):
            if node.name == "a" and node.get_text(strip=True) == "Credit Link":
                continue
            parts.append(node.get_text(" ", strip=True))
        else:
            parts.append(str(node))
    return " ".join(" ".join(parts).split())


def media_record(data: Path, path: str, glossary: dict[str, MediaRow]) -> MediaRow:
    """Return the media record for the current review media operation."""
    if path in glossary:
        item = dict(glossary[path])
    else:
        match = RESOURCE.fullmatch(path)
        if not match:
            raise ValueError(f"Invalid OAE media URL path: {path}")
        kind, slug = match.groups()
        url = BASE + path + "/"
        raw = _fetch(data / "raw" / "reviews" / f"{kind}-{slug}.html", url).content
        page = BeautifulSoup(raw, "html.parser")
        download = next(a for a in page.select("a[href]") if a.get_text(" ", strip=True) == "Download File")
        source = urljoin(url, str(download["href"]))
        heading = page.find("h2")
        if not heading:
            raise ValueError(f"Cannot find media title: {url}")
        title = heading.get_text(" ", strip=True)
        license_link = page.select_one("a[rel=license]")
        license_name = license_link.get_text(" ", strip=True) if license_link else label_text(page, "license")
        caption = label_text(page, "caption")
        credit = label_text(page, "credit")
        image = page.select_one("a[href] img[alt][src*='/media/']")
        alt = str(image.get("alt", "")) if image else ""
        if kind == "diagram":
            item = normalize_media(
                {
                    "diagram_slug": slug,
                    "diagram_url": url,
                    "multimedia_file": source,
                    "diagram_title": title,
                    "caption": caption,
                    "alt_text": alt,
                    "credit_text": credit,
                    "license": license_name,
                },
                "diagram",
            )
        else:
            file_type = "img" if Path(urlsplit(source).path).suffix.lower() in IMAGE_SUFFIXES else "vid"
            item = normalize_media(
                {
                    "record_url": url,
                    "file_url": source,
                    "file_type": file_type,
                    "captions": [
                        {
                            "language_code": "en",
                            "file_title": title,
                            "caption": caption,
                            "alt_text": alt,
                            "credit": credit,
                        }
                    ],
                    "license": license_name,
                },
                "media",
            )
        if license_link:
            item["license_url"] = str(license_link["href"])
    source_url = item["source_url"]
    if not source_url:
        return item
    suffix = Path(urlsplit(str(source_url)).path).suffix.lower()
    if suffix not in IMAGE_SUFFIXES or local_file(data, item.get("original_path")):
        return item
    snapshot = _fetch(
        data / "media" / "original" / f"{item['id'].replace(':', '_')}{suffix}",
        str(source_url),
    )
    checksum = digest(snapshot.content)
    if item.get("sha256") and item["sha256"] != checksum:
        raise ValueError(f"Original checksum differs for {item['id']}")
    item["original_path"] = snapshot.path.relative_to(data).as_posix()
    item["sha256"] = checksum
    item["size"] = len(snapshot.content)
    return item


def glossary_media(data: Path) -> dict[str, MediaRow]:
    """Index glossary media rows by their source page path for reuse."""
    items: dict[str, MediaRow] = {}
    for record in (data / "processed" / "terms").glob("*.json"):
        for item in json.loads(record.read_bytes())["media"]:
            record_url = item.get("record_url")
            if isinstance(record_url, str):
                items.setdefault(urlsplit(record_url).path.rstrip("/"), item)
    return items


def review_media(
    data: Path,
    sections: list[dict[str, Any]],
    pool: ThreadPoolExecutor,
    glossary: dict[str, MediaRow],
) -> list[MediaRow]:
    """Return the review media for the current review media operation."""
    paths: list[str] = []
    seen_paths: set[str] = set()
    for section in sections:
        for link in section["links"]:
            path = urlsplit(str(link["url"])).path.rstrip("/")
            if RESOURCE.fullmatch(path) and path not in seen_paths:
                seen_paths.add(path)
                paths.append(path)
    if not paths:
        return []

    def record(path: str) -> MediaRow:
        return media_record(data, path, glossary)

    media: dict[str, MediaRow] = dict(zip(paths, pool.map(record, paths)))
    for section in sections:
        media_ids: list[str] = []
        seen_ids: set[str] = set()
        for link in section["links"]:
            path = urlsplit(str(link["url"])).path.rstrip("/")
            if path in media:
                identifier = media[path]["id"]
                if identifier not in seen_ids:
                    seen_ids.add(identifier)
                    media_ids.append(identifier)
        section["media_ids"] = media_ids
    return list({item["id"]: item for item in media.values()}.values())


def cover_media(data: Path, topic: str, image: Tag, title: str, catalog: Tag) -> MediaRow:
    """Return the cover media for the current review media operation."""
    source_url = urljoin(BASE, str(image["src"]))
    filename = f"oae-review-{topic}{Path(urlsplit(source_url).path).suffix}"
    relative = Path("media/original") / filename
    snapshot = _fetch(data / relative, source_url)
    label = catalog.find("b", string=re.compile(rf"^{re.escape(title)}:$", re.I))
    credit = " ".join(str(label.next_sibling).strip(" ;\n").split()) if label else None
    return {
        "id": f"media:oae-review-{topic}",
        "kind": "media",
        "file_type": "img",
        "source_url": source_url,
        "record_url": f"{BASE}/oae-reviews/{topic}",
        "original_path": snapshot.path.relative_to(data).as_posix(),
        "sha256": digest(snapshot.content),
        "size": len(snapshot.content),
        "alt_en": str(image.get("alt", "")),
        "alt_ru": "",
        "credit": credit,
        "title_en": "",
        "title_ru": "",
        "caption_en": "",
        "caption_ru": "",
        "short_caption_en": "",
        "short_caption_ru": "",
        "review": {"status": "draft", "reviewer": None},
    }


def inline_media(data: Path, image: Tag, page_url: str) -> MediaRow:
    """Return the inline media for the current review media operation."""
    source_url = urljoin(page_url, str(image["src"]))
    suffix = Path(urlsplit(source_url).path).suffix.lower()
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported OAE image: {source_url}")
    slug = f"oae-inline-{digest(source_url.encode())[:20]}"
    relative = Path("media/original/review-topics") / f"{slug}{suffix}"
    snapshot = _fetch(data / relative, source_url)
    link = image.find_parent("a", href=True)
    return {
        "id": f"media:{slug}",
        "kind": "media",
        "file_type": "img",
        "source_url": source_url,
        "record_url": urljoin(page_url, str(link["href"])) if link else page_url,
        "original_path": snapshot.path.relative_to(data).as_posix(),
        "sha256": digest(snapshot.content),
        "size": len(snapshot.content),
        "alt_en": str(image.get("alt", "")),
        "alt_ru": "",
        "title_en": "",
        "title_ru": "",
        "caption_en": "",
        "caption_ru": "",
        "short_caption_en": "",
        "short_caption_ru": "",
        "review": {"status": "draft", "reviewer": None},
    }
