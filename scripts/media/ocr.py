"""Inventory visible labels before ChatGPT image localization."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from app.infra.config import data_directory
from app.infra.files import existing_path, write_json

# pytesseract ships no type stubs. These are the only two calls used here; each
# returns a mapping (image_to_data with Output.DICT) or a plain string.
try:
    import pytesseract  # pyright: ignore[reportMissingTypeStubs]
    from PIL import Image
    from pytesseract import Output  # pyright: ignore[reportMissingTypeStubs]
except ImportError:  # Optional media dependencies, reported per image instead.
    pytesseract = None  # type: ignore[assignment]
    Output = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]


def scan(path: Path) -> dict[str, Any]:
    """Return the recognized words, their confidence and boxes for one image."""
    try:
        if pytesseract is None or Output is None or Image is None:
            raise ImportError("pytesseract and Pillow are required for OCR")
        with Image.open(path) as image:
            dimensions = image.size
            image.thumbnail((2400, 2400))
            recognized = cast(
                dict[str, list[Any]],
                pytesseract.image_to_data(  # pyright: ignore[reportUnknownMemberType]
                    image.convert("RGB"), lang="eng", output_type=Output.DICT, config="--psm 11", timeout=45
                ),
            )
        words: list[dict[str, Any]] = []
        for i, value in enumerate(recognized["text"]):
            if value.strip() and float(recognized["conf"][i]) >= 45:
                words.append(
                    {
                        "text": value.strip(),
                        "confidence": float(recognized["conf"][i]),
                        "box": [recognized[key][i] for key in ("left", "top", "width", "height")],
                    }
                )
        return {"path": str(path), "size": dimensions, "words": words, "error": None}
    except Exception as exc:
        return {"path": str(path), "words": [], "error": str(exc)[:160]}


def labels(path: Path, language: str) -> list[str]:
    """Return the non-empty text lines recognized on one image."""
    if pytesseract is None or Image is None:
        raise ImportError("pytesseract and Pillow are required for OCR")
    with Image.open(path) as image:
        text = cast(
            str,
            pytesseract.image_to_string(  # pyright: ignore[reportUnknownMemberType]
                image.convert("RGB"), lang=language, config="--psm 11"
            ),
        )
    return [line.strip() for line in text.splitlines() if line.strip()]


def ocr_latin(path: Path) -> str:
    """Return up to twelve confident Latin words found by the tesseract CLI."""
    result = subprocess.run(
        ["tesseract", str(path), "stdout", "-l", "eng+rus", "tsv"],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    words: list[str] = []
    for line in result.stdout.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) >= 12:
            try:
                confidence = float(fields[10])
            except ValueError:
                continue
            word = fields[11].strip()
            if confidence >= 60 and re.search(r"[A-Za-z]{4,}", word):
                words.append(word)
    return " ".join(words[:12])


def main() -> None:
    """Parse options and run the OCR command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("diagram", "media", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = data_directory()
    paths = sorted(p for p in (data / "media/original").glob("*") if p.is_file())
    if args.kind != "all":
        paths = [path for path in paths if path.name.startswith(args.kind + "_")]
    report = data / "media" / "localization" / "image_ocr.json"
    previous = existing_path(report, data / "image_ocr.json")
    existing: dict[str, dict[str, Any]] = (
        {
            str(row["path"]): cast(dict[str, Any], row)
            for row in cast(list[Any], json.loads(previous.read_text()))
        }
        if previous.exists()
        else {}
    )
    pending = [path for path in paths if str(path) not in existing]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(scan, path) for path in pending]):
            row = future.result()
            existing[row["path"]] = row
            if len(existing) % 20 == 0:
                write_json(report, list(existing.values()))
                print(f"audited {len(existing)}", flush=True)
    write_json(report, list(existing.values()))
    print(f"audited={len(paths)} with_text={sum(bool(existing[str(path)]['words']) for path in paths)}")
