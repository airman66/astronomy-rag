"""Calibrate the BGE score on one labelled split and check public search on another."""

import argparse
import json
import math
import statistics
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# Positive paraphrases, ordinary off-topic questions and invalid input spellings.
# Neither split contributes any questions to the 82-question assistant benchmark.
CALIBRATION = (
    (
        "en",
        "How does a massive star's corpse become a region light cannot escape?",
        "term:43",
    ),
    (
        "en",
        "A rocky world in orbit around a star other than the Sun",
        "term:106|term:536",
    ),
    ("en", "The extremely dense stellar remnant mostly made of neutrons", "term:214"),
    (
        "en",
        "The path that sunlight shifts to longer wavelengths in an expanding universe",
        "term:471",
    ),
    (
        "en",
        "The mass ejected in a sudden explosion at the end of a massive star's life",
        "term:349",
    ),
    ("en", "The stage when a star steadily fuses hydrogen in its core", "term:186"),
    ("ru", "Название расстояния, на которое луч света уходит за год", "term:178"),
    (
        "ru",
        "Как называется остаток звезды, который остался после сброса оболочки и постепенно остывает?",
        "term:386",
    ),
    (
        "ru",
        "Газовая оболочка вокруг умирающей звезды после сброса её внешних слоёв",
        "term:256",
    ),
    (
        "ru",
        "Видимое изменение частоты волны при движении её источника",
        "term:84|term:535",
    ),
    ("ru", "Как называется закрытие Солнца Луной для земного наблюдателя?", "term:310"),
    ("ru", "Название звезды, чья яркость меняется со временем", "term:485"),
    ("en", "How can I stop a dishwasher from leaving spots on glass?", ""),
    ("en", "Do I need to renew my driving licence after moving house?", ""),
    (
        "en",
        "What is the difference between cash accounting and accrual accounting?",
        "",
    ),
    ("en", "How do I keep bread from going stale before lunch?", ""),
    ("en", "An ergonomic chair for sitting in an office", ""),
    ("en", "Qzpl viqx thrb jqqw 7498", ""),
    ("ru", "Как отмыть жир с кухонной вытяжки?", ""),
    ("ru", "Нужно ли оплачивать комиссию при переводе между банками?", ""),
    ("ru", "Правила подсчёта очков в турнире по настольному теннису", ""),
    ("ru", "Как настроить двустороннюю печать на принтере?", ""),
    ("ru", "Схема вязания носка для начинающих", ""),
    ("ru", "жцхгм йпвк щгтр эюфз 3917", ""),
)

HELD_OUT = (
    ("en", "Milky Way", "term:199"),
    ("en", "Full Moon", "term:113"),
    ("en", "stellar flare", "term:311"),
    ("en", "AGN", "term:5"),
    (
        "en",
        "The shadows on the Moon when Earth passes between it and the Sun",
        "term:181",
    ),
    ("en", "The planets, their moons and other bodies orbiting the Sun", "term:314"),
    ("ru", "Млечный Путь", "term:199"),
    ("ru", "Полная Луна", "term:113"),
    ("ru", "звёздная вспышка", "term:311"),
    ("ru", "АЯГ", "term:5"),
    ("ru", "Тень Земли падает на Луну и затемняет её поверхность", "term:181"),
    (
        "ru",
        "Как называется система планет и малых тел вокруг нашего Солнца?",
        "term:314",
    ),
    ("en", "How much salt should I use for pickling cucumbers?", ""),
    ("en", "Bike repair manuals for setting the brake cable tension", ""),
    ("en", "Changing the default template for a presentation", ""),
    ("en", "The most efficient way to remove tea stains from cotton", ""),
    ("en", "Symbolic link target paths on a shared filesystem", ""),
    ("en", "vwtj jljq zrkk gwpt 6821", ""),
    ("ru", "Как поменять ручку на межкомнатной двери?", ""),
    ("ru", "Где искать номер страхового полиса?", ""),
    ("ru", "Тесто для жареных пирожков с картошкой", ""),
    ("ru", "Озвучка ролика и автоматические субтитры", ""),
    ("ru", "Настройка фильтра тонкой очистки воды в квартире", ""),
    ("ru", "зьнг эщшб ъэъш гжнф 6532", ""),
)


def get_json(url: str, data: dict | None = None):
    request = Request(
        url,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def calibrate(url: str) -> dict:
    import numpy as np

    from app.catalog import storage
    from app.catalog.index import load_artifacts

    index, mapping, chunks, manifest, _ = load_artifacts(
        storage.DATA / "index", require_current_encoding=True
    )
    encoding = manifest["encoding"]
    rows = []
    for split, cases in (("calibration", CALIBRATION), ("held_out", HELD_OUT)):
        response = get_json(url, {"texts": [query for _, query, _ in cases]})
        if response["encoding"] != encoding:
            raise ValueError("Embedding service model disagrees with index")
        vectors = np.asarray(response["vectors"], dtype="float32")
        if vectors.shape != (len(cases), index.d) or not np.isfinite(vectors).all():
            raise ValueError("Invalid query vector payload")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError("BGE vectors are not L2-normalized")
        scores, identifiers = index.search(vectors, index.ntotal)
        for case, distances, positions in zip(cases, scores, identifiers, strict=True):
            locale, query, expected = case
            top = []
            for score, position in zip(distances, positions, strict=True):
                chunk = chunks[mapping[int(position)]["chunk_id"]]
                if chunk["locale"] == locale:
                    top.append(
                        (
                            float(score),
                            chunk.get("source_record_id") or chunk["record_id"],
                        )
                    )
            expected_ids = expected.split("|") if expected else []
            rows.append(
                {
                    "split": split,
                    "locale": locale,
                    "query": query,
                    "expected": expected_ids,
                    "top_score": top[0][0],
                    "top_record": top[0][1],
                    "best_expected_score": next(
                        (score for score, record in top if record in expected_ids), None
                    ),
                }
            )

    # First hundredth strictly above every calibration negative. The held-out split
    # is only scored after this threshold is selected.
    max_negative = max(
        row["top_score"]
        for row in rows
        if row["split"] == "calibration" and not row["expected"]
    )
    threshold = (math.floor(max_negative * 100) + 1) / 100
    for row in rows:
        row["semantic_pass"] = (
            row["best_expected_score"] is not None
            and row["best_expected_score"] >= threshold
            if row["expected"]
            else row["top_score"] < threshold
        )
    return {
        "threshold": threshold,
        "encoding": encoding,
        "index_sha256": manifest["index_sha256"],
        "rows": rows,
    }


def public_api(url: str) -> dict:
    def lookup(query, locale):
        endpoint = (
            url.rstrip("/")
            + "/api/v1/search?"
            + urlencode({"q": query, "locale": locale, "page_size": 5})
        )
        return get_json(endpoint)

    return evaluate_held_out(lookup)


def evaluate_held_out(lookup) -> dict:
    rows = []
    for locale, query, expected in HELD_OUT:
        started = time.perf_counter()
        result = lookup(query, locale)
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        top = [item["record_id"] for item in result["items"]]
        expected_ids = expected.split("|") if expected else []
        rows.append(
            {
                "query": query,
                "locale": locale,
                "expected": expected_ids,
                "top5": top,
                "total": result["total"],
                "mode": result["mode"],
                "ms": elapsed,
                "passed": bool(set(expected_ids) & set(top))
                if expected_ids
                else result["total"] == 0,
            }
        )
    return {
        "p50_ms": statistics.median(row["ms"] for row in rows),
        "p95_ms": sorted(row["ms"] for row in rows)[math.ceil(len(rows) * 0.95) - 1],
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "api"))
    parser.add_argument("url")
    args = parser.parse_args()
    print(
        json.dumps(
            {"calibrate": calibrate, "api": public_api}[args.mode](args.url),
            ensure_ascii=False,
        )
    )
