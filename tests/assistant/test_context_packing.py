import unittest
from unittest.mock import patch

from app.assistant import retrieval
from app.assistant.source_policy import ArticleScope
from app.catalog import storage
from app.corpus.records import Record, RecordSection
from tests.support.catalog import seed_star, use_catalog


def _record(record_id: str, title: str = "Документ") -> Record:
    """A minimal record shape accepted by _section_evidence."""
    return {
        "id": record_id,
        "review": {"status": "reviewed"},
        "sections": [],
        "locales": {"ru": {"title": title, "blocks": {}}},
    }


def _section(record: Record, section_id: str, body: str, *, heading: str = "Раздел") -> RecordSection:
    section: RecordSection = {"id": section_id, "type": "source_block", "heading": heading, "media_ids": []}
    record["sections"].append(section)
    record["locales"]["ru"].setdefault("blocks", {})[section_id] = {"heading": heading, "body": body}
    return section


def _item(
    record: Record,
    section_id: str,
    body: str,
    kind: retrieval.EvidenceKind = "article",
    chunk_id: str | None = None,
) -> retrieval.Evidence:
    return retrieval.Evidence(
        record,
        {"id": section_id, "type": "article_body"},
        kind,
        record["locales"]["ru"]["title"],
        "Раздел",
        body,
        None,
        f"/api/v1/articles/{record['id']}",
        "reviewed",
        chunk_id,
    )


def _cost(item: retrieval.Evidence) -> int:
    return len(item.title) + len(item.heading) + len(item.text)


class ExactPassageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = use_catalog(self)
        seed_star(self.root)

    def test_exact_passage_keeps_its_text_and_chunk_without_duplicating_the_primary(self):
        record = storage.get_term(1)
        assert record is not None
        _section(record, "spectra", "Ранний абзац. Поздний найденный фрагмент.", heading="Spectra")
        hit = {
            "record_id": "term:1",
            "section_id": "spectra",
            "chunk_id": "primary",
            "evidence_text": "Ранний абзац.",
            "passages": [
                {
                    "chunk_id": "second",
                    "evidence_text": "Поздний найденный фрагмент.",
                    "rank": 1,
                    "score": 0.9,
                },
                {"chunk_id": "primary", "evidence_text": "Ранний абзац.", "rank": 2, "score": 0.8},
            ],
        }
        with (
            patch.object(retrieval, "search_with_mode", return_value=([hit], "hybrid")) as search,
            patch.object(retrieval, "_hydrate", return_value=record),
        ):
            fragments = retrieval.evidence_for("Почему голубой свет?", "ru")
        self.assertIs(search.call_args.kwargs["passage_candidates"], True)
        self.assertEqual(
            [item.section["id"] for item in fragments.values()], ["definition", "spectra", "spectra"]
        )
        self.assertEqual(fragments["e2"].text, "Ранний абзац.")
        self.assertEqual(fragments["e2"].chunk_id, "primary")
        self.assertEqual(fragments["e3"].text, "Поздний найденный фрагмент.")
        self.assertEqual(fragments["e3"].chunk_id, "second")

    def test_explicit_article_appends_only_verified_chunks_after_the_glossary_reservation(self):
        article = _record("article:sample")
        term = storage.get_term(1)
        assert term is not None
        term["locales"]["ru"].setdefault("blocks", {})["definition"]["body"] = "звезда " * 180
        pages = []
        for i in range(3):
            text = f"Section {i}. " + "x" * 2500
            section = _section(article, f"page-{i}", text)
            section["type"] = "article_body"
            pages.append(
                {
                    "record_id": article["id"],
                    "section_id": section["id"],
                    "chunk_id": f"c{i}",
                    "evidence_text": text,
                }
            )
        records = {article["id"]: article, term["id"]: term}
        hits = [*pages, {"record_id": term["id"], "section_id": "definition"}]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", side_effect=lambda _, rid: records[rid]),
            patch.object(retrieval, "_within_record", return_value=pages),
        ):
            packed = retrieval.evidence_for("Есть статья о звезде?", "ru", prefer_article=True)
        self.assertEqual([item.chunk_id for item in packed.values()], ["c0", None, "c1", "c2"])
        self.assertEqual(packed["e2"].kind, "term")
        self.assertGreater(sum(map(_cost, packed.values())), 8500)
        self.assertLessEqual(sum(map(_cost, packed.values())), 12500)

    def test_packing_respects_eight_slots_and_the_recorded_character_sum(self):
        record = storage.get_term(1)
        assert record is not None
        hits = []
        for index in range(10):
            section_id = f"extra-{index}"
            _section(record, section_id, "а" * 900)
            hits.append({"record_id": "term:1", "section_id": section_id})
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", return_value=record),
        ):
            fragments = retrieval.evidence_for("Как светят звёзды?", "ru")
        total = sum(_cost(item) for item in fragments.values())
        self.assertEqual(len(fragments), retrieval.EVIDENCE_LIMIT)
        self.assertLessEqual(total, retrieval.CONTEXT_LIMIT)

    def test_baseline_order_and_duplicate_passages_are_skipped(self):
        term = storage.get_term(1)
        assert term is not None
        second_sentence = "Первый раздел продолжается."
        for section_id, body in (
            ("first", f"Первый раздел. {second_sentence}"),
            ("second", "Второй раздел."),
            ("third", "Третий."),
        ):
            _section(term, section_id, body)
        hits = [
            {
                "record_id": "term:1",
                "section_id": "first",
                "chunk_id": "one",
                "evidence_text": f"Первый раздел. {second_sentence}",
                "passages": [
                    {"chunk_id": "first-more", "evidence_text": second_sentence, "rank": 1, "score": 0.9},
                    {
                        "chunk_id": "again",
                        "evidence_text": f"Первый раздел. {second_sentence}",
                        "rank": 2,
                        "score": 0.8,
                    },
                ],
            },
            {
                "record_id": "term:1",
                "section_id": "second",
                "chunk_id": "two",
                "evidence_text": "Второй раздел.",
            },
            {"record_id": "term:1", "section_id": "third", "chunk_id": "three", "evidence_text": "Третий."},
        ]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", return_value=term),
        ):
            fragments = retrieval.evidence_for("Как светят звёзды?", "ru")
        self.assertEqual(
            [item.section["id"] for item in fragments.values()],
            ["definition", "first", "second", "third", "first"],
        )
        self.assertEqual(fragments["e2"].text, f"Первый раздел. {second_sentence}")
        self.assertEqual(fragments["e2"].chunk_id, "one")
        self.assertEqual(fragments["e3"].text, "Второй раздел.")
        self.assertEqual(fragments["e4"].text, "Третий.")
        self.assertEqual(fragments["e4"].chunk_id, "three")
        self.assertEqual(fragments["e5"].text, second_sentence)
        self.assertEqual(fragments["e5"].chunk_id, "first-more")
        self.assertEqual(
            len({(item.record["id"], item.section["id"], item.text) for item in fragments.values()}), 5
        )

    def test_extra_passages_stay_behind_primary_and_support(self):
        term = storage.get_term(1)
        assert term is not None
        d_body = "А. Дополнительно. Ещё немного."
        d_second = "Конец раздела D."
        for section_id, body in (
            ("a", "А."),
            ("b", "Б."),
            ("c", "В."),
            ("d", f"{d_body} {d_second}"),
        ):
            _section(term, section_id, body)
        hits = [
            {"record_id": "term:1", "section_id": "a", "chunk_id": "a1", "evidence_text": "А."},
            {"record_id": "term:1", "section_id": "b", "chunk_id": "b1", "evidence_text": "Б."},
            {"record_id": "term:1", "section_id": "c", "chunk_id": "c1", "evidence_text": "В."},
            {
                "record_id": "term:1",
                "section_id": "d",
                "chunk_id": "d1",
                "evidence_text": d_body,
                "passages": [{"chunk_id": "d2", "evidence_text": d_second, "rank": 1, "score": 0.7}],
            },
        ]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", return_value=term),
        ):
            fragments = retrieval.evidence_for("Как светят звёзды?", "ru")
        sections = [item.section["id"] for item in fragments.values()]
        self.assertEqual(sections, ["definition", "a", "b", "c", "d", "d"])
        self.assertEqual(fragments["e5"].text, d_body)
        self.assertEqual(fragments["e5"].chunk_id, "d1")
        self.assertEqual(fragments["e6"].text, d_second)
        self.assertEqual(fragments["e6"].chunk_id, "d2")

    def test_extra_passage_duplicating_a_primary_passage_is_dropped(self):
        term = storage.get_term(1)
        assert term is not None
        for section_id, body in (("a", "А."), ("b", "Б."), ("c", "В.")):
            _section(term, section_id, body)
        hits = [
            {"record_id": "term:1", "section_id": "a", "chunk_id": "a1", "evidence_text": "А."},
            {"record_id": "term:1", "section_id": "b", "chunk_id": "b1", "evidence_text": "Б."},
            {"record_id": "term:1", "section_id": "c", "chunk_id": "c1", "evidence_text": "В."},
            {
                "record_id": "term:1",
                "section_id": "a",
                "passages": [{"chunk_id": "a9", "evidence_text": "А.", "rank": 1, "score": 0.9}],
            },
        ]
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", return_value=term),
        ):
            fragments = retrieval.evidence_for("Как светят звёзды?", "ru")
        self.assertEqual([item.section["id"] for item in fragments.values()], ["definition", "a", "b", "c"])
        self.assertEqual(fragments["e2"].text, "А.")
        self.assertEqual(fragments["e2"].chunk_id, "a1")


class ScopedPackingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = use_catalog(self)
        seed_star(self.root)

    def _pack(self, record_ids: tuple[str, ...], primary: dict, extras: dict) -> list[retrieval.Evidence]:
        scope = ArticleScope(record_ids)
        with storage.snapshot() as catalogue, patch.object(retrieval, "_page_evidence", return_value=None):
            fragments = retrieval._pack_scoped(scope, primary, extras, "ru", catalogue)
        return list(fragments.values())

    def test_comparison_reserves_both_articles_without_replaying_neighbours(self):
        records = {rid: _record(rid, rid) for rid in ("article:a", "article:b")}
        hits = []
        for rid, record in records.items():
            texts = [f"{rid}-{i} " + "x" * (1810 if i == 0 else 900) for i in range(8)]
            _section(record, "p", "\n\n".join(texts))
            passages = [
                {"chunk_id": f"{rid}-{i}", "evidence_text": text, "rank": i + 1, "score": 0.9}
                for i, text in enumerate(texts)
            ]
            hits.extend(
                {"record_id": rid, "section_id": "p", **hit, "passages": passages[:2]} for hit in passages
            )
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", side_effect=lambda _, rid: records[rid]),
        ):
            packed = retrieval.evidence_for("Compare.", "ru", article_scope=ArticleScope(tuple(records)))
        self.assertEqual(len(packed), 12)
        self.assertEqual(
            [item.chunk_id for item in packed.values()], [f"{rid}-{i}" for i in range(6) for rid in records]
        )
        self.assertLessEqual(sum(map(_cost, packed.values())), 16000)

    def test_comparison_preserves_only_exact_bounded_source_blocks(self):
        record = _record("article:a")
        for size, exact, comparison, expected in (
            (3200, True, True, True),
            (3201, True, True, False),
            (1801, False, True, False),
            (1801, True, False, False),
        ):
            with self.subTest(size=size, exact=exact, comparison=comparison):
                body = "x" * size
                section = _section(record, f"page-{len(record['sections'])}", body)
                hit = {"chunk_id": "c1", "evidence_text": body if exact else "foreign"}
                item = retrieval._section_evidence(
                    record, record["locales"]["ru"], section, hit, comparison=comparison
                )
                self.assertEqual(item is not None, expected)
                if item:
                    self.assertEqual((item.chunk_id, item.text), ("c1", body))

    def test_reservation_keeps_the_second_document_when_first_passages_overflow(self):
        first = _record("article:first", "Первый")
        second = _record("article:second", "Второй")
        first_long = "п" * 5600
        first_short = "к" * 1000
        second_body = "в" * 3950
        primary = {
            "article:first": _item(first, "page-1", first_long),
            "article:second": _item(second, "page-1", second_body),
        }
        extras = {("article:first", "page-2", first_short): _item(first, "page-2", first_short)}
        chosen = self._pack(("article:first", "article:second"), primary, extras)
        self.assertEqual([item.record["id"] for item in chosen], ["article:first", "article:second"])
        self.assertEqual(chosen[0].text, first_short)
        self.assertEqual(chosen[1].text, second_body)
        self.assertEqual(chosen[0].chunk_id, None)
        self.assertLessEqual(sum(_cost(item) for item in chosen), retrieval.CONTEXT_LIMIT)

    def test_minima_over_budget_keep_the_previous_ranking(self):
        first = _record("article:first", "Первый")
        second = _record("article:second", "Второй")
        primary = {
            "article:first": _item(first, "page-1", "п" * 6000),
            "article:second": _item(second, "page-1", "в" * 6000),
        }
        chosen = self._pack(("article:first", "article:second"), primary, {})
        self.assertEqual([item.record["id"] for item in chosen], ["article:first"])

    def test_scoped_group_with_one_expensive_alternative_is_still_admitted(self):
        record = _record("article:sample", "Статья")
        small = "б" * 40
        large = "в" * 4000
        primary = {"article:sample": _item(record, "page-1", small)}
        extras = {("article:sample", "page-2", large): _item(record, "page-2", large, chunk_id="huge")}
        chosen = self._pack(("article:sample",), primary, extras)
        self.assertEqual([item.section["id"] for item in chosen], ["page-1", "page-2"])
        self.assertEqual(chosen[0].text, small)
        self.assertEqual(chosen[1].text, large)
        self.assertEqual(chosen[1].chunk_id, "huge")
        self.assertLessEqual(sum(_cost(item) for item in chosen), retrieval.CONTEXT_LIMIT)

    def test_old_order_is_kept_when_every_first_choice_fits(self):
        first = _record("article:first", "Первый")
        second = _record("article:second", "Второй")
        primary = {
            "article:first": _item(first, "page-1", "п" * 500),
            "article:second": _item(second, "page-1", "в" * 500),
        }
        chosen = self._pack(("article:first", "article:second"), primary, {})
        self.assertEqual([item.record["id"] for item in chosen], ["article:first", "article:second"])


class DenseTopPairTests(unittest.TestCase):
    """Dense top-1/top-2 promotion; dt is the real page-1 hit of the D article."""

    def setUp(self) -> None:
        self.root = use_catalog(self)
        seed_star(self.root)

    def _article_hits(self, *, top2_elsewhere: bool):
        term = storage.get_term(1)
        assert term is not None
        _section(term, "gloss", "Глоссарий.")
        article = _record("article:sample", "Статья")
        for section_id, body in (
            ("page-1", "Начало статьи. Продолжение строки."),
            ("page-2", "Вторая страница."),
            ("page-3", "Третья страница."),
        ):
            _section(article, section_id, body)
        extra = _record("article:other", "Другая статья")
        _section(extra, "page-9", "Чужой раздел.")
        dt = (
            "Поток вещества перетекает с одной звезды на другую. "
            "Он образует аккреционный диск вокруг компактного объекта. "
            "Скорость вращения зависит от расстояния до центра."
        )
        ac = "Он образует аккреционный диск вокруг компактного объекта."
        stream = "Поток вещества перетекает с одной звезды на другую."
        do = "Перетекание вещества уси"
        long_article = _record("article:long", "Длинная статья")
        for section_id, body in (("dt", dt), ("do", do)):
            _section(long_article, section_id, body)
        page1 = {
            "record_id": "article:long",
            "section_id": "dt",
            "chunk_id": "dt-primary",
            "evidence_text": dt,
            "passages": [
                {"chunk_id": "dt-ac", "evidence_text": ac, "rank": 1, "score": 0.93},
                {"chunk_id": "dt-next", "evidence_text": stream, "rank": 2, "score": 0.88},
            ],
        }
        hits = [
            {"record_id": "term:1", "section_id": "gloss", "chunk_id": "g1", "evidence_text": "Глоссарий."},
            {"record_id": "article:long", "section_id": "do", "chunk_id": "do-1", "evidence_text": do},
            {
                "record_id": "article:other",
                "section_id": "page-9",
                "chunk_id": "o9",
                "evidence_text": "Чужой раздел.",
            },
            {
                "record_id": "article:sample",
                "section_id": "page-2",
                "chunk_id": "p2",
                "evidence_text": "Вторая страница.",
            },
            page1,
            {
                "record_id": "article:sample",
                "section_id": "page-3",
                "chunk_id": "p3",
                "evidence_text": "Третья страница.",
            },
        ]
        if top2_elsewhere:
            # The same-section rank-2 is withdrawn so only the foreign passage
            # remains as a rank-2 candidate.
            page1["passages"].pop(1)
            # The foreign rank-2 arrives inside its own record's hit and never
            # shares the parent section of the dense top-1.
            hits.append(
                {
                    "record_id": "article:other",
                    "section_id": "page-9",
                    "passages": [
                        {"chunk_id": "foreign", "evidence_text": "Чужой раздел.", "rank": 2, "score": 0.8}
                    ],
                }
            )
        records = {
            "term:1": term,
            "article:sample": article,
            "article:other": extra,
            "article:long": long_article,
        }
        return hits, records

    def _run(self, *, top2_elsewhere: bool, context_record_id: str | None = None):
        hits, records = self._article_hits(top2_elsewhere=top2_elsewhere)
        with (
            patch.object(retrieval, "search_with_mode", return_value=(hits, "hybrid")),
            patch.object(retrieval, "_hydrate", side_effect=lambda _catalogue, rid: records[rid]),
            patch.object(retrieval, "_page_evidence", return_value=None),
        ):
            return retrieval.evidence_for(
                "Как устроен диск?",
                "ru",
                prefer_article=context_record_id is not None,
                context_record_id=context_record_id,
            )

    def test_dense_top1_and_same_section_rank2_lead_without_dropping_other_groups(self):
        fragments = self._run(top2_elsewhere=False)
        self.assertEqual(
            [(item.record["id"], item.section["id"]) for item in fragments.values()],
            [
                ("article:long", "dt"),
                ("article:long", "dt"),
                ("term:1", "definition"),
                ("article:long", "do"),
                ("article:other", "page-9"),
                ("article:sample", "page-2"),
                ("term:1", "gloss"),
                ("article:sample", "page-3"),
            ],
        )
        self.assertEqual(fragments["e1"].chunk_id, "dt-ac")
        self.assertEqual(
            fragments["e1"].text,
            "Он образует аккреционный диск вокруг компактного объекта.",
        )
        self.assertEqual(fragments["e2"].chunk_id, "dt-next")
        self.assertEqual(fragments["e2"].text, "Поток вещества перетекает с одной звезды на другую.")
        self.assertNotIn("dt-primary", [item.chunk_id for item in fragments.values()])
        self.assertEqual(fragments["e2"].kind, "article")

    def test_rank2_from_another_record_does_not_take_the_second_slot(self):
        fragments = self._run(top2_elsewhere=True)
        self.assertEqual(list(fragments)[:2], ["e1", "e2"])
        self.assertEqual(fragments["e1"].chunk_id, "dt-ac")
        self.assertEqual(fragments["e2"].section["id"], "definition")
        self.assertEqual(fragments["e2"].text, "Горячая звезда.")
        self.assertNotEqual(fragments["e2"].text, "Чужой раздел.")
        self.assertEqual(
            [item.section["id"] for item in fragments.values()],
            ["dt", "definition", "do", "page-9", "page-2", "gloss", "page-3"],
        )

    def test_page_hint_keeps_the_previous_order_without_dense_promotion(self):
        fragments = self._run(top2_elsewhere=False, context_record_id="term:1")
        sections = [(item.record["id"], item.section["id"]) for item in fragments.values()]
        self.assertEqual(fragments["e1"].record["id"], "article:long")
        self.assertEqual(fragments["e1"].section["id"], "do")
        self.assertEqual(fragments["e1"].chunk_id, "do-1")
        self.assertIn(("term:1", "definition"), sections)
        self.assertNotEqual(fragments["e1"].chunk_id, "dt-ac")
        self.assertIn(("article:other", "page-9"), sections)
        self.assertIn(("article:sample", "page-2"), sections)
        self.assertIn(("article:sample", "page-3"), sections)
        self.assertLessEqual(len(sections), retrieval.EVIDENCE_LIMIT)
        passages = [(item.record["id"], item.section["id"], item.text) for item in fragments.values()]
        self.assertEqual(len(passages), len(set(passages)))


if __name__ == "__main__":
    unittest.main()
