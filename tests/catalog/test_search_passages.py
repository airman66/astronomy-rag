import unittest
from unittest.mock import patch

from app.catalog import search


def _hit(record_id: str, section_id: str, score: float, chunk_id: str | None = None, text: str = "") -> dict:
    row = {
        "record_id": record_id,
        "section_id": section_id,
        "title": "T",
        "excerpt": "E",
        "score": score,
    }
    if chunk_id is not None:
        row["chunk_id"] = chunk_id
        row["evidence_text"] = text
    return row


class PassageCandidatesTest(unittest.TestCase):
    def _patch_vector(self, lexical, semantic):
        return (
            patch.object(search.storage, "lexical_search_snapshot", return_value=(lexical, "sha")),
            patch.object(search.vector, "encode_query", return_value=("idx", [0.0])),
            patch.object(search.vector, "search", return_value=semantic),
            patch.object(search.vector, "rank", return_value=semantic),
            patch.object(search, "count", lambda *_: None),
        )

    def test_flag_off_keeps_previous_shape(self) -> None:
        lexical = [_hit("art:1", "s1", 1.0)]
        semantic = [_hit("art:1", "s1", 0.9, "c1", "text1")]
        patches = self._patch_vector(lexical, semantic)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            results, mode = search.search_with_mode("q", "ru")
        self.assertEqual(mode, "hybrid")
        self.assertNotIn("passages", results[0])
        self.assertEqual(results[0].get("chunk_id"), "c1")

    def test_flag_on_adds_at_most_two_passages(self) -> None:
        lexical = [_hit("art:1", "s1", 1.0)]
        semantic = [
            _hit("art:1", "s1", 0.9, "c1", "text1"),
            _hit("art:1", "s1", 0.85, "dup", "text1"),
            _hit("art:1", "s1", 0.8, "c2", "text2"),
            _hit("art:1", "s1", 0.7, "c3", "text3"),
        ]
        patches = self._patch_vector(lexical, semantic)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            results, _ = search.search_with_mode("q", "ru", passage_candidates=True)
        passages = results[0]["passages"]
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[0]["chunk_id"], "c1")
        self.assertEqual(passages[0]["rank"], 1)
        self.assertEqual(passages[1]["score"], 0.8)
        self.assertEqual(passages[1]["chunk_id"], "c2")
        self.assertEqual(passages[1]["rank"], 3)
        self.assertEqual(results[0]["chunk_id"], "c1")

    def test_flag_on_scoped_uses_same_ranking(self) -> None:
        lexical = [_hit("art:1", "s1", 1.0)]
        semantic = [_hit("art:1", "s1", 0.9, "c1", "text1")]
        patches = self._patch_vector([], semantic)
        with (
            patch.object(search.storage, "lexical_search_snapshot", return_value=(lexical, "sha")),
            patch.object(search.storage, "corpus_version", return_value="sha"),
            patches[1],
            patches[3],
            patches[4],
        ):
            results, mode = search.search_with_mode("q", "ru", record_ids=("art:1",), passage_candidates=True)
        self.assertEqual(mode, "hybrid")
        self.assertEqual(results[0]["passages"][0]["chunk_id"], "c1")

    def test_flag_on_record_ids_keeps_all_section_chunks_and_lexical_sections(self) -> None:
        lexical = [_hit("art:1", "s1", 1.0), _hit("art:1", "s2", 0.5)]
        semantic = [
            _hit("art:1", "s1", 0.9, "c1", "text1"),
            _hit("art:1", "s1", 0.8, "c2", "text2"),
        ]
        patches = self._patch_vector(lexical, semantic)
        with (
            patch.object(
                search.storage, "lexical_search_snapshot", side_effect=[(lexical, "sha"), ([], "sha")]
            ),
            patch.object(search.storage, "corpus_version", return_value="sha"),
            patches[1],
            patch.object(search.vector, "rank", side_effect=[semantic, []]),
            patches[4],
        ):
            results, mode = search.search_with_mode(
                "q", "ru", record_ids=("art:1", "art:2"), passage_candidates=True
            )
        self.assertEqual(mode, "hybrid")
        self.assertEqual([r["section_id"] for r in results], ["s1", "s1", "s2"])
        self.assertEqual(results[0]["chunk_id"], "c1")
        self.assertEqual(results[1]["chunk_id"], "c2")
        self.assertEqual(results[1]["passages"][1]["chunk_id"], "c2")
        self.assertEqual(results[2]["section_id"], "s2")
        self.assertNotIn("chunk_id", results[2])

    def test_flag_off_record_ids_keeps_old_scope_merge(self) -> None:
        lexical = [_hit("art:1", "s1", 1.0), _hit("art:1", "s2", 0.5)]
        semantic = [
            _hit("art:1", "s1", 0.9, "c1", "text1"),
            _hit("art:1", "s1", 0.8, "c2", "text2"),
        ]
        patches = self._patch_vector(lexical, semantic)
        with (
            patches[0],
            patch.object(search.storage, "corpus_version", return_value="sha"),
            patches[1],
            patches[3],
            patches[4],
        ):
            results, mode = search.search_with_mode("q", "ru", record_ids=("art:1",))
        self.assertEqual(mode, "hybrid")
        self.assertNotIn("passages", results[0])
        self.assertEqual([r["section_id"] for r in results], ["s1", "s2"])
        self.assertEqual(results[0]["chunk_id"], "c1")

    def test_fallback_lexical_unaffected_by_flag(self) -> None:
        lexical = [_hit("art:1", "s1", 1.0)]
        patches = self._patch_vector(lexical, [])
        with (
            patches[0],
            patches[1],
            patch.object(search.vector, "search", side_effect=RuntimeError("boom")),
            patches[4],
        ):
            results, mode = search.search_with_mode("q", "ru", passage_candidates=True)
        self.assertEqual(mode, "lexical")
        self.assertEqual(results, lexical)

    def test_assigned_articles_use_their_own_lexical_and_dense_questions_in_one_batch(self):
        def rank(index, embedding, locale, limit, threshold, *, record_id):
            return [_hit(record_id, "page-1", 0.8, record_id + str(embedding[0]), "evidence")]

        with (
            patch.object(search.storage, "corpus_version", return_value="sha"),
            patch.object(search.storage, "lexical_search_snapshot", return_value=([], "sha")) as lexical,
            patch.object(search.vector, "encode_query", return_value=("idx", [0, 1, 2])) as encode,
            patch.object(search.vector, "rank", side_effect=rank),
        ):
            results, mode = search.search_with_mode(
                "both",
                "en",
                record_ids=("a", "b"),
                parts=("one", "two"),
                assigned=True,
                passage_candidates=True,
            )
        self.assertEqual(mode, "hybrid")
        self.assertEqual([c.args[0] for c in lexical.call_args_list], ["one", "two"])
        encode.assert_called_once()
        self.assertEqual(encode.call_args.kwargs["parts"], ("one", "two"))
        self.assertEqual([r["chunk_id"] for r in results], ["a1", "a0", "b2", "b0"])
