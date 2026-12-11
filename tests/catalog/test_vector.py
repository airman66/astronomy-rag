"""The active FAISS generation and the encoder must use the same contract."""

import json
import unittest
from unittest.mock import patch

import faiss
import numpy as np

from app.catalog import bge, search, storage, vector
from app.catalog import index as index_files
from app.catalog.corpus import SearchChunk, corpus_digest
from tests.catalog.fixtures import bind_vector_index, embedding_payload, seed_vector_index
from tests.support.catalog import make_term, temporary_dir, use_catalog, use_vector_root, write_term


class RankFusionTests(unittest.TestCase):
    def test_multiple_vector_chunks_do_not_outvote_an_agreement_between_searches(self):
        agreed = {"record_id": "term:1", "section_id": "definition"}
        repeated = {"record_id": "article:other", "section_id": "overview"}
        semantic = [
            {**repeated, "chunk_id": "first", "evidence_text": "First passage"},
            {**repeated, "chunk_id": "second", "evidence_text": "Second passage"},
            {**agreed, "chunk_id": "agreed", "evidence_text": "Definition"},
        ]
        with (
            patch.object(storage, "lexical_search_snapshot", return_value=([agreed], "test-corpus")),
            patch.object(vector, "search", return_value=semantic),
        ):
            results, mode = search.search_with_mode("definition", "en")
        self.assertEqual(mode, "hybrid")
        self.assertEqual([row["chunk_id"] for row in results], ["agreed", "first"])


class CorpusSnapshotTests(unittest.TestCase):
    def test_sqlite_replacement_during_search_never_fuses_different_corpora(self):
        root = use_catalog(self)
        seed_vector_index(root)
        write_term(root, make_term(1, "Sun", "Солнце", "Moon.", "Луна."))
        storage.build_database(root, storage.DB)
        (root / "processed/terms/1.json").unlink()
        write_term(root, make_term(2, "Moon", "Луна", "Satellite.", "Спутник."))
        replacement = root / "replacement.db"
        storage.build_database(root, replacement)
        bind_vector_index(root, corpus_digest(root))
        original_load = vector.load

        def load_after_replacement():
            if replacement.exists():
                replacement.replace(storage.DB)
            return original_load()

        with (
            patch.object(storage, "READ_ONLY", True),
            patch.object(bge, "_post", return_value=embedding_payload(1)) as post,
            patch.object(vector, "load", side_effect=load_after_replacement),
        ):
            hits, mode = search.search_with_mode("Луна", "ru", limit=1)
            self.assertEqual(mode, "lexical")
            self.assertEqual({hit["record_id"] for hit in hits}, {"term:1"})
            post.assert_not_called()

            hits, mode = search.search_with_mode("Луна", "ru", limit=1)
            self.assertEqual(mode, "hybrid")
            self.assertEqual({hit["record_id"] for hit in hits}, {"term:2"})


class VectorContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = temporary_dir(self)
        use_vector_root(self, self.root)
        seed_vector_index(self.root)

    def test_query_is_encoded_once_without_a_prefix(self):
        with (
            patch.object(storage, "corpus_version", return_value="test-corpus"),
            patch.object(bge, "_post", return_value=embedding_payload(0)) as post,
        ):
            result = vector.search("Что такое Солнце?", "ru", 2)
        self.assertEqual(result[0]["record_id"], "term:1")
        post.assert_called_once_with("embeddings", {"texts": ["Что такое Солнце?"]}, bge.query_timeout())

    def test_checked_generation_is_rejected_if_replaced_with_legacy_manifest(self):
        vector.load()
        path = self.root / "index/index-manifest.json"
        payload = json.loads(path.read_text())
        payload["schema_version"] = 1
        path.write_text(json.dumps(payload))
        self.assertIsNone(vector.loaded_generation())
        self.assertIsNone(vector.current())
        with self.assertRaisesRegex(ValueError, "pinned BGE configuration"):
            vector.load()

    def test_failed_generation_is_retried_when_index_file_is_repaired(self):
        path = self.root / "index/vector-map.json"
        intact = path.read_bytes()
        path.write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            vector.load()
        with patch.object(index_files, "checksum", wraps=index_files.checksum) as checksum:
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                vector.load()
            checksum.assert_not_called()
        path.write_bytes(intact)
        self.assertIsNotNone(vector.load())

    def test_file_replaced_during_load_is_not_admitted(self):
        path = self.root / "index/vector-map.json"
        original_read = index_files.read_chunks

        def replace_mapping(chunks):
            replacement = path.with_suffix(".tmp")
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
            return original_read(chunks)

        with patch.object(index_files, "read_chunks", side_effect=replace_mapping):
            with self.assertRaisesRegex(ValueError, "artifacts changed during loading"):
                vector.load()
        self.assertIsNone(vector.loaded_generation())
        self.assertIsNotNone(vector.load())

    def test_online_queries_require_and_lose_proof_of_matching_weights(self):
        with patch.object(bge, "_post", return_value=embedding_payload(0)) as post:
            with self.assertRaisesRegex(ValueError, "probe does not match"):
                vector.probe("test-corpus")
            with self.assertRaises(bge.SemanticUnavailable):
                vector.encode_query("звезда", "test-corpus", allow_index_load=False)
            post.assert_called_once()
        with patch.object(bge, "_post", return_value=embedding_payload(1)):
            self.assertEqual(vector.probe("test-corpus"), vector.loaded_generation())
            self.assertIsNotNone(vector.current())
            vector.encode_query("звезда", "test-corpus", allow_index_load=False)
        with patch.object(bge, "_post", return_value=embedding_payload(0)):
            with self.assertRaisesRegex(ValueError, "probe does not match"):
                vector.probe("test-corpus")
            self.assertIsNone(vector.current())
            with self.assertRaises(bge.SemanticUnavailable):
                vector.encode_query("звезда", "test-corpus", allow_index_load=False)


class VectorScopeTests(unittest.TestCase):
    def test_filtering_by_article_and_language_precedes_top_k(self):
        index = faiss.IndexFlatIP(3)
        query = np.array([[1.0, 0, 0]], dtype=np.float32)
        index.add(np.array([[1, 0, 0], [1, 0, 0], [0.8, 0.6, 0]], dtype=np.float32))
        chunks: dict[str, SearchChunk] = {
            str(i): {
                "id": str(i),
                "locale": locale,
                "record_id": article,
                "section_id": "overview",
                "kind": "article",
                "title": "Star",
                "text": "A star",
                "url": "/article",
                "review_status": "draft",
            }
            for i, (locale, article) in enumerate(
                (
                    ("en", "article:wanted"),
                    ("ru", "article:other"),
                    ("ru", "article:wanted"),
                )
            )
        }
        mapping = [{"chunk_id": str(i)} for i in range(len(chunks))]
        hits = vector.rank_chunks(index, mapping, chunks, query, "ru", 1, -1.0, record_id="article:wanted")
        self.assertEqual([item["chunk_id"] for item in hits], ["2"])

    def test_two_requested_articles_share_one_embedding_and_keep_local_sections(self):
        root = use_catalog(self)
        seed_vector_index(root)
        write_term(root, make_term(1, "Sun", "Солнце", "A star.", "Звезда."))
        storage.build_database(root, storage.DB)
        bind_vector_index(root, corpus_digest(root))
        ids = ("article:first", "article:second")
        lex = [{"record_id": ids[0], "section_id": "local"}]
        dense = [{"record_id": ids[1], "section_id": "dense"}]
        corpus = corpus_digest(root)
        with (
            patch.object(bge, "_post", return_value=embedding_payload(0)) as post,
            patch.object(storage, "lexical_search_snapshot", side_effect=[(lex, corpus), ([], corpus)]),
            patch.object(vector, "rank", side_effect=[[], dense]) as rank,
        ):
            hits, mode = search.search_with_mode("звезда", "ru", record_ids=ids)
        self.assertEqual((hits, mode), (lex + dense, "hybrid"))
        post.assert_called_once()
        self.assertEqual([call.kwargs["record_id"] for call in rank.call_args_list], list(ids))
