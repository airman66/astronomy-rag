import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import faiss
import numpy as np

from app.infra.files import checksum
from experiments.embedding_benchmark import current_rerank, encode, run


class EmbeddingBenchmarkTests(unittest.TestCase):
    def test_gemma_server_probe_tolerates_numerical_drift_but_detects_a_change(self):
        model_id, _, _ = encode.MODELS["gemma2"]
        reference = json.loads(encode.GEMMA_REFERENCE.read_bytes())
        correct = np.asarray(reference["embeddings"], dtype="float32")
        drift = correct.copy()
        drift[1][0] += 0.002
        different = np.roll(correct, 1, axis=1)
        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.touch()
            with (
                patch.object(encode.requests, "get") as get,
                patch.object(encode, "gemma_encoder") as encoder,
                patch.object(encode, "checksum", return_value=encode.GEMMA_SHA),
            ):
                get.return_value.json.return_value = {
                    "model_path": str(model),
                    "build_info": "b13007",
                    "default_generation_settings": {"n_ctx": 4096},
                    "total_slots": 2,
                }
                encoder.return_value.side_effect = [
                    correct,
                    drift,
                    different,
                ]
                url = "http://localhost:18736/v1/embeddings"
                server, before = encode.gemma_server_signature(url, model_id, model)
                same_server, warm = encode.gemma_server_signature(url, model_id, model)
                with self.assertRaisesRegex(ValueError, "--pooling mean"):
                    encode.gemma_server_signature(url, model_id, model)
        self.assertEqual(server, same_server)
        self.assertEqual(server["pooling"], "mean")
        self.assertEqual(server["reference_sha256"], checksum(encode.GEMMA_REFERENCE))
        self.assertTrue(encode.same_gemma_probe(before, warm.tolist()))
        self.assertFalse(encode.same_gemma_probe(before, different))
        self.assertFalse(encode.same_gemma_probe(before, None))

    def test_gemma_worker_encodes_questions_with_the_qa_prefix(self):
        question = "Почему происходит затмение?"
        model_id, revision, dimension = encode.MODELS["gemma2"]
        encoder = Mock(return_value=np.ones((1, dimension), dtype="float32"))
        with TemporaryDirectory() as directory:
            request = {
                "arm": "gemma2",
                "gemma_url": "http://localhost:18736/v1/embeddings",
                "server": {"pooling": "mean"},
                "weights_file_bytes": 1,
                "batch_size": 16,
                "output": directory,
                "chunk_ids": [],
                "questions": [question],
            }
            with (
                patch("sys.stdin", StringIO(json.dumps(request))),
                patch.object(encode, "gemma_encoder", return_value=encoder) as start,
            ):
                encode.main()
            report = json.loads((Path(directory) / "encoder.json").read_bytes())

        start.assert_called_once_with(request["gemma_url"], model_id)
        query = [f"task: question answering | query: {question}"]
        self.assertEqual(encoder.call_args_list, [call(query, 1), call(query, 1)])
        self.assertEqual(report["model"]["query_format"], "QuestionAnswering")
        self.assertEqual(report["model"]["revision"], revision)

    def test_qwen_server_signature_requires_the_pinned_gguf(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(b"weights")
            other = Path(directory) / "other.gguf"
            other.write_bytes(b"weights")
            url = "http://localhost:18735/v1/embeddings"
            manifest = {"model_sha256": checksum(model)}
            props = {
                "model_path": str(model),
                "build_info": "b13007",
                "default_generation_settings": {"n_ctx": 4096},
                "total_slots": 1,
            }
            with patch.object(encode.requests, "get") as get:
                get.return_value.json.return_value = props
                server = encode.qwen_server_signature(url, manifest, model)
                self.assertEqual(server["build_info"], "b13007")
                props["model_path"] = str(other)
                with self.assertRaisesRegex(ValueError, "pinned"):
                    encode.qwen_server_signature(url, manifest, model)
                props["model_path"] = str(model)
                with self.assertRaisesRegex(ValueError, "checksum"):
                    encode.qwen_server_signature(url, {"model_sha256": "stale"}, model)

    def test_qwen_pooling_checks_the_document_vectors(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.asarray([[1, 0], [0, 1]], dtype="float32"))
        mapping = [{"chunk_id": "a"}, {"chunk_id": "b"}]
        chunks = {"a": {"search_text": "first"}, "b": {"search_text": "second"}}
        encoder = Mock(side_effect=[[1, 0.002], [0.002, 1], [1, 0], [1, 0]])

        run.check_qwen_pooling(encoder, index, mapping, chunks)
        self.assertEqual(
            encoder.call_args_list,
            [
                call("first", as_query=False),
                call("second", as_query=False),
            ],
        )
        with self.assertRaisesRegex(ValueError, "--pooling last"):
            run.check_qwen_pooling(encoder, index, mapping, chunks)

    def test_bge_rejects_non_cls_pooling(self):
        class Pooling:
            pooling_mode = "mean"

        modules = {
            "torch": Mock(),
            "sentence_transformers": Mock(
                SentenceTransformer=Mock(return_value=[Pooling()])
            ),
            "sentence_transformers.sentence_transformer.modules": Mock(Pooling=Pooling),
        }
        with (
            patch.object(encode, "import_module", side_effect=modules.__getitem__),
            self.assertRaisesRegex(ValueError, "CLS pooling"),
        ):
            model, revision, _ = encode.MODELS["bge-m3"]
            encode.bge_encoder(
                {"device": "cpu", "dtype": "float32", "threads": 1}, model, revision
            )

    def test_prepare_requires_every_question_exactly_once(self):
        questions = {"q1": {}, "q2": {}}
        provenance = {
            "chunks_sha256": "chunks",
            "source_index": {"index_sha256": "a" * 64},
        }
        with (
            TemporaryDirectory() as directory,
            patch.object(
                current_rerank, "replay_inputs", return_value=(questions, provenance)
            ),
        ):
            path = Path(directory) / "candidates.json"
            for ids in (["q1"], ["q1", "q1"], ["q1", "q2", "q2"], ["q1", "bad"]):
                with self.subTest(ids=ids):
                    path.write_text(
                        json.dumps(
                            {
                                **provenance,
                                "semantic_pool": 40,
                                "min_score": -1.0,
                                "arm": "qwen",
                                "index_sha256": provenance["source_index"][
                                    "index_sha256"
                                ],
                                "cases": [{"id": case_id} for case_id in ids],
                            }
                        ),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "exactly once"):
                        current_rerank.prepare([path])

    def test_prepare_checks_source_manifest_and_actual_index_hash(self):
        source_index = {"manifest_sha256": "a" * 64, "index_sha256": "b" * 64}
        provenance = {
            "chunks_sha256": "chunks",
            "source_index": source_index,
            "retrieval_code_sha256": {"app/catalog/search.py": "c" * 64},
        }
        report = {
            **provenance,
            "semantic_pool": 40,
            "min_score": -1.0,
            "arm": "qwen",
            "index_sha256": source_index["index_sha256"],
        }
        with (
            TemporaryDirectory() as directory,
            patch.object(
                current_rerank, "replay_inputs", return_value=({}, provenance)
            ),
        ):
            path = Path(directory) / "candidates.json"
            cases = [
                (
                    {"source_index": {**source_index, "manifest_sha256": "c" * 64}},
                    "source_index",
                ),
                ({"retrieval_code_sha256": None}, "retrieval_code_sha256"),
                ({"index_sha256": "d" * 64}, "Qwen index_sha256"),
                (
                    {"arm": "bge-m3", "index_sha256": None},
                    "missing or invalid index_sha256",
                ),
            ]
            for overrides, error in cases:
                with self.subTest(error=error):
                    path.write_text(
                        json.dumps({**report, **overrides}), encoding="utf-8"
                    )
                    with self.assertRaisesRegex(ValueError, error):
                        current_rerank.prepare([path])

    def test_retrieval_code_sha_changes_when_rrf_changes(self):
        path = "app/catalog/search.py"
        self.assertIn(path, run.RETRIEVAL_CODE_FILES)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / path
            source.parent.mkdir(parents=True)
            source.write_text("RRF_K = 60\n")
            with (
                patch.object(run, "REPO_ROOT", root),
                patch.object(run, "RETRIEVAL_CODE_FILES", (path,)),
            ):
                original = run.retrieval_code_sha256()
                self.assertEqual(original, {path: checksum(source)})
                source.write_text("RRF_K = 30\n")
                self.assertNotEqual(run.retrieval_code_sha256(), original)

    def test_evaluate_rejects_stale_replay_inputs(self):
        provenance = {
            "packing_version": "new packer",
            "chunks_sha256": "new chunks",
            "suite_sha256": {"suite.json": "new suite"},
            "source_index": {"manifest_sha256": "new index manifest"},
            "retrieval_code_sha256": {"app/catalog/search.py": "new search"},
        }
        with patch.object(
            current_rerank, "replay_inputs", return_value=({}, provenance)
        ):
            for key in provenance:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    current_rerank.evaluate({**provenance, key: "stale"}, {})

    def test_evaluate_records_verified_inputs_and_score_metadata(self):
        repo, revision = current_rerank.MODELS["minilm"]
        provenance = {
            "source_index": {"index_sha256": "source"},
            "packing_version": "packer",
            "retrieval_code_sha256": {"app/catalog/search.py": "search digest"},
        }
        arms = {"qwen": {"index_sha256": "index", "sha256": "candidate export"}}
        with TemporaryDirectory() as directory:
            pool_path = Path(directory) / "pools.json"
            score_path = Path(directory) / "minilm.json"
            output = Path(directory) / "result.json"
            pool_path.write_text(json.dumps({**provenance, "arms": arms, "cases": {}}))
            score = {
                "model": "minilm",
                "repo": repo,
                "revision": revision,
                "device": "cpu",
                "dtype": "float32",
                "max_length": 512,
                "batch_size": 2,
                "versions": {"torch": "test-version"},
                "pools_sha256": checksum(pool_path),
                "cases": {},
            }
            score_path.write_text(json.dumps(score))
            argv = [
                "current_rerank",
                "evaluate",
                "--pools",
                str(pool_path),
                "--scores",
                str(score_path),
                "--output",
                str(output),
            ]
            with (
                patch("sys.argv", argv),
                patch.object(
                    current_rerank, "replay_inputs", return_value=({}, provenance)
                ),
            ):
                current_rerank.main()
                result = json.loads(output.read_bytes())
                self.assertEqual(result["pools_sha256"], checksum(pool_path))
                self.assertEqual(result["source_index"], provenance["source_index"])
                self.assertEqual(
                    result["retrieval_code_sha256"], provenance["retrieval_code_sha256"]
                )
                self.assertEqual(result["embedding_arms"], arms)
                self.assertEqual(
                    result["rerankers"]["minilm"]["scores_sha256"], checksum(score_path)
                )
                self.assertEqual(result["rerankers"]["minilm"]["revision"], revision)
                for key in ("pools_sha256", "revision"):
                    with self.subTest(key=key):
                        score_path.write_text(json.dumps({**score, key: "stale"}))
                        with self.assertRaisesRegex(ValueError, "Incompatible"):
                            current_rerank.main()
