import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import faiss
import numpy as np

from app.infra.files import checksum
from experiments.embedding_benchmark import current_rerank, encode, run


class EmbeddingBenchmarkTests(unittest.TestCase):
    def test_gemma_server_probe_tolerates_numerical_drift_but_detects_a_change(self):
        model_id, _, dimension = encode.MODELS["gemma2"]
        first = [1.0, *([0.0] * (dimension - 1))]
        drift = [1.0, 0.002, *([0.0] * (dimension - 2))]
        second = [0.0, 1.0, *([0.0] * (dimension - 2))]
        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.touch()
            with (
                patch.object(encode.requests, "get") as get,
                patch.object(encode, "gemma_encoder") as encoder,
            ):
                get.return_value.json.return_value = {
                    "model_path": str(model),
                    "build_info": "b13007",
                    "default_generation_settings": {"n_ctx": 4096},
                    "total_slots": 2,
                }
                encoder.return_value.side_effect = [
                    [first, first],
                    [first, drift],
                    [first, second],
                ]
                url = "http://localhost:18736/v1/embeddings"
                server, before = encode.gemma_server_signature(url, model_id, model)
                same_server, warm = encode.gemma_server_signature(url, model_id, model)
                _, different = encode.gemma_server_signature(url, model_id, model)
        self.assertEqual(server, same_server)
        self.assertTrue(encode.same_gemma_probe(before, warm.tolist()))
        self.assertFalse(encode.same_gemma_probe(before, different))
        self.assertFalse(encode.same_gemma_probe(before, None))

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
        provenance = {"chunks_sha256": "chunks", "source_index": source_index}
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

    def test_evaluate_rejects_stale_replay_inputs(self):
        provenance = {
            "packing_version": "new packer",
            "chunks_sha256": "new chunks",
            "suite_sha256": {"suite.json": "new suite"},
            "source_index": {"manifest_sha256": "new index manifest"},
        }
        with patch.object(
            current_rerank, "replay_inputs", return_value=({}, provenance)
        ):
            for key in provenance:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    current_rerank.evaluate({**provenance, key: "stale"}, {})
