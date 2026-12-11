"""PERF-01: the BGE client reuses connections and closes them on shutdown."""

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from app.catalog import bge, search
from app.catalog.embedding import ENCODING, RERANKER, RERANKER_REVISION
from app.infra.config import load_env


def unit_vector() -> list[float]:
    return [1.0] + [0.0] * (int(ENCODING["dimension"]) - 1)


class PostHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    ports: set[int] = set()
    requests = 0
    busy = False
    failing = False
    gate: threading.Barrier | None = None
    lock = threading.Lock()

    def do_POST(self) -> None:
        received = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(received)
        with self.lock:
            type(self).requests += 1
            type(self).ports.add(self.client_address[1])
        gate = type(self).gate
        if gate is not None:
            gate.wait(timeout=5)
        if type(self).busy:
            status, payload = 429, b'{"detail": "busy"}'
        elif type(self).failing:
            status, payload = 500, b'{"detail": "failed"}'
        else:
            status, payload = 200, json.dumps({"encoding": ENCODING, "vectors": [unit_vector()]}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class BgeClientTests(unittest.TestCase):
    def setUp(self) -> None:
        PostHandler.ports, PostHandler.requests, PostHandler.busy, PostHandler.failing = (
            set(),
            0,
            False,
            False,
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), PostHandler)
        PostHandler.gate = None
        self.addCleanup(setattr, PostHandler, "gate", None)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(bge.close)
        self.enterContext(
            patch.dict("os.environ", {"BGE_URL": f"http://127.0.0.1:{self.server.server_address[1]}"})
        )

    def test_sequential_encodes_share_one_connection_and_close_on_shutdown(self):
        with bge.Client() as client:
            for _ in range(8):
                self.assertEqual(bge.encode_with(client, ["star"]).shape, (1, ENCODING["dimension"]))
            self.assertEqual(PostHandler.requests, 8)
            self.assertEqual(len(PostHandler.ports), 1)
        self.assertTrue(client.closed)

    def test_parallel_encodes_reuse_the_same_pool(self):
        size = 4
        PostHandler.gate = threading.Barrier(size)
        with bge.Client() as client, ThreadPoolExecutor(size) as workers:
            for _ in range(2):
                shapes = list(workers.map(lambda _: bge.encode_with(client, ["star"]).shape, range(size)))
                self.assertEqual(shapes, [(1, ENCODING["dimension"])] * size)
            self.assertEqual(len(PostHandler.ports), size)
            self.assertEqual(PostHandler.requests, size * 2)

    def test_busy_and_failures_surface_without_reopening_per_call(self):
        with bge.Client() as client:
            PostHandler.busy = True
            with self.assertRaises(bge.EmbeddingBusy):
                bge.encode_with(client, ["star"])
            PostHandler.busy = False
            PostHandler.failing = True
            with self.assertRaises(bge.SemanticUnavailable):
                bge.encode_with(client, ["star"])
            PostHandler.failing = False
            self.assertEqual(bge.encode_with(client, ["star"]).shape, (1, ENCODING["dimension"]))
            self.assertEqual(len(PostHandler.ports), 1)

    def test_requests_after_close_are_refused_until_reopened(self):
        client = bge.Client()
        self.enterContext(client)
        self.assertEqual(bge.encode_with(client, ["star"]).shape, (1, ENCODING["dimension"]))
        client.close()
        self.assertTrue(client.closed)
        with self.assertRaises(bge.EmbeddingUnavailable):
            bge.encode_with(client, ["star"])
        client.reopen()
        self.assertFalse(client.closed)
        self.assertEqual(bge.encode_with(client, ["star"]).shape, (1, ENCODING["dimension"]))
        self.assertEqual(PostHandler.requests, 2)

    def test_module_level_encode_keeps_the_single_request_contract(self):
        before = PostHandler.requests
        vectors = bge.encode(["star"], timeout=3.0)
        self.assertEqual(vectors.shape, (1, ENCODING["dimension"]))
        self.assertEqual(PostHandler.requests, before + 1)

    def test_rerank_is_unavailable_by_default(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(bge.rerank("star", ["a", "b"]))

    def test_environment_loaded_after_import_controls_both_requests(self):
        hits = [{"title": "a", "excerpt": "A"}, {"title": "b", "excerpt": "B"}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "eval.env"
            path.write_text("EMBEDDING_TIMEOUT=42\nBGE_RERANK=1\nBGE_RERANK_TIMEOUT=60\n")
            with (
                patch.dict("os.environ", {}, clear=True),
                patch.object(
                    bge,
                    "_post",
                    side_effect=[
                        {"encoding": ENCODING, "vectors": [unit_vector()]},
                        {"model": RERANKER, "revision": RERANKER_REVISION, "scores": [0.1, 0.9]},
                    ],
                ) as post,
            ):
                load_env(path)
                bge.encode(["star"])
                self.assertEqual(search.rerank_candidates("star", hits), list(reversed(hits)))
        self.assertEqual([call.args[2] for call in post.call_args_list], [42.0, 60.0])
