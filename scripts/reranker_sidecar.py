"""Serve the optional assistant cross-encoder on a private listener."""

import argparse
import json
import logging
import math
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
MAX_DOCUMENTS = 20
MAX_BODY_BYTES = 2_000_000
LOG = logging.getLogger(__name__)


class RerankerServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], score: Callable[[str, list[str]], list[float]]):
        super().__init__(address, Handler)
        self.score = score
        self.scoring = Lock()


class Handler(BaseHTTPRequestHandler):
    server: RerankerServer

    def setup(self) -> None:
        self.request.settimeout(5)
        super().setup()

    def do_GET(self) -> None:
        if self.path == "/health":
            self._respond(HTTPStatus.OK, {"status": "ok", "model": MODEL, "revision": REVISION})
        else:
            self._respond(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/rerank":
            self._respond(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY_BYTES:
                raise ValueError("Invalid body length")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            query, documents = payload.get("query"), payload.get("documents")
            if (
                not isinstance(query, str) or not query.strip()
                or not isinstance(documents, list) or not 1 <= len(documents) <= MAX_DOCUMENTS
                or any(not isinstance(document, str) or not document.strip() for document in documents)
            ):
                raise ValueError("Invalid question or candidates")
        except (ValueError, OSError):
            self._respond(HTTPStatus.BAD_REQUEST, {"error": "Invalid reranking request"})
            return

        if not self.server.scoring.acquire(blocking=False):
            self._respond(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Reranker busy"})
            return
        try:
            scores = self.server.score(query, documents)
            if len(scores) != len(documents) or not all(math.isfinite(score) for score in scores):
                raise ValueError("Invalid model scores")
        except (RuntimeError, ValueError, TypeError) as exc:
            LOG.warning("Reranker inference failed: %s", type(exc).__name__)
            self._respond(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Reranker inference failed"})
        else:
            self._respond(HTTPStatus.OK, {"scores": scores})
        finally:
            self.server.scoring.release()

    def _respond(self, status: HTTPStatus, result: dict) -> None:
        body = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--download", action="store_true", help="Allow fetching the pinned model")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    import torch
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(2)
    model = CrossEncoder(
        MODEL,
        revision=REVISION,
        max_length=512,
        activation_fn=torch.nn.Identity(),
        trust_remote_code=False,
        local_files_only=not args.download,
        model_kwargs={"use_safetensors": True},
        device="cpu",
    )

    def score(query: str, documents: list[str]) -> list[float]:
        pairs = [(query, document) for document in documents]
        predictions = model.predict(pairs, batch_size=8, show_progress_bar=False)
        return [float(value) for value in predictions.reshape(-1)]

    with RerankerServer((args.host, args.port), score) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
