"""Serve deterministic local Chat Completions for the Docker smoke test."""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class SmokeProvider(BaseHTTPRequestHandler):
    """Reply with a valid general answer or delay the synthetic timeout case."""

    def do_POST(self) -> None:
        """Handle a bounded Chat Completions fixture request."""
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 100_000:
            self.send_error(400)
            return
        request = self.rfile.read(size)
        if b"slow-smoke-case" in request:
            time.sleep(3)
        completion: dict[str, object] = {
            "mode": "general",
            "coverage": "complete",
            "article_fallback": "default",
            "article_reference": None,
            "definition_id": None,
            "blocks": [{"text": "Gravity keeps planets in orbit.", "evidence_ids": []}],
        }
        payload = json.dumps(
            {
                "model": "smoke-model",
                "choices": [{"message": {"content": json.dumps(completion)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            }
        ).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            # The assistant cancels the HTTP call when its deadline expires.
            pass


def main() -> None:
    """Run the test provider on the isolated Compose network."""
    with ThreadingHTTPServer(("0.0.0.0", 8080), SmokeProvider) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
