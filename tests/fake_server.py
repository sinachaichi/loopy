"""A tiny OpenAI-compatible server on 127.0.0.1 that plays scripted replies."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tests.sse import sse


class FakeOpenAI:
    def __init__(self, replies: list[list[dict[str, Any]]], api_key: str) -> None:
        self.replies = replies
        self.api_key = api_key
        self.requests: list[dict[str, Any]] = []

    def handle(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers["Content-Length"])
        body = json.loads(handler.rfile.read(length))
        self.requests.append(body)
        if handler.path != "/v1/chat/completions":
            self._send(handler, 404, b'{"error": "not found"}', "application/json")
        elif handler.headers["Authorization"] != f"Bearer {self.api_key}":
            error = b'{"error": {"message": "invalid api key"}}'
            self._send(handler, 401, error, "application/json")
        else:
            self._send(handler, 200, sse(*self.replies.pop(0)), "text/event-stream")

    def _send(
        self, handler: BaseHTTPRequestHandler, status: int, body: bytes, kind: str
    ) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", kind)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)


@contextmanager
def serve(fake: FakeOpenAI) -> Iterator[str]:
    """Run the server in a thread and yield its base URL."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            fake.handle(self)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
