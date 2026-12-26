"""本地假 OpenAI 兼容服务，用于离线测试 LLM 评委。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        return

    def _send(self, status: int, payload: Dict[str, object]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        srv = self.server  # type: ignore[assignment]
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": srv.model_id, "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        srv = self.server  # type: ignore[assignment]
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            body = {}
        srv.requests.append(
            {
                "path": self.path,
                "body": body,
                "auth": self.headers.get("Authorization"),
            }
        )
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        if srv.http_status != 200:
            self._send(srv.http_status, {"error": "mock failure"})
            return
        idx = min(srv.call_count, max(0, len(srv.responses) - 1))
        content = srv.responses[idx] if srv.responses else "{}"
        srv.call_count += 1
        self.server.call_count = srv.call_count
        message = {"role": "assistant", "content": content}
        if srv.reasoning:
            message["reasoning_content"] = srv.reasoning
        self._send(
            200,
            {
                "id": "mock-chatcmpl",
                "object": "chat.completion",
                "model": srv.model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "stop",
                    }
                ],
            },
        )


class MockLLMServer:
    def __init__(
        self,
        responses: Optional[List[str]] = None,
        model_id: str = "mock-model",
        http_status: int = 200,
        reasoning: str = "",
    ) -> None:
        self.responses = list(responses) if responses is not None else []
        self.model_id = model_id
        self.http_status = http_status
        self.reasoning = reasoning
        self.requests: List[Dict[str, object]] = []
        self.call_count = 0
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return "http://%s:%d/v1" % (host, port)

    def __enter__(self) -> "MockLLMServer":
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        httpd.model_id = self.model_id  # type: ignore[attr-defined]
        httpd.responses = self.responses  # type: ignore[attr-defined]
        httpd.http_status = self.http_status  # type: ignore[attr-defined]
        httpd.reasoning = self.reasoning  # type: ignore[attr-defined]
        httpd.requests = self.requests  # type: ignore[attr-defined]
        httpd.call_count = 0  # type: ignore[attr-defined]
        self._httpd = httpd
        self._call_httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def call_count_now(self) -> int:
        return int(getattr(self._call_httpd, "call_count", self.call_count))

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
