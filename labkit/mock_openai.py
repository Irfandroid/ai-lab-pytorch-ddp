"""A deterministic OpenAI-compatible server.

Every agent project in this repo is tested against this server, so the test
suite runs with no API key and no network. The policy is intentionally boring:
serve scripted turns in order, per conversation.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_SCENARIO = {
    "turns": [
        {"tool": "$FIRST_TOOL", "arguments": {"query": "$USER"}},
        {"content": "Done. The tool returned a usable result."},
    ]
}


def load_scenario() -> dict:
    path = os.environ.get("LABKIT_MOCK_SCENARIO")
    if not path:
        return DEFAULT_SCENARIO
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _last_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
    return ""


def _all_text(messages: list[dict]) -> str:
    return json.dumps(messages, ensure_ascii=False)


def _conversation_key(messages: list[dict]) -> str:
    first = next((m for m in messages if m.get("role") == "user"), {"content": "empty"})
    blob = json.dumps(first.get("content"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _render(value, user_text: str):
    if isinstance(value, str):
        return value.replace("$USER", user_text)
    if isinstance(value, list):
        return [_render(item, user_text) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, user_text) for key, item in value.items()}
    return value


def build_reply(payload: dict, scenario: dict, turn: int) -> dict:
    messages = payload.get("messages", [])
    tools = payload.get("tools") or []
    user_text = _last_user_text(messages)
    turns = scenario.get("turns") or DEFAULT_SCENARIO["turns"]
    step = turns[min(turn, len(turns) - 1)]

    if "json" in scenario and payload.get("response_format"):
        content = json.dumps(scenario["json"], ensure_ascii=False)
        return {"content": content}

    if "content" in step:
        content = _render(step["content"], user_text)
        return {"content": content}

    if not tools:
        return {"content": "No tools were supplied; answering directly."}

    requested = step.get("tool", "$FIRST_TOOL")
    if requested == "$FIRST_TOOL":
        requested = tools[0]["function"]["name"]

    args = _render(step.get("arguments", {"query": user_text}), user_text)
    return {"tool": requested, "arguments": args}


class MockOpenAI:
    """Thread-hosted OpenAI-compatible endpoint with a deterministic policy."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0, scenario: dict | None = None):
        self.scenario = scenario or load_scenario()
        self._turns: dict[str, int] = {}
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def start(self) -> "MockOpenAI":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> "MockOpenAI":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep pytest output clean
                pass

            def _json(self, status: int, body: dict) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    self._json(200, {"object": "list", "data": [
                        {"id": "labkit-mock", "object": "model", "created": 0, "owned_by": "labkit"}
                    ]})
                    return
                if self.path.rstrip("/") == "/health":
                    self._json(200, {"ok": True})
                    return
                self._json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path.rstrip("/").endswith("/chat/completions"):
                    self._chat(payload)
                    return
                if self.path.rstrip("/").endswith("/responses"):
                    self._responses(payload)
                    return
                self._json(404, {"error": {"message": f"unknown path {self.path}"}})

            def _chat(self, payload: dict):
                messages = payload.get("messages", [])
                key = _conversation_key(messages)
                with outer._lock:
                    turn = outer._turns.get(key, 0)
                    outer._turns[key] = turn + 1
                reply = build_reply(payload, outer.scenario, turn)
                model = payload.get("model", "labkit-mock")
                created = int(time.time())
                message: dict = {"role": "assistant", "content": None}
                finish = "stop"
                if "tool" in reply:
                    message["tool_calls"] = [{
                        "id": f"call_{key}_{turn}",
                        "type": "function",
                        "function": {
                            "name": reply["tool"],
                            "arguments": json.dumps(reply["arguments"], ensure_ascii=False),
                        },
                    }]
                    finish = "tool_calls"
                else:
                    message["content"] = reply["content"]
                body = {
                    "id": f"chatcmpl-{key}-{turn}",
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 16, "total_tokens": 48},
                }
                if payload.get("stream"):
                    self._stream(body, reply)
                    return
                self._json(200, body)

            def _stream(self, body: dict, reply: dict):
                key = body["id"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send(chunk: dict):
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()

                choice = body["choices"][0]
                send({"id": key, "object": "chat.completion.chunk", "created": 0,
                      "model": body["model"],
                      "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
                if "tool" in reply:
                    delta = {"tool_calls": [{"index": 0, "id": choice["message"]["tool_calls"][0]["id"],
                                             "type": "function",
                                             "function": choice["message"]["tool_calls"][0]["function"]}]}
                    send({"id": key, "object": "chat.completion.chunk", "created": 0,
                          "model": body["model"], "choices": [{"index": 0, "delta": delta,
                                                                "finish_reason": None}]})
                else:
                    text = choice["message"]["content"]
                    for piece in [text[i:i + 40] for i in range(0, len(text), 40)] or [""]:
                        send({"id": key, "object": "chat.completion.chunk", "created": 0,
                              "model": body["model"],
                              "choices": [{"index": 0, "delta": {"content": piece},
                                           "finish_reason": None}]})
                send({"id": key, "object": "chat.completion.chunk", "created": 0,
                      "model": body["model"],
                      "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _responses(self, payload: dict):
                """Minimal Responses API so SDKs that default to it still work."""
                text = _last_user_text(payload.get("input", [])) if isinstance(payload.get("input"), list) else ""
                if not text:
                    text = _all_text(payload.get("input", ""))
                self._json(200, {
                    "id": "resp_labkit",
                    "object": "response",
                    "created_at": int(time.time()),
                    "model": payload.get("model", "labkit-mock"),
                    "status": "completed",
                    "output": [{
                        "type": "message",
                        "id": "msg_labkit",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Mock response.", "annotations": []}],
                    }],
                    "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                })

        return Handler


def serve(port: int = 8765) -> None:
    """Run in the foreground, e.g. `python -m labkit.mock_openai`."""
    mock = MockOpenAI(port=port).start()
    print(f"mock OpenAI server on {mock.base_url}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        mock.stop()


if __name__ == "__main__":
    serve(int(os.environ.get("PORT", "8765")))
