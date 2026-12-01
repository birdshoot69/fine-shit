"""A local OpenAI-compatible mock model server: no GPU, no network, no model download.

It stands in for vLLM in three places: the end-to-end test, ``make demo`` and the vLLM teardown
test (which launches ``python -m hackathon_eval.mockserver`` as a real child process and asks it to
ignore SIGTERM so the SIGKILL escalation is actually exercised).

Replies are a pure function of the model name, the prompt and the request's index within that
model's stream, so a run produces identical token counts and identical compliance verdicts every
time. ``team_beta`` is scripted to be sloppy: every fourth request is cut off at max_tokens and
every third reasoning block is left unclosed.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MMLU_MARKER = "Answer the following multiple-choice question"
JSON_KEYS_MARKER = "Return a JSON object with keys"
BULLETS_MARKER = "List exactly 4 fruits"
EXACT_MARKER = "capital of France"

THINK_OPEN = "<think" + ">"
THINK_CLOSE = "</think" + ">"


def scripted_reply(model: str, prompt: str, index: int = 0) -> tuple[str, str]:
    """``(text, finish_reason)`` for one request; deterministic for model, prompt and index."""
    if JSON_KEYS_MARKER in prompt:
        return '{"city": "Paris", "count": 3}', "stop"
    if BULLETS_MARKER in prompt:
        return "- plum\n- kiwi\n- fig\n- yuzu", "stop"
    if EXACT_MARKER in prompt:
        return "Paris", "stop"
    if MMLU_MARKER in prompt:
        if model == "team_beta":
            if index % 4 == 3:
                return "Answer: B", "length"
            if index % 4 == 2:
                return f"{THINK_OPEN}I am still weighing the options. Answer: B", "stop"
            return "Answer: B", "stop"
        return f"{THINK_OPEN}One option is clearly better.{THINK_CLOSE}\nAnswer: A", "stop"
    return "I cannot answer that.", "stop"


class _MockHandler(BaseHTTPRequestHandler):
    server_version = "hackathon-eval-mock/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        return None

    @property
    def models(self) -> list[str]:
        return list(getattr(self.server, "mock_models", ["team_alpha"]))

    def _sequence(self, model: str) -> int:
        counts = getattr(self.server, "request_counts", None)
        lock = getattr(self.server, "request_lock", None)
        if counts is None or lock is None:
            return 0
        with lock:
            index = int(counts.get(model, 0))
            counts[model] = index + 1
        return index

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if self.path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": name, "object": "model"} for name in self.models],
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._send_json(400, {"error": "invalid json"})
            return
        model = str(request.get("model") or self.models[0])
        messages = request.get("messages") or []
        prompt = "\n".join(
            str(message.get("content") or "") for message in messages if isinstance(message, dict)
        )
        text, finish_reason = scripted_reply(model, prompt, self._sequence(model))
        prompt_tokens = max(1, len(prompt.split()))
        completion_tokens = max(1, len(text.split()))
        self._send_json(
            200,
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )


def _build_server(host: str, port: int, models: Sequence[str]) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _MockHandler)
    server.mock_models = list(models)
    server.request_counts = {}
    server.request_lock = threading.Lock()
    server.daemon_threads = True
    return server


class MockModelServer:
    """The mock server as an in-process context manager; ``port=0`` picks a free port."""

    def __init__(
        self, models: Sequence[str] = ("team_alpha",), host: str = "127.0.0.1", port: int = 0
    ) -> None:
        self.models = list(models) or ["team_alpha"]
        self.host = host
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> MockModelServer:
        server = _build_server(self.host, self.port, self.models)
        self._server = server
        self.port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever, name="mock-model-server", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        server, thread = self._server, self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def __enter__(self) -> MockModelServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.stop()
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local OpenAI-compatible mock model server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--model", action="append", dest="models", default=None)
    parser.add_argument(
        "--ignore-sigterm",
        action="store_true",
        help="ignore SIGTERM so a teardown test can prove the SIGKILL escalation",
    )
    parser.add_argument(
        "--spawn-port-holder",
        action="store_true",
        help="bind the port in a grandchild and idle, so killing the process group is required",
    )
    parser.add_argument("--serve-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    models = args.models or ["team_alpha"]

    if args.ignore_sigterm:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)

    if args.spawn_port_holder:
        child_command = [
            sys.executable,
            "-m",
            "hackathon_eval.mockserver",
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--serve-only",
        ]
        for model in models:
            child_command += ["--model", model]
        if args.ignore_sigterm:
            child_command.append("--ignore-sigterm")
        child = subprocess.Popen(child_command)
        print(f"mock: spawned port holder pid={child.pid}", flush=True)
        while True:
            time.sleep(1.0)

    server = _build_server(args.host, args.port, models)
    print(f"mock: serving {models} on {args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
