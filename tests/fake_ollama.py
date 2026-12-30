"""Fake Ollama server for the tests: same routes as the real one, immediate answers, no real measurement."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOllama:
    """models: {name: options}. Options: thinking (declared capability), capabilities (the whole list; without
    “completion”, conversations are refused as by Ollama), broken (refuses to load), size (bytes), digest. delay: duration of each answer, in seconds. stop_after: cuts the service after
    this number of answers, like Ollama being stopped in the middle of a test."""

    def __init__(self, models, delay=0.0, stop_after=None, port=0):
        self.models = {name: dict(options or {}) for name, options in models.items()}
        self.delay, self.stop_after = delay, stop_after
        self.loaded, self.chats = [], []
        self.downloads = threading.Event()  # to be set to let the downloads finish
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.host = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def capabilities(self, model):
        options = self.models[model]
        return options.get("capabilities") or ["completion"] + (["thinking"] if options.get("thinking") else [])

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def _handler(fake):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def reply(self, payload, status=200):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/api/version":
                    self.reply({"version": "0.0.0-test"})
                elif self.path == "/api/tags":
                    self.reply({"models": [
                        {"name": name, "model": name, "digest": options.get("digest", "sha256:" + name.replace(":", "-")),
                         "size": options.get("size", 1_000_000_000), "modified_at": "2026-12-01T00:00:00Z",
                         "capabilities": fake.capabilities(name)}
                        for name, options in fake.models.items()]})
                elif self.path == "/api/ps":
                    self.reply({"models": [{"name": name, "size": 10 ** 9, "size_vram": 0} for name in fake.loaded]})
                else:
                    self.reply({"error": "unknown route"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                model = body.get("model")
                if self.path == "/api/pull":
                    self.pull(model)
                elif model not in fake.models:
                    self.reply({"error": f"model '{model}' not found"}, 404)
                elif self.path == "/api/show":
                    self.reply({"details": {}, "capabilities": fake.capabilities(model)})
                elif self.path == "/api/generate":  # keep_alive 0: unload
                    with fake.lock:
                        fake.loaded = [name for name in fake.loaded if name != model]
                    self.reply({"done": True})
                elif "completion" not in fake.capabilities(model):
                    self.reply({"error": f'"{model}" does not support chat'}, 400)
                elif fake.models[model].get("broken"):
                    self.reply({"error": "model requires more system memory than is available"}, 500)
                else:
                    self.chat(model, body)

            def pull(self, model):
                """Downloads slowly until downloads.set(), or until the client gives up."""
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                done = 0
                try:
                    while not fake.downloads.wait(0.05):
                        done += 1
                        self.event(status="pulling", digest="sha256:x", total=10 ** 6, completed=done)
                    fake.models[model] = {}
                    self.event(status="success")
                except OSError:
                    pass  # download cancelled

            def event(self, **values):
                self.wfile.write(json.dumps(values).encode() + b"\n")
                self.wfile.flush()

            def chat(self, model, body):
                with fake.lock:
                    if model not in fake.loaded:
                        fake.loaded.append(model)
                    fake.chats.append((model, body["messages"][-1]["content"][:60]))
                    last = fake.stop_after is not None and len(fake.chats) >= fake.stop_after
                time.sleep(fake.delay)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for word in ("Answer", ":", " 42", ".", " End"):
                    self.wfile.write(json.dumps({"message": {"content": word}, "done": False}).encode() + b"\n")
                self.wfile.write(json.dumps({
                    "done": True, "done_reason": "stop", "eval_count": 50, "eval_duration": 2_500_000_000,
                    "prompt_eval_count": 60, "prompt_eval_duration": 1_000_000_000, "load_duration": 10_000_000,
                }).encode() + b"\n")
                if last:
                    threading.Thread(target=fake.close, daemon=True).start()
        return Handler
