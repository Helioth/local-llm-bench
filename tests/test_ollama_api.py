import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from llb_ollama import (OllamaAPIError, PullCancelled, PullControl, PullInterrupted, PullStalled, delete_model,
                        explain_pull_error, normalize_host, pull_model, pull_resuming, same_host,
                        stall_verdict)


class MockOllama(BaseHTTPRequestHandler):
    deleted = []
    pull_events = 0
    disconnected = []
    requests = {}

    def log_message(self, *_args):
        pass

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def _reply_json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = self._read_json()
        if self.path != "/api/pull":
            self._reply_json({"error": "not found"}, 404)
            return
        model = data.get("model", "")
        attempt = type(self).requests[model] = type(self).requests.get(model, 0) + 1
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        # flaky: stuck on the first try, as after a suspend; resumed, it succeeds.
        if model in ("frozen:1b", "crawling:1b", "silent:1b", "endless:1b") or (model == "flaky:1b" and attempt == 1):
            self._stream_forever("frozen:1b" if model == "flaky:1b" else model)
            return
        if model == "resumed:1b":
            self._stream_resumed()
            return
        if model == "missing:1b":
            events = [{"status": "pulling manifest"}, {"error": "model not found"}]
        elif model == "mlx:1b":
            events = [{"status": "pulling manifest"},
                      {"error": "this model requires MLX support, but the MLX runtime is not available"}]
        elif model == "netfail:1b" and attempt == 1:
            events = [{"status": "pulling manifest"}, {"error": "max retries exceeded: Get \"https://r2.example/blob\": "
                                                                "dial tcp: lookup r2.example: no such host"}]
        elif model == "parts:1b":  # weights, image projector, then licence, announced one after the other
            events = [{"status": "pulling manifest"},
                      *({"status": f"pulling {name}", "digest": name, "total": total, "completed": done}
                        for name, total in (("weights", 8000), ("projector", 1990), ("licence", 10))
                        for done in (0, total // 2, total)),
                      {"status": "verifying sha256 digest"}, {"status": "success"}]
        elif model == "broken:1b":
            events = [{"status": "pulling manifest"}]
        else:
            events = [
                {"status": "pulling manifest"},
                {"status": "downloading", "total": 100, "completed": 25},
                {"status": "downloading", "total": 100, "completed": 100},
                {"status": "success"},
            ]
        for event in events:
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()
            type(self).pull_events += 1

    def _stream_forever(self, model):
        """Endless stream, like Ollama restarting its stuck parts; stops when the client leaves."""
        completed = 0
        deadline = time.monotonic() + 20
        try:
            self.wfile.write(b'{"status": "pulling manifest"}\n')
            self.wfile.flush()
            while time.monotonic() < deadline:
                time.sleep(0.03)
                if model == "silent:1b":
                    continue        # headers sent, then nothing more
                completed += {"frozen:1b": 0, "crawling:1b": 10, "endless:1b": 50_000}[model]
                event = {"status": "pulling 20e436143017", "digest": "sha256:20e436143017",
                         "total": 2_244_012_160, "completed": 5_000_000 + completed}
                self.wfile.write((json.dumps(event) + "\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            type(self).disconnected.append(model)
            return
        # Client connected until the end: the test that waits for it will fail on this mark.
        type(self).disconnected.append(model + " (never disconnected)")

    def _stream_resumed(self):
        """Resumed download: Ollama announces the 2 GB already received at once, then moves on at ≈ 1.7 MB/s."""
        total, completed = 2_244_012_160, 2_000_000_000
        for _ in range(50):
            event = {"status": "pulling 20e436143017", "digest": "sha256:20e436143017",
                     "total": total, "completed": completed}
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()
            completed += 50_000
            time.sleep(0.03)
        self.wfile.write(b'{"status": "success"}\n')
        self.wfile.flush()

    def do_DELETE(self):
        data = self._read_json()
        if self.path != "/api/delete":
            self._reply_json({"error": "not found"}, 404)
            return
        model = data.get("model", "")
        if model == "missing:1b":
            self._reply_json({"error": "model not found"}, 404)
        else:
            type(self).deleted.append(model)
            self._reply_json({})


class HostTests(unittest.TestCase):
    def test_every_form_accepted_by_ollama_gives_a_full_address(self):
        for value, expected in (
                (None, "http://127.0.0.1:11434"), ("", "http://127.0.0.1:11434"), ("127.0.0.1", "http://127.0.0.1:11434"),
                ("127.0.0.1:11434", "http://127.0.0.1:11434"), ("0.0.0.0", "http://0.0.0.0:11434"),
                (":8080", "http://127.0.0.1:8080"), ("localhost:11434/", "http://localhost:11434"),
                ("http://127.0.0.1:11434/", "http://127.0.0.1:11434"), ("https://ollama.example/api", "https://ollama.example/api"),
                ("http://machine", "http://machine"), ("::1", "http://[::1]:11434"), ("[::1]:99", "http://[::1]:99")):
            self.assertEqual(normalize_host(value), expected, repr(value))
            self.assertEqual(normalize_host(expected), expected, "already complete")


    def test_the_same_ollama_is_recognised_under_its_other_names(self):
        for first, second in (("localhost", "http://127.0.0.1:11434"), ("http://localhost:11434/", "127.0.0.1"),
                              ("0.0.0.0:8080", ":8080"), ("::1", "LOCALHOST"), ("http://machine", "http://Machine:80")):
            self.assertTrue(same_host(first, second), (first, second))
        for first, second in (("localhost", "localhost:8080"), ("127.0.0.1", "192.168.1.10"), ("https://a", "http://a"),
                              ("http://a/x", "http://a/y"), ("a:port", "127.0.0.1")):
            self.assertFalse(same_host(first, second), (first, second))


class OllamaClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllama)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_pull_streams_each_progress_event(self):
        progress = []
        count = pull_model("granite4.2:3b", progress.append, host=self.host)
        self.assertEqual(count, 4)
        self.assertEqual(len(progress), 4)
        self.assertIn("25.0%", progress[1])
        self.assertIn("100.0%", progress[2])
        self.assertIn("success", progress[3])

    def test_pull_propagates_model_error(self):
        with self.assertRaisesRegex(OllamaAPIError, "model not found"):
            pull_model("missing:1b", host=self.host)

    def test_pull_requires_final_success(self):
        with self.assertRaisesRegex(OllamaAPIError, "without a success confirmation"):
            pull_model("broken:1b", host=self.host)

    def _assert_disconnected(self, model):
        for _ in range(100):
            if model in MockOllama.disconnected:
                return
            time.sleep(0.03)
        self.fail(f"The server did not see {model} disconnect: {MockOllama.disconnected}")

    def test_frozen_download_is_stopped_automatically(self):
        started = time.monotonic()
        with self.assertRaisesRegex(PullStalled, "no data received"):
            pull_model("frozen:1b", host=self.host, stall_seconds=0.6, poll_seconds=0.05)
        self.assertLess(time.monotonic() - started, 3)
        self._assert_disconnected("frozen:1b")

    def test_crawling_download_is_stopped_on_low_throughput(self):
        # Real case: Ollama keeps sending events while the bytes hardly move.
        progress = []
        with self.assertRaisesRegex(PullStalled, "rate too low") as caught:
            pull_model("crawling:1b", progress.append, host=self.host, stall_seconds=30,
                       slow_window=0.6, slow_min_bytes=100_000, poll_seconds=0.05)
        self.assertIn("Ollama keeps the parts", str(caught.exception))
        self.assertTrue(progress)
        self._assert_disconnected("crawling:1b")

    def test_silent_server_is_stopped_even_while_a_read_is_blocked(self):
        started = time.monotonic()
        with self.assertRaisesRegex(PullStalled, "has not started any download"):
            pull_model("silent:1b", host=self.host, stall_seconds=0.5, poll_seconds=0.05)
        self.assertLess(time.monotonic() - started, 3)

    def test_user_cancellation_closes_the_stream_quickly(self):
        control = PullControl()
        progress = []
        timer = threading.Timer(1.4, control.cancel)
        timer.start()
        started = time.monotonic()
        try:
            with self.assertRaisesRegex(PullCancelled, "cancelled"):
                pull_model("endless:1b", progress.append, host=self.host, control=control, poll_seconds=0.05)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - started, 3)
        self.assertTrue(any("MB/s" in line or "kB/s" in line for line in progress), progress[-3:])
        self._assert_disconnected("endless:1b")

    def test_cancel_before_connection_never_downloads(self):
        control = PullControl()
        control.cancel()
        with self.assertRaises(PullCancelled):
            pull_model("granite4.2:3b", host=self.host, control=control)

    def test_stall_verdict_rules(self):
        self.assertIsNone(stall_verdict(100, "waiting", 0, 0, None, stall_seconds=180))
        self.assertIn("has not started any download", stall_verdict(181, "waiting", 0, 0, None, stall_seconds=180))
        self.assertIn("no data", stall_verdict(500, "bytes", 0, 300, None, stall_seconds=180))
        self.assertIsNone(stall_verdict(500, "bytes", 0, 499, 40_000_000))
        slow = stall_verdict(500, "bytes", 0, 499, 12_600_000)
        self.assertIn("12.6 MB in 5 min", slow)
        self.assertIn("42 kB/s", slow)
        # Checking a big model or writing its manifest: no time limit.
        self.assertIsNone(stall_verdict(10_000, "other", 0, 0, 0))

    def test_stalled_download_is_resumed_automatically(self):
        # Real case: a download stuck after a suspend, finished in 71 s once started again.
        resumes = []
        events = pull_resuming("flaky:1b", host=self.host, pause=0.05, stall_seconds=0.6, poll_seconds=0.05,
                               on_resume=lambda *args: resumes.append(args))
        self.assertEqual(events, 4)
        self.assertEqual(len(resumes), 1)
        self.assertEqual(resumes[0][:2], (1, 3))
        self.assertIn("no data received", resumes[0][2])
        self.assertEqual(MockOllama.requests["flaky:1b"], 2)

    def test_network_error_reported_by_ollama_is_resumed(self):
        resumes = []
        with self.assertRaises(PullInterrupted):
            pull_model("netfail:1b", host=self.host)
        MockOllama.requests.pop("netfail:1b")
        self.assertEqual(pull_resuming("netfail:1b", host=self.host, pause=0.01,
                                       on_resume=lambda *args: resumes.append(args)), 4)
        self.assertEqual([args[:2] for args in resumes], [(1, 3)])
        self.assertIn("no such host", resumes[0][2])

    def test_model_errors_are_not_resumed_and_are_explained(self):
        resumes = []
        for model, words in (("mlx:1b", "Mac with an Apple chip"), ("missing:1b", "")):
            with self.assertRaises(OllamaAPIError) as caught:
                pull_resuming(model, host=self.host, pause=0.01, on_resume=lambda *args: resumes.append(args))
            self.assertNotIsInstance(caught.exception, (PullStalled, PullInterrupted))
            if words:
                self.assertIn(words, explain_pull_error(str(caught.exception)))
        self.assertEqual(resumes, [])
        self.assertIn("update Ollama", explain_pull_error(
            "pull model manifest: 412: \nThe model you are attempting to pull requires a newer version of Ollama."))
        self.assertIn("update Ollama", explain_pull_error(
            "model requires ollama version v0.40.24 or newer (current version is v0.40.22)"))
        self.assertEqual(explain_pull_error("model not found"), "")

    def test_resumes_are_bounded(self):
        resumes = []
        with self.assertRaisesRegex(PullStalled, "stopped automatically.*2 automatic resumptions without success"):
            pull_resuming("frozen:1b", host=self.host, resumes=2, pause=0.01, stall_seconds=0.4,
                          poll_seconds=0.05, on_resume=lambda *args: resumes.append(args))
        self.assertEqual([args[:2] for args in resumes], [(1, 2), (2, 2)])

    def test_cancel_during_the_pause_before_a_resume(self):
        controls = []

        def new_control():
            controls.append(PullControl())
            return controls[-1]

        def cancel_soon(*_args):
            threading.Timer(0.2, lambda: controls[-1].cancel()).start()

        started = time.monotonic()
        with self.assertRaisesRegex(PullCancelled, "cancelled before it resumed"):
            pull_resuming("frozen:1b", host=self.host, pause=30, stall_seconds=0.4, poll_seconds=0.05,
                          new_control=new_control, on_resume=cancel_soon)
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(len(controls), 2)

    def test_bytes_already_received_are_not_shown_as_throughput(self):
        progress = []
        pull_model("resumed:1b", progress.append, host=self.host)
        rates = [line.rsplit("— ", 1)[1] for line in progress if line.endswith("/s")]
        self.assertTrue(rates, progress[-3:])
        # ≈ 1.7 MB/s: the 2 GB already received must not count as received just now (≈ 1,000 MB/s).
        self.assertTrue(all(rate.endswith("kB/s") or float(rate.split()[0]) < 10 for rate in rates), rates)

    def percents(self, model, **options):
        lines = []
        pull_model(model, lines.append, host=self.host, **options)
        return [float(line.split(" — ")[2].rstrip("%")) for line in lines if "%" in line]

    def test_progress_covers_every_file_of_the_model(self):
        # The first file alone must not reach 100%: the interface would then stay at 99% during the others.
        self.assertEqual(self.percents("parts:1b", expected_bytes=10_000),
                         [0.0, 40.0, 80.0, 80.0, 90.0, 99.9, 99.9, 100.0, 100.0])

    def test_progress_without_a_reliable_size_stays_within_bounds(self):
        for expected in (0, 5_000, 20_000):
            values = self.percents("parts:1b", expected_bytes=expected)
            self.assertTrue(all(0 <= value <= 100 for value in values), values)
            self.assertEqual(values[-1], 100.0 if expected <= 10_000 else 50.0)
        self.assertEqual(self.percents("granite4.2:3b"), [25.0, 100.0], "model made of a single file")

    def test_unreachable_ollama_is_reported(self):
        with self.assertRaisesRegex(OllamaAPIError, "Cannot connect to Ollama"):
            pull_model("granite4.2:3b", host="http://127.0.0.1:9")

    def test_cancel_after_the_confirmation_does_not_hide_an_installed_model(self):
        control = PullControl()

        def cancel_at_the_end(line):
            if "success" in line:
                control.cancel()

        self.assertGreater(pull_model("qwen3:4b", on_progress=cancel_at_the_end, host=self.host, control=control), 0)

    def test_a_silent_deletion_is_reported_in_plain_words(self):
        with mock.patch("llb_ollama.urlopen", side_effect=TimeoutError("timed out")), \
                self.assertRaisesRegex(OllamaAPIError, "did not confirm the deletion of qwen3:4b"):
            delete_model("qwen3:4b", host=self.host)

    def test_delete_uses_api_and_model_name(self):
        delete_model("granite4.2:3b", host=self.host)
        self.assertEqual(MockOllama.deleted[-1], "granite4.2:3b")

    def test_delete_reports_http_error(self):
        with self.assertRaisesRegex(OllamaAPIError, "model not found"):
            delete_model("missing:1b", host=self.host)


if __name__ == "__main__":
    unittest.main()
