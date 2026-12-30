"""Complete engine against a fake Ollama server: order of the steps, resuming and failures."""
import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import bench_localllm as engine
import llb_queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from fake_ollama import FakeOllama  # noqa: E402

# The real engine, but without waiting a minute for a stopped Ollama to come back. The option
# --quiet-wait 0 turns off the wait for a quiet machine: changing QUIET_WAIT_MINUTES here would rewrite
# the description.md of the repository, which the engine generates again at each run.
LAUNCHER = "import sys, bench_localllm as engine; engine.OLLAMA_WAIT_S = 1; sys.exit(engine.main())"
DESCRIPTION = ROOT / "description.md"


class EngineRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.description = DESCRIPTION.read_bytes()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def command(self, server, *options):
        return [sys.executable, "-c", LAUNCHER, "--host", server.host, "-y", "--quiet-wait", "0",
                *map(str, options)]

    def run_engine(self, server, *options, expected=0, env=None):
        result = subprocess.run(self.command(server, *options), cwd=ROOT, capture_output=True, text=True, timeout=120,
                                env=env)
        self.assertEqual(result.returncode, expected, (result.stdout + result.stderr)[-3000:])
        self.assertDescriptionUnchanged()
        return result.stdout

    def assertDescriptionUnchanged(self):
        if DESCRIPTION.read_bytes() != self.description:
            DESCRIPTION.write_bytes(self.description)
            self.fail("The tested engine rewrote description.md (put back as it was): a test changes a setting "
                      "that appears in the protocol, or description.md is no longer what the engine writes.")

    def test_repository_description_is_the_protocol_the_engine_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            written = Path(folder) / "description.md"
            engine.write_test_descriptions(engine.build_tasks(False), [str(written)])
            self.assertEqual(written.read_text(encoding="utf-8"), DESCRIPTION.read_text(encoding="utf-8"),
                             "description.md is no longer the protocol the engine writes: generate it again")

    def test_a_download_announced_by_the_interface_is_noted_in_every_measure(self):
        # Ollama, which downloads, is left out of the load of the other programs; the interface announces
        # the download, and a speed measured during it is pointed out.
        folder, marker = self.root / "test-download", self.root / "download.json"
        marker.write_text(json.dumps({"model": "gemma3:12b", "pid": os.getpid()}), encoding="utf-8")
        env = {**os.environ, "LLB_DOWNLOAD_MARKER": str(marker)}
        with FakeOllama({"a:1b": {}}) as server:
            self.run_engine(server, "--models", "a:1b", "--run-dir", folder, "--phases", "speed", env=env)
        speed = [record for record in self.records(folder) if record["phase"] == "speed"]
        self.assertTrue(speed and all(record["download"] == "gemma3:12b" for record in speed))
        state = llb_queue.read_state(folder)
        self.assertEqual(state["speed_disturbance"]["download"], "gemma3:12b")
        self.assertIn("Ollama download of gemma3:12b in progress during", (folder / "report.md").read_text(encoding="utf-8"))

    @staticmethod
    def records(folder):
        return list(llb_queue.read_records(folder))

    @staticmethod
    def events(output):
        return [json.loads(line.split(" ", 1)[1]) for line in output.splitlines() if line.startswith("@@LLB_PROGRESS ")]

    def test_one_model_runs_speed_context_quality_then_speed_again(self):
        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {"thinking": True}}) as server:
            output = self.run_engine(server, "--models", "a:1b", "--run-dir", folder)
        records = self.records(folder)
        self.assertEqual(len(records), llb_queue.FULL_TEST)
        order = []
        for record in records:
            step = (record["phase"], record.get("pass_number"))
            if not order or order[-1] != step:
                order.append(step)
        self.assertEqual(order, [("speed", 1), ("ctx", None), ("quality", None), ("speed", 2)])
        state = llb_queue.read_state(folder)
        self.assertEqual((state["status"], state["models"], state["thinking_models"], state["speed_gap"]),
                         ("completed", ["a:1b"], ["a:1b"], 0.0))
        # Each measurement records the load of the other programs; the result depends on the test machine.
        speed = [record for record in records if record["phase"] in ("speed", "ctx")]
        self.assertTrue(all(isinstance(record["foreign_cpu"], float) for record in speed))
        self.assertIn("speed_disturbance", state)
        with (folder / "summary.csv").open(encoding="utf-8") as handle:
            summary = {row[0]: row[1:] for row in csv.reader(handle)}
        self.assertEqual(summary["metric"], ["a:1b"])
        self.assertEqual(len(summary["composite"]), 1)
        report = (folder / "report.md").read_text(encoding="utf-8")
        self.assertIn("## 5. SCORES", report)
        for absent in ("RECOMMENDED", "Sensitivity to the weights", "Against "):
            self.assertNotIn(absent, report)
        self.assertIn("# Answers to the failed tests", (folder / "answers.md").read_text(encoding="utf-8"))
        self.assertFalse((folder / "side_by_side.md").exists())
        # New analysis of a single model: same files, old ones kept aside, no call to Ollama.
        engine.reanalyse_campaign(folder, engine.parse_weights(engine.DEFAULT_WEIGHTS))
        saved = next(folder.glob("before-reanalysis-*"))
        self.assertEqual({path.name for path in saved.iterdir()}, {"report.md", "summary.csv", "answers.md", "description.md"})
        self.assertIn("## 5. SCORES", (folder / "report.md").read_text(encoding="utf-8"))
        events = self.events(output)
        self.assertEqual((events[0]["completed_measures"], events[0]["total_measures"]), (0, 110))
        self.assertEqual((events[-1]["state"], events[-1]["completed_measures"], events[-1]["fraction"]), ("finished", 110, 1.0))

    def test_stop_then_resume_redoes_nothing_and_skips_finished_steps(self):
        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {}}, delay=0.02) as server:
            process = subprocess.Popen(self.command(server, "--models", "a:1b", "--run-dir", folder),
                                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 60
            while len(self.records(folder)) < 30 and time.monotonic() < deadline:
                time.sleep(0.05)
            process.send_signal(signal.SIGINT)
            self.assertEqual(process.wait(30), engine.EXIT_INTERRUPTED)
            before = self.records(folder)
            self.assertGreaterEqual(len(before), 30)
            self.assertLess(len(before), 110)
            self.assertEqual(llb_queue.read_state(folder)["status"], "interrupted")
            server.delay, server.chats = 0, []
            output = self.run_engine(server, "--resume", folder)
        self.assertEqual(self.records(folder)[:len(before)], before)
        self.assertEqual(len({record["key"] for record in self.records(folder)}), 110)
        self.assertEqual(len(self.records(folder)), 110, "no measurement is made again")
        self.assertIn("Already measured: speed, pass 1.", output)
        # At most 3 warm-ups: the step already complete did not load the model again.
        self.assertLessEqual(len(server.chats), 110 - len(before) + 3)

    def test_resume_alone_keeps_the_options_of_the_interrupted_test(self):
        folder = self.root / "test-a"
        options = ("--speed-runs", "1", "--max-tokens", "512", "--phases", "speed,quality")
        server = FakeOllama({"a:1b": {}}, stop_after=12)
        self.run_engine(server, "--models", "a:1b", "--run-dir", folder, *options, expected=engine.EXIT_OLLAMA_DOWN)
        with FakeOllama({"a:1b": {}}, port=server.port) as again:
            refused = self.run_engine_error(again, "--resume", folder, "--max-tokens", "1024")
            self.assertIn("the parameter max_tokens has changed (512 → 1024)", refused)
            self.run_engine(again, "--resume", folder)
        state = llb_queue.read_state(folder)
        self.assertEqual((state["status"], state["phases"]), ("completed", ["quality", "speed"]))
        self.assertEqual((state["configuration"]["speed_runs"], state["configuration"]["max_tokens"]), (1, 512))
        self.assertEqual({record["phase"] for record in self.records(folder)}, {"speed", "quality"})

    def test_ollama_failure_pauses_the_test_without_recording_false_zeros(self):
        folder = self.root / "test-a"
        server = FakeOllama({"a:1b": {}}, stop_after=40)
        output = self.run_engine(server, "--models", "a:1b", "--run-dir", folder, expected=engine.EXIT_OLLAMA_DOWN)
        state = llb_queue.read_state(folder)
        self.assertEqual(state["status"], "interrupted")
        self.assertIn("Ollama no longer answers", state["error"])
        self.assertIn("Ollama no longer answers", self.events(output)[-1]["error"])
        self.assertFalse([record["key"] for record in self.records(folder) if record.get("error")])
        with FakeOllama({"a:1b": {}}, port=server.port) as again:
            self.run_engine(again, "--resume", folder)
        self.assertEqual(len(self.records(folder)), 110)
        self.assertNotIn("error", llb_queue.read_state(folder))

    def test_a_model_that_cannot_load_fails_and_the_next_one_runs(self):
        with FakeOllama({"bad:9b": {"broken": True}, "a:1b": {}}) as server:
            self.run_engine(server, "--models", "bad:9b,a:1b", "--out", self.root, "--quick", expected=1)
        states = {llb_queue.read_state(folder)["models"][0]: llb_queue.read_state(folder)
                  for folder in self.root.iterdir()}
        self.assertEqual({model: state["status"] for model, state in states.items()},
                         {"bad:9b": "failed", "a:1b": "completed"})
        self.assertEqual(states["bad:9b"]["error"], "Ollama cannot load bad:9b: model requires more "
                                                    "system memory than is available (HTTP 500)")

    def test_a_model_that_does_not_write_text_is_refused_before_any_question(self):
        # Real case of 30 December 2026: kev and d1-omni, “does not support chat (HTTP 400)”.
        with FakeOllama({"kev:0.8b": {"capabilities": ["decision"]}, "a:1b": {}}) as server:
            self.run_engine(server, "--models", "kev:0.8b,a:1b", "--out", self.root, "--quick", expected=1)
            self.assertNotIn("kev:0.8b", {model for model, _question in server.chats})
        states = {llb_queue.read_state(folder)["models"][0]: llb_queue.read_state(folder)
                  for folder in self.root.iterdir()}
        self.assertEqual({model: state["status"] for model, state in states.items()},
                         {"kev:0.8b": "failed", "a:1b": "completed"})
        self.assertEqual(states["kev:0.8b"]["error"], "kev:0.8b cannot be tested: it does not write text "
                                                      "(capabilities given by Ollama: decision)")

    def test_resume_of_an_old_campaign_splits_it_by_model(self):
        runs, model_run = self.root / "runs", self.root / "test-a"
        campaign = runs / "20261220_182105"
        campaign.mkdir(parents=True)
        options = ("--quick", "--phases", "ctx")
        with FakeOllama({"a:1b": {}, "b:2b": {}}) as server:
            # An old campaign: two models in one folder, stopped after a measurement of the first one.
            self.run_engine(server, "--models", "a:1b", "--run-dir", model_run, *options)
            measured = {**self.records(model_run)[0], "wall": 1.25}
            (campaign / "raw.jsonl").write_text(json.dumps(measured) + "\n", encoding="utf-8")
            llb_queue.write_json(campaign / "run_state.json", {
                **llb_queue.read_state(model_run), "models": ["a:1b", "b:2b"], "status": "interrupted"})
            self.run_engine(server, "--resume", campaign, *options)
            again = self.run_engine_error(server, "--resume", campaign)
        names = sorted(path.name for path in runs.iterdir())
        self.assertEqual(names, ["20261220_182105", "20261220_182105_a-1b", "20261220_182105_b-2b"])
        for name in names[1:]:
            self.assertEqual(llb_queue.read_state(runs / name)["status"], "completed")
            self.assertEqual(len(self.records(runs / name)), len(self.records(model_run)))
        self.assertEqual(self.records(runs / names[1])[0], measured, "the original measurement is taken as it is")
        self.assertIn("has nothing left to resume", again)

    def run_engine_error(self, server, *options):
        result = subprocess.run(self.command(server, *options), cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        return result.stderr


class StoreTests(unittest.TestCase):
    def test_a_line_cut_by_a_power_failure_does_not_swallow_the_next_measure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "raw.jsonl")
            Path(path).write_text('{"key": "a", "wall": 1}\n{"key": "b", "wa', encoding="utf-8")
            engine.Store(path).put("c", {"wall": 3})
            self.assertEqual(sorted(engine.Store(path).rec), ["a", "c"])


if __name__ == "__main__":
    unittest.main()
