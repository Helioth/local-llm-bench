"""Order of the tests on a busy machine, with the real engine and a fake Ollama.

The speed is only measured on a quiet machine. Meanwhile the questions go first, then those of the other
models; the speed comes back as soon as the machine is quiet. The load of the machine is played by a file:
as long as it exists, a program named encoder.py uses 3.9 cores.
"""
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

# Only the durations and the reading of the load are replaced: --quiet-wait (in minutes) does the rest.
LAUNCHER = """
import os, sys, bench_localllm as engine
engine.OLLAMA_WAIT_S, engine.QUIET_PROBE_S, engine.QUIET_RETRY_S, engine.QUIET_AGAIN_S = 1, 0.0, 0.02, 0.02
engine.load_between = lambda *_: {"encoder.py": 3.9} if os.path.exists(os.environ["TEST_BUSY"]) else {}
engine.process_times = lambda: {}  # reading every process of the test machine would take most of the time
engine.machine_load.__defaults__ = (0.0,)
sys.exit(engine.main())
"""
SPEED_1, CTX, QUESTIONS, SPEED_2 = ("speed", 1), ("ctx", None), ("quality", None), ("speed", 2)


class FlexibleOrderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.busy, self.queue = self.root / "busy", self.root / "queue.json"
        self.env = {**os.environ, "TEST_BUSY": str(self.busy), "LLB_QUEUE_FILE": str(self.queue)}

    def start(self, server, *options, wait="0.002"):
        # The output goes to a file: a pipe nobody reads during the test would fill up and block the engine.
        self.output = open(self.root / "output.txt", "w+", encoding="utf-8")
        self.addCleanup(self.output.close)
        process = subprocess.Popen(
            [sys.executable, "-c", LAUNCHER, "--host", server.host, "-y", "--quiet-wait", wait, *map(str, options)],
            cwd=ROOT, env=self.env, stdout=self.output, stderr=subprocess.STDOUT)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def end(self, process, expected=0):
        process.wait(120)
        self.output.seek(0)
        output = self.output.read()
        self.assertEqual(process.returncode, expected, output[-3000:])
        return output

    def wait_for(self, condition, what):
        deadline = time.monotonic() + 60
        while not condition():
            self.assertLess(time.monotonic(), deadline, f"timed out: {what}")
            time.sleep(0.005)

    def queue_of(self, *rows, stop_after=False):
        llb_queue.write_json(self.queue, {"version": 1, "stop_after": stop_after, "items": [
            {"model": model, "state": state, "speed_only": speed_only} for model, state, speed_only in rows]})

    @staticmethod
    def records(folder):
        return list(llb_queue.read_records(folder))

    def order(self, folder):
        steps = []
        for record in self.records(folder):
            step = (record["phase"], record.get("pass_number"))
            if not steps or steps[-1] != step:
                steps.append(step)
        return steps

    def assertComplete(self, folder, measures=110):
        keys = [record["key"] for record in self.records(folder)]
        self.assertEqual((len(keys), len(set(keys))), (measures, measures), "a measurement is missing or was made twice")
        self.assertEqual(llb_queue.read_state(folder)["status"], "completed")

    def test_on_a_busy_machine_the_questions_go_first_and_the_speed_comes_back_between_two_of_them(self):
        folder = self.root / "a"
        self.busy.touch()
        with FakeOllama({"a:1b": {}}, delay=0.05) as server:
            process = self.start(server, "--models", "a:1b", "--run-dir", folder)
            self.wait_for(lambda: len(self.records(folder)) >= 10, "questions on a busy machine")
            self.busy.unlink()
            output = self.end(process)
        self.assertEqual(self.order(folder), [QUESTIONS, SPEED_1, CTX, QUESTIONS, SPEED_2])
        self.assertComplete(folder)
        self.assertIn("The questions go first; speed pass 1 will follow", output)
        self.assertIn("Machine quiet again", output)
        self.assertFalse([r["key"] for r in self.records(folder) if r["phase"] != "quality" and engine.disturbed(r)],
                         "a speed was measured on a busy machine")

    def test_a_speed_pass_stops_when_the_machine_becomes_busy_and_goes_on_later(self):
        folder = self.root / "a"
        with FakeOllama({"a:1b": {}}, delay=0.3) as server:  # slow enough to become busy during the pass
            process = self.start(server, "--models", "a:1b", "--run-dir", folder)
            self.wait_for(lambda: len(self.records(folder)) >= 4, "first speed measurements")
            self.busy.touch()
            server.delay = 0.02
            self.wait_for(lambda: any(r["phase"] == "quality" for r in self.records(folder)), "questions meanwhile")
            self.busy.unlink()
            output = self.end(process)
        self.assertEqual(self.order(folder), [SPEED_1, QUESTIONS, SPEED_1, CTX, QUESTIONS, SPEED_2])
        self.assertComplete(folder)
        self.assertIn("Machine busy again", output)
        speeds = [r for r in self.records(folder) if r["phase"] != "quality"]
        self.assertLessEqual(sum(map(engine.disturbed, speeds)), 1, "only the measurement in progress can be disturbed")

    def test_only_the_speed_left_the_test_leaves_its_place_to_the_other_models_of_the_queue(self):
        folder = self.root / "a"
        self.busy.touch()
        self.queue_of(("a:1b", "running", False), ("b:2b", "waiting", False))
        with FakeOllama({"a:1b": {}}) as server:
            output = self.end(self.start(server, "--models", "a:1b", "--run-dir", folder), engine.EXIT_POSTPONED)
            state = llb_queue.read_state(folder)
            self.assertEqual((state["status"], state["postponed"]), ("interrupted", "encoder.py is using 3.9 cores"))
            self.assertEqual(self.order(folder), [QUESTIONS])
            self.assertIn("Speed of a:1b postponed", output)
            self.assertFalse((folder / "report.md").exists())
            self.busy.unlink()
            self.end(self.start(server, "--models", "a:1b", "--run-dir", folder))
        self.assertEqual(self.order(folder), [QUESTIONS, SPEED_1, CTX, SPEED_2])
        self.assertComplete(folder)
        self.assertNotIn("postponed", llb_queue.read_state(folder))

    def test_with_nothing_else_to_do_the_speed_waits_until_a_model_is_added_or_the_test_is_stopped(self):
        folder = self.root / "a"
        self.busy.touch()
        self.queue_of(("a:1b", "running", False), ("b:2b", "waiting", True))
        with FakeOllama({"a:1b": {}}) as server:
            process = self.start(server, "--models", "a:1b", "--run-dir", folder)
            self.wait_for(lambda: len(self.records(folder)) == 70, "all the questions")
            time.sleep(1)
            self.assertIsNone(process.poll(), "the test does not wait for a quiet machine")
            self.queue_of(("a:1b", "running", False), ("c:3b", "waiting", False), stop_after=True)
            time.sleep(0.5)
            self.assertIsNone(process.poll(), "the queue stops after this model: nobody takes its place")
            self.queue_of(("a:1b", "running", False), ("c:3b", "waiting", False))
            self.end(process, engine.EXIT_POSTPONED)
            self.queue.unlink()
            process = self.start(server, "--models", "a:1b", "--run-dir", folder)
            self.wait_for(lambda: llb_queue.read_state(folder).get("attempts") == 2, "second start")
            time.sleep(1)
            process.send_signal(signal.SIGINT)
            self.end(process, engine.EXIT_INTERRUPTED)
        self.assertEqual(self.order(folder), [QUESTIONS], "no speed was measured on a busy machine")

    def test_on_the_command_line_the_models_answer_their_questions_then_their_speeds_are_measured(self):
        self.busy.touch()
        models = {"a:1b": {}, "b:2b": {}, "c:3b": {}}
        questions = len(engine.build_tasks(True))
        with FakeOllama(models) as server:
            process = self.start(server, "--models", ",".join(models), "--out", self.root / "runs", "--quick")
            self.wait_for(lambda: sum(len(self.records(path)) for path in (self.root / "runs").glob("*")) == 3 * questions,
                          "the questions of the three models")
            self.busy.unlink()
            self.end(process)
        folders = sorted((self.root / "runs").iterdir(), key=lambda path: llb_queue.read_state(path)["models"])
        self.assertEqual(len(folders), 3)
        for folder in folders:
            self.assertEqual(self.order(folder), [QUESTIONS, SPEED_1, CTX])
            self.assertComplete(folder, questions + 7 + 3)  # one pass, one run of each prompt, one depth

    def test_a_wait_turned_off_measures_at_once_in_the_usual_order(self):
        folder = self.root / "a"
        self.busy.touch()
        with FakeOllama({"a:1b": {}}) as server:
            self.end(self.start(server, "--models", "a:1b", "--run-dir", folder, wait="0"))
        self.assertEqual(self.order(folder), [SPEED_1, CTX, QUESTIONS, SPEED_2])
        self.assertComplete(folder)
        self.assertEqual(llb_queue.read_state(folder)["speed_disturbance"]["program"], "encoder.py")
        self.assertIn("70 of 70 questions answered on a busy machine", (folder / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
