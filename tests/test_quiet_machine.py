"""Quiet machine for the speed measurements.

Another program that takes several cores slows Ollama down, even at a low priority: one was seen to change
the speeds by 20 to 57% from one pass to the other. The engine therefore waits for a quiet machine before
the speed and the long context (the other tests go first meanwhile, see test_flexible_order), records the
load of the other programs in each measurement, and names in the report the one that got in the way.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import bench_localllm as engine


class ProgramNameTests(unittest.TestCase):
    def test_a_script_is_named_after_its_file_not_its_interpreter(self):
        self.assertEqual(engine.program_name(
            ["/home/u/tool/.venv/bin/python", "/home/u/tool/encoder.py", "--in", "a.pdf"]), "encoder.py")
        self.assertEqual(engine.program_name(["bash", "./build.sh", "--fast"]), "build.sh")

    def test_option_values_are_not_taken_for_the_script(self):
        self.assertEqual(engine.program_name(["/usr/bin/python3", "-W", "ignore", "-m", "unittest", "t"]), "unittest")
        self.assertEqual(engine.program_name(["python3", "-X", "dev", "tool.py"]), "tool.py")
        self.assertEqual(engine.program_name(["python3", "-u", "tool.py"]), "tool.py")

    def test_inline_code_keeps_the_interpreter_name(self):
        self.assertEqual(engine.program_name(["python3", "-c", "print(1)"]), "python3")

    def test_a_rewritten_title_uses_the_short_name(self):
        self.assertEqual(engine.program_name(["/usr/share/code/code --type=renderer --enable-sandbox"], "code"), "code")

    def test_plain_programs_and_empty_command_lines(self):
        self.assertEqual(engine.program_name(["/usr/bin/cinnamon", "--replace"]), "cinnamon")
        self.assertEqual(engine.program_name([], "kworker/0:1"), "kworker/0:1")


class LoadTests(unittest.TestCase):
    def test_load_adds_up_processes_of_one_program(self):
        ticks = engine._CLOCK_TICKS
        before = {1: (100, "encoder.py"), 2: (50, "cinnamon"), 3: (10, "encoder.py"), 5: (10, "old")}
        after = {1: (100 + 3 * ticks, "encoder.py"), 2: (50, "cinnamon"), 3: (10 + ticks, "encoder.py"),
                 4: (999, "new"), 5: (500, "reused")}
        load = engine.load_between(before, after, 2.0)
        self.assertEqual(set(load), {"encoder.py"}, "a process that has just appeared or a reused number does not count")
        self.assertAlmostEqual(load["encoder.py"], 2.0)
        self.assertEqual(engine.load_between(before, after, 0), {})

    def test_reason_names_the_heaviest_program(self):
        self.assertEqual(engine.busy_reason({}), "")
        self.assertEqual(engine.busy_reason({"cinnamon": 0.07, "claude": 0.3}), "")
        self.assertEqual(engine.busy_reason({"encoder.py": 3.94, "cinnamon": 0.07}),
                         "encoder.py is using 3.9 cores")
        self.assertEqual(engine.busy_reason({"make": 1.2}), "make is using 1.2 cores")
        self.assertEqual(engine.busy_reason({"make": 1.96}), "make is using 2.0 cores")
        self.assertEqual(engine.busy_reason({"a": 0.8, "b": 0.7, "c": 0.6}),
                         "other programs are using 2.1 cores (mostly a, 0.8 core)")

    def test_this_engine_and_ollama_are_not_counted(self):
        own = engine.process_times()
        self.assertNotIn(os.getpid(), own)
        self.assertFalse(any(name.startswith(("ollama", "llama")) for _ticks, name in own.values()))
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        try:
            time.sleep(0.2)
            self.assertNotIn(child.pid, engine.process_times(), "a child of the engine (tested code) would be counted")
        finally:
            child.kill()
            child.wait()

    def test_measures_record_the_load_or_leave_it_unknown(self):
        self.assertEqual(engine.foreign_fields({"encoder.py": 3.944, "cinnamon": 0.07}),
                         {"foreign_cpu": 4.01, "foreign_top": "encoder.py", "foreign_top_cpu": 3.94})
        self.assertEqual(engine.foreign_fields({}), {"foreign_cpu": 0.0, "foreign_top": "", "foreign_top_cpu": 0.0})
        self.assertEqual(engine.foreign_fields(None), {"foreign_cpu": None, "foreign_top": None, "foreign_top_cpu": None})


class DownloadMarkerTests(unittest.TestCase):
    """Ollama does the downloads, and it is left out of the load of the other programs. The interface
    announces them in a file whose path is given to the engine (LLB_DOWNLOAD_MARKER)."""

    def marker(self, content=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "download.json"
        if content is not None:
            path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        patch = mock.patch.dict(os.environ, {engine.DOWNLOAD_MARKER_ENV: str(path)})
        patch.start()
        self.addCleanup(patch.stop)
        return path

    def test_without_the_interface_there_is_no_download(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(engine.DOWNLOAD_MARKER_ENV, None)
            self.assertEqual(engine.download_in_progress(), "")
        self.marker()
        self.assertEqual(engine.download_in_progress(), "", "path given, no file: nothing is being downloaded")

    def test_a_download_of_a_living_interface_is_seen(self):
        self.marker({"model": "gemma3:12b", "pid": os.getpid()})
        self.assertEqual(engine.download_in_progress(), "gemma3:12b")
        self.assertEqual(engine.quiet_reason(lambda: self.fail("the load must not be measured")),
                         "Ollama download of gemma3:12b in progress")

    def test_a_marker_left_by_a_dead_interface_or_damaged_is_ignored(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        self.marker({"model": "gemma3:12b", "pid": child.pid})
        self.assertEqual(engine.download_in_progress(), "")
        for damaged in ("{", "[]", json.dumps({"model": "x:1b"}), json.dumps({"model": "x:1b", "pid": "abc"})):
            self.marker(damaged)
            self.assertEqual(engine.download_in_progress(), "", damaged)


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeProgress:
    def __init__(self):
        self.waiting = []

    def emit_state(self, state, **details):
        self.waiting.append(details.get("waiting"))


class WaitTests(unittest.TestCase):
    BUSY = {"encoder.py": 3.9}

    def wait(self, loads, minutes=15, downloads=("",), other_work=None):
        clock, progress, probes, checks = FakeClock(), FakeProgress(), [], []

        def probe():
            probes.append(clock.now)
            clock.now += engine.QUIET_PROBE_S
            return loads[min(len(probes), len(loads)) - 1]

        def download():
            checks.append(clock.now)
            return downloads[min(len(checks), len(downloads)) - 1]

        output = io.StringIO()
        with mock.patch.object(engine, "time", SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep, strftime=time.strftime)), \
                mock.patch.object(engine, "download_in_progress", download), \
                mock.patch.object(engine, "PROGRESS", progress), contextlib.redirect_stdout(output):
            reason = engine.wait_for_quiet_machine("Speed pass 1", minutes, other_work, probe)
        return reason, progress.waiting, len(probes), clock.now, output.getvalue()

    def test_a_calm_machine_starts_at_once(self):
        reason, waiting, probes, _now, output = self.wait([{"cinnamon": 0.1}])
        self.assertEqual((reason, waiting, probes, output), ("", [], 1, ""))

    def test_the_measure_waits_until_the_machine_calms_down(self):
        reason, waiting, probes, now, output = self.wait([self.BUSY, self.BUSY, {}])
        self.assertEqual(reason, "")
        self.assertEqual(waiting, ["encoder.py is using 3.9 cores"] * 2 + [""], "the interface sees the wait, then its end")
        self.assertEqual(probes, 3)
        self.assertAlmostEqual(now, 2 * engine.QUIET_RETRY_S + engine.QUIET_PROBE_S)
        self.assertIn("waits for a quiet machine", output)
        self.assertIn("Machine quiet: Speed pass 1 starts.", output)

    def test_a_machine_that_stays_busy_leaves_the_place_to_the_other_tests(self):
        reason, waiting, probes, now, output = self.wait([self.BUSY], minutes=2, other_work=lambda: True)
        self.assertEqual(reason, "encoder.py is using 3.9 cores")
        self.assertEqual(waiting[-1], "", "the wait is cleared before the other tests")
        self.assertLessEqual(now, 2 * 60 + 2 * engine.QUIET_PROBE_S)
        self.assertGreater(probes, 4)
        self.assertEqual(output.count("waits for a quiet machine"), 1, "the first notice, then one after two minutes")
        self.assertIn("after 2 min, the other tests go first", output)

    def test_without_other_tests_the_measure_waits_as_long_as_necessary(self):
        for other_work in (None, lambda: False):
            reason, waiting, probes, now, output = self.wait([self.BUSY] * 1000 + [{}], minutes=2, other_work=other_work)
            self.assertEqual((reason, waiting[-1], probes), ("", "", 1001), "never measured on a busy machine")
            self.assertGreater(now, 5 * 3600)
            self.assertLess(output.count("waits for a quiet machine"), 12, "the notices become rare")
            self.assertNotIn("the other tests go first", output)

    def test_other_tests_added_during_a_long_wait_go_first(self):
        answers = iter([False] * 50)
        reason, _waiting, probes, _now, _output = self.wait([self.BUSY], minutes=2, other_work=lambda: next(answers, True))
        self.assertEqual((reason, probes), ("encoder.py is using 3.9 cores", 51))

    def test_waiting_can_be_disabled(self):
        reason, waiting, probes, _now, _output = self.wait([self.BUSY], minutes=0)
        self.assertEqual((reason, waiting, probes), ("", [], 0))
        reason, waiting, probes, _now, _output = self.wait([{}], minutes=0, downloads=("gemma3:12b",))
        self.assertEqual((reason, waiting, probes), ("", [], 0))

    def test_the_measure_waits_for_the_end_of_a_download(self):
        reason, waiting, probes, _now, output = self.wait([{}], downloads=("gemma3:12b", "gemma3:12b", ""))
        self.assertEqual(reason, "")
        self.assertEqual(waiting, ["Ollama download of gemma3:12b in progress"] * 2 + [""])
        self.assertEqual(probes, 1, "the load of the other programs is only measured after the download")
        self.assertIn("Machine busy: Ollama download of gemma3:12b in progress", output)

    def test_a_download_that_lasts_leaves_the_place_to_the_other_tests(self):
        reason, waiting, _probes, now, _output = self.wait([{}], minutes=2, downloads=("gemma3:12b",), other_work=lambda: True)
        self.assertEqual(reason, "Ollama download of gemma3:12b in progress")
        self.assertEqual(waiting[-1], "")
        self.assertLessEqual(now, 2 * 60 + engine.QUIET_RETRY_S)


class DisturbanceTests(unittest.TestCase):
    def store(self, records):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = engine.Store(os.path.join(folder.name, "raw.jsonl"))
        for index, record in enumerate(records):
            store.put(f"k{index}", {"model": "m:1b", **record})
        return store

    @staticmethod
    def measure(phase="speed", cpu=0.1, top="cinnamon", top_cpu=0.1):
        return {"phase": phase, "foreign_cpu": cpu, "foreign_top": top, "foreign_top_cpu": top_cpu}

    def test_measures_from_before_this_reading_are_not_judged(self):
        self.assertIsNone(engine.speed_disturbance(self.store([{"phase": "speed", "gen_tps": 10.0}] * 5), "m:1b"))

    def test_one_disturbed_measure_is_absorbed_by_the_medians(self):
        store = self.store([self.measure(cpu=4.0, top="encoder.py", top_cpu=3.9)] + [self.measure()] * 9)
        self.assertIsNone(engine.speed_disturbance(store, "m:1b"))

    def test_the_heaviest_program_is_named_with_the_share_of_measures(self):
        store = self.store([self.measure(cpu=4.0, top="encoder.py", top_cpu=3.9),
                            self.measure(phase="ctx", cpu=1.3, top="make", top_cpu=1.2),
                            self.measure(cpu=2.4, top="firefox", top_cpu=0.9),
                            self.measure(phase="quality", cpu=6.0, top="gcc", top_cpu=6.0),
                            self.measure(cpu=None, top=None, top_cpu=None)] + [self.measure()] * 5)
        disturbance = engine.speed_disturbance(store, "m:1b")
        self.assertEqual(disturbance, {"program": "encoder.py", "cores": 3.9, "measures": 3, "total": 8})
        self.assertEqual(engine.disturbance_text(disturbance), "encoder.py was using 3.9 cores during 3 of 8 measurements")

    def test_a_download_during_the_measures_is_named(self):
        pulled = {**self.measure(), "download": "gemma3:12b"}
        store = self.store([pulled, {**self.measure(phase="ctx"), "download": "gemma3:12b"},
                            {**self.measure(phase="quality"), "download": "gemma3:12b"},
                            {"phase": "speed", "download": "gemma3:12b"}] + [self.measure()] * 6)
        disturbance = engine.speed_disturbance(store, "m:1b")
        self.assertEqual(disturbance, {"program": "Ollama download of gemma3:12b", "download": "gemma3:12b",
                                       "cores": None, "measures": 3, "total": 9})
        self.assertEqual(engine.disturbance_text(disturbance),
                         "Ollama download of gemma3:12b in progress during 3 of 9 measurements")
        self.assertIsNone(engine.speed_disturbance(self.store([pulled] + [self.measure()] * 9), "m:1b"),
                          "a single affected measurement is absorbed by the medians")

    def test_the_cause_of_most_disturbed_measures_is_named(self):
        busy = self.measure(cpu=4.0, top="encoder.py", top_cpu=3.9)
        store = self.store([busy] * 3 + [{**self.measure(), "download": "gemma3:12b"}] * 2 + [self.measure()] * 3)
        self.assertEqual(engine.speed_disturbance(store, "m:1b")["program"], "encoder.py")


if __name__ == "__main__":
    unittest.main()
