"""Resumes, failures and limits of the engine: no measurement is lost, mixed or distorted."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import bench_localllm as engine
import llb_queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from fake_ollama import FakeOllama  # noqa: E402
from tools import SANDBOX  # noqa: E402

LAUNCHER = "import sys, bench_localllm as engine; engine.OLLAMA_WAIT_S = 1; sys.exit(engine.main())"
TASKS = {task["id"]: task for task in engine.build_tasks(False)}
CODE_TASKS = [task for task in TASKS.values() if task["cat"] == "code"]


class TemporaryFolderCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)


class StoredMeasuresTests(TemporaryFolderCase):
    def test_a_line_cut_inside_an_accented_character_does_not_block_the_resume(self):
        raw = self.root / "raw.jsonl"
        raw.write_bytes(b'{"key":"a","content":"\xc3\xa9t\xc3\xa9"}\n{"key":"b","content":"\xc3')
        store = engine.Store(str(raw))
        self.assertEqual(list(store.rec), ["a"])
        self.assertEqual(store.get("a")["content"], "été")
        store.put("c", {"content": "next"})
        self.assertEqual(list(engine.Store(str(raw)).rec), ["a", "c"])

    def test_unicode_line_separators_inside_an_answer_do_not_hide_it_from_regrading(self):
        for separator in ("\u2028", "\u2029", "\x85"):
            record = {"phase": "quality", "id": "math3", "key": "k", "model": "m", "score": 0.0, "detail": "old",
                      "content": f"Computation{separator}\nAnswer: 13113"}
            other = {"phase": "speed", "key": "s", "content": separator}
            raw = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in (record, other))
            text, changes = engine.regrade_answers(raw, {"math3"}, {"at": "x"})
            self.assertEqual([change["record"]["score"] for change in changes], [1.0], repr(separator))
            self.assertEqual([json.loads(line)["key"] for line in text.split("\n") if line], ["k", "s"])
            self.assertEqual(engine.regrade_answers(text, {"math3"}, {})[0], text, "marked twice")


class CheckerAvailabilityTests(TemporaryFolderCase):
    """A missing or broken tool must never replace a mark with 0."""

    ANSWER = ("```\n_count_bytes _plot_pixel_ocs _fill_rect_ocs\nmodule fem1d_mod\nmodule quad1d_mod\n"
              "subroutine solve_poisson_1d(\nsubroutine integrate_x4(\n```")

    def test_every_code_checker_says_when_its_tool_is_missing(self):
        with mock.patch.object(engine.shutil, "which", return_value=None), \
                mock.patch.object(engine, "vasm_path", return_value=None):
            for task in CODE_TASKS:
                with self.subTest(task=task["id"]):
                    score, detail = task["check"](self.ANSWER)
                    self.assertEqual(score, 0.0)
                    self.assertTrue(engine.checker_unavailable(detail), detail)

    def test_a_mark_survives_a_resume_without_the_tools(self):
        record = {"phase": "quality", "id": "shell1", "key": "k", "score": 1.0, "detail": "executed", "content": "x"}
        store = mock.Mock(rec={"k": record})
        with mock.patch.object(engine.shutil, "which", return_value=None):
            self.assertIsNone(engine.regrade_record(record, TASKS["shell1"], {}))
            self.assertEqual(engine.regrade_stored_answers(store, list(TASKS.values()), {}), 0)
        store.put.assert_not_called()

    def test_a_missing_tool_leaves_the_answer_without_a_mark_until_it_is_installed(self):
        answer = {"phase": "quality", "id": "code1", "cat": "code", "model": "m", "content": "answer"}
        task = {"id": "code1", "check": lambda _answer: (0.0, "bwrap missing")}
        score, detail, _exhausted = engine.grade_answer(task, answer)
        self.assertEqual((score, detail), (None, "not graded: bwrap missing"))
        stored = {**answer, "score": score, "detail": detail}
        self.assertIsNone(engine.regrade_record(stored, task, {}), "still no tool: nothing changes")
        graded = engine.regrade_record(stored, {"id": "code1", "check": lambda _answer: (1.0, "executed")}, {"at": "x"})
        self.assertEqual((graded["score"], graded["detail"]), (1.0, "executed"))
        self.assertEqual(engine.get_scores(mock.Mock(rec={"k": stored}), "m"), {}, "a test without a mark counts")

    def test_faults_of_the_answer_are_not_taken_for_missing_tools(self):
        for detail in ("module fem1d_mod not found", "missing argument accepted (exit code 0)", "0/5 tests",
                       "incomplete strict mode (set -e, -u and -o pipefail required)", "timeout sandbox", "", None,
                       "result of the FEM tests missing or unreadable", "routine _count_bytes not found"):
            self.assertFalse(engine.checker_unavailable(detail), detail)

    def test_a_sandbox_refused_by_the_system_is_not_a_fault_of_the_answer(self):
        # Some distributions (Ubuntu 24.04 and later) can forbid unprivileged user namespaces: bwrap then fails.
        broken = self.root / "bwrap"
        broken.write_text("#!/bin/sh\necho 'bwrap: setting up uid map: Permission denied' >&2\nexit 1\n", encoding="utf-8")
        broken.chmod(0o755)
        real = shutil.which
        with mock.patch.object(engine.shutil, "which",
                               side_effect=lambda name, *a, **k: str(broken) if name == "bwrap" else real(name, *a, **k)):
            for name, answer in (("code2", "def f(): pass"), ("shell1", "set -euo pipefail"),
                                 ("fem1", "module fem1d_mod\nsubroutine solve_poisson_1d(n)\n")):
                if name == "fem1" and not real("gfortran"):
                    continue
                score, detail = TASKS[name]["check"](answer)
                self.assertEqual(score, 0.0)
                self.assertTrue(engine.checker_unavailable(detail), f"{name}: {detail}")


@unittest.skipUnless(SANDBOX and shutil.which("prlimit"), "prlimit or a working sandbox missing")
class SandboxLimitsTests(unittest.TestCase):
    def check(self, code):
        return TASKS["code2"]["check"](f"```python\n{code}\n```")

    def test_endless_output_stops_early_and_stays_out_of_the_engine_memory(self):
        import resource
        before, started = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, time.monotonic()
        score, detail = self.check("import os\nwhile True:\n    os.write(1, b'x' * 1000000)")
        self.assertEqual(score, 0.0, detail)
        self.assertLess(time.monotonic() - started, 10, "the endless output lasted until the timeout")
        grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
        self.assertLess(grown, 150, f"{grown:.0f} MiB taken by the engine")

    def test_a_huge_allocation_is_refused(self):
        score, detail = self.check("block = bytearray(3 * 2 ** 30)")
        self.assertEqual((score, "MemoryError" in detail), (0.0, True), detail)

    def test_output_that_is_not_utf8_is_graded_normally(self):
        score, detail = self.check("import os\nos.write(1, b'\\xff\\xfe')")
        self.assertEqual((score, "tests" in detail), (0.0, True), detail)

    def test_python_of_a_virtual_environment_is_replaced_by_the_system_one(self):
        with mock.patch.object(engine.sys, "executable", "/home/user/venv/bin/python3"):
            self.assertTrue(engine.sandbox_python().startswith("/usr/"))
            _score, detail = self.check("pass")
        self.assertFalse(engine.checker_unavailable(detail), detail)


class LeftoverReasoningTests(unittest.TestCase):
    def test_only_the_text_after_a_lone_closing_tag_is_the_answer(self):
        for raw, expected in (
                ("Answer: C? No.\n</think>\n\nAnswer: A", "Answer: A"),
                ("one</think>two</THINK>\nthree", "three"), ("<think>a</think>b", "b"),
                ("<think>a<think>b</think>c</think>d", "d"), ("Answer: B\n</think>\n", "Answer: B"),
                ("</think>", ""), ("", ""), (None, ""), (" simple<end_of_turn>\n", "simple")):
            self.assertEqual(engine.clean(raw), expected, repr(raw))


class NumberFormTests(unittest.TestCase):
    def test_a_thousands_separator_does_not_cost_a_right_answer(self):
        check = TASKS["math3"]["check"]
        for answer in ("13113", "13'113 CHF", "13 113", "13\u202f113", "13,113", "13.113", "13.113 CHF", "13,113.00", "13112,72"):
            self.assertEqual(check(f"Answer: {answer}")[0], 1.0, answer)
        for answer in ("13,112", "13.114", "13,11", "1311.3", "131,13", "13", "13,1131"):
            self.assertEqual(check(f"Answer: {answer}")[0], 0.0, answer)

    def test_small_results_keep_their_decimal_reading(self):
        self.assertEqual(engine.num_check(240)("Answer: 0,240")[0], 0.0)
        self.assertEqual(engine.num_check(2)("Answer: 2.000")[0], 1.0)


class ModelNameTests(unittest.TestCase):
    def test_a_name_without_tag_is_measured_under_its_full_name(self):
        self.assertEqual(engine.full_model_name("mistral"), "mistral:latest")
        self.assertEqual(engine.full_model_name("hf.co:443/org/mistral"), "hf.co:443/org/mistral:latest")
        self.assertEqual(engine.full_model_name("gemma3:4b"), "gemma3:4b")
        api = mock.Mock()
        api.ps.return_value = [{"name": "mistral:latest", "size": 4 * 2 ** 30, "size_vram": 0}]
        sampler = engine.Sampler(api, "mistral")
        sampler.sample()
        self.assertEqual(sampler.peak_size, 4096)


class EngineProcessTests(TemporaryFolderCase):
    """The real engine, against a fake Ollama server."""

    def command(self, server, *options):
        return [sys.executable, "-c", LAUNCHER, "--host", server.host, "-y", "--quiet-wait", "0", "--quick", "--phases", "quality",
                *map(str, options)]

    def run_engine(self, server, *options, expected=0, env=None):
        result = subprocess.run(self.command(server, *options), cwd=ROOT, capture_output=True, text=True, timeout=120,
                                env=env)
        self.assertEqual(result.returncode, expected, (result.stdout + result.stderr)[-3000:])
        return result.stdout

    def partial_run(self, server, folder, count):
        """Folder of a test stopped after count tests."""
        self.run_engine(server, "--models", "a:1b", "--run-dir", folder)
        raw = folder / "raw.jsonl"
        raw.write_text("".join(line + "\n" for line in raw.read_text(encoding="utf-8").split("\n")[:count]), encoding="utf-8")
        state = llb_queue.read_state(folder)
        llb_queue.write_json(folder / "run_state.json", {**state, "status": "interrupted"})
        return raw.read_bytes()

    def test_a_model_downloaded_again_in_another_version_is_not_mixed_with_the_old_one(self):
        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {}}) as server:
            kept = self.partial_run(server, folder, 5)
            self.assertEqual(llb_queue.read_state(folder)["model_digest"], "sha256:a-1b")
            server.models["a:1b"]["digest"] = "sha256:new"
            server.chats.clear()
            output = self.run_engine(server, "--models", "a:1b", "--run-dir", folder, expected=1)
            self.assertEqual(server.chats, [], "the new model was questioned")
            self.assertIn("has changed since this test started", output)
            self.assertEqual((folder / "raw.jsonl").read_bytes(), kept, "the existing measurements have changed")
            state = llb_queue.read_state(folder)
            self.assertEqual((state["status"], state["model_digest"]), ("failed", "sha256:a-1b"))
            # Once the original weights are installed again, the test goes on where it stopped.
            del server.models["a:1b"]["digest"]
            self.run_engine(server, "--models", "a:1b", "--run-dir", folder)
        self.assertEqual(llb_queue.read_state(folder)["status"], "completed")
        self.assertTrue((folder / "raw.jsonl").read_bytes().startswith(kept))

    def test_a_test_without_the_tools_says_which_marks_are_missing(self):
        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {}}) as server:
            self.run_engine(server, "--models", "a:1b", "--run-dir", folder, env={**os.environ, "PATH": str(self.root)})
        code = [record for record in engine.read_records(folder) if record.get("cat") == "code"]
        self.assertTrue(code)
        self.assertEqual({record["score"] for record in code}, {None}, [record["detail"] for record in code])
        self.assertTrue(all(record["content"] for record in code), "the answer must be kept")
        self.assertEqual(llb_queue.read_state(folder)["ungraded"], len(code))
        self.assertIn("because a checking tool is missing", (folder / "report.md").read_text(encoding="utf-8"))
        # The tools are back: the stored answers get their marks, without running the test again. A tool that
        # this computer does not have leaves its own tests without a mark.
        absent = {record["id"] for record in code
                  if engine.checker_unavailable(TASKS[record["id"]]["check"](record["content"])[1])}
        report = engine.reanalyse_campaign(folder, engine.parse_weights(engine.DEFAULT_WEIGHTS),
                                           regrade=[task["id"] for task in CODE_TASKS])
        self.assertTrue(report)
        marks = {record["id"]: record["score"] for record in engine.read_records(folder) if record.get("cat") == "code"}
        self.assertEqual({test_id for test_id, mark in marks.items() if mark is None}, absent)
        self.assertEqual("because a checking tool is missing" in (folder / "report.md").read_text(encoding="utf-8"), bool(absent))

    def test_measures_without_state_file_are_resumed_with_their_own_model(self):
        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {}, engine.DEFAULT_MODELS[0]: {}}) as server:
            self.partial_run(server, folder, 5)
            (folder / "run_state.json").unlink()
            server.chats.clear()
            self.run_engine(server, "--resume", folder)
            self.assertEqual({model for model, _prompt in server.chats}, {"a:1b"})
        with (folder / "raw.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": "x", "model": "b:2b"}) + "\n")
        (folder / "run_state.json").unlink()
        result = subprocess.run([sys.executable, "-c", LAUNCHER, "--resume", str(folder)], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("which model to resume", result.stderr)

    def test_two_engines_never_write_in_the_same_folder(self):
        folder = self.root / "test-a"
        with engine.folder_lock(folder) as first:
            self.assertTrue(first)
            with engine.folder_lock(folder, wait=0.3) as second:
                self.assertFalse(second)
        with engine.folder_lock(folder, wait=0) as again:
            self.assertTrue(again, "the lock stays after the end of the first one")

    def test_a_read_only_installation_can_still_run_tests(self):
        real = engine.write_test_descriptions

        def refuse(tasks, paths):
            if any(Path(path).parent == ROOT for path in paths):
                raise PermissionError(13, "Permission denied", paths[0])
            real(tasks, paths)

        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {}}) as server, mock.patch.object(engine, "write_test_descriptions", refuse), \
                mock.patch.object(sys, "argv", ["bench", "--host", server.host, "-y", "--quiet-wait", "0", "--quick",
                                                "--phases", "quality", "--models", "a:1b", "--run-dir", str(folder)]), \
                mock.patch("sys.stdout"):
            self.assertEqual(engine.main(), 0)
        self.assertTrue((folder / "description.md").is_file())

    def test_the_stop_button_works_when_the_interface_was_started_by_a_script(self):
        # bash makes the commands started with “&” in a script ignore SIGINT, and every child inherits it.
        folder = self.root / "test-a"
        with FakeOllama({"a:1b": {}}, delay=0.2) as server:
            process = subprocess.Popen(self.command(server, "--models", "a:1b", "--run-dir", folder), cwd=ROOT,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       env={**os.environ, "LLB_PARENT_PID": str(os.getpid())},
                                       preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
            try:
                deadline = time.monotonic() + 30
                while len(server.chats) < 3 and time.monotonic() < deadline:
                    time.sleep(0.02)
                process.send_signal(signal.SIGINT)
                output, _ = process.communicate(timeout=30)
            finally:
                process.kill()
            self.assertEqual(process.returncode, 130, output[-2000:])
            self.assertEqual(server.loaded, [], "model not unloaded")
        self.assertEqual(llb_queue.read_state(folder)["status"], "interrupted")

    def test_the_engine_stops_cleanly_when_the_window_that_started_it_is_killed(self):
        folder = self.root / "test-a"
        parent_code = ("import os, subprocess, sys, time\n"
                       "env = {**os.environ, 'LLB_PARENT_PID': str(os.getpid())}\n"
                       "child = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)\n"
                       "print(child.pid, flush=True)\n"
                       "time.sleep(60)\n")
        with FakeOllama({"a:1b": {}}, delay=0.4) as server:
            parent = subprocess.Popen([sys.executable, "-c", parent_code,
                                       *self.command(server, "--models", "a:1b", "--run-dir", folder)],
                                      cwd=ROOT, stdout=subprocess.PIPE, text=True)
            child = int(parent.stdout.readline())
            try:
                self.wait_for(lambda: llb_queue.count_measures(folder) >= 2, "two measurements")
                server.delay = 60  # the next question lasts much longer than the test
                self.wait_for(lambda: len(server.chats) > llb_queue.count_measures(folder) + 1, "question in progress")
                parent.kill()
                parent.wait()
                started = time.monotonic()
                self.wait_for(lambda: not self.alive(child), "stop of the orphan engine", 15)
                self.assertLess(time.monotonic() - started, 12)
            finally:
                parent.stdout.close()
                if self.alive(child):
                    os.kill(child, signal.SIGKILL)
        state = llb_queue.read_state(folder)
        self.assertEqual(state["status"], "interrupted", state)
        self.assertGreaterEqual(llb_queue.count_measures(folder), 2)
        self.assertEqual(server.loaded, [], "the model stays loaded in Ollama")

    @staticmethod
    def alive(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rpartition(")")[2].split()[0] != "Z"
        except OSError:
            return False

    def wait_for(self, condition, what, timeout=20):
        end = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), end, f"timeout: {what}")
            time.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
