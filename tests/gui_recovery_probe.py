#!/usr/bin/env python3
"""GTK probe of failures and closings (LLB 1.27.0): the real window, a fake Ollama and a fake engine.

Damaged files at start, closing during every kind of operation or when it ends during the question, refusal
of the engine, late answer of Ollama, database failure, simultaneous deletions, self-check that cannot run.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from fake_ollama import FakeOllama  # noqa: E402
from probe_isolation import require_isolated_home  # noqa: E402

INSTALLED = ["ok-a:1b", "ok-b:2b", "long:6b", "refuse:3b", "split-a:1b", "split-b:2b"]
SCENARIOS = 13


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    require_isolated_home("gui_recovery_probe.py")
    control = Path(tempfile.mkdtemp(prefix="llb-recovery-probe-"))
    server = FakeOllama({name: {} for name in INSTALLED})
    os.environ["OLLAMA_HOST"] = server.host.removeprefix("http://")  # short form, the one Ollama uses
    os.environ["LLB_FAKE_CONTROL"] = str(control)

    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk
    import llb_app
    from llb_update import UpdateOutcome
    from llb_versions import ENGINE_VERSION
    os.environ["LLB_FAKE_ENGINE_VERSION"] = ENGINE_VERSION
    llb_app.SCRIPT = ROOT / "tests" / "fake_engine.py"
    llb_app.catalog_refresh_due = lambda _payload: False
    llb_app.Gtk.main_quit = lambda *_args: None
    llb_app.installed_models_patiently.__defaults__ = (3, 0.05)
    window = None

    def pump(seconds=0.0):
        end = time.monotonic() + seconds
        while True:
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            if time.monotonic() >= end:
                return
            time.sleep(0.005)

    def wait(condition, what, timeout=10):
        end = time.monotonic() + timeout
        while not condition():
            check(time.monotonic() < end, f"Timed out: {what} · {window.status.get_text() if window else ''}")
            pump(0.01)
        pump()

    def lines():
        return {row[2]: row[3] for row in window.queue_store}

    def line(model):
        return next(row for row in window.queue_store if row[2] == model)

    def enqueue(*models):
        window.queue.remove([item["id"] for item in window.queue.items])
        window.queue.add(models)
        window._refresh_queue()
        window._update_run_actions()

    def open_window():
        opened = llb_app.MainWindow()
        opened.show_all()
        opened.closed = []
        opened.connect("destroy", lambda *_args: opened.closed.append((opened.busy, opened.operation_busy)))
        end = time.monotonic() + 10
        while len(opened.run_store) != len(server.models) or opened.busy:
            check(time.monotonic() < end, "The installed models do not appear")
            pump(0.01)
        return opened

    class Answer:
        """Dialog box: during() plays what happens while it is open."""
        reply, asked, during = Gtk.ResponseType.YES, [], None

        def __init__(self, **options):
            self.asked.append(options.get("text", ""))

        def format_secondary_text(self, text):
            self.asked[-1] += "\n" + text

        def add_button(self, *_args):
            pass

        set_default_response = add_button

        def run(self):
            action, Answer.during = Answer.during, None
            if action:
                action()
            return self.reply

        def destroy(self):
            pass

    real_dialog, llb_app.Gtk.MessageDialog = llb_app.Gtk.MessageDialog, Answer
    try:
        # 1. Damaged settings, old campaign and damaged test folder: the application opens anyway.
        for folder in (llb_app.CONFIG_DIR, llb_app.RUNS_DIR):
            Path(folder).mkdir(parents=True)
        llb_app.PREFERENCES_FILE.write_text(json.dumps({
            "sort": [], "filters": 3, "column_widths": "x", "paned_positions": None, "column_layouts": 1,
            "radar_choices": [], "catalog_ram_max": 8}), encoding="utf-8")
        llb_app.WINDOW_FILE.write_text("[1]", encoding="utf-8")
        campaign = llb_app.RUNS_DIR / "99999999_999999"
        campaign.mkdir()
        (campaign / "run_state.json").write_text(json.dumps({
            "models": ["split-a:1b", "split-b:2b"], "status": "interrupted", "engine_version": ENGINE_VERSION}), encoding="utf-8")
        (campaign / "raw.jsonl").write_text("".join(json.dumps({"key": f"q|{model}|t1", "model": model}) + "\n"
                                                    for model in ("split-a:1b", "split-b:2b")), encoding="utf-8")
        window = open_window()
        check(set(lines()) == {"split-a:1b", "split-b:2b"}, f"Unfinished tests: {lines()}")
        check(window.preferences.get("catalog_ram_max") == 8, "A damaged group loses the other settings")

        # 2. OLLAMA_HOST without a scheme, as Ollama accepts it: the models are found.
        check(set(window.installed) == set(INSTALLED) and llb_app.OLLAMA_HOST == server.host, llb_app.OLLAMA_HOST)

        # 3. A refusal of the engine is explained; the error of an earlier attempt does not take its place.
        old = llb_app.RUNS_DIR / "20261224_000000_refuse-3b"
        old.mkdir()
        (old / "run_state.json").write_text(json.dumps({"error": "old error", "engine_version": ENGINE_VERSION}), encoding="utf-8")
        enqueue("refuse:3b")
        window.queue.items[0]["folder"] = str(old)
        window.run_button.clicked()
        wait(lambda: not window.queue_active, "refusal of the engine")
        check(line("refuse:3b")[8] == "Resume refused: the parameter ctx has changed", f"Reason shown: {line('refuse:3b')[8]}")
        check((control / "parent.txt").read_text() == str(os.getpid()), "The engine does not know which window to watch")

        # 4. A late answer of Ollama does not pause the queue, a database failure does not block it.
        real_installed, late = llb_app.installed_models, [TimeoutError("too long")]

        def sometimes_late():
            if late:
                raise late.pop()
            return real_installed()

        llb_app.installed_models = sometimes_late
        real_durations, broken = window.db.test_durations, [OSError("disk full")]

        def broken_once():
            if broken:
                raise broken.pop()
            return real_durations()

        window.db.test_durations = broken_once
        enqueue("ok-a:1b", "ok-b:2b")
        window.run_button.clicked()
        wait(lambda: not window.queue_active, "queue with a late answer and a database failure")
        check(lines() == {"ok-a:1b": "Finished", "ok-b:2b": "Finished"} and not late and not broken, f"Queue: {lines()}")
        check("Note of the test not available" in window.technical_buffer.get_property("text"), "Database failure not reported")
        llb_app.installed_models, window.db.test_durations = real_installed, real_durations

        # 5. Thousands of output lines do not leave one mark each.
        for index in range(300):
            window._append_run_line(f"line {index}\n")
        check(len(window.run_buffer.get_end_iter().get_marks()) < 10, "One text mark stays per line shown")

        # 6. One deletion at a time, and the window waits for its end.
        window.notebook.set_current_page(2)
        pump(0.2)
        window.history_notebook.set_current_page(1)
        pump(0.1)
        window.test_detail_tree.get_selection().select_path(Gtk.TreePath.new_first())
        check(window.delete_test_button.get_sensitive(), "No test to delete")
        gate, calls, real_delete = threading.Event(), [], window.db.delete_test_result

        def slow_delete(result_id):
            calls.append(result_id)
            gate.wait(10)
            return real_delete(result_id)

        window.db.delete_test_result = slow_delete
        before = window.db.counts()["tests"]
        Answer.reply = Gtk.ResponseType.OK
        window.delete_test_button.clicked()
        wait(lambda: calls, "start of the deletion")
        window.test_detail_tree.get_selection().select_path(Gtk.TreePath.new_from_string("1"))
        check(not window.delete_test_button.get_sensitive(), "A second deletion is offered during the first one")
        window.delete_selected_test()
        check(window._on_delete_event() is True and "deletion" in Answer.asked[-1], "Closing during a deletion")
        gate.set()
        wait(lambda: not window.history_delete_busy, "end of the deletion")
        check(len(calls) == 1 and window.db.counts()["tests"] == before - 1, f"Deletions: {calls}")
        window.db.delete_test_result = real_delete

        # 7. A second stop does not cut the clean stop of the engine.
        class Process:
            signals = []

            def poll(self):
                return None

            def send_signal(self, number):
                self.signals.append(number)

        window.run_process, window._stop_requested = Process(), False
        window.stop_benchmark()
        window.stop_benchmark()
        check(len(Process.signals) == 1, f"Signals sent: {Process.signals}")
        window.run_process, window._stop_requested = None, False

        # 8. Self-check that cannot run (its report folder cannot be written): the program started is stopped.
        broken_root = control / "app"
        broken_root.mkdir()
        (broken_root / "qa_reports").write_text("", encoding="utf-8")
        (broken_root / "self_check.py").write_text(
            f"import os, time\nopen({str(control / 'check.pid')!r}, 'w').write(str(os.getpid()))\n"
            "print('start', flush=True)\ntime.sleep(60)\n", encoding="utf-8")
        real_root, llb_app.ROOT = llb_app.ROOT, broken_root
        real_popen, started = llb_app.subprocess.Popen, []
        llb_app.subprocess.Popen = lambda *args, **kwargs: started.append(real_popen(*args, **kwargs)) or started[-1]
        try:
            window._set_busy(True, "Self-check")
            window._stop_requested = False
            threading.Thread(target=window._self_check_worker, daemon=True).start()
            wait(lambda: not window.busy, "self-check that cannot run")
        finally:
            llb_app.ROOT, llb_app.subprocess.Popen = real_root, real_popen
        check(started[0].poll() is not None, "The abandoned self-check is still running")
        check(started[0].wait(1) is not None and "self-check could not run" in Answer.asked[-1], Answer.asked[-1])

        # 9. Closing during a refresh, then during a check for an update: the window closes at the end.
        Answer.reply = Gtk.ResponseType.YES
        gate = threading.Event()
        llb_app.installed_models = lambda: gate.wait(10) and real_installed()
        window.refresh_all()
        check(window.busy and window._on_delete_event() is True and not window.closed, "Closing during the refresh")
        gate.set()
        wait(lambda: window.closed, "closing after the refresh")
        llb_app.installed_models = real_installed

        window = open_window()
        gate, asked = threading.Event(), len(Answer.asked)
        real_update = llb_app.update_from_github
        llb_app.update_from_github = lambda *_args: gate.wait(10) and UpdateOutcome("No update", "body")
        window.update_from_github()
        check(window.busy and window._on_delete_event() is True and not window.closed, "Closing during the update")
        gate.set()
        wait(lambda: window.closed, "closing after the check for an update")
        check(len(Answer.asked) == asked + 1, f"A box holds the closing back: {Answer.asked[asked:]}")
        llb_app.update_from_github = real_update

        # 10. The test ends while the closing question is shown: the answer Yes closes anyway.
        window = open_window()
        enqueue("long:6b")
        window.run_button.clicked()
        wait(lambda: line("long:6b")[5] == "20 / 110", "long test")

        def finish_test():
            (control / "continue").touch()
            wait(lambda: not window.queue_active, "end of the test during the question")

        Answer.during = finish_test
        check(window._on_delete_event() is True, "Closing without a question")
        wait(lambda: window.closed, "closing after a test that ended during the question")
        check(window.closed[0] == (False, False), f"Closed with an operation in progress: {window.closed}")

        # 11. The same with a download.
        window = open_window()
        check(line("long:6b")[3] == "Finished", f"The test that ended during the question is lost: {lines()}")
        window._model_operation(["new:1b"], "pull")
        wait(lambda: getattr(window, "_pull_control", None) is not None, "download")

        def finish_download():
            server.downloads.set()
            wait(lambda: not window.operation_busy, "end of the download during the question")

        Answer.during = finish_download
        check(window._on_delete_event() is True, "Closing without a question")
        wait(lambda: window.closed, "closing after a download that ended during the question")

        # 12. Answering No keeps the window open and usable.
        window = open_window()
        check("new:1b" in window.installed, "The downloaded model is missing")
        (control / "continue").unlink()
        enqueue("long:6b")
        window.run_button.clicked()
        wait(lambda: line("long:6b")[5] == "20 / 110", "second long test")
        Answer.reply = Gtk.ResponseType.NO
        check(window._on_delete_event() is True and not window._closing() and not window._stop_requested, "No stops the test")
        (control / "continue").touch()
        wait(lambda: not window.queue_active, "end of the second test")
        check(line("long:6b")[3] == "Finished" and not window.closed, "No closed the window")

        # 13. Refreshing the catalogue by hand does not block Run: a full test runs meanwhile.
        gate, real_discover = threading.Event(), llb_app.discover_catalog

        def slow_discovery(_models):
            gate.wait(20)
            raise OSError("library out of reach")

        llb_app.discover_catalog = slow_discovery
        window.refresh_catalog_button.clicked()
        check(not window.busy and window._refresh_background, "The refresh of the catalogue occupies the window")
        check(not window.refresh_catalog_button.get_sensitive(), "A second refresh can start")
        enqueue("ok-a:1b")
        check(window.run_button.get_sensitive(), "Start is disabled during the refresh of the catalogue")
        window.run_button.clicked()
        wait(lambda: not window.queue_active, "test during the refresh of the catalogue")
        check(line("ok-a:1b")[3] == "Finished" and window._refresh_background, f"Test disturbed by the catalogue: {lines()}")
        asked = len(Answer.asked)
        gate.set()
        wait(lambda: not window._refresh_background, "end of the refresh of the catalogue")
        check(len(Answer.asked) == asked + 1 and "Refresh finished" in Answer.asked[-1], Answer.asked[asked:])
        check(window.refresh_catalog_button.get_sensitive(), "Refresh stays disabled")
        llb_app.discover_catalog = real_discover
        window.destroy()
        pump()
        print(f"GUI_RECOVERY_PROBE_OK scenarios={SCENARIOS}", flush=True)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"GUI_RECOVERY_PROBE_FAIL {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        llb_app.Gtk.MessageDialog = real_dialog
        if window is not None and getattr(window.run_process, "pid", None) and window.run_process.poll() is None:
            window.run_process.kill()
        server.close()
        import shutil
        shutil.rmtree(control, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
