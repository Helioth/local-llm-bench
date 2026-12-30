#!/usr/bin/env python3
"""GTK probe of the Run tab: the real window, a fake Ollama and a fake engine (LLB 1.17.0).

Goes through what a user does with the queue: resuming an old campaign, adding, reordering, removing,
starting, changing it during a test, stopping after a model or at once, a failure or an Ollama breakdown,
closing then reopening.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from fake_ollama import FakeOllama  # noqa: E402
from probe_isolation import require_isolated_home  # noqa: E402

INSTALLED = ["ok-a:1b", "ok-b:2b", "ok-gap:3b", "bad:4b", "cut:5b", "long:6b", "old-a:7b", "old-b:8b", "busy:9b",
             "speed-a:1b", "speed-b:2b"]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    require_isolated_home("gui_queue_probe.py")
    control = Path(tempfile.mkdtemp(prefix="llb-queue-probe-"))
    server = FakeOllama({name: {"size": 1_000_000_000 * int(name[-2])} for name in INSTALLED})
    os.environ["OLLAMA_HOST"] = server.host
    os.environ["LLB_FAKE_CONTROL"] = str(control)

    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk
    import llb_app
    from llb_database import BenchDatabase
    from llb_versions import ENGINE_VERSION
    os.environ["LLB_FAKE_ENGINE_VERSION"] = ENGINE_VERSION
    llb_app.SCRIPT = ROOT / "tests" / "fake_engine.py"
    llb_app.catalog_refresh_due = lambda _payload: False
    llb_app.Gtk.main_quit = lambda *_args: None

    runs = Path(llb_app.RUNS_DIR)
    old = runs / "20261220_182105"
    old.mkdir(parents=True)
    (old / "run_state.json").write_text(json.dumps({
        "models": ["old-a:7b", "old-b:8b"], "status": "interrupted", "engine_version": ENGINE_VERSION}), encoding="utf-8")
    (old / "raw.jsonl").write_text("".join(
        json.dumps({"key": f"q|{model}|t{i}", "model": model, "phase": "quality", "cat": "code", "test": f"t{i}",
                    "score": 1.0, "max": 1.0}) + "\n"
        for model, count in (("old-a:7b", 10), ("old-b:8b", 40)) for i in range(1, count + 1)), encoding="utf-8")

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
            check(time.monotonic() < end, f"Timed out: {what} · {window.queue_status.get_text()} · {lines()}")
            pump(0.01)
        pump()

    def lines():
        return [(row[2], row[3]) for row in window.queue_store]

    def line(model):
        return next(row for row in window.queue_store if row[2] == model)

    def select(*models):
        selection = window.queue_tree.get_selection()
        selection.unselect_all()
        for row in window.queue_store:
            if row[2] in models:
                selection.select_iter(row.iter)
        pump()

    def tick(*models):
        for row in window.run_store:
            row[0] = row[2] in models
        window._update_run_actions()

    def click(button):
        check(button.get_sensitive(), f"Inactive button: {button.get_label()}")
        button.clicked()
        pump()

    def footer():
        """Bars shown at the bottom of the window, each with the text on the same line: {bar: text}."""
        pump(0.05)
        shown = {}
        for name, bar in (("benchmark", window.progress), ("download", window.download_progress)):
            if bar.get_mapped():
                place = bar.get_allocation()
                shown[name] = next((text.get_text() for text in (window.status, window.download_status)
                                    if text.get_mapped() and text.get_allocation().y == place.y), None)
        return shown

    def history():
        return sorted((row["model_name"], row["status"]) for row in window.db.results(latest_only=False))

    def launches():
        return [json.loads(text) for text in (control / "launches.jsonl").read_text(encoding="utf-8").splitlines()]

    def open_window():
        opened = llb_app.MainWindow()
        opened.show_all()
        end = time.monotonic() + 10
        while len(opened.run_store) != len(server.models):  # installed models, downloaded ones included
            check(time.monotonic() < end, "The installed models do not appear")
            pump(0.01)
        pump(0.05)
        return opened

    class Answer:
        """Stands in for the confirmation box: notes what it says and answers as planned."""
        reply, asked = Gtk.ResponseType.CANCEL, []

        def __init__(self, **options):
            self.asked.append(options.get("text", ""))

        def format_secondary_text(self, text):
            self.asked[-1] += "\n" + text

        def add_button(self, *_args):
            pass

        def set_default_response(self, *_args):
            pass

        def run(self):
            return self.reply

        def destroy(self):
            pass

    real_dialog, llb_app.Gtk.MessageDialog = llb_app.Gtk.MessageDialog, Answer
    try:
        # 1. An old unfinished campaign comes back in the queue, one model per row, without starting alone.
        BenchDatabase(llb_app.DATABASE_FILE).record_folder(old, "1.16.1", status="interrupted", engine_version=ENGINE_VERSION)
        window = open_window()
        check(lines() == [("old-b:8b", "To resume"), ("old-a:7b", "To resume")], f"Old campaign badly resumed: {lines()}")
        check(line("old-b:8b")[5] == "40 / 110", "The measurements of the old campaign are not counted")
        check(not window.queue_active and not (control / "launches.jsonl").exists(), "The queue starts without being asked")
        check(window.run_button.get_label() == "Resume the queue", "The button does not announce a resumption")
        check(not [row for row in history() if row[1] != "completed"], f"Left over from the old campaign: {history()}")

        # 2. Removing a started test asks for a confirmation; cancelling changes nothing.
        window.notebook.set_current_page(0)
        select("old-a:7b")
        folder = Path(window.queue.items[1]["folder"])
        click(window.queue_remove_button)
        check("old-a:7b: 10 measurements out of 110" in Answer.asked[-1], f"Unclear confirmation: {Answer.asked[-1]}")
        check(len(lines()) == 2 and folder.is_dir(), "Cancelling the removal removed something")
        Answer.reply = Gtk.ResponseType.OK
        click(window.queue_remove_button)
        check(lines() == [("old-b:8b", "To resume")] and not folder.exists(), "The removed test is not erased")
        check(old.is_dir(), "The folder of the old campaign disappeared")

        # 3. Add, test next, reorder, remove: no question when nothing is lost.
        check(not window.queue_add_button.get_sensitive(), "Add is active without a ticked model")
        tick("ok-a:1b", "ok-b:2b", "bad:4b")
        click(window.queue_add_button)
        check([name for name, _state in lines()] == ["old-b:8b", "bad:4b", "ok-a:1b", "ok-b:2b"], f"Add: {lines()}")
        check(not window._selected_run_models(), "The boxes stay ticked after the addition")
        tick("ok-gap:3b", "old-b:8b")
        click(window.queue_add_button)
        check([name for name, _state in lines()].count("old-b:8b") == 1, "A model is twice in the queue")
        select("ok-gap:3b", "ok-b:2b")
        click(window.queue_up_button)
        check([name for name, _state in lines()] == ["old-b:8b", "bad:4b", "ok-b:2b", "ok-gap:3b", "ok-a:1b"], f"Move up: {lines()}")
        check(len(window._selected_queue_ids()) == 2, "Moving rows loses the selection")
        select("ok-a:1b")
        check(not window.queue_down_button.get_sensitive() and window.queue_up_button.get_sensitive(), "Move down is active in the last place")
        questions = len(Answer.asked)
        click(window.queue_remove_button)
        check(len(Answer.asked) == questions and "ok-a:1b" not in dict(lines()), "Removing a model that has not started asks a question")
        check([row[1] for row in window.queue_store] == ["1", "2", "3", "4"], "The ranks do not follow")

        # 4. The queue goes on: resumption without redoing, isolated failure, History filled as it goes.
        tick("long:6b")
        click(window.queue_add_button)
        window.notebook.set_current_page(2)
        pump(0.05)
        window.notebook.set_current_page(0)
        click(window.run_button)
        check(window.run_button.get_label() == "Queue running" and not window.run_button.get_sensitive(), "Start stays active while the queue runs")
        wait(lambda: line("long:6b")[3] == "Running" and line("long:6b")[5] == "20 / 110", "the long model being reached")
        check(launches()[0] == {"model": "old-b:8b", "folder": "20261220_182105_old-b-8b", "from": 40, "estimate_from": ""},
              f"The resumption does not go on with the right folder: {launches()[0]}")
        check(dict(lines()) == {"old-b:8b": "Finished", "bad:4b": "Failed", "ok-b:2b": "Finished", "ok-gap:3b": "Finished",
                                "long:6b": "Running"}, f"Running the queue: {lines()}")
        check(line("bad:4b")[8] == "not enough memory" and line("bad:4b")[5] == "5 / 110", "The reason of the failure is not shown")
        check("Score" in line("ok-b:2b")[8] and "to check" not in line("ok-b:2b")[8], f"Note: {line('ok-b:2b')[8]}")
        check("speed to check: 14% between the two passes" in line("ok-gap:3b")[8], "The gap between the two passes is not reported")
        check(history() == [(name, "completed") for name in ("ok-b:2b", "ok-gap:3b", "old-b:8b")], f"History: {history()}")
        shown = {row[0] for row in window.results_store}
        check({"ok-b:2b", "ok-gap:3b", "old-b:8b"} <= shown, f"The Overview does not show the finished tests: {shown}")
        tested = {row[2]: row[9] for row in window.run_store}
        check(tested["ok-b:2b"] == "Yes" and tested["bad:4b"] == "No", "The Tested column does not follow")
        scores = {row[2]: row[11] for row in window.run_store}
        check(scores["ok-b:2b"] and scores["ok-b:2b"] in line("ok-b:2b")[8] and scores["bad:4b"] == "",
              f"The Score column does not follow: {scores}")

        window.results_tree.get_selection().select_iter(window.results_sort.get_iter_first())
        pump()
        chosen = window._selected_result()[0]

        # 5. During a test: the current row is locked, the rest can be changed.
        select("long:6b")
        check(not any(button.get_sensitive() for button in (window.queue_up_button, window.queue_down_button,
                                                            window.queue_remove_button)), "The current test can be changed")
        tick("ok-a:1b")
        click(window.queue_add_button)
        tick("cut:5b")
        click(window.queue_next_button)
        check([name for name, _state in lines()][-3:] == ["long:6b", "cut:5b", "ok-a:1b"], f"Test next: {lines()}")
        check(line("cut:5b")[7] != "—" and "end of the queue" in window.queue_status.get_text(), "No expected end time")
        select("bad:4b")
        click(window.queue_retry_button)
        check(lines()[-1] == ("bad:4b", "To resume"), f"Retry: {lines()}")
        click(window.queue_clear_button)
        check([name for name, _state in lines()] == ["long:6b", "cut:5b", "ok-a:1b", "bad:4b"], f"Clear finished: {lines()}")
        check(len(history()) == 3, "Clear finished touches the History")

        # 6. Stop after this model: can be cancelled, then is respected.
        click(window.stop_after_button)
        check(window.stop_after_button.get_label() == "Cancel the planned stop" and "will stop afterwards" in window.queue_status.get_text(),
              "The planned stop is not announced")
        click(window.stop_after_button)
        check(window.stop_after_button.get_label() == "Stop after this model", "The planned stop cannot be cancelled")
        click(window.stop_after_button)
        (control / "continue").touch()
        wait(lambda: not window.queue_active, "stop after the model")
        check(line("long:6b")[3] == "Finished" and line("cut:5b")[3] == "Waiting", f"Stop after the model: {lines()}")
        check(window.run_button.get_label() == "Start the queue" and not window.busy, "The queue cannot start again")
        check(len(window.results_store) == 4 and window._selected_result()[0] == chosen,
              "A finished test loses the row chosen in the History")

        # 7. Ollama breaks down: pause, nothing lost, resumption at the same place.
        click(window.run_button)
        wait(lambda: not window.queue_active, "pause after the Ollama breakdown")
        check(lines()[1:] == [("cut:5b", "To resume"), ("ok-a:1b", "Waiting"), ("bad:4b", "To resume")], f"Breakdown: {lines()}")
        check("Ollama no longer answers" in window.queue_status.get_text(), f"Breakdown not explained: {window.queue_status.get_text()}")
        for name in ("ollama-back", "repaired"):
            (control / name).touch()
        click(window.run_button)
        wait(lambda: not window.queue_active, "end of the queue")
        check({state for _name, state in lines()} == {"Finished"}, f"End of the queue: {lines()}")
        check([item["from"] for item in launches() if item["model"] in ("cut:5b", "bad:4b")] == [0, 0, 30, 5],
              "Some measurements were made again")
        check(window.queue_status.get_text() == "Queue finished · results in the History", window.queue_status.get_text())

        # 8. Testing a model again: new folder, known duration, and immediate stop.
        (control / "continue").unlink()
        tick("long:6b", "ok-a:1b")
        click(window.queue_add_button)
        check("?" not in line("long:6b")[6], "The duration of a model already tested stays uncertain")
        click(window.run_button)
        wait(lambda: line("long:6b")[5] == "20 / 110", "second test of the long model")
        last = launches()[-1]
        check(last["from"] == 0 and last["estimate_from"].endswith("long-6b"), f"Second test: {last}")
        click(window.stop_button)
        wait(lambda: not window.queue_active, "immediate stop")
        check(lines()[-2:] == [("long:6b", "To resume"), ("ok-a:1b", "Waiting")], f"Immediate stop: {lines()}")
        check(all(state == "completed" for _name, state in history()), "A stopped test enters the History")

        # 9. A stopped test moved down to the second place: the queue starts with the new first, then resumes it.
        select("long:6b")
        click(window.queue_down_button)
        check(lines()[-2:] == [("ok-a:1b", "Waiting"), ("long:6b", "To resume")], f"Moving a stopped test down: {lines()}")
        check(window.run_button.get_label() == "Start the queue", "The button announces a resumption although another test comes first")
        click(window.run_button)
        wait(lambda: line("long:6b")[3] == "Running" and launches()[-1]["model"] == "long:6b", "resumption of the test moved down")
        check(line("ok-a:1b")[3] == "Finished" and ("ok-a:1b", "completed") in history(), f"The new first did not run first: {lines()}")
        check([(item["model"], item["from"]) for item in launches()[-2:]] == [("ok-a:1b", 0), ("long:6b", 20)]
              and launches()[-1]["folder"] == last["folder"], f"The test moved down does not resume its 20 measurements: {launches()[-2:]}")
        click(window.stop_button)
        wait(lambda: not window.queue_active, "second stop")
        tick("ok-a:1b")
        click(window.queue_add_button)

        # 10. Close during a test, then reopen: the queue is intact and does not start alone.
        click(window.run_button)
        wait(lambda: window.run_process is not None and "FAKE_ENGINE_READY" in window.run_buffer.get_property("text"), "resumption")
        closed = []
        window.connect("destroy", lambda *_args: closed.append(True))
        Answer.reply = Gtk.ResponseType.YES
        check(window._on_delete_event() is True, "The window closes without stopping the test")
        check("will go on from there" in Answer.asked[-1], f"Closing question: {Answer.asked[-1]}")
        end = time.monotonic() + 10
        while not closed:
            check(time.monotonic() < end, "The window does not close after the stop")
            pump(0.01)
        llb_app.QUEUE_FILE.with_suffix(".copy").write_bytes(llb_app.QUEUE_FILE.read_bytes())
        window = open_window()
        waiting = [item for item in lines() if item[1] != "Finished"]
        check(waiting == [("long:6b", "To resume"), ("ok-a:1b", "Waiting")], f"After reopening: {lines()}")
        check(line("long:6b")[5] == "20 / 110" and not window.queue_active, "Reopening loses or restarts the test")

        # 11. A damaged queue file does not prevent the start, and the started tests are found again.
        window.destroy()
        pump()
        llb_app.QUEUE_FILE.write_text("{damaged", encoding="utf-8")
        window = open_window()
        check(lines() == [("long:6b", "To resume")], f"After a damaged file: {lines()}")
        journal = window.technical_buffer.get_property("text")
        check("unreadable queue" in journal and "Unfinished tests put back in the queue: long:6b" in journal, f"The log says nothing of the damaged file: {journal[:400]}")

        # 12. Installation and benchmark at the same time, in both orders, with separate progress bars.
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()
        (control / "continue").unlink(missing_ok=True)
        tick("long:6b")
        click(window.queue_add_button)

        # A benchmark is already running: Install must stay green and clickable for a missing model.
        check(footer() == {}, f"Bar shown although nothing runs: {footer()}")
        click(window.run_button)
        wait(lambda: window.busy and line("long:6b")[5] == "20 / 110", "benchmark before the download")
        check(list(footer()) == ["benchmark"], f"Bars of a benchmark alone: {footer()}")
        benchmark_text, benchmark_left = window.status.get_text(), window.progress.get_allocation().x
        absent_row = next((row for row in window.catalog_store if row[7] == "No"), None)
        check(absent_row is not None, "No model missing from Ollama in the catalogue to test the installation")
        absent_name = absent_row[2]
        absent_row[0] = True
        window._update_catalog_actions()
        check(window.install_button.get_sensitive()
              and window.install_button.get_style_context().has_class("suggested-action"),
              "Install stays disabled during a benchmark")
        check(not window.uninstall_button.get_sensitive(), "Remove stays active during a benchmark")
        window.run_store[0][0] = True
        window._update_run_actions()
        check(window.queue_add_button.get_sensitive() and not window.run_uninstall_button.get_sensitive(),
              "Uninstall stays active in Run during a benchmark")
        window.run_store[0][0] = False
        window._update_run_actions()

        real_capacity_warnings = llb_app.install_capacity_warnings
        llb_app.install_capacity_warnings = lambda *_args: []
        try:
            window.install_button.clicked()
        finally:
            llb_app.install_capacity_warnings = real_capacity_warnings
        wait(lambda: window.operation_busy and window.download_progress_row.get_visible()
                    and window.download_progress.get_visible() and window.download_progress_text.get_visible()
                    and window.download_progress.get_allocated_width() > 1
                    and window.download_progress.get_allocated_height() > 1,
             "download during the benchmark: bar and label really allocated")
        check(window.busy and window.operation_busy, "The two operations do not run together")
        check(window.progress is not window.download_progress, "The two operations share the same bar")
        # 2.0.1: each bar has its text on its line; the download never writes on the line of the benchmark.
        check(footer() == {"benchmark": benchmark_text, "download": f"Download · {absent_name}"},
              f"Texts of the two bars: {footer()}")
        check(window.progress.get_allocation().x == window.download_progress.get_allocation().x == benchmark_left,
              "The bars are not aligned, or move with the text")
        check(not window.progress_text.get_text().startswith("Benchmark ·"),
              "The label of the benchmark still has a stray prefix")
        # 1.26.0: the engine knows the file where the window announces the download, which Ollama makes
        # without being counted in the load of the other programs; its speed measurements wait for its end.
        marker = llb_app.DOWNLOAD_MARKER_FILE
        received = (control / "download_marker.txt").read_text(encoding="utf-8")
        check(received == str(marker), f"The engine ignores the download: {received!r}")
        wait(lambda: marker.exists(), "download announced to the engine")
        check(json.loads(marker.read_text(encoding="utf-8")) == {"model": absent_name, "pid": os.getpid()},
              f"Announcement of the download: {marker.read_text(encoding='utf-8')}")
        benchmark_fraction = window.progress.get_fraction()
        window._set_model_download_progress(0, 1, absent_name, "50%")
        check(abs(window.download_progress.get_fraction() - 0.5) < 0.001,
              "The download bar does not follow its own progress")
        check(abs(window.progress.get_fraction() - benchmark_fraction) < 0.001,
              "The progress of the download changed that of the benchmark")
        server.downloads.set()
        wait(lambda: not window.operation_busy, "end of the download during the benchmark")
        check(not marker.exists(), "The announcement of the download stays after its end")
        check(footer() == {"benchmark": benchmark_text}, f"After the download, during the benchmark: {footer()}")
        (control / "continue").touch()
        wait(lambda: not window.queue_active, "end of the benchmark after the download")
        check(absent_name in window.installed and line("long:6b")[3] == "Finished",
              f"The two operations did not succeed: {lines()} · {window.installed}")

        # The other way round, starting a benchmark while a download is already running.
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()
        (control / "continue").unlink(missing_ok=True)
        server.downloads.clear()
        tick("long:6b")
        click(window.queue_add_button)
        window._model_operation(["ok-other:1b"], "pull")
        wait(lambda: window.operation_busy and getattr(window, "_pull_control", None) is not None,
             "download before the benchmark")
        wait(lambda: footer() == {"download": "Download · ok-other:1b"}, "bar and text of a download alone")
        started = len(launches())
        click(window.run_button)
        wait(lambda: window.busy and window.operation_busy and len(launches()) > started
                    and line("long:6b")[5] == "20 / 110",
             "benchmark started during the download")
        check("its own progress bar" in window.run_button.get_tooltip_text()
              and "wait for the end of the download" in window.run_button.get_tooltip_text(),
              "The tooltip does not say that the speed waits for the end of the download")
        wait(lambda: marker.exists(), "download announced before the benchmark")
        check(list(footer()) == ["benchmark", "download"] and footer()["download"] == "Download · ok-other:1b"
              and "Download" not in footer()["benchmark"], f"Benchmark started during the download: {footer()}")
        window.cancel_downloads()
        wait(lambda: not window.operation_busy, "cancellation of the download during the benchmark")
        check(not marker.exists(), "The announcement of the download stays after its cancellation")
        (control / "continue").touch()
        wait(lambda: not window.queue_active, "end of the benchmark after the cancellation of the download")
        check(line("long:6b")[3] == "Finished", "The cancellation of the download stopped the benchmark")
        check(footer() == {}, f"Bar left after the last operation: {footer()}")
        # The benchmark ends first: the download goes on alone, on the line of the status text.
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()
        (control / "continue").unlink(missing_ok=True)
        tick("long:6b")
        click(window.queue_add_button)
        click(window.run_button)
        wait(lambda: window.busy and line("long:6b")[5] == "20 / 110", "benchmark that ends before the download")
        window._model_operation(["ok-other:1b"], "pull")
        wait(lambda: len(footer()) == 2, "the two bars")
        (control / "continue").touch()
        wait(lambda: not window.queue_active, "end of the benchmark during the download")
        wait(lambda: footer() == {"download": "Download · ok-other:1b"}, "download alone after the benchmark")
        window.cancel_downloads()
        wait(lambda: not window.operation_busy, "cancellation of the download alone")
        check(footer() == {} and window.status.get_text().startswith("Download cancelled · 0/1 model installed"),
              f"After the cancellation: {footer()} · {window.status.get_text()}")
        # A speed measured during a download is reported in the queue, like a disturbing program.
        pulled = control / "pulled"
        pulled.mkdir()
        (pulled / "run_state.json").write_text(json.dumps({"speed_disturbance": {
            "program": "Ollama download of ok-other:1b", "download": "ok-other:1b", "cores": None,
            "measures": 12, "total": 40}}), encoding="utf-8")
        note = window._result_note("long:6b", pulled)
        check(note.endswith(" · speed measured during the download of ok-other:1b"), f"Note: {note}")

        # Closing during a download alone: the queue can no longer start before the window closes (1.25.3).
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()
        (control / "continue").unlink(missing_ok=True)
        server.downloads.clear()
        tick("long:6b")
        click(window.queue_add_button)
        window._model_operation(["ok-other:1b"], "pull")
        wait(lambda: window.operation_busy and getattr(window, "_pull_control", None) is not None,
             "download before closing")
        closed = []
        window.connect("destroy", lambda *_args: closed.append((window.busy, window.operation_busy)))
        Answer.reply = Gtk.ResponseType.YES
        started = len(launches())
        check(window._on_delete_event() is True, "The window closes without cancelling the download")
        check(not window.run_button.get_sensitive(), "The queue can still start after closing was requested")
        window.start_queue()
        wait(lambda: closed, "closing after the cancellation of the download")
        check(closed[0] == (False, False) and len(launches()) == started,
              f"Closing with an operation in progress: {closed[0]} · {launches()[started:]}")

        # Closing during a test AND a download: the question mentions both, the window waits for their end.
        window = open_window()
        (control / "continue").unlink(missing_ok=True)
        server.downloads.clear()
        click(window.run_button)
        wait(lambda: window.busy and line("long:6b")[5] == "20 / 110", "benchmark before closing")
        window._model_operation(["ok-other:1b"], "pull")
        wait(lambda: window.operation_busy and getattr(window, "_pull_control", None) is not None,
             "download during the benchmark, before closing")
        closed = []
        window.connect("destroy", lambda *_args: closed.append((window.busy, window.operation_busy)))
        check(window._on_delete_event() is True, "The window closes without stopping the test")
        check("download in progress is cancelled" in Answer.asked[-1],
              f"The closing question does not mention the download: {Answer.asked[-1]}")
        check(not window.install_button.get_sensitive(), "Install stays active after closing was requested")
        wait(lambda: closed, "closing after the test and the download")
        check(closed[0] == (False, False), f"The window closes with an operation in progress: {closed[0]}")
        window = open_window()
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()

        # 13. Moving up or down keeps the list where it was: only the moved row stays in view.
        window.queue.add([f"long-{index:02d}:1b" for index in range(40)])
        window._refresh_queue()
        window.notebook.set_current_page(0)
        pump(0.2)
        adjustment = window.queue_tree.get_vadjustment()
        check(adjustment.get_upper() > adjustment.get_page_size() + 100, "The queue of 40 rows does not scroll")
        adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
        pump(0.1)

        def visible(model):
            first, last = window.queue_tree.get_visible_range()
            index = [row[2] for row in window.queue_store].index(model)
            return first.get_indices()[0] <= index <= last.get_indices()[0]

        for button in (window.queue_up_button, window.queue_down_button):
            first, last = window.queue_tree.get_visible_range()
            model = window.queue_store[(first.get_indices()[0] + last.get_indices()[0]) // 2][2]
            select(model)
            for _ in range(8):
                before = adjustment.get_value()
                click(button)
                pump(0.05)
                check(visible(model), f"{model} leaves the view after {button.get_label()}")
                check(abs(adjustment.get_value() - before) <= 2 * adjustment.get_step_increment() + 40,
                      f"{button.get_label()} makes the list jump: {before:.0f} → {adjustment.get_value():.0f}")
            check(adjustment.get_value() > 0, f"{button.get_label()} brings the list back to the top")
        window.queue.items = [item for item in window.queue.items if not item["model"].startswith("long-")]
        window.queue.save()
        window._refresh_queue()

        # 14. Machine busy with another program: the current row says what the engine waits for, without
        #     saving it, then the final note names the program that disturbed the measurement.
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()
        tick("busy:9b")
        click(window.queue_add_button)
        click(window.run_button)
        wait(lambda: "quiet machine" in line("busy:9b")[8], "waiting for a quiet machine")
        check(line("busy:9b")[3] == "Running" and line("busy:9b")[8]
              == "Waiting for a quiet machine: encoder.py is using 3.9 cores", f"Waiting: {line('busy:9b')}")
        pump(1.1)
        check("waiting for a quiet machine: encoder.py" in window.progress_text.get_text(),
              f"The progress bar does not mention the wait: {window.progress_text.get_text()}")
        check("quiet machine" not in llb_app.QUEUE_FILE.read_text(encoding="utf-8"), "The wait is saved in the queue")
        (control / "quiet").touch()
        wait(lambda: not window.queue_active, "end of the test on a busy machine")
        note = line("busy:9b")[8]
        check(line("busy:9b")[3] == "Finished" and "quiet machine" not in note
              and "speed measured while encoder.py was using 3.9 cores" in note, f"Final note: {note}")
        check(not window._quiet_wait, "The wait stays displayed after the test")

        # 15. Machine still busy once the questions are answered: the model leaves its place to the next ones,
        #     which answer theirs; a model added during the last wait goes first too; the speeds come last.
        (control / "quiet").unlink()
        window.queue.remove([item["id"] for item in window.queue.items])
        window._refresh_queue()
        first = len(launches())
        for model in ("speed-a:1b", "speed-b:2b", "ok-a:1b"):  # added one by one: this is the order of the queue
            tick(model)
            click(window.queue_add_button)
        click(window.run_button)
        wait(lambda: line("ok-a:1b")[3] == "Finished" and "quiet machine: " in line("speed-a:1b")[8],
             "end of the questions on a busy machine")
        check([row["model"] for row in launches()[first:]] == ["speed-a:1b", "speed-b:2b", "ok-a:1b", "speed-a:1b"],
              f"Order on a busy machine: {launches()[first:]}")
        check(line("speed-a:1b")[3] == "Running" and line("speed-b:2b")[3] == "Speed pending"
              and line("speed-b:2b")[5] == "70 / 110"
              and line("speed-b:2b")[8] == "Speed left to measure on a quiet machine (encoder.py is using 3.9 cores)",
              f"Postponed speed: {lines()} · {line('speed-b:2b')[8]}")
        click(window.stop_after_button)
        tick("ok-b:2b")
        click(window.queue_add_button)
        pump(0.3)
        check(line("speed-a:1b")[3] == "Running", "A planned stop does not keep the current model")
        click(window.stop_after_button)
        wait(lambda: line("ok-b:2b")[3] == "Finished" and "quiet machine: " in line("speed-a:1b")[8],
             "model added while the speed was waiting")
        check(launches()[-1]["model"] == "speed-a:1b" and launches()[-1]["from"] == 70, f"Resumed: {launches()[-1]}")
        (control / "quiet").touch()
        wait(lambda: not window.queue_active, "speeds on a quiet machine")
        check([state for _model, state in lines()] == ["Finished"] * 4, f"End of the queue: {lines()}")
        check([row["model"] for row in launches()[first + 4:]] == ["ok-b:2b", "speed-a:1b", "speed-b:2b"],
              f"Order once the machine is quiet: {launches()[first + 4:]}")

        # 16. Only one window manages the queue.
        lock = llb_app.acquire_instance_lock()
        check(lock is not None and llb_app.acquire_instance_lock() is None, "Two windows can manage the same queue")
        lock.close()
        window.destroy()
        pump()
        print(f"GUI_QUEUE_PROBE_OK scenarios=16 launches={len(launches())} history={len(BenchDatabase(llb_app.DATABASE_FILE).results(latest_only=False))}",
              flush=True)
        return 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"GUI_QUEUE_PROBE_FAIL {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        llb_app.Gtk.MessageDialog = real_dialog
        if window is not None and window.run_process is not None and window.run_process.poll() is None:
            window.run_process.kill()
        server.close()
        import shutil
        shutil.rmtree(control, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
