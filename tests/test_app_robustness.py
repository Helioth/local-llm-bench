"""Functions of the application that talk to the machine, to Ollama and to the programs it starts."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import llb_app


class DiskSpaceTests(unittest.TestCase):
    @unittest.skipIf(os.geteuid() == 0, "root can read every folder")
    def test_the_service_folder_closed_to_the_user_still_gives_its_volume(self):
        # /usr/share/ollama belongs to the service: Path.exists() raises PermissionError there, and Install did nothing.
        with tempfile.TemporaryDirectory() as root:
            closed = Path(root) / "ollama"
            (closed / ".ollama/models").mkdir(parents=True)
            closed.chmod(0)
            try:
                with mock.patch.object(llb_app, "OLLAMA_MODEL_DIRS", (str(closed / ".ollama/models"),)), \
                        mock.patch.dict(os.environ, {"OLLAMA_MODELS": ""}):
                    self.assertGreater(llb_app.ollama_free_disk_gb(), 0)
            finally:
                closed.chmod(0o700)

    def test_no_known_folder_gives_no_figure(self):
        with mock.patch.object(llb_app, "OLLAMA_MODEL_DIRS", ("/nonexistent/models",)), \
                mock.patch.dict(os.environ, {"OLLAMA_MODELS": ""}):
            self.assertIsNone(llb_app.ollama_free_disk_gb())


class ActivityLogTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.file = Path(temporary.name) / "activity.log"
        for name, value in (("ACTIVITY_LOG_FILE", self.file), ("ACTIVITY_LOG_BYTES", 2_000)):
            patcher = mock.patch.object(llb_app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.window = types.SimpleNamespace(status=mock.Mock(),
                                            _previous_activity_log=llb_app.MainWindow._previous_activity_log)

    def test_the_log_is_bounded_and_its_last_lines_stay_visible(self):
        for number in range(200):
            llb_app.MainWindow.log(self.window, f"action {number}")
        files = sorted(self.file.parent.iterdir())
        self.assertEqual([path.name for path in files], ["activity.log", "activity.log.1"])
        self.assertLess(sum(path.stat().st_size for path in files), 4_200)
        shown = llb_app.MainWindow._load_activity_log(self.window).splitlines()
        numbers = [int(entry.rsplit(" ", 1)[1]) for entry in shown]
        self.assertEqual(numbers, list(range(199, 199 - len(numbers), -1)), "order or lines lost between the two files")
        self.assertGreater(len(numbers), len(self.file.read_text(encoding="utf-8").splitlines()))

    def test_a_log_of_the_former_version_is_read_as_it_is(self):
        self.file.write_text("[2026-12-24 10:00:00] older\n", encoding="utf-8")
        self.assertEqual(llb_app.MainWindow._load_activity_log(self.window), "[2026-12-24 10:00:00] older\n")


class QueueNoteTests(unittest.TestCase):
    def test_the_queue_says_when_some_answers_could_not_be_marked(self):
        window = types.SimpleNamespace(db=mock.Mock(results=lambda **_options: []))
        with tempfile.TemporaryDirectory() as folder:
            for count, expected in ((0, "Score —"), (1, "1 test not marked because"), (3, "3 tests not marked because")):
                (Path(folder) / "run_state.json").write_text(json.dumps({"ungraded": count}), encoding="utf-8")
                note = llb_app.MainWindow._result_note(window, "a:1b", folder)
                self.assertIn(expected, note)
                self.assertEqual("not marked" in note, bool(count))


class DownloadProgressTests(unittest.TestCase):
    def test_the_final_check_is_announced_instead_of_a_silent_99_percent(self):
        window = types.SimpleNamespace(_model_progress_values=[0.0], _model_progress_weights=[1.0],
                                       download_progress=mock.Mock(), download_progress_text=mock.Mock(),
                                       _say_download=mock.Mock())
        show = llb_app.MainWindow._set_model_download_progress
        show(window, 0, 1, "a:1b", "a:1b — pulling 20e4 — 83.0% — 12.0 MB/s")
        self.assertIn("83% · 12.0 MB/s", window.download_progress_text.set_text.call_args[0][0])
        show(window, 0, 1, "a:1b", "a:1b — pulling 20e4 — 100.0%")
        show(window, 0, 1, "a:1b", "a:1b — verifying sha256 digest")
        self.assertIn("99% · verification", window.download_progress_text.set_text.call_args[0][0])

    def test_each_model_of_a_batch_counts_for_its_size(self):
        window = types.SimpleNamespace(_model_progress_values=[0.0, 0.0], _model_progress_weights=[1.0, 19.0],
                                       download_progress=mock.Mock(), download_progress_text=mock.Mock(),
                                       _say_download=mock.Mock())
        show = llb_app.MainWindow._set_model_download_progress
        show(window, 0, 2, "small:1b", "success 100.0%")
        self.assertAlmostEqual(window.download_progress.set_fraction.call_args[0][0], 0.05)
        show(window, 1, 2, "big:20b", "big:20b — pulling 20e4 — 50.0%")
        self.assertAlmostEqual(window.download_progress.set_fraction.call_args[0][0], 0.525)
        self.assertIn("52% · model 2/2 · big:20b", window.download_progress_text.set_text.call_args[0][0])


class PatienceTests(unittest.TestCase):
    def test_one_late_answer_does_not_pause_the_queue(self):
        with mock.patch.object(llb_app, "installed_models", side_effect=[TimeoutError("too long"), {"a:1b": {}}]) as ask:
            self.assertEqual(llb_app.installed_models_patiently(pause=0), {"a:1b": {}})
        self.assertEqual(ask.call_count, 2)

    def test_a_stopped_ollama_is_reported_after_a_few_attempts(self):
        with mock.patch.object(llb_app, "installed_models", side_effect=ConnectionRefusedError("refused")) as ask, \
                self.assertRaises(ConnectionRefusedError):
            llb_app.installed_models_patiently(attempts=3, pause=0)
        self.assertEqual(ask.call_count, 3)


class ChildProcessTests(unittest.TestCase):
    @staticmethod
    def start(code):
        process = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=subprocess.PIPE, text=True)
        process.stdout.readline()
        return process

    def test_a_child_nobody_reads_any_more_is_stopped(self):
        process = self.start("import time\nprint('ready')\ntime.sleep(60)")
        llb_app.end_process(process, grace=5)
        self.assertEqual(process.returncode, -signal.SIGINT)

    def test_a_child_that_ignores_the_request_is_killed(self):
        process = self.start("import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\nprint('ready')\ntime.sleep(60)")
        started = time.monotonic()
        llb_app.end_process(process, grace=0.3)
        self.assertEqual(process.returncode, -signal.SIGKILL)
        self.assertLess(time.monotonic() - started, 5)

    def test_nothing_to_stop(self):
        llb_app.end_process(None)
        process = self.start("print('done')")
        process.wait()
        llb_app.end_process(process)
        self.assertEqual(process.returncode, 0)
        process.stdout.close()


if __name__ == "__main__":
    unittest.main()
