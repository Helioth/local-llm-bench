#!/usr/bin/env python3
"""End-to-end GTK probe: GitHub missing, Ollama offline, close during benchmark."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = ["long:4b", "ok:1.7b"]


class OllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path != "/api/tags":
            self.send_error(404)
            return
        payload = {
            "models": [
                {"name": name, "model": name, "digest": f"sha256:{name.replace(':','-')}",
                 "size": 1_000_000_000, "modified_at": "2026-12-01T00:00:00Z"}
                for name in MODELS
            ]
        }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main():
    from probe_isolation import require_isolated_home
    require_isolated_home('gui_lifecycle_probe.py')
    home = Path.home()
    temp = Path(tempfile.mkdtemp(prefix="llb-gui-probe-"))
    (temp / "bin").mkdir()
    if shutil.which("bwrap"):  # recent versions of GTK start it to read the icons
        (temp / "bin/bwrap").symlink_to(shutil.which("bwrap"))
    os.environ["PATH"] = str(temp / "bin")
    server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["OLLAMA_HOST"] = f"http://127.0.0.1:{server.server_address[1]}"

    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk, GLib
    import llb_app
    from llb_database import BenchDatabase

    # The probe must not make a live scan of hundreds of Ollama pages on the GTK
    # main thread. Exercise the same merge/refresh path with a private catalogue
    # and a deterministic, successful zero-new-tag discovery result.
    live_catalog = llb_app.CATALOG_FILE
    llb_app.CATALOG_FILE = temp / "models_catalog.json"
    llb_app.USER_CATALOG_FILE = temp / "user-data" / "models_catalog.json"
    shutil.copy2(live_catalog, llb_app.CATALOG_FILE)
    bundled_before = llb_app.CATALOG_FILE.read_bytes()
    # The first scan, started with the window, only ends when the probe says so: a slow ollama.com.
    library_read = threading.Event()
    llb_app.catalog_refresh_due = lambda _payload: not library_read.is_set()

    def read_library(existing):
        library_read.wait(15)
        return [], {"families_seen": 283, "families_scanned": 240,
                    "tag_models": len(existing), "tag_pages_failed": 0}

    llb_app.discover_catalog = read_library

    # The model “long” of the fake engine waits for ever at 20 measurements: closing catches it in the middle of a test.
    llb_app.SCRIPT = ROOT / "tests" / "fake_engine.py"
    os.environ["LLB_FAKE_CONTROL"] = str(temp)
    os.environ["LLB_FAKE_ENGINE_VERSION"] = llb_app.ENGINE_VERSION
    window = llb_app.MainWindow()
    window.show_all()
    outcome = {"error": None, "dialog": False}
    done = {"value": False}

    def finish_with_error(exc):
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        done["value"] = True
        window.destroy()
        return False

    initial_started = time.monotonic()

    def trigger_close():
        try:
            expected = set(MODELS)
            if set(window.installed) != expected:
                if time.monotonic() - initial_started < 8:
                    return True
                raise AssertionError(
                    f"Initial models mismatch: {window.installed}; status={window.status.get_text()}"
                )
            if len(window.run_store) != 2:
                raise AssertionError(f"Run list not populated: {len(window.run_store)}")
            # The installed models are shown while the library is still being read (2.2.2).
            if not library_read.is_set():
                if not window._refresh_background:
                    raise AssertionError("The scan of the start is not running: nothing was checked")
                library_read.set()
            if window._refresh_background:
                return True

            # A private GitHub catalogue is optional; lack of gh must not suppress Ollama tags.
            window._refresh_worker(remote_catalog=True)
            GLib.timeout_add(250, verify_after_refresh)
        except Exception as exc:
            return finish_with_error(exc)
        return False

    def verify_after_refresh():
        try:
            if set(window.installed) != set(MODELS):
                raise AssertionError(f"Refresh without gh erased Ollama tags: {window.installed}")
            # The daily scan must leave the Git-tracked catalogue untouched (clean tree for updates).
            if llb_app.CATALOG_FILE.read_bytes() != bundled_before:
                raise AssertionError("Catalogue scan rewrote the bundled models_catalog.json")
            if not llb_app.USER_CATALOG_FILE.is_file():
                raise AssertionError("Catalogue scan did not write the user catalogue")
            window._refresh_done(None, "mock", "mock Ollama offline")
            if set(window.installed) != set(MODELS):
                raise AssertionError("Offline refresh erased the last known installed model state")

            window.select_all_run_models()
            window.queue_add_button.clicked()
            window.run_button.clicked()
            GLib.timeout_add(80, wait_for_process)
        except Exception as exc:
            return finish_with_error(exc)
        return False

    def answer_dialog():
        for top in Gtk.Window.list_toplevels():
            if isinstance(top, Gtk.MessageDialog) and top.get_visible():
                top.response(Gtk.ResponseType.YES)
                return False
        return True

    def wait_for_process():
        try:
            if window.run_process is None or window.queue_store[0][5] != "20 / 110":
                return True
            if window.run_process.poll() is not None:
                raise AssertionError("Fake benchmark exited before close request")
            # A late answer to an earlier refresh must not make the running test look finished.
            window._refresh_done(None, "late", "")
            if not window.busy:
                raise AssertionError("A late refresh cleared the busy state during a test")
            GLib.timeout_add(100, answer_dialog)
            handled = window._on_delete_event(None, None)
            if not handled or not window._close_after_benchmark or not window._stop_requested:
                raise AssertionError("Window close did not become an orderly stop request")
            outcome["dialog"] = True
        except Exception as exc:
            return finish_with_error(exc)
        return False

    def timeout():
        if not done["value"]:
            finish_with_error(TimeoutError("GTK probe exceeded 20 seconds"))
        return False

    window.connect("destroy", lambda *_args: done.__setitem__("value", True))
    GLib.timeout_add(300, trigger_close)
    GLib.timeout_add(20000, timeout)
    Gtk.main()
    try:
        if outcome["error"]:
            raise AssertionError(outcome["error"])
        # A stopped test does not enter the history: it waits in the queue with its measurements.
        rows = BenchDatabase(home / ".local/state/llb/history.sqlite3").results(latest_only=False)
        if rows:
            raise AssertionError(f"An unfinished test reached the history: {rows}")
        items = llb_app.BenchQueue(home / ".local/state/llb/queue.json").items
        if [(item["model"], item["state"], item["measured"]) for item in items] != [
                ("long:4b", "waiting", 20), ("ok:1.7b", "waiting", 0)]:
            raise AssertionError(f"The queue did not survive closing: {items}")
        state = json.loads((Path(items[0]["folder"]) / "run_state.json").read_text(encoding="utf-8"))
        if state["status"] != "interrupted":
            raise AssertionError(f"The engine was not stopped cleanly: {state['status']}")
        if not outcome["dialog"]:
            raise AssertionError("Close confirmation was not exercised")
        print("GUI_LIFECYCLE_PROBE_OK no_gh_refresh=preserved ollama_offline=preserved "
              "close_during_run=SIGINT queue=kept history_rows=0", flush=True)
        result = 0
    except Exception as exc:
        print("GUI_LIFECYCLE_PROBE_FAIL " + f"{type(exc).__name__}: {exc}", flush=True)
        result = 1
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(temp, ignore_errors=True)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
