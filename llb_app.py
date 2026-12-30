#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local LLM Benchmark: GTK 3 window for Ollama and the test engine bench_localllm.py."""
from __future__ import annotations

import fcntl
import json
import locale
import math
import os
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, GLib, Gdk, GdkPixbuf, GObject, Pango

from llb_database import ALL, BenchDatabase
from llb_machine import advice, read_machine
from llb_ollama import (RESUME_PAUSE_SECONDS, PullCancelled, PullControl, PullInterrupted, PullStalled,
                        SLOW_MIN_BYTES, SLOW_WINDOW_SECONDS, STALL_SECONDS, delete_model, explain_pull_error,
                        format_rate, normalize_host, one_line, pull_model, pull_resuming)
from llb_queue import (DONE, FAILED, RUNNING, WAITING, BenchQueue, estimate_duration, new_run_folder,
                       read_state, remaining_time, unfinished_runs)
from llb_scoring import FINAL_FORMULA, SCORE_FORMULAS, SCORE_KEYS, SCORE_LABELS, SPEED_GAP_LIMIT, ungraded_text
from llb_update import UpdateOutcome, program_fingerprint, update_from_github
from llb_versions import ENGINE_VERSION
from llb_catalog import (UNKNOWN_PUBLISHER, combine_catalogs, discover_catalog, merge_catalog, offered_models,
                         refresh_due as catalog_refresh_due, write_catalog)

APP_NAME = "Local LLM Benchmark"
ICON_NAME = "local-llm-bench"
APP_ICON_SIZES = (16, 22, 24, 32, 48, 64, 96, 128, 256)
APP_VERSION = "2.2.3"
ROOT = Path(__file__).resolve().parent
# The program now running, compared with the files on disk to know whether a restart is needed.
RUNNING_PROGRAM = program_fingerprint(ROOT)
SCRIPT = ROOT / "bench_localllm.py"
CATALOG_FILE = ROOT / "models_catalog.json"
STATE_DIR = Path.home() / ".local/state/llb"
DATA_DIR = Path.home() / ".local/share/llb"
RUNS_DIR = DATA_DIR / "runs"
# The daily scan writes here, never in the Git repository (a tracked file changed locally would block
# the update from GitHub).
USER_CATALOG_FILE = DATA_DIR / "models_catalog.json"
CONFIG_DIR = Path.home() / ".config/llb"
PREFERENCES_FILE = CONFIG_DIR / "preferences.json"
WINDOW_FILE = CONFIG_DIR / "window.json"
DATABASE_FILE = STATE_DIR / "history.sqlite3"
QUEUE_FILE = STATE_DIR / "queue.json"
# Ollama download in progress, announced to the engine: Ollama, which downloads, is left out of its load measurement.
DOWNLOAD_MARKER_FILE = STATE_DIR / "download.json"
LOCK_FILE = STATE_DIR / "llb.lock"
ACTIVITY_LOG_FILE = STATE_DIR / "activity.log"
ACTIVITY_LOG_BYTES = 1_000_000  # beyond this, the log becomes activity.log.1 and a new one starts
OLLAMA_HOST = normalize_host(os.environ.get("OLLAMA_HOST"))
# Pause before a download resumes on its own (shortened by the interface probes).
DOWNLOAD_RESUME_PAUSE = RESUME_PAUSE_SECONDS
FOOTER_TEXT_CHARS = 40  # width of the text on the left of a progress bar
REPO = "Helioth/local-llm-bench"
OLLAMA_MODEL_DIRS = ("/usr/share/ollama/.ollama/models", "/var/lib/ollama", str(Path.home() / ".ollama/models"))
# Stops of the RAM slider of the LLM tab: one GB apart for the small models, then wider and wider
# (the full catalogue goes beyond 400 GB).
RAM_FILTER_STOPS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32,
                    40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512)

# Score columns of the Overview: the final score, then the five scores that make it up.
SCORE_COLUMNS = ("Score", *SCORE_LABELS.values())
# Chart axes: label, unit. The scores have a fixed scale from 0 to 100; they keep the word “score”, which
# tells the speed score from the speed measurements offered next to it.
CHART_SCORES = ("final", *SCORE_KEYS)
CHART_AXES = {
    "final": ("Final score", "%"),
    **{key: (f"{label} score", "%") for key, label in SCORE_LABELS.items()},
    "gen_tps": ("Generation speed", "tok/s"), "prompt_tps": ("Prompt reading speed", "tok/s"),
    "ttft_ms": ("First-token latency", "ms"), "wall_s": ("Average time of a test", "s"),
}
# Radar: one line per model. Beyond a few lines it becomes unreadable: only the best final scores are
# shown at first, the others are added with a click in the legend.
RADAR_DEFAULT_MODELS = 5
# Colours of the scatter plot, ordered so that the first ones, hence the best models, are easy to tell apart.
RADAR_PALETTE = (
    (0.25, 0.79, 0.73), (0.96, 0.43, 0.45), (0.95, 0.82, 0.30), (0.38, 0.65, 0.98),
    (0.56, 0.80, 0.38), (0.77, 0.54, 0.94), (0.98, 0.66, 0.25), (0.27, 0.77, 0.93),
)
RADAR_DASHES = ((), (9, 5), (2, 5))  # one line style per round of the palette
RADAR_ROW = 24      # height of a legend row
RADAR_FADED = 0.2   # opacity of the other models, lines and legend, while one is hovered
RADAR_LEGEND_TOP, RADAR_LEGEND_FOOT = 30, 62

CSS = b"""
* { font-family: Sans; font-size: 14px; color: #dbe6f0; }
window, dialog, messagedialog { background-color: #151e27; color: #dbe6f0; }
headerbar { background-image: none; box-shadow: none; background-color: #101820; color: #edf4fa; border: 0; border-bottom: 1px solid #2b3b49; }
headerbar label { color: #edf4fa; font-size: 15px; font-weight: 700; }
notebook { background-color: #151e27; border-color: #344654; }
notebook > stack { background-color: #151e27; }
notebook > header { background-color: #101820; border: 0; border-bottom: 1px solid #344654; padding: 6px 10px 0; }
notebook > header tab { background-color: #243440; border: 1px solid #344957; border-bottom: 0; border-radius: 8px 8px 0 0; padding: 9px 18px; margin-right: 4px; }
notebook > header tab:checked { box-shadow: none; background-color: #176d69; border-color: #258f87; }
notebook > header tab label { color: #b8c8d6; font-weight: 700; }
notebook > header tab:checked label { color: #fff; }
.page { background-color: #151e27; }
.section-title { font-size: 21px; font-weight: 800; color: #7ad2c8; }
.body-copy { font-size: 14px; color: #b8c7d4; }
.system-info { background-color: #202f3b; border: 1px solid #354b5b; border-radius: 9px; padding: 11px; color: #d6e2ec; }
.footer-panel { background-color: #101820; border-top: 1px solid #30414f; padding: 9px 15px; }
.footer-panel label { color: #d2dee8; font-size: 12px; font-weight: 600; }
button { background-image: none; box-shadow: none; text-shadow: none; background-color: #293945; color: #e1eaf2; border: 1px solid #435867; border-radius: 7px; padding: 7px 12px; font-weight: 600; }
button:hover { background-color: #354b5a; color: #fff; border-color: #587183; }
button.suggested-action { background-image: none; background-color: #167c75; color: #fff; border-color: #23988e; font-weight: 700; }
button.suggested-action:hover { background-color: #1a9187; }
button.suggested-action.destructive-action { background-image: none; background-color: #167c75; color: #fff; border-color: #23988e; }
button.suggested-action.destructive-action:hover { background-color: #1a9187; }
button.destructive-action { background-color: #8c3e43; color: #fff; border-color: #a95459; }
button:disabled { background-color: #202a33; color: #718391; border-color: #303e49; }
entry { background-color: #1b2731; color: #e2ebf3; border: 1px solid #405564; border-radius: 6px; padding: 7px; }
entry:focus { border-color: #2aa69c; }
checkbutton, checkbutton label { color: #d7e2eb; font-weight: 600; }
textview, textview text { background-color: #1b2731; color: #d6e1ea; }
.log-panel { background-color: #1b2731; color: #d6e1ea; border: 1px solid #354957; border-radius: 8px; }
treeview, treeview.view { background-color: #1b2731; color: #dce6ef; }
treeview.overview-table row { padding: 2px 4px; min-height: 27px; }
treeview.overview-table row:nth-child(even) { background-color: #202f3a; }
treeview.view:selected,
treeview.view:selected:focus,
treeview.view:selected:backdrop,
treeview.view row:selected,
treeview.view row:selected:focus,
treeview.view row:selected:backdrop,
treeview.overview-table row:selected {
  background-image: none;
  background-color: #087f78;
  color: #ffffff;
}
treeview.view:selected cell,
treeview.view row:selected cell,
treeview.view row:selected:focus cell,
treeview.view row:selected:backdrop cell {
  background-image: none;
  background-color: #087f78;
  color: #ffffff;
}
treeview.overview-table header button { background-color: #283946; color: #dce7ef; border: 1px solid #3e5361; padding: 5px 7px; font-weight: 700; }
scrolledwindow { background-color: transparent; border: 0; }
scrollbar { background-color: #18232c; }
scrollbar slider { background-color: #526a7b; min-width: 12px; min-height: 12px; border-radius: 6px; }
label:link, label link { color: #54c8bd; }
separator, paned > separator { background-color: #354957; }
paned > separator { background-image: none; border: 0; }
.warning-panel { background-color: #392d1d; border: 1px solid #80602f; border-radius: 8px; padding: 10px; color: #f1d7a8; }
.progress-text { color: #f4fbff; font-size: 11px; font-weight: 800; }
progressbar trough { background-color: #263744; border: 1px solid #3b5262; border-radius: 7px; min-height: 18px; }
progressbar progress { background-color: #2868a6; border-radius: 6px; min-height: 18px; }
progressbar.download-progress progress { background-color: #238b68; }
"""

try:
    locale.setlocale(locale.LC_NUMERIC, "")
except locale.Error:
    pass


def _normalize_locale_separators(value):
    """The system's separators, with the Swiss grouping mark as a plain apostrophe."""
    return value.replace("\u2019", "'").replace("\u02bc", "'").replace("\u2018", "'")


def format_decimal(value, decimals=1, grouping=False):
    try:
        rendered = locale.format_string(f"%.{int(decimals)}f", float(value), grouping=grouping)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    return _normalize_locale_separators(rendered)


def score_text(value):
    """Score from 0 to 100 shown with one decimal; “—” when missing."""
    return "—" if value is None else f"{format_decimal(float(value), 1)}%"


def format_integer(value):
    try:
        rendered = locale.format_string("%d", int(value), grouping=True)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    return _normalize_locale_separators(rendered)


def format_elapsed(seconds):
    seconds = max(0, int(seconds or 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def format_duration(seconds):
    """Duration rounded to the minute, for estimates: “12 min”, “2 h 05 min”."""
    minutes = int(round(max(0.0, seconds) / 60))
    if minutes < 1:
        return "< 1 min"
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def format_end(end, now):
    """Expected end time: “18:40”, “tomorrow 03:40”, “Wed 23, 09:15”."""
    days = (end.date() - now.date()).days
    day = {0: "", 1: "tomorrow "}.get(days, f"{WEEKDAYS[end.weekday()]} {end.day}, ")
    return f"{day}{end:%H:%M}"


def numeric_sort_key(value):
    """First number of a displayed label (“2.90 GB”, “128k”, “75.0%”); None without one."""
    text = re.sub(r"[\u202f\u00a0'’]", "", str(value or ""))
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*([kKmM]?)", text)
    if not match:
        return None
    number = float(match.group(1).replace(",", "."))
    suffix = match.group(2).lower()
    return number * (1000.0 if suffix == "k" else 1_000_000.0 if suffix == "m" else 1.0)


def score_sort_key(value):
    """Displayed score; a model without one comes below every score, as in the Overview."""
    number = numeric_sort_key(value)
    return -1.0 if number is None else number


_AGE_UNITS = (
    (r"minutes?|min", 1 / 1440), (r"hours?|h", 1 / 24), (r"days?|d", 1),
    (r"weeks?|w", 7), (r"months?|mo", 30), (r"years?|y", 365),
)


def release_age_days(value):
    """Approximate age in days of a relative date of Ollama."""
    text = str(value or "").strip().lower()
    if text == "today":
        return 0.0
    if text == "yesterday":
        return 1.0
    match = re.search(r"(\d+)\s*([a-z]+)", text)
    if not match:
        return None
    for pattern, days in _AGE_UNITS:
        if re.fullmatch(pattern, match.group(2)):
            return int(match.group(1)) * days
    return None


_RELEASE_SHORT = {"m": "minute", "h": "hour", "d": "day", "w": "week", "mo": "month", "y": "year"}


def format_release(value):
    """Age given by Ollama (“2 months ago”, “3d”) shown as a duration: “2 months”, “3 days”."""
    text = re.sub(r"\s*\(approx(?:imately)?\.?\)", "", str(value or "—"), flags=re.IGNORECASE).strip() or "—"
    lower = text.lower()
    if lower == "today":
        return "today"
    if lower == "yesterday":
        return "1 day"
    match = re.fullmatch(r"(\d+)\s+(minute|hour|day|week|month|year)s?\s+ago", lower)
    if not match:
        match = re.fullmatch(r"(\d+)\s*(mo|[mhdwy])", lower)
    if match:
        count = int(match.group(1))
        unit = _RELEASE_SHORT.get(match.group(2), match.group(2))
        return f"{count} {unit if count == 1 else unit + 's'}"
    return text


def ram_filter_stops(maximum):
    """Stops of the RAM slider, from 0 to the first one that covers the biggest estimate of the catalogue."""
    try:
        maximum = float(maximum)
    except (TypeError, ValueError):
        maximum = 0.0
    stops = []
    for stop in RAM_FILTER_STOPS:
        stops.append(stop)
        if stop >= maximum and len(stops) > 1:
            return stops
    while stops[-1] < maximum:
        stops.append(stops[-1] * 2)
    return stops


def ram_stop_index(stops, value, upper_bound):
    """Stop of a saved value: the smallest stop ≥ value for the upper bound, the largest stop ≤ value
    for the lower bound; without a value, the matching end."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return len(stops) - 1 if upper_bound else 0
    if upper_bound:
        return next((i for i, stop in enumerate(stops) if stop >= value), len(stops) - 1)
    return max((i for i, stop in enumerate(stops) if stop <= value), default=0)


def ram_in_range(ram, low=None, high=None):
    """Inclusive RAM filter; None = no bound on that side."""
    if low is None and high is None:
        return True
    ram = 0.0 if ram is None else float(ram)
    return (low is None or ram >= low) and (high is None or ram <= high)


# Stops of the Release slider (age in days, month = 30 d, year = 365 d as in release_age_days).
RELEASE_FILTER_STOPS = (0, 1, 2, 3, 7, 14, 21, 30, 60, 90, 120, 150, 180, 270, 365, 545, 730, 1095,
                        1460, 1825, 2190, 2555, 2920, 3285, 3650)


def release_filter_stops(maximum_days):
    """Stops of the Release slider, from today to the first one that covers the oldest publication."""
    try:
        maximum_days = float(maximum_days)
    except (TypeError, ValueError):
        maximum_days = 0.0
    stops = []
    for stop in RELEASE_FILTER_STOPS:
        stops.append(stop)
        if stop >= maximum_days and len(stops) > 1:
            return stops
    while stops[-1] < maximum_days:
        stops.append(stops[-1] + 365)
    return stops


def format_age_short(days):
    """Short label of a stop of the Release slider: “3 d”, “2 wk”, “6 mo”, “2 y”."""
    days = int(days)
    if days < 7:
        return f"{days} d"
    if days < 30:
        return f"{days // 7} wk"
    if days < 365 or days % 365:
        return f"{round(days / 30)} mo"
    return f"{days // 365} y"


def ollama_free_disk_gb():
    """Free space (decimal GB) of the volume where Ollama keeps its models (None if not found)."""
    candidates = [os.environ.get("OLLAMA_MODELS", "")] + list(OLLAMA_MODEL_DIRS)
    for candidate in candidates:
        if not candidate:
            continue
        try:
            os.stat(candidate)
        except PermissionError:
            pass  # folder of the Ollama service, closed to other accounts: its parents are on the same volume
        except (OSError, ValueError):
            continue
        for path in (Path(candidate), *Path(candidate).parents):
            try:
                return shutil.disk_usage(path).free / 1e9
            except OSError:
                continue
    return None


def install_capacity_warnings(models, memory_gb, free_disk_gb):
    """Models that need more than the memory of the machine or the free disk space: [(name, reason), …]."""
    warnings = []
    remaining = free_disk_gb
    for item in models:
        reasons = []
        try:
            ram = float(item.get("ram_gb") or 0)
            disk = float(item.get("disk_gb") or 0)
        except (TypeError, ValueError):
            continue
        if memory_gb is not None and ram > memory_gb:
            reasons.append(f"estimated memory {format_gb(ram)} > {format_gb(memory_gb)} available (RAM, video memory and swap)")
        if remaining is not None:
            if disk > remaining:
                reasons.append(f"download {format_gb(disk)} > {format_gb(max(0.0, remaining))} free")
            remaining -= disk
        if reasons:
            warnings.append((str(item.get("name")), "; ".join(reasons)))
    return warnings


class RangeSlider(Gtk.DrawingArea):
    """Slider with two handles (minimum and maximum) on non-linear stops.

    Used by the RAM and Release filters of the LLM tab and of the chart; ``mark`` puts a discreet mark
    at a value (the memory of the machine for the RAM).

    The handle nearest to the click follows the mouse; with the keyboard, Left/Right move the active
    handle, Down/Up choose the min/max handle. “changed” is sent at each move, “committed” on release.
    """
    __gsignals__ = {
        "changed": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "committed": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }
    PAD = 11
    RADIUS = 8

    def __init__(self, mark=None):
        super().__init__()
        self.mark = mark
        self.stops = [0, 1]
        self.low = 0
        self.high = 1
        self.active = "high"
        self.dragging = None
        self.set_size_request(220, 28)
        self.set_can_focus(True)
        self.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK
                        | Gdk.EventMask.BUTTON1_MOTION_MASK | Gdk.EventMask.KEY_PRESS_MASK
                        | Gdk.EventMask.FOCUS_CHANGE_MASK)
        self.connect("draw", self._on_draw)
        self.connect("button-press-event", self._on_press)
        self.connect("motion-notify-event", self._on_motion)
        self.connect("button-release-event", self._on_release)
        self.connect("key-press-event", self._on_key)
        self.connect("focus-in-event", lambda *_args: self.queue_draw())
        self.connect("focus-out-event", lambda *_args: self.queue_draw())

    def configure(self, stops, low_value=None, high_value=None):
        """Replaces the stops and puts the handles on the saved values (without a signal)."""
        self.stops = list(stops) if len(stops) > 1 else [0, 1]
        self.low = ram_stop_index(self.stops, low_value, False)
        self.high = max(self.low, ram_stop_index(self.stops, high_value, True))
        self.queue_draw()

    def values(self):
        return self.stops[self.low], self.stops[self.high]

    def bounds(self):
        """(min, max) to apply; None when the handle is at its end (no bound)."""
        return (self.stops[self.low] if self.low > 0 else None,
                self.stops[self.high] if self.high < len(self.stops) - 1 else None)

    def set_indices(self, low, high):
        last = len(self.stops) - 1
        low = max(0, min(int(low), last))
        high = max(low, min(int(high), last))
        if (low, high) != (self.low, self.high):
            self.low, self.high = low, high
            self.queue_draw()
            self.emit("changed")
        self.emit("committed")

    def x_for(self, index, width=None):
        width = self.get_allocated_width() if width is None else width
        span = max(1, width - 2 * self.PAD)
        return self.PAD + span * index / max(1, len(self.stops) - 1)

    def mark_position(self):
        """Place of the mark as a fractional stop index; None when it is outside the scale."""
        if self.mark is None or not self.stops[0] < self.mark < self.stops[-1]:
            return None
        above = next(i for i, stop in enumerate(self.stops) if stop >= self.mark)
        below = self.stops[above - 1]
        return above - 1 + (self.mark - below) / (self.stops[above] - below)

    def index_at(self, x, width=None):
        width = self.get_allocated_width() if width is None else width
        span = max(1, width - 2 * self.PAD)
        ratio = min(1.0, max(0.0, (x - self.PAD) / span))
        return int(round(ratio * (len(self.stops) - 1)))

    def _move(self, handle, index):
        if handle == "low":
            index = min(index, self.high)
            changed = index != self.low
            self.low = index
        else:
            index = max(index, self.low)
            changed = index != self.high
            self.high = index
        if changed:
            self.queue_draw()
            self.emit("changed")

    def _on_press(self, _widget, event):
        if event.button != 1:
            return False
        self.grab_focus()
        index = self.index_at(event.x)
        if self.low == self.high:
            # Handles on top of each other: the direction of the click decides which one moves.
            handle = "low" if index < self.low or self.high == len(self.stops) - 1 and index == self.high else "high"
        else:
            low_distance = abs(event.x - self.x_for(self.low))
            high_distance = abs(event.x - self.x_for(self.high))
            handle = "low" if low_distance < high_distance else "high"
        self.active = self.dragging = handle
        self._move(handle, index)
        return True

    def _on_motion(self, _widget, event):
        if self.dragging:
            self._move(self.dragging, self.index_at(event.x))
            return True
        return False

    def _on_release(self, _widget, event):
        if self.dragging and event.button == 1:
            self.dragging = None
            self.emit("committed")
            return True
        return False

    def _on_key(self, _widget, event):
        name = Gdk.keyval_name(event.keyval) or ""
        if name in ("Up", "Down"):
            self.active = "high" if name == "Up" else "low"
            self.queue_draw()
            return True
        if name in ("Left", "Right", "Home", "End"):
            current = self.low if self.active == "low" else self.high
            target = {"Left": current - 1, "Right": current + 1, "Home": 0,
                      "End": len(self.stops) - 1}[name]
            self._move(self.active, max(0, min(target, len(self.stops) - 1)))
            self.emit("committed")
            return True
        return False

    def _on_draw(self, _widget, cr):
        width = self.get_allocated_width()
        middle = self.get_allocated_height() / 2.0

        def rounded(x0, x1, half):
            cr.new_sub_path()
            cr.arc(x0 + half, middle, half, math.pi / 2, 3 * math.pi / 2)
            cr.arc(x1 - half, middle, half, 3 * math.pi / 2, math.pi / 2)
            cr.close_path()

        rounded(self.PAD - 3, width - self.PAD + 3, 3.5)
        cr.set_source_rgb(0x26 / 255, 0x37 / 255, 0x44 / 255)
        cr.fill_preserve()
        cr.set_source_rgb(0x3b / 255, 0x52 / 255, 0x62 / 255)
        cr.set_line_width(1)
        cr.stroke()
        mark = self.mark_position()
        if mark is not None:
            x = self.x_for(mark, width)
            cr.set_source_rgb(0x8a / 255, 0x9b / 255, 0xa8 / 255)
            cr.rectangle(x - 0.75, middle + 6, 1.5, 5)
            cr.fill()
        x_low, x_high = self.x_for(self.low, width), self.x_for(self.high, width)
        rounded(x_low - 3, x_high + 3, 3.5)
        cr.set_source_rgb(0x2a / 255, 0xa6 / 255, 0x9c / 255)
        cr.fill()
        focused = self.has_focus()
        for handle, x in (("low", x_low), ("high", x_high)):
            if focused and handle == self.active:
                cr.arc(x, middle, self.RADIUS + 3, 0, 2 * math.pi)
                cr.set_source_rgba(0x7a / 255, 0xd2 / 255, 0xc8 / 255, 0.55)
                cr.fill()
            cr.arc(x, middle, self.RADIUS, 0, 2 * math.pi)
            cr.set_source_rgb(0xe1 / 255, 0xea / 255, 0xf2 / 255)
            cr.fill_preserve()
            cr.set_source_rgb(0x1f / 255, 0x8f / 255, 0x86 / 255)
            cr.set_line_width(2)
            cr.stroke()
        return False


def family_marker_shape(index, palette_size=8, shape_count=8):
    """Marker shape of family number index; its colour is index % palette_size.

    The shape shifts by one at each round of the palette, so that every (colour, shape) pair stays
    unique up to palette_size × shape_count families.
    """
    return (index % palette_size + index // palette_size) % shape_count


def format_gb(value):
    """Memory and disk sizes, in decimal gigabytes."""
    return f"{format_decimal(value, 2)} GB"


def format_parameters(value):
    """Number of parameters in billions (“8.0 B”), in the number format of the system."""
    text = str(value or "").strip()
    match = re.search(r"([0-9]+(?:[.,][0-9]+)?)\s*[Bb]", text)
    if match:
        raw = match.group(1)
        digits = len(re.split(r"[.,]", raw, maxsplit=1)[1]) if re.search(r"[.,]", raw) else 0
        return format_decimal(float(raw.replace(",", ".")), digits) + " B"
    return text


def format_context(value):
    """Context sizes such as 256000 -> 256k, in the number format of the system."""
    text = str(value or "").strip()
    match = re.fullmatch(r"([0-9]+(?:[.,][0-9]+)?)\s*([kKmMgG]?)", text)
    if not match:
        return text
    raw, suffix = match.group(1), match.group(2).lower()
    number = float(raw.replace(",", "."))
    digits = len(re.split(r"[.,]", raw, maxsplit=1)[1]) if re.search(r"[.,]", raw) else 0
    if suffix:
        return format_decimal(number, digits) + suffix
    if number >= 1000 and number < 1_000_000 and number % 1000 == 0:
        return f"{int(number // 1000)}k"
    return format_decimal(number, digits)

def read_catalog():
    bundled = json.loads(CATALOG_FILE.read_text(encoding="utf-8"))
    discovered = None
    try:
        if USER_CATALOG_FILE.is_file():
            discovered = json.loads(USER_CATALOG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        discovered = None  # Unreadable discovered file: the bundled catalogue can still be used.
    data = combine_catalogs(bundled, discovered)
    models = data.get("models", [])
    if not models:
        raise ValueError("The catalogue is empty.")
    return data

def installed_models():
    req = urllib.request.Request(OLLAMA_HOST + "/api/tags")
    with urllib.request.urlopen(req, timeout=5) as response:
        payload = json.loads(response.read().decode("utf-8"))
    found = {}
    for model in payload.get("models", []):
        name = model.get("name") or model.get("model")
        if name:
            found[name] = {
                "digest": model.get("digest", ""),
                "size": model.get("size", 0),
                "modified": model.get("modified_at", ""),
                "capabilities": model.get("capabilities") or []  # empty with an Ollama that does not say
            }
    return found


def installed_models_patiently(attempts=3, pause=3.0):
    """installed_models before a test: one late answer does not pause the whole queue."""
    for attempt in range(1, attempts + 1):
        try:
            return installed_models()
        except (OSError, ValueError):
            if attempt == attempts:
                raise
            time.sleep(pause)


def end_process(process, grace=20.0):
    """Stops a program started by the application that nobody follows any more: SIGINT, then SIGKILL after grace seconds."""
    if process is None or process.poll() is not None:
        return
    process.stdout.close()  # without a reader, a full pipe would block the program before its end
    try:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=grace)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def model_reasons(name):
    """True if the model thinks before it answers, according to Ollama; None if unknown."""
    request = urllib.request.Request(OLLAMA_HOST + "/api/show", data=json.dumps({"model": name}).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return "thinking" in (json.loads(response.read().decode("utf-8")).get("capabilities") or [])
    except (OSError, ValueError, AttributeError):
        return None


def run_command(args, timeout=10):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


ENGINE_UP_TO_DATE = "Up to date"


def engine_version_display(value):
    """“Up to date” if the test engine is the current one, otherwise the version used."""
    version = str(value or "unversioned")
    return ENGINE_UP_TO_DATE if version == ENGINE_VERSION else version


def apply_application_icon(window):
    """Provide multi-resolution PNG icons to GTK and the X11 window manager."""
    pixbufs = []
    for size in APP_ICON_SIZES:
        icon_path = ROOT / "assets" / "icons" / f"{ICON_NAME}-{size}.png"
        if not icon_path.is_file():
            continue
        try:
            pixbuf = GdkPixbuf.Pixbuf.new_from_file(str(icon_path))
            if pixbuf.get_width() == size and pixbuf.get_height() == size:
                pixbufs.append(pixbuf)
        except (OSError, GLib.Error):
            continue
    if pixbufs:
        Gtk.Window.set_default_icon_name(ICON_NAME)
        Gtk.Window.set_default_icon_list(pixbufs)
        window.set_icon_name(ICON_NAME)
        window.set_icon_list(pixbufs)
        return True
    try:
        window.set_icon_from_file(str(ROOT / "assets" / "local-llm-bench-v4.svg"))
        return True
    except (OSError, GLib.Error):
        return False


class MainWindow(Gtk.Window):
    def __init__(self, database=None):
        super().__init__(title=f"{APP_NAME} v{APP_VERSION}")
        self.set_wmclass("local-llm-bench", "LocalLLMBench")
        self.set_resizable(True)
        apply_application_icon(self)
        for path in (STATE_DIR, DATA_DIR, RUNS_DIR, CONFIG_DIR):
            path.mkdir(parents=True, exist_ok=True)
        self._clear_download_mark()  # left by a window stopped in the middle of a download
        self.db = database or BenchDatabase(DATABASE_FILE)
        self.history_initialized = False
        self._refreshing_history_filters = False
        self._refreshing_results = False
        self._chart_rows = None
        self.radar_choices = {}   # model -> shown or hidden, once it has been clicked in the legend
        self.radar_hover = None   # model under the pointer, brought forward
        self.radar_lines = []     # (point, vertices) of the lines drawn
        self.radar_legend = []    # (x0, y0, x1, y1, point or action) of the clickable areas
        catalog_payload = read_catalog()
        self.catalog = catalog_payload["models"]
        self.catalog_refresh_due = catalog_refresh_due(catalog_payload)
        self.tested_models = self.db.tested_engines()  # {model: test engine of its last finished test}
        self.tested_scores = self.db.tested_scores()   # {model: final score of the same test}
        self.machine = read_machine()
        self.installed = {}
        self.run_process = None
        self.busy = False
        self.operation_busy = False
        self.history_delete_busy = False
        self._stop_requested = False
        self.queue = BenchQueue(QUEUE_FILE)
        self.queue_active = False        # the queue is running its tests one after another
        self._machine_busy = False       # the last test left its place: machine too busy to measure its speed
        self.queue_notice = ""           # reason of the last stop, shown above the queue
        self._stop_after_model = False
        self._run_error = ""
        self.model_reasoning = {}        # {model: thinks or not}, to estimate the durations
        self.test_durations = self.db.test_durations()
        self._busy_started_at = None
        self._progress_current = None
        self._progress_total = None
        self._progress_eta_seconds = None
        self._progress_global = None
        self._progress_event_at = None
        self._quiet_wait = ""
        self._refresh_notify = False
        self._refresh_background = False
        self._close_after_benchmark = False
        self._close_after_models = False
        self.selected_run_report = ""
        self.preferences = self._load_preferences()
        saved_radar = self.preferences.get("radar_choices")
        if isinstance(saved_radar, dict):
            self.radar_choices = {str(model): bool(shown) for model, shown in saved_radar.items()}
        self._restore_geometry()
        self._build()
        # GtkNotebook only switches to a visible page: the saved tabs are restored when the window is
        # shown, since its pages are visible then.
        self._tabs_restored = False
        self.connect("show", self._restore_tabs)
        self.connect("delete-event", self._on_delete_event)
        self.connect("destroy", Gtk.main_quit)
        self.refresh_results()
        try:
            self._restore_unfinished_tests()
        except Exception as exc:
            self.log(f"Unfinished tests not put back in the queue: {exc}")
            self._refresh_queue()
        self.status.set_text("Ready · local SQLite database")
        # Automatic Ollama discovery at most once every 24 h; the button of the catalogue forces a scan.
        auto_discover = self.catalog_refresh_due and "--smoke-test" not in sys.argv
        self.refresh_all(remote_catalog=auto_discover, notify=False, background=auto_discover)
        if "--smoke-test" in sys.argv:
            # After the background tasks of the start (restored sort order…), even on a busy machine.
            GLib.timeout_add(1400, lambda: (GLib.idle_add(self._smoke_exit), False)[1])

    PREFERENCE_GROUPS = ("filters", "sort", "paned_positions", "column_layouts", "column_widths", "radar_choices")

    def _load_preferences(self):
        try:
            data = json.loads(PREFERENCES_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
        if not isinstance(data, dict):
            return {}
        # A damaged group (file edited by hand) starts empty again; the other settings stay.
        return {key: value for key, value in data.items()
                if key not in self.PREFERENCE_GROUPS or isinstance(value, dict)}

    def _persist_preferences(self):
        try:
            PREFERENCES_FILE.parent.mkdir(parents=True, exist_ok=True)
            temporary = PREFERENCES_FILE.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.preferences, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(PREFERENCES_FILE)
        except OSError as exc:
            if hasattr(self, "status"):
                self.status.set_text(f"Preferences not saved: {exc}")

    def _restore_tabs(self, *_args):
        if self._tabs_restored:
            return
        self._tabs_restored = True
        for notebook, saved, last in ((self.notebook, self.preferences.get("tab", 0), 4),
                                      (self.history_notebook, self._saved_filter("history_tab", 0), 2)):
            try:
                notebook.set_current_page(max(0, min(last, int(saved))))
            except (TypeError, ValueError):
                pass
        self.history_notebook.connect(
            "switch-page", lambda _notebook, _page, number: self._store_filter("history_tab", number))

    # Filters, searches and display choices: saved at each change (key “filters” of the preferences) and
    # applied again at the next start.
    def _saved_filter(self, name, default=None):
        filters = self.preferences.get("filters")
        value = filters.get(name) if isinstance(filters, dict) else None
        return default if value is None else value

    def _store_filter(self, name, value):
        filters = self.preferences.get("filters")
        if not isinstance(filters, dict):
            filters = self.preferences["filters"] = {}
        if filters.get(name) != value:
            filters[name] = value
            self._persist_preferences()

    def _remember_choice(self, name, combo, default):
        """Menu with fixed values: saved choice applied again (otherwise default), then each change saved."""
        saved = self._saved_filter(name, default)
        if not isinstance(saved, str) or not combo.set_active_id(saved):
            combo.set_active_id(default)
        combo.connect("changed", lambda widget: widget.get_active_id() is not None
                      and self._store_filter(name, widget.get_active_id()))

    def _remember_text(self, name, entry):
        """Search field: saved text applied again, then each keystroke saved."""
        saved = self._saved_filter(name, "")
        entry.set_text(saved if isinstance(saved, str) else "")
        entry.connect("changed", lambda widget: self._store_filter(name, widget.get_text()))

    def _remember_history_choice(self, name, combo):
        """Menu filled from the history: only a choice of the user is saved, not a refill.

        A choice that is no longer in the history (deleted model) shows “All” without being forgotten.
        """
        combo.connect("changed", lambda widget: not self._refreshing_history_filters
                      and widget.get_active_text() is not None
                      and self._store_filter(name, widget.get_active_text()))

    def _new_vertical_paned(self, key, default_position):
        paned = Gtk.Paned.new(Gtk.Orientation.VERTICAL)
        paned.set_wide_handle(True)
        paned.set_vexpand(True)
        paned.set_hexpand(True)
        saved = self.preferences.get("paned_positions", {}).get(key, default_position)
        try:
            position = max(180, int(saved))
        except (TypeError, ValueError):
            position = default_position
        paned.set_position(position)
        paned.wanted, paned.shown_height = position, 0
        paned.connect("notify::position", self._store_paned_position, key)
        paned.connect("size-allocate", self._restore_paned_position)
        return paned

    @staticmethod
    def _restore_paned_position(paned, allocation):
        """When the window changes size, the separator returns where the user put it, as soon as there is room."""
        if allocation.height != paned.shown_height:
            paned.shown_height = allocation.height
            GLib.idle_add(lambda: paned.set_position(paned.wanted))

    def _store_paned_position(self, paned, _pspec, key):
        """Saves a deliberate move, never the one GTK makes alone when the window changes size."""
        position = int(paned.get_position())
        low, high = paned.get_property("min-position"), paned.get_property("max-position")
        resizing = paned.get_allocated_height() != paned.shown_height
        squeezed = position in (low, high) and not low <= paned.wanted <= high
        if position < 100 or resizing or squeezed:
            return
        paned.wanted = position
        self.preferences.setdefault("paned_positions", {})[key] = position
        self._persist_preferences()

    def _on_sort_column_changed(self, sortable, key):
        try:
            state = sortable.get_sort_column_id()
            if len(state) == 3:
                has_sort, column, order = state
                if not has_sort:
                    return
            elif len(state) == 2:
                column, order = state
                if column is None:
                    return
            else:
                return
            self.preferences.setdefault("sort", {})[key] = {
                "column": int(column),
                "order": "desc" if order == Gtk.SortType.DESCENDING else "asc"
            }
            self._persist_preferences()
        except (TypeError, ValueError, AttributeError):
            pass

    def _attach_sort_persistence(self, sortable, key):
        sortable.connect("sort-column-changed", self._on_sort_column_changed, key)
        saved = self.preferences.get("sort", {}).get(key, {})
        try:
            column = int(saved.get("column"))
            order = Gtk.SortType.DESCENDING if saved.get("order") == "desc" else Gtk.SortType.ASCENDING
            if column >= 0:
                GLib.idle_add(sortable.set_sort_column_id, column, order)
        except (TypeError, ValueError, AttributeError):
            pass

    def _attach_table_persistence(self, tree, sortable, key):
        """Saves the sort order and the column widths; sortable None: table whose order is imposed."""
        if sortable is not None:
            self._attach_sort_persistence(sortable, key)
        tree._llb_widths_ready = False
        tree._llb_restoring_widths = False
        tree.connect("map", self._restore_tree_column_widths, key)
        for column in tree.get_columns():
            column.connect("notify::width", self._tree_column_width_changed, tree, key)

    def _migrate_summary_column_widths(self):
        """1.7.0: Parameters, Disk and RAM inserted after Publisher (position 2) in the Overview.

        The widths are saved by position: those of the following columns are shifted once, so that
        they do not apply to the new columns.
        """
        layouts = self.preferences.setdefault("column_layouts", {})
        if layouts.get("summary", 1) >= 2:
            return
        widths = self.preferences.get("column_widths", {}).get("summary")
        if isinstance(widths, dict):
            moved = {}
            for key, width in widths.items():
                try:
                    index = int(key)
                except (TypeError, ValueError):
                    continue
                moved[str(index + 3 if index >= 3 else index)] = width
            self.preferences["column_widths"]["summary"] = moved
        layouts["summary"] = 2

    # Columns that used to be the last one of their table. GTK stretches the last column to the edge;
    # that stretched width was saved like a choice, then restored as a fixed width once a column had
    # been added behind it, which ended up off screen (Context at 960 px pushed Tested out in Run).
    # Overview, version 5: positions 9 to 14 now hold the final score and the five scores. Date, Tool
    # version and Test engine (6 to 8) go back to their useful width to make room for them: Test engine
    # kept a wider one, and Generation tok/s left the screen.
    STALE_FILLER_WIDTHS = {"run": (2, ("8",)), "catalog": (2, ("9",)),
                           "summary": (5, ("6", "7", "8", "9", "10", "11", "12", "13", "14"))}

    def _migrate_filler_column_widths(self):
        """1.12.0: forgets once the stretched widths of the former last columns."""
        layouts = self.preferences.setdefault("column_layouts", {})
        widths = self.preferences.setdefault("column_widths", {})
        for key, (version, indices) in self.STALE_FILLER_WIDTHS.items():
            if layouts.get(key, 1) >= version:
                continue
            saved = widths.get(key)
            if isinstance(saved, dict):
                for index in indices:
                    saved.pop(index, None)
            layouts[key] = version

    def _migrate_catalog_column_widths(self):
        """2.1.0: Tested moved after Context in the LLM tab (position 8 to 10), so Release goes from 9 to 8."""
        layouts = self.preferences.setdefault("column_layouts", {})
        if layouts.get("catalog", 1) >= 3:
            return
        widths = self.preferences.get("column_widths", {}).get("catalog")
        if isinstance(widths, dict):
            moved = {"8": "10", "9": "8"}
            self.preferences["column_widths"]["catalog"] = {
                moved.get(index, index): width for index, width in widths.items()}
        layouts["catalog"] = 3

    def _restore_tree_column_widths(self, tree, key):
        if getattr(tree, "_llb_widths_ready", False):
            return False
        saved = self.preferences.get("column_widths", {}).get(key, {})
        tree._llb_restoring_widths = True
        try:
            # The last column keeps a free width: GTK stretches it to the edge of the table.
            for index, column in enumerate(tree.get_columns()[:-1]):
                try:
                    width = int(saved.get(str(index)))
                except (TypeError, ValueError):
                    continue
                if width >= 24:
                    column.set_sizing(Gtk.TreeViewColumnSizing.FIXED)
                    column.set_fixed_width(width)
                    column.set_resizable(True)
        finally:
            tree._llb_restoring_widths = False
            tree._llb_widths_ready = True
        GLib.idle_add(self._store_tree_column_widths, tree, key)
        return False

    def _tree_column_width_changed(self, _column, _pspec, tree, key):
        if not getattr(tree, "_llb_widths_ready", False) or getattr(tree, "_llb_restoring_widths", False):
            return
        if not hasattr(self, "_column_width_pending"):
            self._column_width_pending = {}
        if key not in self._column_width_pending:
            self._column_width_pending[key] = GLib.timeout_add(250, self._store_tree_column_widths, tree, key)

    def _store_tree_column_widths(self, tree, key):
        if hasattr(self, "_column_width_pending"):
            self._column_width_pending.pop(key, None)
        widths = {}
        # The width of the last column is not saved: it is the stretching of GTK, not a choice.
        for index, column in enumerate(tree.get_columns()[:-1]):
            width = int(column.get_width())
            if width >= 24:
                widths[str(index)] = width
        if widths and self.preferences.get("column_widths", {}).get(key) != widths:
            self.preferences.setdefault("column_widths", {})[key] = widths
            self._persist_preferences()
        return False

    def _set_markdown_text(self, view, buffer, content):
        view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        view.set_pixels_above_lines(2)
        view.set_pixels_below_lines(4)
        view.set_pixels_inside_wrap(2)
        view.set_left_margin(12)
        view.set_right_margin(12)
        view.set_top_margin(12)
        view.set_bottom_margin(12)
        # Absolute point sizes avoid GTK theme defaults changing the visual
        # hierarchy between headings, paragraphs, bullets and code.
        tags = {
            "h1": buffer.create_tag(
                "llb-h1", family="Sans", size=22 * Pango.SCALE,
                weight=Pango.Weight.BOLD, foreground="#f0f6fb",
                pixels_above_lines=16, pixels_below_lines=9
            ),
            "h2": buffer.create_tag(
                "llb-h2", family="Sans", size=18 * Pango.SCALE,
                weight=Pango.Weight.BOLD, foreground="#7ad2c8",
                pixels_above_lines=15, pixels_below_lines=7
            ),
            "h3": buffer.create_tag(
                "llb-h3", family="Sans", size=15 * Pango.SCALE,
                weight=Pango.Weight.BOLD, foreground="#a9c9e2",
                pixels_above_lines=11, pixels_below_lines=5
            ),
            "muted": buffer.create_tag(
                "llb-muted", family="Sans", size=11 * Pango.SCALE,
                foreground="#a7b6c2", style=Pango.Style.ITALIC,
                pixels_above_lines=2, pixels_below_lines=3
            ),
            "bullet": buffer.create_tag(
                "llb-bullet", family="Sans", size=13 * Pango.SCALE,
                foreground="#d5e2ec", left_margin=18,
                pixels_above_lines=1, pixels_below_lines=4
            ),
            "code": buffer.create_tag(
                "llb-code", family="Monospace", size=11 * Pango.SCALE,
                foreground="#b8d8c9", background="#1d2d37",
                indent=8, left_margin=10, right_margin=10,
                pixels_above_lines=2, pixels_below_lines=3
            ),
            "bold": buffer.create_tag(
                "llb-bold", family="Sans", size=13 * Pango.SCALE,
                weight=Pango.Weight.BOLD, foreground="#eef6fc"
            ),
            "body": buffer.create_tag(
                "llb-body", family="Sans", size=13 * Pango.SCALE,
                foreground="#d6e1ea",
                pixels_above_lines=1, pixels_below_lines=4
            ),
            "bullet2": buffer.create_tag(
                "llb-bullet2", family="Sans", size=13 * Pango.SCALE,
                foreground="#d5e2ec", left_margin=44,
                pixels_above_lines=1, pixels_below_lines=3
            ),
            "inline-code": buffer.create_tag(
                "llb-inline-code", family="Monospace", size=12 * Pango.SCALE,
                foreground="#b8d8c9", background="#1d2d37"
            )
        }

        def insert_inline(text, base):
            # **bold** and `code`, in paragraphs as in lists.
            for part in re.split(r"(\*\*.+?\*\*|`[^`\n]+`)", text):
                if not part:
                    continue
                if part.startswith("**") and part.endswith("**") and len(part) >= 4:
                    buffer.insert_with_tags(buffer.get_end_iter(), part[2:-2], base, tags["bold"])
                elif part.startswith("`") and part.endswith("`") and len(part) >= 2:
                    buffer.insert_with_tags(buffer.get_end_iter(), part[1:-1], base, tags["inline-code"])
                else:
                    buffer.insert_with_tags(buffer.get_end_iter(), part, base)
            buffer.insert_with_tags(buffer.get_end_iter(), "\n", base)
        in_code = False
        fence = chr(96) * 3
        for raw in str(content).splitlines():
            line = raw.rstrip()
            if line.strip().startswith(fence):
                in_code = not in_code
                continue
            if in_code:
                buffer.insert_with_tags(buffer.get_end_iter(), line + "\n", tags["code"])
                continue
            stripped = line.strip()
            if not stripped:
                # Structural spacing comes from heading styles. Do not add a
                # blank screen row after every validation and prompt paragraph.
                continue
            if stripped in ("---", "***", "___"):
                buffer.insert_with_tags(buffer.get_end_iter(), "──────────────────────────────────────────────\n", tags["muted"])
                continue
            heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
            if heading:
                level = len(heading.group(1))
                title = heading.group(2).strip().strip("#").strip()
                buffer.insert_with_tags(buffer.get_end_iter(), title + "\n", tags[f"h{level}"])
                continue
            bullet = re.match(r"^[-*+]\s+(.*)$", stripped)
            numbered = re.match(r"^\d+[.)]\s+(.*)$", stripped)
            if bullet or numbered:
                body = (bullet or numbered).group(1)
                nested = len(line) - len(line.lstrip()) >= 2
                insert_inline(("◦  " if nested else "•  ") + body,
                              tags["bullet2" if nested else "bullet"])
                continue
            if stripped.startswith(">"):
                buffer.insert_with_tags(buffer.get_end_iter(), stripped.lstrip("> ") + "\n", tags["muted"])
                continue
            insert_inline(line, tags["body"])
        if in_code:
            buffer.insert_with_tags(buffer.get_end_iter(), "\n[incomplete code block]\n", tags["muted"])

    def _restore_geometry(self):
        width, height, x, y, maximized = 1320, 860, -1, -1, False
        try:
            data = json.loads(WINDOW_FILE.read_text(encoding="utf-8"))
            width = max(1080, int(data.get("width", width)))
            height = max(720, int(data.get("height", height)))
            x, y = int(data.get("x", -1)), int(data.get("y", -1))
            maximized = bool(data.get("maximized", False))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        screen = Gdk.Screen.get_default()
        if screen is not None:
            try:
                area = screen.get_monitor_workarea(screen.get_primary_monitor())
                if area.width > 0 and area.height > 0:
                    width = min(width, max(720, area.width - 80))
                    height = min(height, max(560, area.height - 96))
                    if x >= 0 and y >= 0:
                        x = min(max(x, area.x), max(area.x, area.x + area.width - width))
                        y = min(max(y, area.y), max(area.y, area.y + area.height - height))
            except (AttributeError, TypeError, ValueError):
                pass
        self.set_default_size(width, height)
        if x >= 0 and y >= 0:
            self.move(x, y)
        else:
            self.set_position(Gtk.WindowPosition.CENTER)
        self.was_maximized = maximized

    def _on_delete_event(self, *_args):
        if self.history_delete_busy:
            self.message(
                "History deletion in progress",
                "Please wait until the deletion is finished before closing the application."
            )
            return True
        if self.busy:
            # 1.25.3: a download may run during the test; the question mentions it and the window waits
            # for the end of both, instead of cutting the download when it closes.
            downloading = self._downloading()
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
                buttons=Gtk.ButtonsType.YES_NO, text="A task is running"
            )
            dialog.format_secondary_text(
                "Closing stops the current test. The measurements already made and the queue are kept: "
                "next time, “Resume the queue” will go on from there. "
                + ("The download in progress is cancelled too: Ollama keeps the parts already received, and "
                   "installing the model again will resume from there. " if downloading else "")
                + "Stop and close?"
                if self.queue_active else
                "Closing interrupts the current operation. Interrupt and close?"
            )
            answer = dialog.run()
            dialog.destroy()
            if answer == Gtk.ResponseType.YES:
                self._close_after_benchmark = True
                if downloading:
                    self._close_after_models = True
                    self.cancel_downloads()
                self.stop_benchmark()
                self._sync_busy_actions()
                self._close_when_idle()  # the task may have ended during the question
            return True
        if self._downloading():
            # 1.8.0: a stalled download prevented the application from closing.
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
                buttons=Gtk.ButtonsType.YES_NO, text="A download is in progress"
            )
            dialog.format_secondary_text(
                "Closing cancels the current download and those still waiting. Ollama keeps the parts already "
                "received: installing the model again will resume from there. Cancel and close?"
            )
            answer = dialog.run()
            dialog.destroy()
            if answer == Gtk.ResponseType.YES:
                self._close_after_models = True
                self.cancel_downloads()
                self._sync_busy_actions()
                self._close_when_idle()  # the download may have ended during the question
            return True
        if self.operation_busy:
            self.message(
                "Ollama operation in progress",
                "A model is being removed. "
                "Please wait until it is finished before closing the application."
            )
            return True
        self._save_geometry()
        return False

    def _save_geometry(self, *_args):
        try:
            width, height = self.get_size()
            x, y = self.get_position()
            WINDOW_FILE.parent.mkdir(parents=True, exist_ok=True)
            WINDOW_FILE.write_text(json.dumps({
                "width": width, "height": height, "x": x, "y": y,
                "maximized": self.is_maximized(),
                "tab": self.notebook.get_current_page() if hasattr(self, "notebook") else 0
            }, indent=2), encoding="utf-8")
            self.preferences["tab"] = self.notebook.get_current_page() if hasattr(self, "notebook") else 0
            self._persist_preferences()
        except OSError as exc:
            self.log(f"Preferences not saved: {exc}")
        return False

    def _page(self):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        box.set_border_width(14)
        box.get_style_context().add_class("page")
        return box

    def _title(self, value):
        label = Gtk.Label(label=value)
        label.set_xalign(0)
        label.get_style_context().add_class("section-title")
        return label

    def _info(self, value):
        label = Gtk.Label(label=value)
        label.set_xalign(0)
        label.set_line_wrap(True)
        label.get_style_context().add_class("body-copy")
        return label

    def _scroller(self, widget, height=220, expand=False):
        box = Gtk.ScrolledWindow()
        box.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        box.set_min_content_height(height)
        box.add(widget)
        if expand:
            box.set_vexpand(True)
        return box

    def _text_view(self, monospace=False):
        view = Gtk.TextView()
        view.set_editable(False)
        view.set_cursor_visible(False)
        view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        view.set_left_margin(10)
        view.set_right_margin(10)
        view.set_top_margin(8)
        view.set_bottom_margin(8)
        if monospace:
            view.set_monospace(True)
            view.override_font(Pango.FontDescription.from_string("DejaVu Sans Mono 10"))
        view.get_style_context().add_class("log-panel")
        return view

    def _build(self):
        settings = Gtk.Settings.get_default()
        if settings:
            settings.set_property("gtk-application-prefer-dark-theme", True)
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.add(outer)
        header = Gtk.HeaderBar()
        header.set_decoration_layout("menu:minimize,maximize,close")
        header.set_show_close_button(True)
        header.props.title = f"{APP_NAME} · v{APP_VERSION}"
        self.set_titlebar(header)
        self.notebook = Gtk.Notebook()
        self.notebook.set_scrollable(True)
        self.notebook.append_page(self._build_run(), Gtk.Label(label="Run"))
        self.notebook.append_page(self._build_llm(), Gtk.Label(label="LLM"))
        self.notebook.append_page(self._build_results(), Gtk.Label(label="History"))
        self.notebook.append_page(self._build_information(), Gtk.Label(label="Information"))
        self.notebook.append_page(self._build_version(), Gtk.Label(label="Version"))
        self.notebook.connect("switch-page", self._page_switched)
        outer.pack_start(self.notebook, True, True, 0)
        # One line per operation: its text on the left, its bar on the right (see _layout_footer).
        self.footer = Gtk.Grid(column_spacing=12, row_spacing=3)
        self.footer.get_style_context().add_class("footer-panel")
        self.status = self._footer_text("Starting…")
        self.progress, self.progress_text, self.progress_row = self._footer_bar()
        self.download_status = self._footer_text("")
        self.download_progress, self.download_progress_text, self.download_progress_row = self._footer_bar()
        self.download_progress.get_style_context().add_class("download-progress")
        self.footer.attach(self.status, 0, 0, 1, 1)
        self.footer.attach(self.progress_row, 1, 0, 1, 1)
        self.footer.attach(self.download_status, 0, 1, 1, 1)
        self.footer.attach(self.download_progress_row, 1, 1, 1, 1)
        for widget in (self.progress_row, self.download_status, self.download_progress_row):
            widget.show_all()
            widget.set_no_show_all(True)  # only _layout_footer decides, not the show_all of the window
        self._layout_footer()
        outer.pack_end(self.footer, False, False, 0)
        self._install_button_state_tracking(outer)

    @staticmethod
    def _footer_text(value):
        label = Gtk.Label(label=value)
        label.set_xalign(0)
        label.set_ellipsize(Pango.EllipsizeMode.END)
        label.set_width_chars(FOOTER_TEXT_CHARS)
        label.set_max_width_chars(FOOTER_TEXT_CHARS)
        label.set_size_request(-1, 20)  # height of a bar: the footer keeps its height when the bar disappears
        return label

    @staticmethod
    def _footer_bar():
        """(bar, text written on it, widget that holds both)."""
        bar = Gtk.ProgressBar()
        bar.set_show_text(False)
        text = Gtk.Label(label="")
        text.get_style_context().add_class("progress-text")
        text.set_ellipsize(Pango.EllipsizeMode.END)
        text.set_halign(Gtk.Align.CENTER)
        text.set_valign(Gtk.Align.CENTER)
        overlay = Gtk.Overlay()
        overlay.add(bar)
        overlay.add_overlay(text)
        overlay.set_overlay_pass_through(text, True)
        overlay.set_hexpand(True)
        return bar, text, overlay

    def _layout_footer(self):
        """Shows a bar only while its operation runs, on the line of the text that describes it."""
        downloading = self._downloading()
        both = self.busy and downloading
        self.progress_row.set_visible(self.busy)
        self.download_progress_row.set_visible(downloading)
        self.download_status.set_visible(both)
        # A download alone takes the first line, that of the status text; next to a benchmark it has its own.
        self.footer.child_set_property(self.download_progress_row, "top-attach", int(both))
        # Next to a bar, the text has a fixed width: the bar would move at each new text. Alone, it takes the line.
        alone = not self.busy and not downloading
        self.status.set_width_chars(-1 if alone else FOOTER_TEXT_CHARS)
        self.status.set_max_width_chars(-1 if alone else FOOTER_TEXT_CHARS)
        self.status.set_hexpand(alone)

    def _say_download(self, text):
        """Text of the download, on the line of its bar: during a benchmark, the status text is not its own."""
        self.download_status.set_text(text)
        if not self.busy:
            self.status.set_text(text)

    def _log_download(self, message):
        self.log(message, download=True)

    def _install_button_state_tracking(self, root):
        def visit(widget):
            if isinstance(widget, Gtk.Button):
                widget.connect("notify::sensitive", self._button_sensitivity_changed)
                self._button_sensitivity_changed(widget, None)
            if isinstance(widget, Gtk.Container):
                for child in widget.get_children():
                    visit(child)
        visit(root)

    @staticmethod
    def _button_sensitivity_changed(button, _pspec):
        context = button.get_style_context()
        enabled = button.get_sensitive()
        if getattr(button, "_llb_state_managed", False):
            enabled = enabled and bool(getattr(button, "_llb_visual_active", False))
        if enabled:
            context.add_class("suggested-action")
        else:
            context.remove_class("suggested-action")
            if getattr(button, "_llb_state_managed", False):
                context.remove_class("destructive-action")

    def _install_tree_selection_highlight(self, tree, color_column=None):
        """Paint the whole selected row and every cell, including sorted/filter proxy models.

        color_column: column of the model that gives the text colour of the rows that are not selected."""
        selection = tree.get_selection()
        highlight_css = Gtk.CssProvider()
        highlight_css.load_from_data(
            b"treeview.view:selected, treeview.view:selected:focus, treeview.view:selected:backdrop, "
            b"treeview.view row:selected, treeview.view row:selected:focus, treeview.view row:selected:backdrop "
            b"{ background-image: none; background-color: #087f78; color: #ffffff; } "
            b"treeview.view:selected cell, treeview.view row:selected cell "
            b"{ background-image: none; background-color: #087f78; color: #ffffff; }"
        )
        tree.get_style_context().add_provider(highlight_css, Gtk.STYLE_PROVIDER_PRIORITY_USER)
        tree._llb_highlight_css = highlight_css

        def redraw(*_args):
            tree.queue_draw()

        selection.connect("changed", redraw)
        tree.connect("cursor-changed", redraw)
        tree.connect("button-release-event", lambda *_args: (tree.queue_draw(), False)[1])

        def style_cell(_column, cell, model, tree_iter, _data=None):
            try:
                selected = selection.iter_is_selected(tree_iter)
            except (TypeError, ValueError):
                selected = selection.path_is_selected(model.get_path(tree_iter))
            if selected:
                cell.set_property("cell-background", "#087f78")
                cell.set_property("cell-background-set", True)
                if cell.find_property("background") is not None:
                    cell.set_property("background", "#087f78")
                    cell.set_property("background-set", True)
                if cell.find_property("foreground") is not None:
                    cell.set_property("foreground", "#ffffff")
                    cell.set_property("foreground-set", True)
            else:
                cell.set_property("cell-background-set", False)
                if cell.find_property("background-set") is not None:
                    cell.set_property("background-set", False)
                if cell.find_property("foreground-set") is not None:
                    color = model.get_value(tree_iter, color_column) if color_column is not None else ""
                    cell.set_property("foreground-set", bool(color))
                    if color:
                        cell.set_property("foreground", color)

        for column in tree.get_columns():
            for renderer in column.get_cells():
                column.set_cell_data_func(renderer, style_cell)

    def _page_switched(self, _notebook, _page, page_number):
        GLib.idle_add(self._save_geometry)
        # GTK switch-page emits (notebook, page_widget, page_number).
        # History queries are deferred until the user opens this tab.
        if int(page_number) == 2 and not self.history_initialized:
            GLib.idle_add(self._ensure_history_loaded)
        return False

    def _ensure_history_loaded(self):
        if not self.history_initialized:
            self.history_initialized = True
            self._refresh_history_filters()
        return False

    # ------------------------------- Run ---------------------------------
    def _build_run(self):
        page = self._page()
        outputs_paned = self._new_vertical_paned("run-outputs", 640)
        tables_paned = self._new_vertical_paned("run-queue", 300)
        for paned, upper, lower in (
            (tables_paned, self._build_queue_area(), self._build_installed_area()),
            (outputs_paned, tables_paned, self._build_outputs_area()),
        ):
            paned.pack1(upper, resize=True, shrink=False)
            paned.pack2(lower, resize=True, shrink=False)
        self.run_queue_paned, self.run_paned = tables_paned, outputs_paned
        page.pack_start(outputs_paned, True, True, 0)
        return page

    def _run_area(self):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_border_width(6)
        return box

    @staticmethod
    def _action_button(label, tooltip, callback, bar, end=False):
        button = Gtk.Button(label=label)
        button.set_tooltip_text(tooltip)
        button.connect("clicked", callback)
        (bar.pack_end if end else bar.pack_start)(button, False, False, 0)
        return button

    # Text colour of a queue row according to its state; waiting keeps the ordinary colour.
    QUEUE_COLORS = {RUNNING: "#7ad2c8", DONE: "#8fa6b5", FAILED: "#f0a0a4", WAITING: ""}

    START_TIP = ("Tests the waiting models one after another, in the order of the table. Each finished model is added "
                 "to the History at once. Plug a laptop in: a test takes from 30 minutes to several hours.")
    START_DURING_DOWNLOAD_TIP = ("The benchmark can start during an Ollama download. "
                                 "Each operation has its own progress bar. The speed and long-context measurements "
                                 "wait for the end of the download, which would distort them; the questions go "
                                 "first meanwhile.")

    def _build_queue_area(self):
        area = self._run_area()
        heading = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        heading.pack_start(self._title("Queue"), False, False, 0)
        self.queue_status = self._info("")
        self.queue_status.set_ellipsize(Pango.EllipsizeMode.END)
        self.queue_status.set_line_wrap(False)
        heading.pack_start(self.queue_status, True, True, 0)
        area.pack_start(heading, False, False, 0)

        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.run_button = self._action_button("Start the queue", self.START_TIP, self.start_queue, bar)
        self.stop_after_button = self._action_button(
            "Stop after this model",
            "Finishes the current test, adds it to the History, then stops the queue. A second click cancels this stop.",
            self.toggle_stop_after_model, bar)
        self.stop_button = self._action_button(
            "Stop now",
            "Stops the test immediately. Only the current question is lost: the model stays at the head of the "
            "queue with its measurements, and will go on from where it stopped.",
            self.stop_benchmark, bar)
        self.queue_clear_button = self._action_button(
            "Clear finished", "Removes the finished models from the queue. Their results stay in the History.",
            self.clear_finished_tests, bar, end=True)
        self.queue_retry_button = self._action_button(
            "Retry", "Puts the selected failures back at the end of the queue. The measurements already made are kept.",
            self.retry_failed_tests, bar, end=True)
        self.queue_remove_button = self._action_button(
            "Remove", "Removes the selected rows from the queue, except the current test.",
            self.remove_from_queue, bar, end=True)
        self.queue_down_button = self._action_button(
            "Move down", "Moves the selected models one place later.",
            lambda *_: self._move_in_queue(1), bar, end=True)
        self.queue_up_button = self._action_button(
            "Move up", "Moves the selected models one place earlier. The current test is never interrupted.",
            lambda *_: self._move_in_queue(-1), bar, end=True)
        area.pack_start(bar, False, False, 0)

        # identifier, rank, model, state, percentage, measurements, time left, end, note, colour, tooltip
        self.queue_store = Gtk.ListStore(str, str, str, str, int, str, str, str, str, str, str)
        self.queue_tree = Gtk.TreeView(model=self.queue_store)
        self.queue_tree.get_style_context().add_class("overview-table")
        for index, title, width, tip in (
            (1, "No.", 45, "Order in which the waiting models will run."),
            (2, "Model / tag", 210, "Exact identifier of the Ollama model, tag included."),
            (3, "State", 110, "Waiting, to resume (already started), speed pending (only the speed is left, it waits for a "
                              "quiet machine), running, finished or failed."),
            (5, "Progress", 170, "Measurements made out of those of a full test. The bar follows the time: "
                                 "the longest measurements count for more."),
            (6, "Time left", 125, "Estimate. A model already tested uses the duration of its last test. For a model "
                                  "never tested, “?” marks a mere order of magnitude, taken from the models of a similar size."),
            (7, "Expected end", 130, "Expected end time if the queue runs without a stop; actual time for a finished test."),
            (8, "Result or note", 300, "Final score of a finished test, or the reason of a stop or a failure."),
        ):
            if index == 5:
                renderer = Gtk.CellRendererProgress()
                column = Gtk.TreeViewColumn(title, renderer, text=5, value=4)
            else:
                renderer = Gtk.CellRendererText()
                column = Gtk.TreeViewColumn(title, renderer, text=index)
            column.set_resizable(True)
            column.set_min_width(width)
            header = Gtk.Label(label=title)
            header.set_tooltip_text(tip)
            column.set_widget(header)
            header.show()
            self.queue_tree.append_column(column)
        self.queue_tree.set_tooltip_column(10)
        selection = self.queue_tree.get_selection()
        selection.set_mode(Gtk.SelectionMode.MULTIPLE)
        selection.connect("changed", lambda *_: self._update_run_actions())
        self._install_tree_selection_highlight(self.queue_tree, color_column=9)
        self._attach_table_persistence(self.queue_tree, None, "queue")
        area.pack_start(self._scroller(self.queue_tree, 105, expand=True), True, True, 0)
        return area

    def _build_installed_area(self):
        area = self._run_area()
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        heading = self._title("Installed models")
        heading.set_margin_end(8)
        bar.pack_start(heading, False, False, 0)
        self.queue_add_button = self._action_button(
            "Add to the queue", "Adds the ticked models at the end of the queue, even during a test.",
            lambda *_: self.add_to_queue(), bar)
        self.queue_next_button = self._action_button(
            "Test next", "Puts the ticked models right after the current test, before the others.",
            lambda *_: self.add_to_queue(first=True), bar)
        self.select_all_button = self._action_button(
            "Select all", "Ticks all the models shown in this table.",
            self.select_all_run_models, bar)
        self.run_uninstall_button = self._action_button(
            "Uninstall", "Deletes the ticked models from Ollama, after a confirmation. The reports and the history are "
            "kept. Not possible during a test or a download.",
            self.uninstall_run_models, bar)
        self.run_tested_filter = self._run_filter(
            "run_tested", "Tested", "Filters on the existence of at least one finished test for this exact tag.",
            (("all", "All"), ("yes", "Tested"), ("no", "Never tested")), bar)
        self.run_engine_filter = self._run_filter(
            "run_engine", "Test engine",
            f"Up to date: last test made with the current test engine ({ENGINE_VERSION}). Not up to date: all the others, "
            "models never tested included. Add Tested = Tested to keep only the tests of an older engine.",
            (("all", "All"), ("yes", "Up to date"), ("no", "Not up to date")), bar)
        self.refresh_models_button = self._action_button(
            "Refresh the installed models",
            "Asks Ollama on this machine and refreshes the list of the models actually installed.",
            lambda *_: self.refresh_all(remote_catalog=False), bar, end=True)
        area.pack_start(bar, False, False, 0)

        self.run_store = Gtk.ListStore(bool, str, str, str, str, str, str, str, str, str, str, str)
        self.run_filter = self.run_store.filter_new()
        self.run_filter.set_visible_func(self._run_model_visible)
        self.run_sort = Gtk.TreeModelSort(model=self.run_filter)
        self._install_sort_keys(self.run_sort, {3: numeric_sort_key, 4: numeric_sort_key, 5: numeric_sort_key,
                                                7: release_age_days, 8: numeric_sort_key, 11: score_sort_key})
        self.run_tree = Gtk.TreeView(model=self.run_sort)
        self.run_tree.get_style_context().add_class("overview-table")
        toggle = Gtk.CellRendererToggle()
        toggle.connect("toggled", self._toggle_run_model)
        col = Gtk.TreeViewColumn("Selection", toggle, active=0)
        col.set_resizable(True)
        col.set_sort_column_id(0)
        self.run_tree.append_column(col)
        run_columns = [
            (1, "Family", 105, "Generic family of the model."),
            (2, "Model / tag", 190, "Exact identifier of the Ollama model, tag included."),
            (3, "Parameters", 90, "Announced number of parameters, in billions."),
            (4, "Disk", 75, "Size of the weights on disk."),
            (5, "RAM", 75, "Estimate of the memory needed."),
            (6, "Publisher", 125, "Organisation that publishes the model."),
            (7, "Release", 92, "Time since the publication of the model (for example “2 months”)."),
            (8, "Context", 82, "Announced context size."),
            (9, "Tested", 70, "Yes if this exact tag has at least one finished test in the history. Removing the "
                              "model does not erase it: it shows “Yes” again once reinstalled."),
            (11, "Score", 65, self.TESTED_SCORE_TIP),
            (10, "Test engine", 105, f"“Up to date” if the last finished test was made with the current test engine "
                                     f"({ENGINE_VERSION}); otherwise, the version used. “—”: never tested.")
        ]
        for index, title, width, tip in run_columns:
            renderer = Gtk.CellRendererText()
            column = Gtk.TreeViewColumn(title, renderer, text=index)
            column.set_resizable(True)
            column.set_min_width(width)
            column.set_sort_column_id(index)
            header = Gtk.Label(label=title)
            header.set_tooltip_text(tip)
            column.set_widget(header)
            header.show()
            column.set_clickable(True)
            self.run_tree.append_column(column)
        self.run_tree.set_headers_visible(True)
        self.run_tree.get_selection().set_mode(Gtk.SelectionMode.SINGLE)
        self._install_tree_selection_highlight(self.run_tree)
        self._attach_table_persistence(self.run_tree, self.run_sort, "run")
        area.pack_start(self._scroller(self.run_tree, 105, expand=True), True, True, 0)
        return area

    TESTED_SCORE_TIP = (f"Final score of the last finished test of this exact tag, as in the Overview: {FINAL_FORMULA}. "
                        "Empty: never tested.")

    def _run_filter(self, name, title, tooltip, options, bar):
        """Drop-down list that filters the installed models; the choice is kept from one session to the next."""
        label, combo = Gtk.Label(label=title), Gtk.ComboBoxText()
        label.set_margin_start(8)
        for key, text in options:
            combo.append(key, text)
        self._remember_choice(name, combo, "all")
        combo.connect("changed", self._run_filter_changed)
        for widget in (label, combo):
            widget.set_tooltip_text(tooltip)
            bar.pack_start(widget, False, False, 0)
        return combo

    def _run_model_visible(self, model, it, _data=None):
        for combo, column, value in ((self.run_tested_filter, 9, "Yes"), (self.run_engine_filter, 10, ENGINE_UP_TO_DATE)):
            wanted = combo.get_active_id()
            if wanted != "all" and (model.get_value(it, column) == value) != (wanted == "yes"):
                return False
        return True

    def _run_filter_changed(self, *_args):
        """Hiding a row unticks it: the buttons only act on what is visible."""
        self.run_filter.refilter()
        visible = {row[2] for row in self.run_filter}
        for row in self.run_store:
            if row[0] and row[2] not in visible:
                row[0] = False
        self._update_run_actions()

    def _build_outputs_area(self):
        area = self._run_area()
        area.pack_start(self._title("Progress and output"), False, False, 0)
        self.output_notebook = Gtk.Notebook()
        self.output_notebook.set_scrollable(True)
        progress_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        progress_page.set_border_width(6)
        self.run_output = self._text_view(monospace=True)
        self.run_output.set_wrap_mode(Gtk.WrapMode.NONE)
        self.run_buffer = self.run_output.get_buffer()
        self.run_buffer.set_text(
            "Waiting for the output of the test engine.\n"
            "Progress, time left, test identifiers and verdicts will be shown here as they are written."
        )
        progress_page.pack_start(self._scroller(self.run_output, 120, expand=True), True, True, 0)
        self.output_notebook.append_page(progress_page, Gtk.Label(label="Benchmark output"))
        technical_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        technical_page.set_border_width(6)
        self.technical_output = self._text_view(monospace=True)
        self.technical_buffer = self.technical_output.get_buffer()
        self.technical_buffer.set_text(self._load_activity_log())
        technical_page.pack_start(self._scroller(self.technical_output, 120, expand=True), True, True, 0)
        self.output_notebook.append_page(technical_page, Gtk.Label(label="Activity log"))
        area.pack_start(self.output_notebook, True, True, 0)
        return area

    # Display of the queue
    def _item_remaining(self, item):
        """Time left for a row in seconds, and whether the estimate comes from this very model."""
        if item["state"] == RUNNING and self._progress_global is not None:
            return self._progress_figures()[2], True
        name = item["model"]
        size_gb = (self.installed.get(name, {}).get("size") or 0) / 1e9
        duration, known = estimate_duration(name, size_gb, self.model_reasoning.get(name), self.test_durations)
        return remaining_time(item, duration), known or bool(item["measured"] and item["remaining_s"] is not None)

    def _queue_rows(self):
        """Rows of queue_store and total time left in seconds, None if a model cannot be estimated."""
        rows, rank, total, now = [], 0, 0.0, datetime.now()
        for item in self.queue.items:
            state, note = item["state"], item["note"]
            remaining, known = self._item_remaining(item)
            left = end = number = ""
            if state in (DONE, FAILED):
                label = "Finished" if state == DONE else "Failed"
                if item["finished_at"]:
                    end = format_end(datetime.fromisoformat(item["finished_at"]).replace(tzinfo=None), now)
            else:
                label = ("Running" if state == RUNNING else "Speed pending" if item["speed_only"]
                         else "To resume" if item["measured"] else "Waiting")
                if state == RUNNING and self._quiet_wait:
                    # Passing note, never saved in the queue.
                    note = "Waiting for a quiet machine: " + self._quiet_wait
                if state == WAITING:
                    rank += 1
                    number = str(rank)
                total = None if total is None or remaining is None else total + remaining
                left = "—" if remaining is None else format_duration(remaining) + ("" if known else " ?")
                if left[0].isdigit():
                    left = "≈ " + left
                end = "—" if total is None or not self.queue_active else format_end(now + timedelta(seconds=total), now)
                if self._stop_after_model and state == WAITING:
                    end = "—"
            percent = 100 if state == DONE else int(round(100 * (
                item["fraction"] or item["measured"] / item["total"])))
            rows.append([item["id"], number, item["model"], label, max(0, min(100, percent)),
                         f"{item['measured']} / {item['total']}", left, end, note, self.QUEUE_COLORS[state],
                         GLib.markup_escape_text(note or f"{item['model']} · {label.lower()}")])
        return rows, total

    def _selected_queue_ids(self):
        model, paths = self.queue_tree.get_selection().get_selected_rows()
        return [model[path][0] for path in paths]

    def _refresh_queue(self):
        """Shows the queue again without losing the selection, the summary and the state of the buttons."""
        if not hasattr(self, "queue_store"):
            return
        if self.queue.problem:
            self.log("ERROR: " + self.queue.problem)
            self.queue.problem = ""
        rows, total = self._queue_rows()
        shown_ids, wanted_ids = [row[0] for row in self.queue_store], [row[0] for row in rows]
        if shown_ids != wanted_ids and sorted(shown_ids) == sorted(wanted_ids):
            # Same rows in another order (Move up, Move down): reordered in place, the selection and the
            # scrolling stay; emptying the list would bring it back to the top.
            place = {item_id: index for index, item_id in enumerate(shown_ids)}
            self.queue_store.reorder([place[item_id] for item_id in wanted_ids])
            shown_ids = wanted_ids
        if shown_ids == wanted_ids:
            for shown, row in zip(self.queue_store, rows):
                for index, value in enumerate(row):
                    if shown[index] != value:
                        shown[index] = value
        else:
            chosen = set(self._selected_queue_ids())
            adjustment = self.queue_tree.get_vadjustment()
            top = adjustment.get_value() if adjustment else 0.0
            self.queue_store.clear()
            for row in rows:
                added = self.queue_store.append(row)
                if row[0] in chosen:
                    self.queue_tree.get_selection().select_iter(added)
            if adjustment and top:
                # Rows added or removed: the list stays at about the same place.
                GLib.idle_add(lambda: adjustment.set_value(
                    min(top, max(0.0, adjustment.get_upper() - adjustment.get_page_size()))) and False)
        self.queue_status.set_text(self._queue_summary(total))
        self.queue_status.set_tooltip_text(self.queue_status.get_text())
        self._update_run_actions()

    def _queue_summary(self, total):
        """The state of the queue in one sentence."""
        waiting = len(self.queue.waiting())
        running = self.queue.running()
        models = "model" if waiting == 1 else "models"
        if self.queue_active and running:
            if self._stop_requested:
                return f"Stopping {running['model']}…"
            if self._stop_after_model:
                return f"Running: {running['model']} · the queue will stop afterwards" + (
                    f", {waiting} {models} kept waiting" if waiting else "")
            now = datetime.now()
            end = "" if total is None else (f" · end of the queue around {format_end(now + timedelta(seconds=total), now)} "
                                            f"(in {format_duration(total)})")
            return f"Running: {running['model']} · {waiting or 'no'} {models} afterwards{end}"
        if waiting:
            duration = "" if total is None else f", about {format_duration(total)} of tests"
            state = self.queue_notice or "Queue stopped"
            return state + f" · {waiting} {models} waiting{duration}"
        failures = sum(item["state"] == FAILED for item in self.queue.items)
        if failures:
            return f"Queue finished · {failures} failure{'s' if failures > 1 else ''} to look at"
        if self.queue.items:
            return "Queue finished · results in the History"
        return "Queue empty · tick some installed models, then “Add to the queue”"

    def _update_run_actions(self):
        if not hasattr(self, "queue_add_button"):
            return
        chosen = self._selected_queue_ids()
        states = {self.queue.get(item_id)["state"] for item_id in chosen if self.queue.get(item_id)}
        following, downloading = self.queue.next_item(), self._downloading()
        self.run_button.set_label("Queue running" if self.queue_active else
                                  "Resume the queue" if following and following["measured"] else "Start the queue")
        self.run_button.set_tooltip_text(self.START_DURING_DOWNLOAD_TIP if downloading else self.START_TIP)
        self.run_button.set_sensitive(bool(following) and not self.busy and not self._closing()
                                      and (downloading or not self.operation_busy))
        self.stop_after_button.set_label("Cancel the planned stop" if self._stop_after_model else "Stop after this model")
        self.stop_after_button.set_sensitive(self.queue_active and not self._stop_requested)
        self.stop_button.set_sensitive(self.queue_active and not self._stop_requested)
        self.queue_up_button.set_sensitive(self.queue.can_move(chosen, -1))
        self.queue_down_button.set_sensitive(self.queue.can_move(chosen, 1))
        self.queue_remove_button.set_sensitive(bool(states - {RUNNING}))
        self.queue_retry_button.set_sensitive(FAILED in states)
        self.queue_clear_button.set_sensitive(any(item["state"] == DONE for item in self.queue.items))
        checked = bool(self._selected_run_models())
        self.queue_add_button.set_sensitive(checked)
        self.queue_next_button.set_sensitive(checked)
        self.run_uninstall_button.set_sensitive(checked and not self.busy and not self.operation_busy
                                                and not self._refresh_background and not self._closing())
        self._update_select_all_button()

    def _update_select_all_button(self):
        total = len(self.run_filter)
        all_selected = total > 0 and len(self._selected_run_models()) == total
        self.select_all_button.set_label("Select none" if all_selected else "Select all")
        self.select_all_button.set_tooltip_text(
            "Unticks all the models." if all_selected
            else "Ticks all the models shown in this table."
        )
        self.select_all_button.set_sensitive(total > 0)

    def _toggle_run_model(self, _renderer, path):
        filter_it = self.run_sort.convert_iter_to_child_iter(self.run_sort.get_iter(path))
        child_it = self.run_filter.convert_iter_to_child_iter(filter_it)
        self.run_store.set_value(child_it, 0, not self.run_store.get_value(child_it, 0))
        self.run_tree.get_selection().select_path(path)
        self._update_run_actions()

    def select_all_run_models(self, *_args):
        select_all = len(self._selected_run_models()) < len(self.run_filter)
        visible = {row[2] for row in self.run_filter}
        for row in self.run_store:
            row[0] = select_all and row[2] in visible
        self._update_run_actions()

    def _selected_run_models(self):
        """Ticked models, in the displayed order: the order in which they enter the queue."""
        return [row[2] for row in self.run_sort if row[0]]

    # Changes to the queue, possible at any time
    def add_to_queue(self, first=False):
        chosen = self._selected_run_models()
        refused = [name for name in chosen if not self._writes_text(name)]
        placed, present = self.queue.add([name for name in chosen if name not in refused], first=first)
        for row in self.run_store:
            row[0] = False
        where = "at the head of the queue" if first else "at the end of the queue"
        parts = [f"Placed {where}: {', '.join(placed)}"] if placed else []
        parts += [f"already in the queue: {', '.join(present)}"] if present else []
        parts += [f"cannot be tested, not added: {', '.join(refused)}"] if refused else []
        self.log(" · ".join(parts))
        self._refresh_queue()
        if refused:
            one = len(refused) == 1
            self.message(
                "This model cannot be tested" if one else "These models cannot be tested",
                "\n".join(f"• {name}" for name in refused)
                + f"\n\n{'It does' if one else 'They do'} not write text, only choices, scores or vectors: Ollama refuses "
                f"the questions of the benchmark. {'It was' if one else 'They were'} not added to the queue."
                + (" The other ticked models were." if placed else ""))

    def _move_in_queue(self, step):
        self.queue.move(self._selected_queue_ids(), step)
        self._refresh_queue()
        paths = self.queue_tree.get_selection().get_selected_rows()[1]
        if paths:
            self._keep_queue_row_visible(paths[0] if step < 0 else paths[-1])

    def _keep_queue_row_visible(self, path):
        """The moved row stays in view: the list scrolls just enough if the row leaves it, otherwise not at all.

        scroll_to_cell does not suit: postponed after a reordering, GTK puts the row at the very top or
        at the very bottom of the view instead of scrolling as little as possible.
        """
        adjustment = self.queue_tree.get_vadjustment()
        if adjustment is None:
            return
        area = self.queue_tree.get_background_area(path, None)  # y counted from the top of the view
        page, value = adjustment.get_page_size(), adjustment.get_value()
        if area.y < 0:
            adjustment.set_value(max(0.0, value + area.y))
        elif area.y + area.height > page:
            adjustment.set_value(min(value + area.y + area.height - page, adjustment.get_upper() - page))

    def clear_finished_tests(self, *_args):
        self.queue.clear_finished()
        self._refresh_queue()

    def retry_failed_tests(self, *_args):
        models = self.queue.retry(self._selected_queue_ids())
        self.log(f"Put back in the queue after a failure: {', '.join(models)}")
        self._refresh_queue()

    def remove_from_queue(self, *_args):
        """Removes rows. The measurements of an unfinished test are erased with it, after a confirmation."""
        chosen = [item for item in map(self.queue.get, self._selected_queue_ids()) if item and item["state"] != RUNNING]
        unfinished = [item for item in chosen if item["state"] != DONE and item["measured"]]
        if unfinished:
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
                buttons=Gtk.ButtonsType.NONE, text="Also remove measurements already made?"
            )
            dialog.format_secondary_text(
                "\n".join(f"{item['model']}: {item['measured']} measurements out of {item['total']}" for item in unfinished)
                + "\n\nThese tests are not finished. Removing them erases their measurements: everything will have to "
                  "be done again to test these models. The History is not affected."
            )
            dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
            dialog.add_button("Remove and erase the measurements", Gtk.ResponseType.OK)
            dialog.set_default_response(Gtk.ResponseType.CANCEL)
            answer = dialog.run()
            dialog.destroy()
            if answer != Gtk.ResponseType.OK:
                return
        # A test may have started or ended during the question: the queue returns what it really removed.
        for item in self.queue.remove([item["id"] for item in chosen]):
            erased = item["state"] != DONE and self._erase_unfinished_folder(item["folder"])
            self.log(f"Removed from the queue: {item['model']}" + (" · unfinished measurements erased" if erased else ""))
        self._refresh_queue()

    def _erase_unfinished_folder(self, folder):
        """Erases the folder of an unfinished test, only if it is really inside the folder of the tests."""
        if not folder or Path(folder).resolve().parent != RUNS_DIR.resolve():
            return False
        if read_state(folder).get("status") == "completed":
            return False
        try:
            shutil.rmtree(folder)
            self.db.delete_incomplete_run(str(folder))
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            self.log(f"Unfinished measurements not erased · {folder} · {exc}")
            return False

    def _restore_unfinished_tests(self):
        """At start: puts back in the queue the unfinished tests that are not there, old campaigns included."""
        runs = unfinished_runs(RUNS_DIR, ENGINE_VERSION, self.queue.folders())
        for origin in {read_state(folder).get("split_from") for _model, folder in runs} - {None}:
            # The partial rows of the old campaign would duplicate those of its models.
            self.db.delete_incomplete_run(str(RUNS_DIR / origin))
        restored = self.queue.restore(runs)
        if restored:
            self.log(f"Unfinished tests put back in the queue: {', '.join(restored)}")
        self._refresh_queue()

    def _learn_model_reasoning(self, installed):
        """Asks Ollama which of the models never tested think before they answer (called outside the GTK thread)."""
        for name in installed:
            if name not in self.test_durations and self.model_reasoning.get(name) is None:
                self.model_reasoning[name] = model_reasons(name)

    # Running the queue
    def start_queue(self, *_args):
        """Starts the queue, even if a download is in progress (separate progress bars)."""
        if (self.busy or self._closing() or (self.operation_busy and not self._downloading())
                or not self.queue.next_item()):
            return
        self.run_buffer.set_text("")
        self.output_notebook.set_current_page(0)
        self._stop_requested = self._stop_after_model = self._close_after_benchmark = False
        self.queue_notice = ""
        self._machine_busy = False
        self.queue.set_stop_after(False)
        self.queue_active = True
        self.log(f"Queue started · {len(self.queue.waiting())} model(s) waiting.")
        self._run_next_model()

    def toggle_stop_after_model(self, *_args):
        self._stop_after_model = not self._stop_after_model
        self.queue.set_stop_after(self._stop_after_model)
        self.log("The queue will stop after the current model." if self._stop_after_model
                 else "Planned stop cancelled: the queue will go on.")
        self._refresh_queue()

    def _run_next_model(self):
        """Starts the next waiting model; the queue stays active from one model to the next."""
        item = self.queue.next_item(self._machine_busy)
        model, folder = item["model"], Path(item["folder"]) if item["folder"] else None
        if folder and str(read_state(folder).get("engine_version") or ENGINE_VERSION) != ENGINE_VERSION:
            self.log(f"{model}: measurements of another version of the test engine, the test starts from scratch.")
            folder = None
        folder = folder or new_run_folder(RUNS_DIR, model)
        self._run_error = ""
        self.queue.start(item["id"], folder)
        self._set_busy(True, f"Testing {model}…")
        self.log(f"Test {'resumed' if item['measured'] else 'started'} · {model} · {folder.name}")
        self._refresh_queue()
        previous = self.test_durations.get(model, {}).get("folder")
        threading.Thread(target=self._benchmark_worker, args=(item["id"], model, folder, previous), daemon=True).start()

    def _benchmark_worker(self, item_id, model, folder, previous=None):
        """Tests one model. Outcome: done, postponed (only the speed is left, machine busy), stopped (on
        request), ollama (service missing) or failed."""
        outcome, reason, process = "failed", "", None
        try:
            try:
                installed = installed_models_patiently()
            except Exception as exc:
                outcome, reason = "ollama", f"Ollama does not answer ({exc})"
                return
            if model not in installed:
                reason = "model missing from Ollama: install it again, then “Retry”"
                return
            command = [sys.executable, str(SCRIPT), "--models", model, "--run-dir", str(folder), "-y"]
            if previous and Path(previous).is_dir():
                command += ["--estimate-from", str(previous)]
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["LLB_APP_VERSION"] = APP_VERSION
            env["LLB_DOWNLOAD_MARKER"] = str(DOWNLOAD_MARKER_FILE)
            env["LLB_QUEUE_FILE"] = str(QUEUE_FILE)  # on a busy machine, the engine leaves its place to other models
            env["LLB_PARENT_PID"] = str(os.getpid())  # the engine stops if this window disappears
            self.run_process = process = subprocess.Popen(
                command, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env
            )
            if self._stop_requested and self.run_process.poll() is None:
                self.run_process.send_signal(signal.SIGINT)
            for line in self.run_process.stdout:
                GLib.idle_add(self._append_run_line, line)
            code = self.run_process.wait()
            state = read_state(folder)
            if code == 0 and state.get("status") == "completed":
                # Only a finished test enters the history; an unfinished one stays in the queue.
                self.db.record_folder(folder, APP_VERSION, status="completed", engine_version=ENGINE_VERSION,
                                      model_digests={model: installed[model].get("digest", "")})
                outcome = "done"
            elif code == 76:
                outcome, reason = "postponed", str(state.get("postponed") or "machine busy")
            elif self._stop_requested or code == 130:
                outcome = "stopped"
            elif code == 75:
                outcome, reason = "ollama", str(state.get("error") or "Ollama no longer answers")
            else:
                reason = str(state.get("error") or f"unexpected stop of the engine (code {code}), see Benchmark output")
        except Exception as exc:
            reason = str(exc)
        finally:
            end_process(process)
            self.run_process = None
            GLib.idle_add(self._benchmark_done, item_id, outcome, reason, str(folder))

    def _append_run_line(self, line):
        # Benchmark output is the native engine stream; Activity log never mirrors it.
        raw = str(line)
        native_output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw)
        if native_output.startswith("@@LLB_PROGRESS "):
            self._update_progress_from_output(native_output)
            return False
        if native_output:
            self._update_progress_from_output(native_output)
            end = self.run_buffer.get_end_iter()
            self.run_buffer.insert(end, native_output)
            mark = self.run_buffer.get_mark("end")  # a single mark: one per line slowed long queues down
            if mark is None:
                mark = self.run_buffer.create_mark("end", self.run_buffer.get_end_iter(), False)
            self.run_output.scroll_to_mark(mark, 0.0, True, 0.0, 1.0)
            visible_lines = [part.strip() for part in native_output.splitlines() if part.strip()]
            if visible_lines:
                self.status.set_text(visible_lines[-1][-110:])
        return False

    def _update_progress_from_output(self, output):
        marker = "@@LLB_PROGRESS "
        if str(output).startswith(marker):
            try:
                event = json.loads(str(output)[len(marker):].strip())
                fraction = float(event.get("fraction", 0.0))
                if not math.isfinite(fraction):
                    raise ValueError("the fraction is not finite")
                self._run_error = str(event.get("error") or self._run_error)
                if "waiting" in event:
                    # The engine waits for the other programs to leave the machine quiet.
                    self._quiet_wait = str(event.get("waiting") or "")
                self._progress_global = event
                self._progress_event_at = time.monotonic()
                self._queue_progress(event)
                self.progress.set_fraction(min(1.0, max(0.0, fraction)))
                self._refresh_progress_text()
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self.log(f"Overall progress event ignored: {exc}")
            return
        if self._progress_global is not None:
            return
        match = re.search(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]", output)
        if not match:
            return
        current, total = int(match.group(1)), int(match.group(2))
        if total <= 0:
            return
        self._progress_current, self._progress_total = current, total
        eta = re.search(r"\bETA\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", output, re.IGNORECASE)
        if eta and any(eta.groups()):
            hours, minutes, seconds = (int(value or 0) for value in eta.groups())
            self._progress_eta_seconds = hours * 3600 + minutes * 60 + seconds
        elif current > 0 and self._busy_started_at is not None:
            elapsed = max(0.0, time.monotonic() - self._busy_started_at)
            self._progress_eta_seconds = int(elapsed / current * max(0, total - current))
        self.progress.set_fraction(min(1.0, max(0.0, current / total)))
        self._refresh_progress_text()

    def _progress_figures(self):
        """(progress from 0 to 1, elapsed time, time left) of the current test, from the last event of the engine."""
        event = self._progress_global
        since_event = max(0.0, time.monotonic() - (self._progress_event_at or time.monotonic()))
        elapsed = float(event.get("elapsed_seconds", 0.0) or 0.0) + since_event
        active_elapsed = float(event.get("active_elapsed_seconds", 0.0) or 0.0) + since_event
        active_estimate = float(event.get("active_estimate_seconds", 0.0) or 0.0)
        remaining = float(event.get("remaining_seconds", 0.0) or 0.0)
        eta_seconds = max(0.0, remaining + max(0.0, active_estimate - active_elapsed))
        done_seconds = max(0.0, float(event.get("done_seconds", 0.0) or 0.0))
        planned_total = done_seconds + active_estimate + remaining
        numerator = done_seconds + min(active_elapsed, active_estimate)
        fraction = numerator / planned_total if planned_total > 0 else 1.0
        if event.get("state") in ("start", "update"):
            fraction = min(0.995, fraction)
        if event.get("state") == "finished":
            fraction, eta_seconds = 1.0, 0.0
        return min(1.0, max(0.0, fraction)), elapsed, eta_seconds

    def _queue_progress(self, event):
        """Copies the progress of the engine to the current row of the queue."""
        running = self.queue.running() if self.queue_active else None
        if running and event.get("total_measures"):
            fraction, _elapsed, eta_seconds = self._progress_figures()
            self.queue.progress(running["id"], event.get("completed_measures", 0), event["total_measures"],
                                fraction, eta_seconds)
            self._refresh_queue()

    def _refresh_progress_text(self):
        if not self.busy or self._busy_started_at is None:
            return
        if self._progress_global is not None:
            event = self._progress_global
            fraction, elapsed, eta_seconds = self._progress_figures()
            total_estimate = elapsed + eta_seconds
            percent = int(round(100 * fraction))
            stage = str(event.get("stage") or "")
            model = str(event.get("model") or "")
            unit = str(event.get("unit") or "")
            context = " · ".join(part for part in (stage, model, unit) if part)
            if self._quiet_wait:
                context = "waiting for a quiet machine: " + self._quiet_wait
            suffix = f" · {context}" if context else ""
            self.progress.set_fraction(fraction)
            self.progress_text.set_text(
                f"{percent}% · elapsed {format_elapsed(elapsed)} · "
                f"total ≈ {format_elapsed(total_estimate)} · left {format_elapsed(eta_seconds)}{suffix}"
            )
            return
        elapsed = time.monotonic() - self._busy_started_at
        if self._progress_total:
            current = self._progress_current or 0
            percent = int(100 * min(1.0, current / self._progress_total))
            eta_seconds = self._progress_eta_seconds
            if eta_seconds is None and current > 0:
                eta_seconds = int(elapsed / current * max(0, self._progress_total - current))
            remaining = "—" if eta_seconds is None else format_elapsed(eta_seconds)
            self.progress_text.set_text(f"{percent}% · elapsed {format_elapsed(elapsed)} · left {remaining}")
        else:
            self.progress_text.set_text(f"Running · elapsed {format_elapsed(elapsed)}")

    def _benchmark_done(self, item_id, outcome, reason, folder):
        """End of a model: updates the queue and the History, then goes on to the next one or stops."""
        model = self.queue.get(item_id)["model"]
        if outcome == "done":
            self._machine_busy = False  # its last speed pass has just been measured
            note = ""
            try:
                self.test_durations = self.db.test_durations()
                note = self._result_note(model, folder)
            except Exception as exc:  # the queue goes on: the result is already saved
                self.log(f"Note of the test not available · {model} · {exc}")
            self.queue.finish(item_id, note)
            self.log(f"Test finished and added to the History · {model} · {folder}")
            try:
                self.refresh_results()
            except Exception as exc:
                self.log(f"History not refreshed · {exc}")
        elif outcome == "failed":
            # A refusal of the engine (cannot resume, folder in use) is only announced in its events.
            reason = self._run_error or reason
            self.queue.fail(item_id, reason)
            self.log(f"Test failed · {model} · {reason}")
        elif outcome == "postponed":
            self._machine_busy = True
            self.queue.postpone(item_id, f"Speed left to measure on a quiet machine ({reason})")
            self.log(f"Speed postponed · {model} · {reason} · the other models go first.")
        else:
            self.queue.release(item_id)
            if outcome == "ollama":
                self.queue_notice = "Queue paused: Ollama no longer answers. Start it again, then resume the queue"
                self.log(f"Queue paused · {model} · {reason}")
            else:
                self.log(f"Test stopped on request · {model} · measurements already made are kept.")
        stopping = outcome in ("stopped", "ollama") or self._stop_requested or self._stop_after_model
        if not stopping and self.queue.next_item():
            self._run_next_model()
            return False
        self.queue_active = False
        self._stop_after_model = False
        self._set_busy(False)
        self._refresh_queue()
        summary = self.queue_status.get_text()
        self.log(summary)
        if self._closing():
            self._close_when_idle()  # otherwise the end of the cancelled download will close the window
        return False

    def _result_note(self, model, folder):
        """Final score of a finished test and, where relevant, the reservation on its speed measurements."""
        row = next((row for row in self.db.results(latest_only=False)
                    if row["run_id"] == Path(folder).name and row["model_name"] == model), {})
        note = f"Score {score_text(row.get('final_pct'))}"
        state = read_state(folder)
        disturbance = state.get("speed_disturbance")
        if isinstance(disturbance, dict) and disturbance.get("download"):
            note += f" · speed measured during the download of {disturbance['download']}"
        elif isinstance(disturbance, dict) and disturbance.get("program"):
            cores = round(float(disturbance.get("cores") or 0), 1)
            note += f" · speed measured while {disturbance['program']} was using {cores} core{'s' if cores > 1 else ''}"
        gap = state.get("speed_gap")
        if gap and gap > SPEED_GAP_LIMIT:
            note += f" · speed to check: {100 * gap:.0f}% between the two passes"
        if state.get("ungraded"):
            note += " · " + ungraded_text(state["ungraded"])
        return note

    def start_self_check(self, *_args):
        if self.busy or self.operation_busy:
            return
        self.run_buffer.set_text("")
        self.output_notebook.set_current_page(0)
        self._stop_requested = False
        self._close_after_benchmark = False
        self._set_busy(True, "Self-check in progress…")
        self.log("Self-check: regression tests, window, database, life cycle and usability.")
        self.log("It only runs the local checks delivered with the application.")
        try:
            (ROOT / "qa_reports" / "latest.json").unlink(missing_ok=True)
        except OSError as exc:
            self.log(f"Previous report not erased: {exc}")
        threading.Thread(target=self._self_check_worker, daemon=True).start()

    def _self_check_worker(self):
        command = [sys.executable, str(ROOT / "self_check.py")]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        process = None
        try:
            self.run_process = process = subprocess.Popen(
                command, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env
            )
            qa_log_dir = ROOT / "qa_reports"
            qa_log_dir.mkdir(exist_ok=True)
            with (qa_log_dir / "console.log").open("a", encoding="utf-8") as qa_log:
                qa_log.write("\n=== New self-check ===\n")
                if self._stop_requested and self.run_process.poll() is None:
                    self.run_process.send_signal(signal.SIGINT)
                for line in self.run_process.stdout:
                    qa_log.write(line)
                    qa_log.flush()
                    GLib.idle_add(self._append_run_line, line)
            code = self.run_process.wait()
            GLib.idle_add(self._self_check_done, code)
        except Exception as exc:
            end_process(process)
            GLib.idle_add(self._self_check_failed, str(exc))
        finally:
            self.run_process = None

    def _self_check_failed(self, error):
        self._set_busy(False)
        self.log("ERROR: the self-check could not run · " + error)
        if self._close_after_benchmark:
            self._save_geometry()
            GLib.idle_add(self.destroy)
        else:
            self.message("The self-check could not run", error, True)
        return False

    def _self_check_done(self, code):
        self._set_busy(False)
        report_path = ROOT / "qa_reports" / "latest.json"
        report = {}
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if "failed" in report:
            self.log(f"Self-check: {report.get('passed')} passed, {report['failed']} failed, {report.get('skipped')} skipped · "
                     + ("OK." if not report["failed"] else "see the lines marked FAILED."))
        self.status.set_text(
            "Self-check finished" if code == 0 else "Self-check finished with failures or interrupted"
        )
        self.log("Report: qa_reports/latest.md. No model was benchmarked.")
        if self._close_after_benchmark:
            self._save_geometry()
            GLib.idle_add(self.destroy)
        return False

    def stop_benchmark(self, *_args):
        """Stops at once: only the current question is lost."""
        again, self._stop_requested = self._stop_requested, True
        if not again:
            self.log("Immediate stop requested.")
        process = self.run_process  # read once: the thread of the test sets it back to None when it ends
        if process is not None and process.poll() is None:
            if not again:  # a second SIGINT would cut the clean stop of the engine (model left loaded)
                try:
                    process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
            self.status.set_text("Stop requested · ending the current question…")
        self._refresh_queue()

    # ------------------------------- LLM ---------------------------------
    def _build_llm(self):
        page = self._page()
        paned = self._new_vertical_paned("llm", 520)
        upper = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        lower = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        upper.set_border_width(6)
        lower.set_border_width(6)
        upper.pack_start(self._title("Catalogue of local models"), False, False, 0)
        upper.pack_start(self._info(
            "Read from the official Ollama library: at start, at most once every 24 h (after 1 h if some pages failed), and on "
            "demand, without blocking a benchmark. Every local variant is listed, whatever its size, except those that "
            "cannot work with this application: cloud-only tags, weights for Mac only, and models that do not write text "
            f"(embeddings, decisions). {self._memory_limits()} "
            "Installed = present in Ollama; Tested = at least one finished test in the history for this exact tag; "
            "Score = final score of the last one. "
            "The tick boxes are only used to install or remove several models at once."
        ), False, False, 0)
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.catalog_search = Gtk.SearchEntry()
        self.catalog_search.set_placeholder_text("Filter by name, publisher or description…")
        self._remember_text("catalog_search", self.catalog_search)
        self.catalog_search.connect("search-changed", self._filter_catalog_changed)
        self.catalog_search.set_hexpand(True)
        bar.pack_start(self.catalog_search, True, True, 0)
        refresh = Gtk.Button(label="Discover new models + refresh Ollama")
        refresh.set_tooltip_text(
            "Reads the official Ollama library, adds the new families and local variants, then refreshes "
            "Installed. Cloud-only tags, weights for Mac only and models that do not write text (embeddings, "
            "decisions) are not added; a mixed family keeps its local tags. All sizes are listed; the RAM slider "
            "filters the display."
        )
        self.refresh_catalog_button = refresh
        # In the background, like the daily discovery: a minute spent reading the site does not block Run.
        refresh.connect("clicked", lambda *_: self.refresh_all(remote_catalog=True, background=True))
        bar.pack_end(refresh, False, False, 0)
        upper.pack_start(bar, False, False, 0)

        filters = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        installed_label = Gtk.Label(label="Installed")
        installed_label.set_tooltip_text("Filters on the actual presence of the tag in Ollama.")
        filters.pack_start(installed_label, False, False, 0)
        self.catalog_installed_filter = Gtk.ComboBoxText()
        for key, label in (("all", "All"), ("yes", "Installed"), ("no", "Not installed")):
            self.catalog_installed_filter.append(key, label)
        self._remember_choice("catalog_installed", self.catalog_installed_filter, "all")
        self.catalog_installed_filter.connect("changed", self._filter_catalog_changed)
        filters.pack_start(self.catalog_installed_filter, False, False, 0)

        tested_label = Gtk.Label(label="Tested")
        tested_label.set_tooltip_text("Filters on the existence of at least one finished test for this exact tag.")
        filters.pack_start(tested_label, False, False, 0)
        self.catalog_tested_filter = Gtk.ComboBoxText()
        for key, label in (("all", "All"), ("yes", "Tested"), ("no", "Never tested")):
            self.catalog_tested_filter.append(key, label)
        self._remember_choice("catalog_tested", self.catalog_tested_filter, "all")
        self.catalog_tested_filter.connect("changed", self._filter_catalog_changed)
        filters.pack_start(self.catalog_tested_filter, False, False, 0)

        ram_tip = ("Range of estimated memory (RAM column): the left handle sets the minimum, the right one the "
                   "maximum; at the ends there is no bound. The small mark shows what this machine has "
                   f"({self.machine.memory_text()}). With the keyboard: Left/Right move the active handle, Down/Up "
                   "choose min/max. The range is kept and applied again at the next start.")
        ram_label = Gtk.Label(label="RAM")
        ram_label.set_tooltip_text(ram_tip)
        ram_label.set_margin_start(12)
        filters.pack_start(ram_label, False, False, 0)
        self.catalog_ram_range = RangeSlider(mark=self.machine.total_gb)
        self.catalog_ram_range.set_tooltip_text(ram_tip)
        self.catalog_ram_range.connect("changed", self._catalog_ram_changed)
        self.catalog_ram_range.connect("committed", self._catalog_ram_committed)
        filters.pack_start(self.catalog_ram_range, True, True, 0)
        self.catalog_ram_value = Gtk.Label()
        self.catalog_ram_value.set_tooltip_text(ram_tip)
        self.catalog_ram_value.set_width_chars(11)
        self.catalog_ram_value.set_xalign(0)
        filters.pack_start(self.catalog_ram_value, False, False, 0)

        release_tip = ("Range of ages (Release column): the left handle sets the minimum age, the right one the "
                       "maximum age; at the ends there is no bound. Example: 0 d – 6 mo = models published in the "
                       "last six months. As soon as a bound is set, the models without a known date "
                       "(“Not specified”) are hidden. Same keys as the RAM slider; the range is kept and "
                       "applied again at the next start.")
        release_label = Gtk.Label(label="Release")
        release_label.set_tooltip_text(release_tip)
        release_label.set_margin_start(8)
        filters.pack_start(release_label, False, False, 0)
        self.catalog_release_range = RangeSlider()
        self.catalog_release_range.set_tooltip_text(release_tip)
        self.catalog_release_range.connect("changed", self._catalog_release_changed)
        self.catalog_release_range.connect("committed", self._catalog_release_committed)
        filters.pack_start(self.catalog_release_range, True, True, 0)
        self.catalog_release_value = Gtk.Label()
        self.catalog_release_value.set_tooltip_text(release_tip)
        self.catalog_release_value.set_width_chars(16)
        self.catalog_release_value.set_xalign(0)
        filters.pack_start(self.catalog_release_value, False, False, 0)
        upper.pack_start(filters, False, False, 0)

        self.catalog_store = Gtk.ListStore(bool, str, str, str, str, str, str, str, str, str, str, str, str, str, str)
        self.catalog_filter = self.catalog_store.filter_new()
        self.catalog_filter.set_visible_func(self._catalog_visible)
        self.catalog_sort = Gtk.TreeModelSort(model=self.catalog_filter)
        self._install_sort_keys(self.catalog_sort, {3: numeric_sort_key, 4: numeric_sort_key,
                                                    5: numeric_sort_key, 9: release_age_days,
                                                    13: numeric_sort_key, 14: score_sort_key})
        self.catalog_tree = Gtk.TreeView(model=self.catalog_sort)
        self.catalog_tree.get_style_context().add_class("overview-table")
        self.catalog_tree.set_headers_visible(True)
        renderer = Gtk.CellRendererToggle()
        renderer.connect("toggled", self._toggle_catalog_model)
        selection_column = Gtk.TreeViewColumn("Selection", renderer, active=0)
        selection_column.set_resizable(True)
        self.catalog_tree.append_column(selection_column)
        specs = [
            (1, "Family", 150, "Generic family of the model; it does not hold the Ollama version."),
            (2, "Model / tag", 180, "Exact identifier of the Ollama model, tag and size included."),
            (3, "Parameters", 105, "Announced number of parameters, in billions, or size class of the model."),
            (4, "Disk", 85, "Disk space used by the downloaded weights."),
            (5, "RAM", 85, f"Estimate of the memory needed with a moderate context. {self._memory_limits()}"),
            (6, "Publisher", 155, "Organisation that publishes the model (for example Google, Meta or IBM)."),
            (7, "Installed", 85, "Whether this tag is present in Ollama now."),
            (9, "Release", 120, "Time since the publication of the model (for example “2 months”), according to Ollama."),
            (13, "Context", 90, "Largest context size announced by Ollama."),
            (8, "Tested", 85, "Yes if this exact tag has at least one finished test in the history."),
            (14, "Score", 65, self.TESTED_SCORE_TIP)
        ]
        for index, title, width, tip in specs:
            cell = Gtk.CellRendererText()
            col = Gtk.TreeViewColumn(title, cell, text=index)
            col.set_resizable(True)
            col.set_min_width(width)
            col.set_sort_column_id(index)
            header = Gtk.Label(label=title)
            header.set_tooltip_text(tip)
            col.set_widget(header)
            header.show()
            col.set_clickable(True)
            self.catalog_tree.append_column(col)
        self._attach_table_persistence(self.catalog_tree, self.catalog_sort, "catalog")
        selection = self.catalog_tree.get_selection()
        selection.set_mode(Gtk.SelectionMode.MULTIPLE)
        selection.connect("changed", self._catalog_selection_changed)
        self._install_tree_selection_highlight(self.catalog_tree)
        upper.pack_start(self._scroller(self.catalog_tree, 170, expand=True), True, True, 0)
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.install_button = Gtk.Button(label="Install the selected models")
        self.install_button.get_style_context().add_class("suggested-action")
        self.install_button.set_tooltip_text(
            "A download may run during a benchmark; its speed measurements then wait for the end of the download."
        )
        self.install_button.connect("clicked", self.install_selected)
        actions.pack_start(self.install_button, False, False, 0)
        self.uninstall_button = Gtk.Button(label="Remove the selected models")
        self.uninstall_button.get_style_context().add_class("destructive-action")
        self.uninstall_button.connect("clicked", self.uninstall_selected)
        actions.pack_start(self.uninstall_button, False, False, 0)
        self.cancel_download_button = Gtk.Button(label="Cancel the download")
        self.cancel_download_button.get_style_context().add_class("destructive-action")
        self.cancel_download_button.set_sensitive(False)
        self.cancel_download_button.set_no_show_all(True)     # visible only during a download
        self.cancel_download_button.set_tooltip_text(
            "Stops the current download and those still waiting. Ollama keeps the parts already received: "
            "installing the model again will resume from there. A download also stops on its own when it "
            f"receives nothing for {STALL_SECONDS / 60:g} min, or less than "
            f"{SLOW_MIN_BYTES / 1e6:g} MB in {SLOW_WINDOW_SECONDS / 60:g} min (≈ "
            f"{format_rate(SLOW_MIN_BYTES / SLOW_WINDOW_SECONDS)}); the next model is then tried."
        )
        self.cancel_download_button.connect("clicked", self.cancel_downloads)
        actions.pack_end(self.cancel_download_button, False, False, 0)
        upper.pack_start(actions, False, False, 0)
        lower.pack_start(self._title("Details of the selected models"), False, False, 0)
        self.model_info = self._text_view()
        self.model_info_buffer = self.model_info.get_buffer()
        self.model_info_buffer.set_text("Select one or more rows of the table to see the details of the models below.")
        lower.pack_start(self._scroller(self.model_info, 115, expand=True), True, True, 0)
        self._populate_catalog()
        paned.pack1(upper, resize=True, shrink=False)
        paned.pack2(lower, resize=True, shrink=False)
        page.pack_start(paned, True, True, 0)
        self.llm_paned = paned
        return page

    def _memory_limits(self):
        """What the memory of this machine means for the size of the models, in one or two sentences."""
        machine = self.machine
        if machine.ram_gb is None:
            return "The memory of this machine could not be read: no advice on the size of the models."
        slow = (f"beyond about {machine.fast_gb:.0f} GB a model uses the swap and becomes very slow; "
                if machine.swap_gb >= 0.5 else "")
        return (f"This machine has {machine.memory_text()}: {slow}beyond about {machine.total_gb:.0f} GB "
                "it cannot run, and a confirmation is asked before the installation."
                if slow else
                f"This machine has {machine.memory_text()}: beyond about {machine.total_gb:.0f} GB a model "
                "cannot run, and a confirmation is asked before the installation.")

    def _catalog_visible(self, model, it, _data=None):
        query = self.catalog_search.get_text().strip().casefold() if hasattr(self, "catalog_search") else ""
        if query:
            hay = " ".join(str(model.get_value(it, col)) for col in (1, 2, 6, 10)).casefold()
            if query not in hay:
                return False
        installed_filter = self.catalog_installed_filter.get_active_id() if hasattr(self, "catalog_installed_filter") else "all"
        installed = str(model.get_value(it, 7)) == "Yes"
        if installed_filter == "yes" and not installed:
            return False
        if installed_filter == "no" and installed:
            return False
        tested_filter = self.catalog_tested_filter.get_active_id() if hasattr(self, "catalog_tested_filter") else "all"
        tested = str(model.get_value(it, 8)) == "Yes"
        if tested_filter == "yes" and not tested:
            return False
        if tested_filter == "no" and tested:
            return False
        slider = getattr(self, "catalog_ram_range", None)
        if slider is not None:
            low, high = slider.bounds()
            if not ram_in_range(numeric_sort_key(model.get_value(it, 5)), low, high):
                return False
        slider = getattr(self, "catalog_release_range", None)
        if slider is not None:
            low, high = slider.bounds()
            if low is not None or high is not None:
                # An unknown date (“Not specified”) cannot be inside a chosen range.
                age = release_age_days(model.get_value(it, 9))
                if age is None or not ram_in_range(age, low, high):
                    return False
        return True

    def _filter_catalog_changed(self, *_args):
        if hasattr(self, "catalog_filter"):
            self.catalog_filter.refilter()

    def _catalog_ram_stops(self):
        """Stops of the RAM slider up to the biggest estimate of the catalogue."""
        values = []
        for item in self.catalog:
            try:
                values.append(float(item.get("ram_gb") or 0))
            except (TypeError, ValueError):
                continue
        return ram_filter_stops(max(values, default=0))

    def _sync_catalog_ram_range(self):
        """Adapts the stops to the catalogue and applies the saved RAM and Release ranges again."""
        slider = getattr(self, "catalog_ram_range", None)
        if slider is not None:
            slider.configure(self._catalog_ram_stops(), self.preferences.get("catalog_ram_min"),
                             self.preferences.get("catalog_ram_max"))
            self._update_catalog_ram_label()
        slider = getattr(self, "catalog_release_range", None)
        if slider is not None:
            slider.configure(self._catalog_release_stops(), self.preferences.get("catalog_release_min"),
                             self.preferences.get("catalog_release_max"))
            self._update_catalog_release_label()

    def _catalog_release_stops(self):
        """Stops of the Release slider up to the oldest known publication of the catalogue."""
        ages = [release_age_days(format_release(item.get("release"))) for item in self.catalog]
        return release_filter_stops(max((age for age in ages if age is not None), default=0))

    def _update_catalog_release_label(self):
        slider = getattr(self, "catalog_release_range", None)
        if slider is None or not hasattr(self, "catalog_release_value"):
            return
        low, high = slider.values()
        self.catalog_release_value.set_text(f"{format_age_short(low)} – {format_age_short(high)}")

    def _catalog_release_changed(self, *_args):
        self._update_catalog_release_label()
        self._filter_catalog_changed()

    def _catalog_release_committed(self, slider):
        self._save_range_preferences(slider, "catalog_release_min", "catalog_release_max")

    def _update_catalog_ram_label(self):
        slider = getattr(self, "catalog_ram_range", None)
        if slider is None or not hasattr(self, "catalog_ram_value"):
            return
        low, high = slider.values()
        self.catalog_ram_value.set_text(f"{low} – {high} GB")

    def _catalog_ram_changed(self, *_args):
        self._update_catalog_ram_label()
        self._filter_catalog_changed()

    def _catalog_ram_committed(self, slider):
        self._save_range_preferences(slider, "catalog_ram_min", "catalog_ram_max")

    def _save_range_preferences(self, slider, min_key, max_key):
        """Saves the chosen range; a handle at its end sets no bound."""
        low, high = slider.bounds()
        changed = False
        for key, value in ((min_key, low), (max_key, high)):
            if value is None:
                changed |= self.preferences.pop(key, None) is not None
            elif self.preferences.get(key) != value:
                self.preferences[key] = value
                changed = True
        if changed:
            self._persist_preferences()

    def _populate_catalog(self):
        if not hasattr(self, "catalog_store"):
            return
        selected_before = {row[2] for row in self.catalog_store if row[0]}
        self.catalog_store.clear()
        for item in offered_models(self.catalog, self.installed):
            name = item["name"]
            is_installed = name in self.installed
            tested, _engine, score = self._tested_cells(name)
            digest = self.installed.get(name, {}).get("digest", "")
            self.catalog_store.append([
                name in selected_before, item.get("family", name), name, format_parameters(item.get("parameters", "?")),
                format_gb(item.get("disk_gb", 0)), format_gb(item.get("ram_gb", 0)),
                item.get("publisher", "?"), "Yes" if is_installed else "No", tested,
                self._format_release(item.get("release", "—")), item.get("description", ""),
                item.get("url", ""), digest, format_context(item.get("context", "")), score
            ])
        self._sync_catalog_ram_range()
        self.catalog_filter.refilter()
        self._update_catalog_actions()

    def _toggle_catalog_model(self, _renderer, path):
        sort_it = self.catalog_sort.get_iter(path)
        filter_it = self.catalog_sort.convert_iter_to_child_iter(sort_it)
        child = self.catalog_filter.convert_iter_to_child_iter(filter_it)
        self.catalog_store.set_value(child, 0, not self.catalog_filter.get_value(filter_it, 0))
        self.catalog_tree.get_selection().select_path(path)
        self._update_catalog_actions()
        self._update_model_information()

    def _catalog_selection_changed(self, *_args):
        self._update_model_information()
        self._update_catalog_actions()

    def _selected_catalog_rows(self):
        """Only rows with their explicit checkbox ticked are bulk-action targets."""
        return [row for row in self.catalog_store if bool(row[0])]

    def _selected_catalog_info_rows(self):
        """The clicked row drives the information pane; checkboxes are a fallback."""
        selected = {}
        model, paths = self.catalog_tree.get_selection().get_selected_rows()
        for path in paths:
            sort_iter = model.get_iter(path)
            filter_iter = self.catalog_sort.convert_iter_to_child_iter(sort_iter)
            child_iter = self.catalog_filter.convert_iter_to_child_iter(filter_iter)
            row = self.catalog_store[child_iter]
            selected[row[2]] = row
        return list(selected.values()) or self._selected_catalog_rows()

    @staticmethod
    def _set_suggested_action(button, enabled, destructive=False):
        button._llb_state_managed = True
        button._llb_visual_active = bool(enabled)
        context = button.get_style_context()
        if enabled and button.get_sensitive():
            context.add_class("suggested-action")
            if destructive:
                context.add_class("destructive-action")
        else:
            context.remove_class("suggested-action")
            context.remove_class("destructive-action")

    def _downloading(self):
        return self.operation_busy and getattr(self, "_model_operation_kind", "") == "pull"

    @staticmethod
    def _mark_download(name):
        """Tells the engine which model is being downloaded (called from the thread of the downloads)."""
        try:
            DOWNLOAD_MARKER_FILE.parent.mkdir(parents=True, exist_ok=True)
            temporary = DOWNLOAD_MARKER_FILE.with_suffix(".tmp")
            temporary.write_text(json.dumps({"model": name, "pid": os.getpid()}), encoding="utf-8")
            os.replace(temporary, DOWNLOAD_MARKER_FILE)
        except OSError:
            pass

    @staticmethod
    def _clear_download_mark():
        try:
            DOWNLOAD_MARKER_FILE.unlink(missing_ok=True)
        except OSError:
            pass

    def _closing(self):
        """Closing requested: nothing new starts, the window waits for the end of the test and of the download."""
        return self._close_after_benchmark or self._close_after_models

    def _close_when_idle(self):
        """Closes the window if nothing runs any more; otherwise the end of the other operation will close it."""
        if self.busy or self.operation_busy:
            return False
        self._close_after_benchmark = self._close_after_models = False
        self._save_geometry()
        GLib.idle_add(self.destroy)
        return True

    def cancel_downloads(self, *_args):
        """Cancels the current download and those still waiting (called from the interface)."""
        if not self._downloading():
            return
        self._downloads_cancelled = True
        control = getattr(self, "_pull_control", None)
        if control is not None:
            control.cancel()
        self._log_download("Cancellation of the downloads requested.")
        self._update_catalog_actions()

    def _update_catalog_actions(self):
        if hasattr(self, "cancel_download_button"):
            downloading = self._downloading() and not getattr(self, "_downloads_cancelled", False)
            self.cancel_download_button.set_sensitive(downloading)
            self.cancel_download_button.set_visible(downloading)
        if not hasattr(self, "install_button"):
            return
        selected = self._selected_catalog_rows()
        absent = [row for row in selected if row[7] == "No"]
        present = [row for row in selected if row[7] == "Yes"]
        # A download may run next to a benchmark; a removal may not.
        install_ready = (bool(absent) and not self.operation_busy and not self._refresh_background
                         and not self._closing() and (not self.busy or self.queue_active))
        uninstall_ready = (bool(present) and not self.busy and not self.operation_busy
                           and not self._refresh_background and not self._closing())
        self.install_button.set_sensitive(install_ready)
        self.uninstall_button.set_sensitive(uninstall_ready)
        self._set_suggested_action(self.install_button, install_ready)
        self._set_suggested_action(self.uninstall_button, uninstall_ready, destructive=True)
        self.install_button.set_tooltip_text(
            "Tick one or more models missing from Ollama to install them. "
            "A download may run during a benchmark; its speed measurements then wait for the end of the download."
        )
        self.uninstall_button.set_tooltip_text(
            "Removes the installed models whose box is ticked. "
            "Highlighting a row is not enough."
        )

    def _update_model_information(self):
        if not hasattr(self, "model_info_buffer"):
            return
        chosen = self._selected_catalog_info_rows()
        sections = []
        for row in chosen:
            name = row[2]
            item = next((x for x in self.catalog if x["name"] == name), {})
            digest = self.installed.get(name, {}).get("digest", "—")
            verdict = advice(item.get("ram_gb"), self.machine)
            if not self._writes_text(name):
                verdict = "Cannot be tested: this model does not write text (choices, scores or vectors only)."
            sections.append(
                f"{name}\n{'─' * max(16, len(name))}\n"
                f"Publisher: {item.get('publisher', '—')}\n"
                f"Family: {item.get('family', '—')} · Parameters: {format_parameters(item.get('parameters', '—'))}\n"
                f"Release: {format_release(item.get('release', '—'))} · Announced context: {format_context(item.get('context', '—'))}\n"
                f"Size on disk: {format_gb(item.get('disk_gb', 0))} · RAM: {format_gb(item.get('ram_gb', 0))}\n"
                + (f"{verdict}\n" if verdict else "")
                + f"Local state: {'installed' if name in self.installed else 'not installed'} · "
                f"History: {'tested' if name in self.tested_models else 'never tested'} · Digest: {digest}\n"
                f"Description: {item.get('description', '—')}\n"
                f"Catalogue: {item.get('url', '—')}\n"
            )
        self.model_info_buffer.set_text("\n\n".join(sections) if sections else "No model selected.")

    def install_selected(self, *_args):
        selected = [row[2] for row in self._selected_catalog_rows() if row[7] == "No"]
        by_name = {str(item.get("name")): item for item in self.catalog}
        self.machine = read_machine()  # a swap file may have been added since the start
        warnings = install_capacity_warnings([by_name.get(name, {"name": name}) for name in selected],
                                             self.machine.total_gb, ollama_free_disk_gb())
        if warnings:
            dialog = Gtk.MessageDialog(
                transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
                buttons=Gtk.ButtonsType.NONE, text="Models too big for this machine"
            )
            dialog.format_secondary_text(
                "\n".join(f"• {name}: {reason}" for name, reason in warnings)
                + "\n\nA model bigger than the memory of the machine cannot run, and a download bigger than the free "
                "space fills the disk. Install anyway?"
            )
            dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
            dialog.add_button("Install anyway", Gtk.ResponseType.OK)
            dialog.set_default_response(Gtk.ResponseType.CANCEL)
            answer = dialog.run()
            dialog.destroy()
            if answer != Gtk.ResponseType.OK:
                return
        self._model_operation(selected, "pull")

    def uninstall_selected(self, *_args):
        selected = [row[2] for row in self._selected_catalog_rows() if row[7] == "Yes"]
        if not selected:
            self.message(
                "No model to remove",
                "Tick the “Selection” box of at least one model that is installed. "
                "Clicking on a row is not enough to select a model for removal.",
                False
            )
            return
        self._uninstall(selected)

    def uninstall_run_models(self, *_args):
        self._uninstall(self._selected_run_models())

    def _uninstall(self, selected):
        """Deletes models from Ollama after a confirmation that names them (LLM and Run tabs)."""
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.OK_CANCEL, text="Remove the selected models?"
        )
        dialog.format_secondary_text(
            f"{', '.join(selected)}\n\n"
            "The downloaded weights will be deleted from the Ollama storage. The benchmark reports and the history are kept.")
        answer = dialog.run()
        dialog.destroy()
        if answer == Gtk.ResponseType.OK:
            self._model_operation(selected, "rm")

    def _model_operation(self, models, operation):
        if (self.operation_busy or not models or self._closing()
                or (self.busy and (not self.queue_active or operation != "pull"))):
            return
        self.operation_busy = True
        self._model_operation_kind = operation
        self._downloads_cancelled = False
        self._pull_control = None
        self._model_progress_values = [0.0 for _ in models]
        # Each model counts for its size: after 1 GB out of 20, the bar is not at half.
        sizes = {str(item.get("name")): float(item.get("disk_gb") or 0) for item in self.catalog}
        weights = [sizes.get(name, 0.0) for name in models]
        self._model_progress_weights = weights if all(weights) else [1.0 for _ in models]
        self._sync_busy_actions()
        self._update_catalog_actions()
        verb = "Downloading" if operation == "pull" else "Removing"
        if not self.busy:
            self.status.set_text(f"{verb} {len(models)} model(s)…")
        if operation == "pull":
            self.download_progress.set_fraction(0.0)
            self.download_progress_text.set_text(f"Download · 0% · model 1/{len(models)}")
        for name in models:
            if operation == "pull":
                self._log_download(f"Download requested · {name}")
            else:
                self.log(f"Removal requested · {name}")
        threading.Thread(target=self._model_worker, args=(models, operation), daemon=True).start()

    def _set_model_download_progress(self, index, total, name, line):
        """Shows one overall progress for all the selected models."""
        if not total or not hasattr(self, "_model_progress_values"):
            return False
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)%", str(line))
        current = self._model_progress_values[index] if index < len(self._model_progress_values) else 0.0
        if match:
            current = max(current, min(99.0, float(match.group(1))))
        if "success" in str(line).casefold():
            current = 100.0
        self._model_progress_values[index] = current
        weights = self._model_progress_weights
        received = sum(value * weight for value, weight in zip(self._model_progress_values, weights))
        fraction = received / (100.0 * sum(weights))
        self.download_progress.set_fraction(min(1.0, max(0.0, fraction)))
        percent = int(round(100.0 * fraction))
        rate_match = re.search(r"(?:^|[—-])\s*((?:[0-9]+(?:[.,][0-9]+)?)\s*(?:MB|kB)/s)\s*$", str(line))
        parts = [f"Download · {percent}%"]
        if rate_match:
            parts.append(rate_match.group(1))
        elif "verifying" in str(line).casefold():
            parts.append("verification")  # a big file is read again: tens of seconds without a byte
        parts.extend((f"model {index + 1}/{total}", name))
        self.download_progress_text.set_text(" · ".join(parts))
        self._say_download(f"Download · {name}")
        return False

    def _model_step_done(self, name, operation, found):
        """Updates Installed and Run right after each model."""
        if found is not None:
            self.installed = dict(found)
        if operation == "pull":
            self.installed.setdefault(name, {"digest": "", "size": 0, "modified": ""})
        elif operation == "rm":
            self.installed.pop(name, None)
        self._populate_catalog()
        self._populate_run_models()
        self._update_model_information()
        outcome = "installed" if operation == "pull" else "removed"
        self._log_download(f"Model {outcome} · {name} · Installed column refreshed.")
        self._say_download(f"{name} · {outcome}")
        return False

    def _model_worker(self, models, operation):
        errors = []
        sizes = {str(item.get("name")): float(item.get("disk_gb") or 0) * 1e9 for item in self.catalog}
        for index, name in enumerate(models):
            if operation == "pull" and getattr(self, "_downloads_cancelled", False):
                skipped = models[index:]
                GLib.idle_add(self._log_download, f"Downloads not started after the cancellation · {', '.join(skipped)}")
                break
            try:
                if operation == "pull":
                    GLib.idle_add(self._set_model_download_progress, index, len(models), name, "0%")
                    def report_progress(line):
                        # Byte-level chatter belongs only in the global progress bar.
                        GLib.idle_add(self._set_model_download_progress, index, len(models), name, line)

                    def new_control():
                        # One control per attempt: Cancel stops the current attempt or the pause before a resumption.
                        control = PullControl()
                        self._pull_control = control
                        if getattr(self, "_downloads_cancelled", False):
                            control.cancel()
                        return control

                    def announce_resume(attempt, resumes, reason):
                        GLib.idle_add(self._announce_download_resume, index, len(models), name,
                                      attempt, resumes, reason)
                    # The engine waits for the end of the download before it measures the speed (1.26.0).
                    self._mark_download(name)
                    # pull_model and the pause are read here, at the time of the call: the probes replace them.
                    events = pull_resuming(name, on_progress=report_progress, host=OLLAMA_HOST,
                                           new_control=new_control, on_resume=announce_resume,
                                           pause=DOWNLOAD_RESUME_PAUSE, pull=pull_model,
                                           expected_bytes=sizes.get(name, 0))
                    try:
                        found = installed_models()
                        self._learn_model_reasoning(found)
                    except Exception:
                        found = None
                    GLib.idle_add(self._set_model_download_progress, index, len(models), name, "success 100.0%")
                    GLib.idle_add(self._model_step_done, name, operation, found)
                    GLib.idle_add(self._log_download, f"Download finished · {name} · {events} Ollama events.")
                elif operation == "rm":
                    delete_model(name, host=OLLAMA_HOST)
                    try:
                        found = installed_models()
                    except Exception:
                        found = None
                    GLib.idle_add(self._model_step_done, name, operation, found)
                    GLib.idle_add(self._log_download, f"Removal finished · {name}.")
                else:
                    raise ValueError(f"Unknown Ollama operation: {operation}")
            except PullCancelled:
                GLib.idle_add(self._log_download, f"Download cancelled · {name} · the parts received are kept by Ollama.")
                continue
            except PullStalled as exc:
                errors.append((name, str(exc), True))
                GLib.idle_add(self._log_download, f"Download stopped automatically · {name} · {exc}")
                continue
            except PullInterrupted as exc:
                errors.append((name, str(exc), True))
                GLib.idle_add(self._log_download, f"Download interrupted · {name} · {exc}")
                continue
            except Exception as exc:
                errors.append((name, one_line(exc), False))
                GLib.idle_add(self._log_download, f"{'Download' if operation == 'pull' else 'Removal'} failed · {name} · {one_line(exc)}")
        self._pull_control = None
        GLib.idle_add(self._model_operation_done, errors, operation, len(models))

    def _announce_download_resume(self, index, total, name, attempt, resumes, reason):
        """Automatic resumption announced in the log, next to the bar and on it."""
        self._log_download(f"Automatic resumption {attempt}/{resumes} · {name} · {reason} · Ollama keeps the parts received.")
        self.download_progress_text.set_text(f"Download · model {index + 1}/{total} · {name} · resumption {attempt}/{resumes}")
        self._say_download(f"{name} · {reason} · automatic resumption {attempt}/{resumes} "
                           f"in {DOWNLOAD_RESUME_PAUSE:g} s")
        return False

    def _model_operation_done(self, errors, operation="pull", total=0):
        if operation == "pull":
            self._clear_download_mark()
        self.operation_busy = False
        self._model_operation_kind = ""
        cancelled = operation == "pull" and getattr(self, "_downloads_cancelled", False)
        self._downloads_cancelled = False
        self._sync_busy_actions()
        self._update_run_actions()
        self._update_catalog_actions()
        kind = "download cancelled" if cancelled else ("download" if operation == "pull" else "removal")
        # The log first: log() also writes in the status bar, which the next line replaces.
        self._log_download(f"Ollama operation finished · {kind} · {total} model(s) · {len(errors)} error(s).")
        if operation == "pull":
            # The bar has disappeared: the outcome is said in the status bar, unless a benchmark uses it.
            completed = sum(1 for value in self._model_progress_values if value >= 99.999)
            outcome = (f"Download {'cancelled' if cancelled and not errors else 'finished'} · "
                       f"{completed}/{total} model{'s' if total > 1 else ''} installed")
            if errors:
                outcome += f" · {len(errors)} failed" + (" · cancelled" if cancelled else "")
            if completed < total:
                # The models not installed stay ticked: Install starts them again from where they stopped.
                outcome += " · the models not installed stay ticked: Install resumes them"
            self._say_download(outcome)
        elif not self.busy:
            self.status.set_text("Ollama operation finished" if not errors else "Operation finished with errors")
        if self._closing():
            self._close_when_idle()  # otherwise the end of the stopped test will close the window
            return False
        if errors:
            self._report_operation_errors(errors, operation)
        return False

    def _report_operation_errors(self, errors, operation):
        """Lists the failures, says what they mean and offers to resume those that can be."""
        lines = []
        for name, message, _resumable in errors:
            advice = explain_pull_error(message) if operation == "pull" else ""
            lines.append(f"• {name}: {message}" + (f"\n   → {advice}" if advice else ""))
        body = "\n\n".join(lines)
        if operation != "pull":
            self.message("Some operations failed", body, True)
            return
        resumable = [name for name, _message, can_resume in errors if can_resume]
        title = "A download failed" if len(errors) == 1 else "Some downloads failed"
        if not resumable:
            self.message(title, body, True)
            return
        body += ("\n\nOllama keeps the parts already received: a new download starts from there. "
                 "The models not installed stay ticked in the LLM tab; the Install button starts them again "
                 "at any time.")
        if self.operation_busy or self._refresh_background or (self.busy and not self.queue_active):
            self.message(title, body, True)
            return
        self.message(title, body, True,
                     action=("Resume now", lambda: self._retry_downloads(resumable)))

    def _retry_downloads(self, names):
        if self.operation_busy or self._refresh_background or (self.busy and not self.queue_active):
            self.message("Cannot resume for now",
                         "Another Ollama operation is in progress. The models stay ticked in the LLM tab: "
                         "the Install button will start them again once this operation is finished.")
            return
        self._log_download(f"Resumption requested · {', '.join(names)}")
        self._model_operation(names, "pull")

    # ----------------------------- Results -------------------------------
    # Place of each score in results_store: (displayed text, sort value).
    RESULT_SCORE_COLUMNS = {"code": (15, 16), "quality": (7, 13), "reasoning": (22, 23),
                            "following": (24, 25), "speed": (20, 21)}

    def _build_results(self):
        page = self._page()
        page.pack_start(self._title("History of the campaigns and results"), False, False, 0)
        self.history_notebook = Gtk.Notebook()
        self.history_notebook.set_scrollable(True)

        # Overview: campaign table and selected report have an independent splitter.
        summary_page = self._page()
        summary_upper = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        summary_lower = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        filter_grid = Gtk.Grid()
        filter_grid.set_row_spacing(7)
        filter_grid.set_column_spacing(8)
        self.summary_family = Gtk.ComboBoxText()
        self.summary_publisher = Gtk.ComboBoxText()
        self.summary_category = Gtk.ComboBoxText()
        self.results_search = Gtk.SearchEntry()
        self.results_search.set_placeholder_text("Search for a model / tag…")
        self._remember_text("results_search", self.results_search)
        self.results_search.connect("search-changed", self._summary_filter_changed)
        self.summary_family.connect("changed", self._summary_filter_changed)
        self.summary_publisher.connect("changed", self._summary_filter_changed)
        self.summary_category.connect("changed", self._summary_filter_changed)
        for suffix in ("family", "publisher", "category"):
            self._remember_history_choice(f"summary_{suffix}", getattr(self, f"summary_{suffix}"))
        for col, label, widget in (
            (0, "Family", self.summary_family), (2, "Publisher", self.summary_publisher),
            (4, "Test type", self.summary_category), (6, "Search", self.results_search)
        ):
            filter_grid.attach(Gtk.Label(label=label + ":"), col, 0, 1, 1)
            filter_grid.attach(widget, col+1, 0, 1, 1)
        self.results_search.set_hexpand(True)
        summary_upper.pack_start(filter_grid, False, False, 0)
        info_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        info_button = Gtk.Button(label="ⓘ What the figures mean")
        info_button.set_tooltip_text(
            "Opens the definitions of the score and of the five scores that make it up."
        )
        info_button.connect("clicked", self._show_metric_help)
        self.metric_help_button = info_button
        info_row.pack_start(info_button, False, False, 0)
        info_row.pack_start(self._info(
            f"Score = {FINAL_FORMULA}. All of them go from 0 to 100 and can be compared "
            "from one campaign to another, with the same test engine and machine."
        ), True, True, 0)
        summary_upper.pack_start(info_row, False, False, 0)

        # 17-19: Parameters, Disk, RAM (displayed text, sorted by value).
        # Scores, text then sort value: final 5-6, then the columns of RESULT_SCORE_COLUMNS.
        self.results_store = Gtk.ListStore(
            str, str, str, str, str, str, float, str, float, str, str, str, str, float, str, str, float,
            str, str, str, str, float, str, float, str, float
        )
        self.results_filter = self.results_store.filter_new()
        self.results_filter.set_visible_func(self._results_visible)
        self.results_sort = Gtk.TreeModelSort(model=self.results_filter)
        self._install_sort_keys(self.results_sort, {17: numeric_sort_key, 18: numeric_sort_key,
                                                    19: numeric_sort_key})
        self.results_tree = Gtk.TreeView(model=self.results_sort)
        self.results_tree.get_style_context().add_class("overview-table")
        self.results_tree.set_headers_visible(True)
        columns = [
            (0, 0, "Model / tag", 175, "Exact Ollama name, version included."),
            (1, 1, "Family", 115, "Family of models, as opposed to the exact tag."),
            (2, 2, "Publisher", 145, "Organisation that publishes the model."),
            (17, 17, "Parameters", 95, "Announced number of parameters of the model, in billions (LLM catalogue)."),
            (18, 18, "Disk", 80, "Disk space of the downloaded weights (LLM catalogue)."),
            (19, 19, "RAM", 80, "Estimate of the memory needed with a moderate context (LLM catalogue)."),
            (3, 3, "Test date", 125, "Date of the finished campaign."),
            (4, 4, "Tool version", 100, "Version of the Local LLM Benchmark window; it does not invalidate the tests."),
            (14, 14, "Test engine", 105, "“Up to date” if the test was made with the current test engine; otherwise, the version used: the test has to be made again to be compared."),
            (5, 6, "Score", 65, f"Weighted average, from 0 to 100: {FINAL_FORMULA}."),
            *((*self.RESULT_SCORE_COLUMNS[key], SCORE_LABELS[key], 65, f"From 0 to 100: {SCORE_FORMULAS[key]}.")
              for key in SCORE_KEYS),
            (9, 8, "Generation tok/s", 125, "Generation speed measured in tokens per second.")
        ]
        for text_col, sort_col, title, width, tip in columns:
            cell = Gtk.CellRendererText()
            if title in SCORE_COLUMNS:
                cell.set_property("xalign", 0.5)
            col = Gtk.TreeViewColumn(title, cell, text=text_col)
            col.set_resizable(True)
            col.set_min_width(width)
            col.set_sort_column_id(sort_col)
            header = Gtk.Label(label=title)
            if title in SCORE_COLUMNS:
                header.set_xalign(0.5)
            header.set_tooltip_text(tip)
            col.set_widget(header)
            header.show()
            col.set_clickable(True)
            self.results_tree.append_column(col)
        self.results_tree.get_selection().set_mode(Gtk.SelectionMode.SINGLE)
        self.results_tree.get_selection().connect("changed", self._result_selection_changed)
        self._install_tree_selection_highlight(self.results_tree)
        self.results_tree.connect("row-activated", self._open_selected_report)
        self._migrate_summary_column_widths()
        self._migrate_filler_column_widths()
        self._migrate_catalog_column_widths()
        self._attach_table_persistence(self.results_tree, self.results_sort, "summary")
        summary_upper.pack_start(self._scroller(self.results_tree, 125, expand=True), True, True, 0)
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.open_report_button = Gtk.Button(label="Open the full report")
        self.open_report_button.set_sensitive(False)
        self.open_report_button.connect("clicked", self._open_selected_report)
        actions.pack_start(self.open_report_button, False, False, 0)
        self.delete_report_button = Gtk.Button(label="Delete the selected result…")
        self.delete_report_button.get_style_context().add_class("destructive-action")
        self.delete_report_button.set_sensitive(False)
        self.delete_report_button.set_tooltip_text(
            "Deletes the selected row from the history: the result of this model in this campaign and its detailed "
            "tests. The confirmation also offers to delete the whole campaign. The Overview shows the last result "
            "of each model: if there is an older one, it takes the place of the deleted row. "
            "The raw files and the reports stay on the disk."
        )
        self.delete_report_button.connect("clicked", self.delete_selected_run_report)
        actions.pack_end(self.delete_report_button, False, False, 0)
        summary_upper.pack_start(actions, False, False, 0)
        summary_lower.pack_start(self._title("Report of the selected campaign"), False, False, 0)
        self.report_view = self._text_view(monospace=False)
        self.report_buffer = self.report_view.get_buffer()
        self.report_buffer.set_text("Select a row to read the detailed report of its campaign.")
        summary_lower.pack_start(self._scroller(self.report_view, 90, expand=True), True, True, 0)
        self.history_summary_paned = self._new_vertical_paned("history-summary", 475)
        self.history_summary_paned.pack1(summary_upper, resize=True, shrink=False)
        self.history_summary_paned.pack2(summary_lower, resize=True, shrink=False)
        summary_page.pack_start(self.history_summary_paned, True, True, 0)
        self.history_notebook.append_page(summary_page, Gtk.Label(label="Overview"))

        # Chart: independent filters and selectable metric dimensions.
        chart_page = self._page()
        chart_page.pack_start(self._title("Compare the models"), False, False, 0)
        chart_filters = Gtk.Grid()
        chart_filters.set_row_spacing(6)
        chart_filters.set_column_spacing(7)
        self.chart_family = Gtk.ComboBoxText()
        self.chart_publisher = Gtk.ComboBoxText()
        self.chart_category = Gtk.ComboBoxText()
        self.chart_x_axis = Gtk.ComboBoxText()
        self.chart_y_axis = Gtk.ComboBoxText()
        self.chart_type = Gtk.ComboBoxText()
        self.chart_family.set_tooltip_text("Filters the chart by generic family, whatever the tag or version.")
        self.chart_publisher.set_tooltip_text("Filters the chart by publisher.")
        self.chart_category.set_tooltip_text(
            "Measures the models on the tests of this type only (maths, logic, knowledge…): the “Quality score” axis and "
            "the axis of the score this type belongs to become the score obtained in this type; speeds, latency and time "
            "are measured on these tests. The final score and the other scores do not change. "
            "On the radar, the quality score only changes for a type that belongs to it."
        )
        self.chart_type.set_tooltip_text(
            "Scatter plot: two measurements of your choice, on X and Y.\n"
            f"Radar: the six scores of each model, one line per model. The {RADAR_DEFAULT_MODELS} best final scores "
            "are shown at first; a click in the legend shows or hides a model."
        )
        self.chart_x_axis.set_tooltip_text("Measurement on the horizontal axis.")
        self.chart_y_axis.set_tooltip_text("Measurement on the vertical axis.")
        self.chart_type.append("scatter", "Scatter plot")
        self.chart_type.append("radar", "Radar of the scores")
        self._remember_choice("chart_type", self.chart_type, "scatter")
        for key, (label, unit) in CHART_AXES.items():
            self.chart_x_axis.append(key, f"{label} ({unit})")
            self.chart_y_axis.append(key, f"{label} ({unit})")
        self._remember_choice("chart_x_axis", self.chart_x_axis, "quality")
        self._remember_choice("chart_y_axis", self.chart_y_axis, "gen_tps")
        for col, label, widget in (
            (0, "Family", self.chart_family), (2, "Publisher", self.chart_publisher),
            (4, "Test type", self.chart_category), (6, "Chart", self.chart_type),
            (0, "X axis", self.chart_x_axis), (2, "Y axis", self.chart_y_axis)
        ):
            row = 0 if label in ("Family", "Publisher", "Test type", "Chart") else 1
            chart_filters.attach(Gtk.Label(label=label + ":"), col, row, 1, 1)
            chart_filters.attach(widget, col+1, row, 1, 1)
        range_help = (" The left handle sets the minimum, the right one the maximum; at the ends there is no bound. "
                      "As soon as a bound is set, the models without a known value are hidden. "
                      "The range is kept and applied again at the next start.")
        for col, label, name, tip, mark, show in (
            (4, "RAM", "chart_ram", "Shows only the models whose estimated memory is inside this range.", self.machine.total_gb,
             lambda low, high: f"{low} – {high} GB"),
            (6, "Release", "chart_release", "Shows only the models whose age is inside this range.",
             None, lambda low, high: f"{format_age_short(low)} – {format_age_short(high)}"),
        ):
            chart_filters.attach(Gtk.Label(label=label + ":"), col, 1, 1, 1)
            chart_filters.attach(self._range_filter(name, tip + range_help, mark, show), col + 1, 1, 1, 1)
        chart_page.pack_start(chart_filters, False, False, 0)
        self.chart_family.connect("changed", self._chart_filter_changed)
        self.chart_publisher.connect("changed", self._chart_filter_changed)
        self.chart_category.connect("changed", self._chart_filter_changed)
        self.chart_x_axis.connect("changed", self._chart_filter_changed)
        self.chart_y_axis.connect("changed", self._chart_filter_changed)
        self.chart_type.connect("changed", self._chart_filter_changed)
        for suffix in ("family", "publisher", "category"):
            self._remember_history_choice(f"chart_{suffix}", getattr(self, f"chart_{suffix}"))
        self.history_chart = Gtk.DrawingArea()
        self.history_chart.set_size_request(1000, 220)
        self.history_chart.set_hexpand(True)
        self.history_chart.set_vexpand(True)
        self.history_chart.set_has_tooltip(True)
        self.history_chart.connect("draw", self._draw_history_chart)
        self.history_chart.connect("query-tooltip", self._chart_query_tooltip)
        self.history_chart.add_events(Gdk.EventMask.POINTER_MOTION_MASK | Gdk.EventMask.LEAVE_NOTIFY_MASK
                                      | Gdk.EventMask.BUTTON_PRESS_MASK)
        self.history_chart.connect("motion-notify-event", lambda _w, event: self._radar_pointer(event.x, event.y))
        self.history_chart.connect("leave-notify-event", lambda *_args: self._radar_pointer(None, None))
        self.history_chart.connect("button-press-event", self._radar_click)
        chart_page.pack_start(self._scroller(self.history_chart, 210, expand=True), True, True, 0)
        self.history_notebook.append_page(chart_page, Gtk.Label(label="Chart"))

        # Individual test observations have their own dedicated tab and splitter.
        detail_page = self._page()
        detail_grid = Gtk.Grid()
        detail_grid.set_row_spacing(6)
        detail_grid.set_column_spacing(7)
        self.detail_search = Gtk.SearchEntry()
        self.detail_search.set_placeholder_text("Search for a test identifier or name…")
        self.detail_family = Gtk.ComboBoxText()
        self.detail_publisher = Gtk.ComboBoxText()
        self.detail_model = Gtk.ComboBoxText()
        self.detail_category = Gtk.ComboBoxText()
        self.detail_category.set_tooltip_text("Test type = domain evaluated (code, maths, logic, language, etc.).")
        self.detail_phase = Gtk.ComboBoxText()
        self.detail_phase.set_tooltip_text(
            "Phase = step of the benchmark that produced the row (speed, context or quality)."
        )
        for col, label, widget in (
            (0, "Family", self.detail_family), (2, "Publisher", self.detail_publisher),
            (4, "Model / tag", self.detail_model), (6, "Test type (domain)", self.detail_category),
            (0, "Phase (step)", self.detail_phase), (2, "Test search", self.detail_search)
        ):
            row = 0 if label in ("Family", "Publisher", "Model / tag", "Test type (domain)") else 1
            detail_grid.attach(Gtk.Label(label=label + ":"), col, row, 1, 1)
            detail_grid.attach(widget, col+1, row, 1, 1)
        self.detail_search.set_hexpand(True)
        detail_page.pack_start(detail_grid, False, False, 0)
        for widget in (self.detail_family, self.detail_publisher, self.detail_model,
                       self.detail_category, self.detail_phase):
            widget.connect("changed", self._detail_filter_changed)
        for suffix in ("family", "publisher", "model", "category", "phase"):
            self._remember_history_choice(f"detail_{suffix}", getattr(self, f"detail_{suffix}"))
        self._remember_text("detail_search", self.detail_search)
        self.detail_search.connect("search-changed", self._detail_filter_changed)
        self.detail_status = self._info("The rows are shown page by page; the full answers are kept in the database.")
        detail_page.pack_start(self.detail_status, False, False, 0)
        # Hidden primary key is retained so deletion addresses the exact archived row.
        self.test_detail_store = Gtk.ListStore(int, str, str, str, str, str, str, str, str, str, str, str, str)
        self.test_detail_sort = Gtk.TreeModelSort(model=self.test_detail_store)
        self._install_sort_keys(self.test_detail_sort, {5: numeric_sort_key, 6: numeric_sort_key,
                                                        7: numeric_sort_key, 8: numeric_sort_key})
        self.test_detail_tree = Gtk.TreeView(model=self.test_detail_sort)
        self.test_detail_tree.get_style_context().add_class("overview-table")
        self.test_detail_tree.set_headers_visible(True)
        detail_column_tips = {
            "Date": "Date and time of the measurement.",
            "Model / tag": "Exact identifier of the Ollama model that gave the answer.",
            "Test / ID": "Stable identifier of the benchmark task.",
            "Category": "Domain of the task: code, maths, logic, language, extraction, etc. It answers “which kind of task?”.",
            "Score": "Score of the task; tasks that are not objective may have no automatic score.",
            "Gen. tok/s": "Generation speed: tokens produced per second.",
            "Reading tok/s": "Speed at which the tokens of the prompt are processed.",
            "Time s": "Total time of the measurement, in seconds.",
            "Phase": "Step of the benchmark that produced the measurement: speed, ctx or quality. It answers “at which point of the protocol?”.",
            "Tool version": "Version of the window that saved this measurement.",
            "Test engine": "“Up to date” if the test was made with the current test engine; otherwise, the version used."
        }
        for index, title, width in (
            (1, "Date", 145), (2, "Model / tag", 180), (3, "Test / ID", 150),
            (4, "Category", 130), (5, "Score", 80), (6, "Gen. tok/s", 95),
            (7, "Reading tok/s", 105), (8, "Time s", 75), (9, "Phase", 90),
            (10, "Tool version", 100), (11, "Test engine", 110)
        ):
            cell = Gtk.CellRendererText()
            col = Gtk.TreeViewColumn(title, cell, text=index)
            col.set_resizable(True)
            col.set_min_width(width)
            col.set_sort_column_id(index)
            header = Gtk.Label(label=title)
            header.set_tooltip_text(detail_column_tips[title])
            col.set_widget(header)
            header.show()
            col.set_clickable(True)
            self.test_detail_tree.append_column(col)
        self._attach_table_persistence(self.test_detail_tree, self.test_detail_sort, "details")
        self.test_detail_sort.connect("sort-column-changed", self._test_detail_sort_changed)
        self.test_detail_tree.get_selection().set_mode(Gtk.SelectionMode.SINGLE)
        self.test_detail_tree.get_selection().connect("changed", self._test_detail_selection_changed)
        self._install_tree_selection_highlight(self.test_detail_tree)
        self.detail_page_index = 0
        self.detail_page_size = 200
        detail_table_area = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        detail_response_area = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        navigation = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.detail_prev_button = Gtk.Button(label="← Previous page")
        self.detail_prev_button.connect("clicked", self._detail_previous_page)
        navigation.pack_start(self.detail_prev_button, False, False, 0)
        self.detail_page_label = Gtk.Label(label="Page 1")
        navigation.pack_start(self.detail_page_label, True, True, 0)
        self.detail_next_button = Gtk.Button(label="Next page →")
        self.detail_next_button.connect("clicked", self._detail_next_page)
        navigation.pack_end(self.detail_next_button, False, False, 0)
        detail_table_area.pack_start(navigation, False, False, 0)
        self.delete_test_button = Gtk.Button(label="Delete the selected test…")
        self.delete_test_button.get_style_context().add_class("destructive-action")
        self.delete_test_button.set_sensitive(False)
        self.delete_test_button.set_tooltip_text(
            "Deletes this measurement and its source line in the raw file, after a confirmation."
        )
        self.delete_test_button.connect("clicked", self.delete_selected_test)
        detail_table_area.pack_start(self.delete_test_button, False, False, 0)
        detail_table_area.pack_start(self._scroller(self.test_detail_tree, 135, expand=True), True, True, 0)
        detail_response_area.pack_start(self._title("Answer and raw data of the selected test"), False, False, 0)
        self.test_detail_view = self._text_view(monospace=True)
        self.test_detail_buffer = self.test_detail_view.get_buffer()
        self.test_detail_buffer.set_text("Select a test to read the full answer and its JSON data.")
        detail_response_area.pack_start(self._scroller(self.test_detail_view, 85, expand=True), True, True, 0)
        self.history_paned = self._new_vertical_paned("history", 500)
        self.history_paned.pack1(detail_table_area, resize=True, shrink=False)
        self.history_paned.pack2(detail_response_area, resize=True, shrink=False)
        self.history_details_paned = self.history_paned
        detail_page.pack_start(self.history_paned, True, True, 0)
        self.history_notebook.append_page(detail_page, Gtk.Label(label="Individual results"))
        page.pack_start(self.history_notebook, True, True, 0)
        return page

    def _model_metadata(self, model_name):
        item = next((m for m in self.catalog if m.get("name") == model_name), None)
        if item:
            return {
                "name": str(model_name),
                "family": str(item.get("family") or "Other"),
                "publisher": str(item.get("publisher") or UNKNOWN_PUBLISHER),
                "release": self._format_release(item.get("release") or "—"),
                "parameters": format_parameters(item.get("parameters") or "—"),
                "disk": format_gb(item["disk_gb"]) if item.get("disk_gb") is not None else "—",
                "ram": format_gb(item["ram_gb"]) if item.get("ram_gb") is not None else "—",
            }
        base = str(model_name).split(":", 1)[0].lower()
        families = {
            "gemma": "Gemma", "qwen": "Qwen", "granite": "Granite",
            "lfm": "LFM", "llama": "Llama", "phi": "Phi",
            "ministral": "Ministral", "smollm": "SmolLM",
            "deepseek": "DeepSeek", "aya": "Aya Expanse", "command": "Command",
            "nemotron": "Nemotron"
        }
        publishers = {
            "gemma": "Google", "qwen": "Alibaba Cloud", "granite": "IBM",
            "lfm": "Liquid AI", "llama": "Meta", "phi": "Microsoft",
            "ministral": "Mistral AI", "smollm": "Hugging Face",
            "deepseek": "DeepSeek", "aya": "Cohere For AI", "nemotron": "NVIDIA"
        }
        key = next((x for x in families if base.startswith(x)), "")
        return {
            "name": str(model_name), "family": families.get(key, base.split("-", 1)[0].title() or "Other"),
            "publisher": publishers.get(key, UNKNOWN_PUBLISHER), "release": "—",
            "parameters": "—", "disk": "—", "ram": "—",
        }

    def _family_for_model(self, model_name):
        return self._model_metadata(model_name)["family"]

    def _publisher_for_model(self, model_name):
        return self._model_metadata(model_name)["publisher"]

    @staticmethod
    def _format_release(value):
        return format_release(value)

    @staticmethod
    def _install_sort_keys(sortable, keys):
        """Sorts by value (numbers, sizes, relative dates) instead of the alphabetical order."""
        def compare(model, first, second, data):
            column, key = data
            a, b = key(model.get_value(first, column)), key(model.get_value(second, column))
            if a is None or b is None:
                return (a is None) - (b is None)
            return (a > b) - (a < b)
        for column, key in keys.items():
            sortable.set_sort_func(column, compare, (column, key))

    def _set_combo_options(self, combo, values, current=ALL):
        combo.remove_all()
        for value in values:
            combo.append_text(str(value))
        selected = current if current in values else (values[0] if values else None)
        if selected is not None:
            combo.set_active(values.index(selected))

    def _range_filter(self, name, tooltip, mark, show_values):
        """Two-handle slider of the chart with its range in plain text, saved under name_min and name_max."""
        slider, value = RangeSlider(mark=mark), Gtk.Label()
        value.set_width_chars(15)
        value.set_xalign(0)
        slider.set_size_request(70, 28)  # widens with the window, without raising its minimum width
        slider.set_hexpand(True)
        slider.show_values = lambda: value.set_text(show_values(*slider.values()))

        def changed(*_args):
            slider.show_values()
            self._refresh_history_chart(reload=False)

        slider.connect("changed", changed)
        slider.connect("committed", self._save_range_preferences, f"{name}_min", f"{name}_max")
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=7)
        for widget in (slider, value):
            widget.set_tooltip_text(tooltip)
        box.pack_start(slider, True, True, 0)
        box.pack_start(value, False, False, 0)
        setattr(self, f"{name}_range", slider)
        return box

    @staticmethod
    def _chart_range_values(meta):
        """RAM in GB and age in days of a model, None when unknown."""
        return {"chart_ram": numeric_sort_key(meta["ram"]), "chart_release": release_age_days(meta["release"])}

    def _sync_chart_ranges(self, model_names):
        """Adapts the stops to the tested models and applies the saved ranges again."""
        known = [self._chart_range_values(self._model_metadata(name)) for name in model_names]
        for name, make_stops in (("chart_ram", ram_filter_stops), ("chart_release", release_filter_stops)):
            slider = getattr(self, f"{name}_range")
            slider.configure(make_stops(max((item[name] for item in known if item[name] is not None), default=0)),
                             self.preferences.get(f"{name}_min"), self.preferences.get(f"{name}_max"))
            slider.show_values()

    def _in_chart_ranges(self, meta):
        for name, value in self._chart_range_values(meta).items():
            low, high = getattr(self, f"{name}_range").bounds()
            if (low is not None or high is not None) and (value is None or not ram_in_range(value, low, high)):
                return False
        return True

    def _show_metric_help(self, *_args):
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.INFO,
            buttons=Gtk.ButtonsType.CLOSE, text="What the figures mean"
        )
        dialog.format_secondary_text(
            f"Score: {FINAL_FORMULA}.\n\n"
            + "".join(f"{SCORE_LABELS[key]}: {SCORE_FORMULAS[key]}.\n\n" for key in SCORE_KEYS) +
            "Each test counts in one score only. A speed measurement better than its reference stays at 100.\n\n"
            "All the scores go from 0 to 100. They do not depend on the other models tested: they can be compared "
            "from one campaign to another, with the same test engine and machine.\n\n"
            "Generation speed: tokens generated per second; higher = faster.\n"
            "Prompt reading speed: input tokens processed per second; higher = faster.\n"
            "First-token latency: time until the first token; lower = more responsive.\n"
            "Time: average time of a test; lower = faster.\n\n"
            "Tags such as llama3.2:3b are exact models; Llama is the family and Meta the publisher."
        )
        dialog.run()
        dialog.destroy()
        return False

    def _refresh_history_filters(self):
        if not hasattr(self, "summary_family") or self._refreshing_history_filters:
            return
        self._refreshing_history_filters = True
        try:
            model_names = self.db.test_result_models()
            families = sorted({self._family_for_model(name) for name in model_names}, key=str.casefold)
            publishers = sorted({self._publisher_for_model(name) for name in model_names}, key=str.casefold)
            categories = self.db.test_categories()
            category_labels = {value.replace("_", " ").capitalize(): value for value in categories}
            category_options = [ALL] + list(category_labels)
            for prefix in ("summary", "chart", "detail"):
                for suffix, values in (("family", [ALL] + families),
                                       ("publisher", [ALL] + publishers),
                                       ("category", category_options)):
                    combo = getattr(self, f"{prefix}_{suffix}")
                    old = combo.get_active_text() or self._saved_filter(f"{prefix}_{suffix}")
                    self._set_combo_options(combo, values, old or values[0])
            self._sync_chart_ranges(model_names)
            detail_models = [ALL] + model_names
            old_model = self.detail_model.get_active_text() or self._saved_filter("detail_model", ALL)
            self._set_combo_options(self.detail_model, detail_models, old_model)
            phases = [ALL, "speed", "ctx", "quality"]
            old_phase = self.detail_phase.get_active_text() or self._saved_filter("detail_phase", ALL)
            self._set_combo_options(self.detail_phase, phases, old_phase)
            for prefix in ("summary", "chart", "detail"):
                setattr(self, f"{prefix}_category_map", category_labels.copy())
        finally:
            self._refreshing_history_filters = False
        # Recompute each expensive view exactly once after the widgets are coherent.
        self._summary_filter_changed()
        self._chart_filter_changed()
        self._detail_filter_changed()

    def _summary_filter_changed(self, *_args):
        if self._refreshing_history_filters or not hasattr(self, "results_filter"):
            return
        category_label = self.summary_category.get_active_text() or ALL
        category = getattr(self, "summary_category_map", {}).get(category_label, category_label)
        self.summary_category_models = set(self.db.test_result_models(category)) if category != ALL else None
        self.results_filter.refilter()

    def _chart_filter_changed(self, *_args):
        if not self._refreshing_history_filters and hasattr(self, "history_chart"):
            self._refresh_history_chart()

    def _detail_filter_changed(self, *_args):
        if not self._refreshing_history_filters and hasattr(self, "test_detail_store"):
            self._refresh_test_details(reset_page=True)

    def _detail_previous_page(self, *_args):
        if self.detail_page_index > 0:
            self.detail_page_index -= 1
            self._refresh_test_details()

    def _detail_next_page(self, *_args):
        if (self.detail_page_index + 1) * self.detail_page_size < self.detail_total:
            self.detail_page_index += 1
            self._refresh_test_details()

    def _detail_filter_values(self):
        category_label = self.detail_category.get_active_text() or ALL
        category = getattr(self, "detail_category_map", {}).get(category_label, category_label)
        phase = self.detail_phase.get_active_text() or ALL
        return (
            self.detail_family.get_active_text() or ALL,
            self.detail_publisher.get_active_text() or ALL,
            self.detail_model.get_active_text() or ALL,
            category or ALL,
            "" if phase == ALL else phase,
            self.detail_search.get_text().strip() if hasattr(self, "detail_search") else ""
        )

    def _refresh_test_details(self, reset_page=False):
        if not hasattr(self, "test_detail_store"):
            return
        if reset_page:
            self.detail_page_index = 0
        family, publisher, selected_model, category, phase, query = self._detail_filter_values()
        model_names = self.db.test_result_models(category)
        if family != ALL:
            model_names = [name for name in model_names if self._family_for_model(name) == family]
        if publisher != ALL:
            model_names = [name for name in model_names if self._publisher_for_model(name) == publisher]
        if selected_model != ALL:
            model_names = [name for name in model_names if name == selected_model]
        model_filter = model_names
        self.detail_total = self.db.count_test_results(
            category=category, model_names=model_filter, phase=phase, test_query=query
        )
        page_size = self.detail_page_size
        max_page = max(0, (self.detail_total - 1) // page_size)
        self.detail_page_index = min(self.detail_page_index, max_page)
        offset = self.detail_page_index * page_size
        # The sort order chosen in the header applies to all the filtered results, not only to the
        # 200 rows of the page shown.
        sort_column, sort_order = self.test_detail_sort.get_sort_column_id()
        rows = self.db.test_results(
            category=category, phase=phase, model_names=model_filter,
            test_query=query, limit=page_size, offset=offset,
            order_column=sort_column if isinstance(sort_column, int) and sort_column >= 0 else None,
            descending=sort_order == Gtk.SortType.DESCENDING,
        )
        self.test_detail_store.clear()
        for item in rows:
            score = item.get("score")
            score_text = "—" if score is None else f"{format_decimal(float(score) * 100, 1)}%"
            self.test_detail_store.append([
                int(item.get("test_result_id", 0)),
                str(item.get("run_date", "")).replace("T", " ")[:16],
                item.get("model_name", ""), item.get("test_id", ""),
                item.get("category", ""), score_text,
                "—" if item.get("gen_tps") is None else f"{format_decimal(item['gen_tps'], 1)}",
                "—" if item.get("prompt_tps") is None else f"{format_decimal(item['prompt_tps'], 1)}",
                "—" if item.get("wall_s") is None else f"{format_decimal(item['wall_s'], 1)}",
                item.get("phase", ""), item.get("llb_version", ""),
                engine_version_display(item.get("engine_version", "unversioned")),
                item.get("payload_json", "")
            ])
        first = offset + 1 if self.detail_total else 0
        last = min(offset + len(rows), self.detail_total)
        pages = max(1, (self.detail_total + page_size - 1) // page_size)
        self.detail_page_label.set_text(
            f"Page {self.detail_page_index + 1}/{pages} · rows {format_integer(first)}–{format_integer(last)} of {format_integer(self.detail_total)}"
        )
        self.detail_prev_button.set_sensitive(self.detail_page_index > 0)
        self.detail_next_button.set_sensitive(last < self.detail_total)
        db_paths = (DATABASE_FILE, Path(str(DATABASE_FILE) + "-wal"))
        database_bytes = sum(path.stat().st_size for path in db_paths if path.exists())
        database_mb = database_bytes / 1e6
        self.detail_status.set_text(
            f"{format_integer(self.detail_total)} results with these filters, "
            f"size of the database: {format_decimal(database_mb, 2)} MB."
        )

    def _test_detail_sort_changed(self, *_args):
        # Before the History is first opened, the sort order restored at start is simply read by the
        # first loading: no SQLite query may come before that deferred loading.
        if self.history_initialized:
            self._refresh_test_details(reset_page=True)
        return False

    def _test_detail_selection_changed(self, *_args):
        model, it = self.test_detail_tree.get_selection().get_selected()
        if it is None:
            self.delete_test_button.set_sensitive(False)
            return
        self.delete_test_button.set_sensitive(not self.history_delete_busy)
        payload_text = model.get_value(it, 12)
        try:
            record = json.loads(payload_text)
            answer = record.get("content") or record.get("raw") or "(no text in the answer)"
            details = (
                f"Model: {record.get('evaluated_model') or record.get('model') or '—'} · "
                f"Test: {record.get('id') or record.get('name') or '—'} · "
                f"Category: {record.get('cat') or record.get('category') or '—'}\n"
                f"Phase: {record.get('phase') or '—'} · Raw score: {record.get('score', '—')} · "
                f"Time: {record.get('wall', '—')} s\n"
                f"Generation: {record.get('gen_tps', '—')} tok/s · Reading: {record.get('prompt_tps', '—')} tok/s\n"
                f"Detail: {record.get('detail') or record.get('error') or '—'}\n"
                f"{'─' * 88}\n\nFull answer:\n{answer}\n\n"
                f"Full JSON data:\n{json.dumps(record, ensure_ascii=False, indent=2)}"
            )
        except (ValueError, TypeError):
            details = payload_text
        self.test_detail_buffer.set_text(details)

    def _selected_test_result_id(self):
        model, it = self.test_detail_tree.get_selection().get_selected()
        if it is None:
            return None
        child = self.test_detail_sort.convert_iter_to_child_iter(it)
        return int(self.test_detail_store.get_value(child, 0))

    def delete_selected_test(self, *_args):
        result_id = self._selected_test_result_id()
        if result_id is None or self.history_delete_busy:
            return
        model, it = self.test_detail_tree.get_selection().get_selected()
        label = " · ".join(str(model.get_value(it, index)) for index in (1, 2, 3))
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.OK_CANCEL, text="Delete this test result?"
        )
        dialog.format_secondary_text(
            f"{label}\n\nThis deletes this test for this model in all the campaigns of the history, together with the "
            "matching raw answers. A new campaign can create a new result. "
            "The deletion is final."
        )
        answer = dialog.run()
        dialog.destroy()
        if answer != Gtk.ResponseType.OK:
            return
        self.history_delete_busy = True  # one deletion at a time, and the window waits for its end
        self.delete_test_button.set_sensitive(False)
        self.delete_report_button.set_sensitive(False)
        self.status.set_text("Deleting the result and updating the raw file…")
        self.log(f"Deletion of an individual result requested · id={result_id} · {label}")

        def worker():
            error = None
            try:
                deleted = self.db.delete_test_result(result_id)
                if not deleted:
                    raise RuntimeError("No row was deleted.")
            except Exception as exc:
                deleted, error = 0, str(exc)
            GLib.idle_add(self._delete_test_done, deleted, error, label)

        threading.Thread(target=worker, daemon=True).start()

    def _delete_test_done(self, deleted, error, label=""):
        self.history_delete_busy = False
        self.delete_test_button.set_sensitive(self._selected_test_result_id() is not None)
        self.delete_report_button.set_sensitive(bool(self._selected_result()))
        if error:
            self.log(f"Deletion of an individual result failed · {label} · {error}")
            self.message("Deletion not possible", error, True)
        else:
            self.test_detail_tree.get_selection().unselect_all()
            self.delete_test_button.set_sensitive(False)
            self.status.set_text(f"{deleted} measurement(s) deleted, with their source lines.")
            self.log(f"Individual result deleted · {deleted} measurement(s) · {label}")
            self.test_detail_buffer.set_text("Result deleted. Select another row.")
            self.refresh_results()
            self._refresh_history_filters()
        return False

    def _refresh_history_chart(self, reload=True):
        """Computes the points again. reload=False keeps the measurements already read: a slider only filters them."""
        if not hasattr(self, "history_chart"):
            return
        family = self.chart_family.get_active_text() or ALL
        publisher = self.chart_publisher.get_active_text() or ALL
        category_label = self.chart_category.get_active_text() or ALL
        category = getattr(self, "chart_category_map", {}).get(category_label, category_label)
        x_key = self.chart_x_axis.get_active_id() or "quality"
        y_key = self.chart_y_axis.get_active_id() or "gen_tps"
        radar = self.chart_type.get_active_id() == "radar"
        for combo in (self.chart_x_axis, self.chart_y_axis):
            combo.set_sensitive(not radar)  # the radar has its own six axes
        # With a test type, the quality axis and the axis of the score this type belongs to carry the score of
        # this type: “Maths score”. The other scores stay global and keep their label.
        typed_scores = self.db.typed_scores(category, radar) if category != ALL else set()
        self.chart_metric_labels = {}
        for key, (label, unit) in CHART_AXES.items():
            if key in typed_scores:
                label = f"{category_label} score"
            elif category != ALL and (key == "speed" or key not in CHART_SCORES):
                label = f"{label} · {category_label}"
            self.chart_metric_labels[key] = f"{label} ({unit})"
        if reload or self._chart_rows is None:
            self._chart_rows = [(row, self._model_metadata(row["model_name"]))
                                for row in self.db.chart_results(category=category, radar=radar)]
        points = []
        for row, meta in self._chart_rows:
            if family != ALL and meta["family"] != family:
                continue
            if publisher != ALL and meta["publisher"] != publisher:
                continue
            if not self._in_chart_ranges(meta):
                continue
            point = {"model": row["model_name"], **meta, "date": str(row["run_date"]).replace("T", " "),
                     **{key: row[f"{key}_pct"] for key in CHART_SCORES},
                     "gen_tps": row["mean_gen_tps"], "prompt_tps": row["mean_prompt_tps"],
                     "ttft_ms": None if row["mean_ttft_s"] is None else 1000.0 * row["mean_ttft_s"],
                     "wall_s": row["mean_wall_s"]}
            point["x"], point["y"] = point[x_key], point[y_key]
            if any(point[key] is not None for key in (CHART_SCORES if radar else ())) or (
                    not radar and point["x"] is not None and point["y"] is not None):
                points.append(point)
        height = 220
        if radar:
            def best_first(model, final):
                return (final is None, -(final or 0.0), model.casefold())

            points.sort(key=lambda p: best_first(p["model"], p["final"]))
            # The identity of a model comes from the whole history: a filter changes neither its colour nor its shape.
            ranked = sorted((row for row, _meta in self._chart_rows),
                            key=lambda row: best_first(row["model_name"], row["final_pct"]))
            self.radar_styles = {
                row["model_name"]: (RADAR_PALETTE[index % len(RADAR_PALETTE)],
                                    family_marker_shape(index, len(RADAR_PALETTE)),
                                    RADAR_DASHES[index // len(RADAR_PALETTE) % len(RADAR_DASHES)])
                for index, row in enumerate(ranked)}
            # The legend always fits in two columns; a very long list makes the chart scroll.
            height = max(360, RADAR_LEGEND_TOP + RADAR_ROW * math.ceil(len(points) / 2) + RADAR_LEGEND_FOOT)
        else:
            points.sort(key=lambda p: (p["family"].casefold(), p["model"].casefold()))
        self.history_chart.set_size_request(1000, height)
        self.history_chart_points = points
        self.history_chart.queue_draw()

    def _radar_shown(self, points):
        """Models shown: those chosen in the legend, otherwise the best final scores."""
        return {point["model"] for rank, point in enumerate(points)
                if self.radar_choices.get(point["model"], rank < RADAR_DEFAULT_MODELS)}

    def _radar_target(self, x, y):
        """Legend area or line under the pointer: (point or action, inside the legend)."""
        for x0, y0, x1, y1, target in self.radar_legend:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return target, True
        nearest, best = None, 8.0
        for point, vertices in self.radar_lines:
            for start, end in zip(vertices, vertices[1:] + vertices[:1]):
                if start is None:
                    continue
                (ax, ay), (bx, by) = start, end or start
                length = (bx - ax) ** 2 + (by - ay) ** 2
                along = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length)) if length else 0.0
                distance = math.hypot(x - ax - along * (bx - ax), y - ay - along * (by - ay))
                if distance < best:
                    nearest, best = point, distance
        return nearest, False

    def _radar_pointer(self, x, y):
        """Brings forward the hovered model, on the radar or in the legend."""
        radar = self.chart_type.get_active_id() == "radar"
        target, in_legend = self._radar_target(x, y) if radar and x is not None else (None, False)
        hover = target["model"] if isinstance(target, dict) else None
        if hover != self.radar_hover:
            self.radar_hover = hover
            self.history_chart.queue_draw()
        window = self.history_chart.get_window()
        if window is not None:
            window.set_cursor(Gdk.Cursor.new_from_name(window.get_display(), "pointer") if in_legend else None)
        return False

    def _radar_click(self, _widget, event):
        if self.chart_type.get_active_id() != "radar" or event.button != 1 or event.type != Gdk.EventType.BUTTON_PRESS:
            return False
        target, in_legend = self._radar_target(event.x, event.y)
        if not in_legend:
            return False
        if isinstance(target, dict):
            shown = target["model"] in self._radar_shown(self.history_chart_points)
            self.radar_choices[target["model"]] = not shown
        else:
            self.radar_choices.update({point["model"]: target == "show" for point in self.history_chart_points})
        self.preferences["radar_choices"] = dict(self.radar_choices)
        self._persist_preferences()
        self.history_chart.queue_draw()
        return True

    def _chart_query_tooltip(self, _widget, x, y, _keyboard_mode, tooltip):
        if self.chart_type.get_active_id() == "radar":
            point, in_legend = self._radar_target(x, y)
            if not isinstance(point, dict):
                return False
            scores = "\n".join(
                f"{self.chart_metric_labels[key].removesuffix(' (%)')}: "
                + ("—" if point[key] is None else f"{format_decimal(point[key], 1)}%") for key in CHART_SCORES)
            action = "\nClick: show or hide this model" if in_legend else ""
            tooltip.set_text(f"{point['model']}\nFamily: {point['family']}\nPublisher: {point['publisher']}\n"
                             f"{scores}\nTest of {point['date']}{action}")
            return True
        for px, py, point in reversed(getattr(self, "chart_point_positions", [])):
            if (px - x) ** 2 + (py - y) ** 2 <= 17 ** 2:
                x_key = self.chart_x_axis.get_active_id() or "quality"
                y_key = self.chart_y_axis.get_active_id() or "gen_tps"
                tooltip.set_text(
                    f"{point['model']}\nFamily: {point['family']}\nPublisher: {point['publisher']}\n"
                    f"X · {self.chart_metric_labels[x_key]}: {format_decimal(point['x'], 1, grouping=True)}\n"
                    f"Y · {self.chart_metric_labels[y_key]}: {format_decimal(point['y'], 1, grouping=True)}\n"
                    f"Test of {point['date']}"
                )
                return True
        return False

    def _draw_chart_marker(self, cr, x, y, radius, shape, fill, outline=(0.94, 0.97, 1.0)):
        """Draw one distinct marker without leaving a path that could join points."""
        cr.new_path()
        cr.set_source_rgb(*fill)
        if shape == 0:  # circle
            cr.arc(x, y, radius, 0, 6.28318530718)
        elif shape == 1:  # triangle
            cr.move_to(x, y-radius)
            cr.line_to(x+radius, y+radius*0.82)
            cr.line_to(x-radius, y+radius*0.82)
            cr.close_path()
        elif shape == 2:  # square
            cr.rectangle(x-radius, y-radius, radius*2, radius*2)
        elif shape == 3:  # diamond
            cr.move_to(x, y-radius*1.25)
            cr.line_to(x+radius, y)
            cr.line_to(x, y+radius*1.25)
            cr.line_to(x-radius, y)
            cr.close_path()
        elif shape == 4:  # pentagon
            for i in range(5):
                angle = -1.57079632679 + i*1.25663706144
                px, py = x+radius*1.15*math.cos(angle), y+radius*1.15*math.sin(angle)
                (cr.move_to if i == 0 else cr.line_to)(px, py)
            cr.close_path()
        elif shape == 5:  # hexagon
            for i in range(6):
                angle = i*1.0471975512
                px, py = x+radius*1.1*math.cos(angle), y+radius*1.1*math.sin(angle)
                (cr.move_to if i == 0 else cr.line_to)(px, py)
            cr.close_path()
        elif shape == 6:  # cross
            arm = radius*0.42
            cr.move_to(x-radius, y-arm); cr.line_to(x-arm, y-arm)
            cr.line_to(x-arm, y-radius); cr.line_to(x+arm, y-radius)
            cr.line_to(x+arm, y-arm); cr.line_to(x+radius, y-arm)
            cr.line_to(x+radius, y+arm); cr.line_to(x+arm, y+arm)
            cr.line_to(x+arm, y+radius); cr.line_to(x-arm, y+radius)
            cr.line_to(x-arm, y+arm); cr.line_to(x-radius, y+arm)
            cr.close_path()
        else:  # plus
            arm = radius*0.38
            cr.move_to(x-arm, y-radius); cr.line_to(x+arm, y-radius)
            cr.line_to(x+arm, y-arm); cr.line_to(x+radius, y-arm)
            cr.line_to(x+radius, y+arm); cr.line_to(x+arm, y+arm)
            cr.line_to(x+arm, y+radius); cr.line_to(x-arm, y+radius)
            cr.line_to(x-arm, y+arm); cr.line_to(x-radius, y+arm)
            cr.line_to(x-radius, y-arm); cr.line_to(x-arm, y-arm)
            cr.close_path()
        cr.fill_preserve()
        cr.set_source_rgb(*outline)
        cr.set_line_width(1.25)
        cr.stroke()
        cr.new_path()

    def _draw_history_chart(self, _area, cr):
        width = max(760, self.history_chart.get_allocated_width())
        height = max(360, self.history_chart.get_allocated_height())
        left, top, bottom, right_margin = 118.0, 36.0, 90.0, 235.0
        right = max(left + 300.0, width - right_margin)
        plot_h = max(150.0, height - top - bottom)
        plot_w = max(220.0, right - left)
        cr.set_source_rgb(0.09, 0.13, 0.17)
        cr.paint()
        cr.select_font_face("Sans", 0, 0)
        cr.set_font_size(13)
        points = getattr(self, "history_chart_points", [])
        self.chart_point_positions = []
        self.radar_lines, self.radar_legend = [], []
        if not points:
            cr.set_source_rgb(0.78, 0.84, 0.89)
            cr.move_to(left + 20, top + 42)
            cr.show_text("No data for these dimensions and filters.")
            return False
        if self.chart_type.get_active_id() == "radar":
            self._draw_radar(cr, width, height, points)
            return False
        x_key = self.chart_x_axis.get_active_id() or "quality"
        y_key = self.chart_y_axis.get_active_id() or "gen_tps"
        x_label = self.chart_metric_labels[x_key]
        y_label = self.chart_metric_labels[y_key]
        x_max, y_max = (
            100.0 if key in CHART_SCORES else float(int(max(p[axis] for p in points) * 1.12 / 5 + 1) * 5)
            for axis, key in (("x", x_key), ("y", y_key))
        )

        # Larger tick labels improve readability without changing the data scale.
        cr.set_font_size(15)
        # Only subtle horizontal guides. No interior vertical line can be
        # mistaken for the Y axis; the actual Y axis is always on the far left.
        for i in range(6):
            y = top + plot_h * i / 5
            cr.new_path()
            cr.set_source_rgb(0.27, 0.35, 0.41)
            cr.set_line_width(0.8)
            cr.move_to(left, y)
            cr.line_to(right, y)
            cr.stroke()
            value = y_max * (1 - i / 5)
            cr.set_source_rgb(0.86, 0.90, 0.94)
            tick_label = format_decimal(value, 0 if y_max >= 10 else 1, grouping=True)
            tick_ext = cr.text_extents(tick_label)
            cr.move_to(left - 16 - tick_ext.width, y + 5)
            cr.show_text(tick_label)

        for i in range(6):
            x = left + plot_w * i / 5
            value = x_max * i / 5
            cr.set_source_rgb(0.86, 0.90, 0.94)
            tick_label = format_decimal(value, 0 if x_max >= 10 else 1, grouping=True)
            tick_ext = cr.text_extents(tick_label)
            cr.move_to(x - tick_ext.width / 2, top + plot_h + 27)
            cr.show_text(tick_label)

        # Draw only the two true axes, with a visibly anchored vertical Y axis.
        cr.new_path()
        cr.set_source_rgb(0.95, 0.97, 0.99)
        cr.set_line_width(2.0)
        cr.move_to(left, top)
        cr.line_to(left, top + plot_h)
        cr.line_to(right, top + plot_h)
        cr.stroke()
        cr.new_path()

        cr.set_source_rgb(0.95, 0.97, 0.99)
        cr.set_font_size(16)
        ext = cr.text_extents(x_label[:52])
        cr.move_to(left + max(0, (plot_w - ext.width) / 2), height - 14)
        cr.show_text(x_label[:52])
        cr.save()
        cr.set_font_size(16)
        y_ext = cr.text_extents(y_label[:48])
        cr.translate(24, top + plot_h / 2)
        cr.rotate(-1.57079632679)
        cr.move_to(-y_ext.width / 2, y_ext.height / 2)
        cr.show_text(y_label[:48])
        cr.restore()

        palette = [
            (0.25, 0.79, 0.73), (0.38, 0.65, 0.98), (0.98, 0.66, 0.25),
            (0.77, 0.54, 0.94), (0.56, 0.80, 0.38), (0.96, 0.43, 0.45),
            (0.27, 0.77, 0.93), (0.95, 0.82, 0.30)
        ]
        families = sorted({p["family"] for p in points}, key=str.casefold)
        family_colors = {family: palette[i % len(palette)] for i, family in enumerate(families)}
        self.chart_family_colors = family_colors
        # A family has exactly one visual identity: its color AND its shape.
        # Every model in that family uses the same marker as its legend entry.
        # Beyond 8 families, the shape shifts by one at each round of the palette: every (colour, shape)
        # pair stays unique up to 64 families.
        family_shapes = {family: family_marker_shape(index, len(palette))
                         for index, family in enumerate(families)}
        self.chart_family_shapes = family_shapes

        for point in points:
            x = left + plot_w * point["x"] / x_max
            y = top + plot_h * (1.0 - point["y"] / y_max)
            fill = family_colors[point["family"]]
            shape = family_shapes[point["family"]]
            self._draw_chart_marker(cr, x, y, 7.5, shape, fill)
            self.chart_point_positions.append((x, y, point))

        legend_y = top + 14
        cr.set_font_size(14)
        for family in families:
            fill = family_colors[family]
            shape = family_shapes[family]
            self._draw_chart_marker(cr, right + 18, legend_y - 4, 6.0, shape, fill)
            cr.set_source_rgb(0.90, 0.93, 0.96)
            cr.move_to(right + 36, legend_y)
            cr.show_text(family[:22])
            legend_y += 24
        cr.set_source_rgb(0.76, 0.83, 0.89)
        cr.move_to(right + 12, min(height - 42, legend_y + 14))
        cr.show_text(f"{len(points)} model{'s' if len(points) > 1 else ''}")
        return False

    def _draw_radar(self, cr, width, height, points):
        """One closed line per model on six axes from 0 to 100, and the legend where the models are chosen."""
        surface = (0.09, 0.13, 0.17)
        shown = self._radar_shown(points)
        labels = [self.chart_metric_labels[key].removesuffix(" (%)").split(" · ") for key in CHART_SCORES]

        # The radar and its legend make one centred block: the legend stays close to the lines.
        half = math.cos(math.pi / 6)  # half-width of a hexagon of radius 1
        smallest = 60.0               # smallest radius; names too long for the room left are cut
        cr.set_font_size(16)
        side = 18 + max(cr.text_extents(line).width for lines in labels for line in lines)
        rows_fit = max(1, int((height - RADAR_LEGEND_TOP - RADAR_LEGEND_FOOT) // RADAR_ROW))
        columns = 1 if len(points) <= rows_fit else 2
        rows = math.ceil(len(points) / columns)
        cr.set_font_size(14)
        room = min(320.0, (width - 60 - 2 * (smallest * half + side)) / columns - 58)

        def fitted(name):
            if cr.text_extents(name).width <= room:
                return name
            while len(name) > 1 and cr.text_extents(name + "…").width > room:
                name = name[:-1]
            return name + "…"

        names = [fitted(point["model"]) for point in points]
        column = 58 + max(cr.text_extents(name).width for name in names)
        legend_w = max(230.0, column * columns)
        radius = max(smallest, min(height / 2 - 44, (width - legend_w - 60 - 2 * side) / 2 / half))
        block = 2 * (radius * half + side) + 30 + legend_w
        cx, cy = max(15.0, (width - block) / 2) + side + radius * half, height / 2
        legend_x = cx + radius * half + side + 30

        def vertex(index, value):
            angle = -math.pi / 2 + index * math.pi / 3
            return cx + radius * value / 100 * math.cos(angle), cy + radius * value / 100 * math.sin(angle)

        def trace(vertices):
            """Joins neighbouring scores; a missing score interrupts the line."""
            cr.new_path()
            for start, end in zip(vertices, vertices[1:] + vertices[:1]):
                if start is not None and end is not None:
                    cr.move_to(*start)
                    cr.line_to(*end)
            cr.stroke()

        cr.set_line_width(0.8)
        cr.set_source_rgb(0.27, 0.35, 0.41)
        for value in (20, 40, 60, 80):
            trace([vertex(index, value) for index in range(6)])
        for index in range(6):
            cr.move_to(cx, cy)
            cr.line_to(*vertex(index, 100))
        cr.stroke()
        cr.set_line_width(1.4)
        cr.set_source_rgb(0.45, 0.54, 0.61)
        trace([vertex(index, 100) for index in range(6)])

        cr.set_font_size(16)
        cr.set_source_rgb(0.95, 0.97, 0.99)
        for index, lines in enumerate(labels):
            x, y = vertex(index, 100)
            across, down = round((x - cx) / radius, 2), round((y - cy) / radius, 2)
            first = y - 14 - 19 * (len(lines) - 1) if down < -0.9 else y + 26 if down > 0.9 else y + 5 - 9.5 * (len(lines) - 1)
            for number, line in enumerate(lines):
                text_w = cr.text_extents(line).width
                start = x + 14 if across > 0.1 else x - 14 - text_w if across < -0.1 else x - text_w / 2
                cr.move_to(start, first + 19 * number)
                cr.show_text(line)

        # The hovered line comes to the front, the others fade; otherwise the best model is in front.
        hover = self.radar_hover if self.radar_hover in shown else None
        for point in sorted((p for p in reversed(points) if p["model"] in shown), key=lambda p: p["model"] == hover):
            color, shape, dash = self.radar_styles[point["model"]]
            vertices = [None if point[key] is None else vertex(index, max(0.0, min(100.0, point[key])))
                        for index, key in enumerate(CHART_SCORES)]
            cr.push_group()
            cr.set_source_rgb(*color)
            cr.set_line_width(3.2 if point["model"] == hover else 2.0)
            cr.set_dash(dash)
            trace(vertices)
            cr.set_dash(())
            for place in vertices:
                if place is not None:
                    self._draw_chart_marker(cr, *place, 5.0, shape, color, surface)
                    self.chart_point_positions.append((*place, point))
            cr.pop_group_to_source()
            cr.paint_with_alpha(1.0 if hover in (None, point["model"]) else RADAR_FADED)
            self.radar_lines.append((point, vertices))

        # Scale over the lines, on the vertical axis.
        cr.set_font_size(15)
        for value in (20, 40, 60, 80, 100):
            x, y = vertex(0, value)
            text_w = cr.text_extents(str(value)).width
            cr.set_source_rgba(*surface, 0.8)
            cr.rectangle(x + 8, y - 8, text_w + 6, 17)
            cr.fill()
            cr.set_source_rgb(0.86, 0.90, 0.94)
            cr.move_to(x + 11, y + 6)
            cr.show_text(str(value))

        # Legend: a click on a model shows or hides it. While hovering, as on the radar, only the hovered
        # model stays sharp; the other names fade.
        cr.set_font_size(14)
        legend_y = max(RADAR_LEGEND_TOP, cy - (rows * RADAR_ROW + RADAR_LEGEND_FOOT) / 2)
        for number, (point, name) in enumerate(zip(points, names)):
            x, y = legend_x + column * (number // rows), legend_y + RADAR_ROW * (number % rows)
            visible = point["model"] in shown
            color, shape, dash = self.radar_styles[point["model"]]
            cr.push_group()
            cr.push_group()
            cr.new_path()
            cr.set_source_rgb(*color)
            cr.set_line_width(2.0)
            cr.set_dash(dash)
            cr.move_to(x, y + 12)
            cr.line_to(x + 34, y + 12)
            cr.stroke()
            cr.set_dash(())
            self._draw_chart_marker(cr, x + 17, y + 12, 5.0, shape, color, surface)
            cr.pop_group_to_source()
            cr.paint_with_alpha(1.0 if visible else 0.3)
            cr.set_source_rgb(*((0.95, 0.97, 0.99) if point["model"] == hover else (0.90, 0.93, 0.96) if visible
                                else (0.52, 0.61, 0.68)))
            cr.move_to(x + 44, y + 17)
            cr.show_text(name)
            cr.pop_group_to_source()
            cr.paint_with_alpha(1.0 if hover in (None, point["model"]) else RADAR_FADED)
            self.radar_legend.append((x - 4, y, x + column - 10, y + RADAR_ROW, point))
        y = legend_y + rows * RADAR_ROW + 24
        cr.set_source_rgb(0.76, 0.83, 0.89)
        cr.move_to(legend_x, y)
        cr.show_text(f"{len(shown)} shown out of {len(points)}")
        x = legend_x
        for action, text, possible in (("show", "Show all", len(shown) < len(points)),
                                       ("hide", "Hide all", bool(shown))):
            text_w = cr.text_extents(text).width
            cr.set_source_rgb(*((0.48, 0.82, 0.78) if possible else (0.36, 0.45, 0.52)))
            cr.move_to(x, y + 26)
            cr.show_text(text)
            if possible:
                self.radar_legend.append((x - 4, y + 10, x + text_w + 4, y + 34, action))
            x += text_w + 24

    def _results_visible(self, model, it, _data=None):
        name = str(model.get_value(it, 0))
        family = str(model.get_value(it, 1))
        publisher = str(model.get_value(it, 2))
        query = self.results_search.get_text().strip().casefold() if hasattr(self, "results_search") else ""
        if query and query not in " ".join((name, family, publisher)).casefold():
            return False
        selected_family = self.summary_family.get_active_text() or ALL
        selected_publisher = self.summary_publisher.get_active_text() or ALL
        if selected_family != ALL and family != selected_family:
            return False
        if selected_publisher != ALL and publisher != selected_publisher:
            return False
        allowed = getattr(self, "summary_category_models", None)
        return allowed is None or name in allowed

    def _filter_results_changed(self, *_args):
        self.results_filter.refilter()

    def _refresh_tested_models(self):
        try:
            refreshed = self.db.tested_engines(), self.db.tested_scores()
        except Exception:
            return False
        if refreshed == (self.tested_models, self.tested_scores):
            return False
        self.tested_models, self.tested_scores = refreshed
        if hasattr(self, "catalog_store"):
            self._populate_catalog()
        self._update_run_tested_column()
        return True

    def _update_run_tested_column(self):
        """Refreshes Tested, Test engine and Score in Run, in place: ticked boxes and selected row are kept."""
        if not hasattr(self, "run_store"):
            return
        for row in self.run_store:
            for column, value in zip((9, 10, 11), self._tested_cells(str(row[2]))):
                if row[column] != value:
                    row[column] = value
        self._update_run_actions()

    def _tested_cells(self, name):
        """Tested, Test engine and Score columns of a model; Score is empty when it was never tested."""
        if name not in self.tested_models:
            return "No", "—", ""
        return "Yes", engine_version_display(self.tested_models[name]), score_text(self.tested_scores.get(name))

    def refresh_results(self):
        self._refresh_tested_models()
        if not hasattr(self, "results_store"):
            return
        # A finished model is added while the History is being read: the chosen row and its report stay.
        rows = self.db.results(latest_only=True)
        kept = self._selected_result()
        self._refreshing_results = True
        try:
            self._fill_results(rows)
        finally:
            self._refreshing_results = False
        if kept:
            self._restore_result_selection(kept)

    def _fill_results(self, rows):
        self.results_tree.get_selection().unselect_all()
        self.results_store.clear()
        self.open_report_button.set_sensitive(False)
        self.delete_report_button.set_sensitive(False)
        for item in rows:
            model_name = item.get("model_name", "")
            meta = self._model_metadata(model_name)
            date = item.get("run_date", "").replace("T", " ")
            speed = item.get("gen_tps")
            final, code, quality, reasoning, following, rapidity = (
                (score_text(item.get(key)), float(item[key]) if item.get(key) is not None else -1.0)
                for key in ("final_pct", "code_pct", "quality_pct", "reasoning_pct", "following_pct", "speed_pct")
            )
            self.results_store.append([
                model_name, meta["family"], meta["publisher"], date, item.get("llb_version", ""),
                final[0], final[1], quality[0],
                float(speed) if speed is not None else -1.0,
                "—" if speed is None else format_decimal(float(speed), 1),
                item.get("run_report_path") or item.get("report_path") or "",
                item.get("run_id", ""), item.get("source", ""),
                quality[1],
                engine_version_display(item.get("engine_version", "unversioned")),
                code[0], code[1],
                meta["parameters"], meta["disk"], meta["ram"], rapidity[0], rapidity[1],
                reasoning[0], reasoning[1], following[0], following[1]
            ])
        self.results_filter.refilter()
        if self.history_initialized:
            self._refresh_history_filters()

    def _restore_result_selection(self, kept):
        for row in self.results_sort:
            if (row[0], row[11]) == (kept[0], kept[11]):
                self._refreshing_results = row[10] == kept[10]  # same report: nothing to read again
                self.results_tree.get_selection().select_iter(row.iter)
                self._refreshing_results = False
                self.open_report_button.set_sensitive(bool(row[10] and Path(row[10]).exists()))
                self.delete_report_button.set_sensitive(not self.history_delete_busy)
                return
        self._result_selection_changed()

    def _selected_result(self):
        model, it = self.results_tree.get_selection().get_selected()
        if it is None:
            return None
        filter_it = self.results_sort.convert_iter_to_child_iter(it)
        child = self.results_filter.convert_iter_to_child_iter(filter_it)
        return [self.results_store.get_value(child, i) for i in range(self.results_store.get_n_columns())]

    def _result_selection_changed(self, *_args):
        if self._refreshing_results:
            return
        row = self._selected_result()
        if not row:
            self.selected_run_report = ""
            self.open_report_button.set_sensitive(False)
            self.delete_report_button.set_sensitive(False)
            self.report_buffer.set_text("Select a row to read the detailed report of its campaign.")
            return
        path = row[10]
        self.selected_run_report = path
        self.open_report_button.set_sensitive(bool(path and Path(path).exists()))
        self.delete_report_button.set_sensitive(bool(row[11]) and not self.history_delete_busy)
        if path and Path(path).exists():
            try:
                report = Path(path).read_text(encoding="utf-8", errors="replace")
                detail = (
                    f"Selected result: {row[0]} · {row[3]} · Score {row[5]} · "
                    + "".join(f"{SCORE_LABELS[key]} {row[self.RESULT_SCORE_COLUMNS[key][0]]} · " for key in SCORE_KEYS)
                    + f"{row[9]} tok/s · Family {row[1]} · Publisher {row[2]} · Tool {row[4]}\n"
                    f"{'─' * 92}\n\n{report}"
                )
            except OSError as exc:
                detail = f"The report cannot be read: {exc}"
        else:
            detail = "No detailed report for this entry of the history."
        self.report_buffer.set_text(detail)
        self.status.set_text(f"Selected report: {row[0]}")

    def delete_selected_run_report(self, *_args):
        if self.history_delete_busy:
            return
        row = self._selected_result()
        if not row or not row[11]:
            return
        run_id = str(row[11])
        run_date = str(row[3])
        report_path = str(row[10] or "")
        try:
            details = self.db.run_details(run_id)
        except Exception as exc:
            self.message("Deletion not possible", f"The campaign cannot be read: {exc}", True)
            self.log(f"Deletion of a report refused · the database cannot be read for {run_id}: {exc}")
            return
        if not details:
            self.message("Campaign not found", "This campaign is no longer in the database. Refresh the overview.", True)
            self.log(f"Deletion of a report ignored · campaign already absent from the database: {run_id}")
            self.refresh_results()
            return
        try:
            model_names = json.loads(details.get("models_json") or "[]")
        except (TypeError, ValueError):
            model_names = [row[0]]
        model_name = str(row[0])
        try:
            previous = self.db.previous_result(model_name, run_id)
        except Exception:
            previous = None
        others = [name for name in model_names if name != model_name]
        replacement = (
            f"The Overview shows the last result of each model: the one of the campaign of "
            f"{str(previous['run_date']).replace('T', ' ')[:16]} will take the place of this row.\n\n"
            if previous else ""
        )
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True, message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.NONE, text=f"Delete the result of {model_name}?"
        )
        dialog.format_secondary_text(
            f"Campaign: {run_id}\nDate: {run_date}\n"
            f"Other models of the campaign: {', '.join(others) if others else 'none'}\n\n"
            f"“Delete this result” only removes {model_name} from this campaign (overview and detailed tests)"
            + ("; the campaign, which has no other model, is deleted with it. " if not others else ". ")
            + (f"“Delete the whole campaign” also removes its {len(others)} other model(s). " if others else "")
            + "\n\n" + replacement
            + "The files on the disk (raw.jsonl, Markdown report, logs and description.md) are kept. "
            "This cannot be undone from the application."
        )
        dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        if others:
            dialog.add_button(f"Delete the whole campaign ({len(model_names)} models)", Gtk.ResponseType.APPLY)
        dialog.add_button("Delete this result", Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.CANCEL)
        answer = dialog.run()
        dialog.destroy()
        if answer not in (Gtk.ResponseType.OK, Gtk.ResponseType.APPLY):
            self.log(f"Deletion of a result cancelled · {model_name} · {run_id}")
            return
        whole_campaign = answer == Gtk.ResponseType.APPLY

        self.history_delete_busy = True
        self.delete_report_button.set_sensitive(False)
        self.delete_test_button.set_sensitive(False)
        self.open_report_button.set_sensitive(False)
        if whole_campaign:
            self.status.set_text("Deleting the campaign from the database…")
            self.log(f"Deletion of the campaign requested from the Overview · {run_id} · files kept on the disk.")
        else:
            self.status.set_text(f"Deleting the result of {model_name} from the database…")
            self.log(f"Deletion of the result requested from the Overview · {model_name} · {run_id} · files kept on the disk.")

        def worker():
            deleted = 0
            error = None
            try:
                if whole_campaign:
                    deleted = self.db.delete_run(run_id)
                    if deleted != 1:
                        raise RuntimeError("The campaign was not deleted (it may already be gone).")
                    label = f"campaign {run_id} ({len(model_names)} models)"
                else:
                    outcome = self.db.delete_result(run_id, model_name)
                    deleted = outcome["results"]
                    if deleted != 1:
                        raise RuntimeError("The result was not deleted (it may already be gone).")
                    label = f"result {model_name} · {run_id}" + (
                        "; empty campaign deleted" if outcome["run_deleted"] else "")
            except Exception as exc:
                error = str(exc)
                label = run_id
            GLib.idle_add(self._delete_run_report_done, label, deleted, error)

        threading.Thread(target=worker, daemon=True).start()

    def _delete_run_report_done(self, label, deleted, error):
        self.history_delete_busy = False
        self.delete_test_button.set_sensitive(self._selected_test_result_id() is not None)
        if error:
            self.log(f"Deletion from the database failed · {label} · {error}")
            self.message("Deletion not possible", error, True)
            self.status.set_text("Nothing was deleted.")
        else:
            selection = self.results_tree.get_selection()
            selection.unselect_all()
            self.delete_report_button.set_sensitive(False)
            self.open_report_button.set_sensitive(False)
            self.log(f"Deleted from the database · {label}; files kept on the disk.")
            self.status.set_text(f"Deleted from the database: {label} · files kept on the disk.")
            self.report_buffer.set_text(f"Deleted from the results: {label}. The files of the campaign folder are kept on the disk.")
        self.refresh_results()
        return False

    def _open_selected_report(self, *_args):
        row = self._selected_result()
        path = row[10] if row else self.selected_run_report
        if path and Path(path).exists():
            Gtk.show_uri_on_window(self, Path(path).resolve().as_uri(), Gdk.CURRENT_TIME)
        return False

    # ---------------------------- Information ---------------------------
    def _build_information(self):
        page = self._page()
        page.pack_start(self._title("Protocol and structure of the tests"), False, False, 0)
        page.pack_start(self._info(
            "The benchmark is made of measurement phases, a list of tests and a statistical analysis. "
            "The contents list gives direct access to each part."
        ), False, False, 0)
        try:
            description = (ROOT / "description.md").read_text(encoding="utf-8")
        except OSError:
            description = "The file description.md will be written again the next time the engine runs."
        description = re.sub(r"^# .*?(?:\n+|$)", "", description, count=1)
        toc_expander = Gtk.Expander(label="Contents")
        toc_expander.set_expanded(True)
        toc_flow = Gtk.FlowBox()
        toc_flow.set_selection_mode(Gtk.SelectionMode.NONE)
        toc_flow.set_max_children_per_line(5)
        toc_flow.set_row_spacing(4)
        toc_flow.set_column_spacing(5)
        toc_flow.set_homogeneous(False)
        section_titles = []
        for match in re.finditer(r"^(#{2,3})\s+(.+)$", description, re.M):
            level, heading = len(match.group(1)), match.group(2).strip()
            # Include main sections and numbered protocol phases, not each task ID.
            if level == 2 or re.match(r"^\d+\.", heading):
                if heading not in section_titles:
                    section_titles.append(heading)
        self.documentation_toc = section_titles
        self.documentation_toc_buttons = []
        for heading in section_titles:
            link = Gtk.Button(label=heading)
            self.documentation_toc_buttons.append(link)
            link.set_relief(Gtk.ReliefStyle.NONE)
            link.get_style_context().add_class("documentation-link")
            link.connect("clicked", self._scroll_document_to_heading, heading)
            toc_flow.add(link)
        toc_expander.add(toc_flow)
        page.pack_start(toc_expander, False, False, 0)
        self.description_view = self._text_view()
        self.description_view.get_style_context().add_class("documentation-view")
        self.description_buffer = self.description_view.get_buffer()
        self._set_markdown_text(self.description_view, self.description_buffer, description)
        page.pack_start(self._scroller(self.description_view, 500, expand=True), True, True, 0)
        return page

    def _scroll_document_to_heading(self, _button, heading):
        cursor = self.description_buffer.get_start_iter()
        while True:
            found = cursor.forward_search(heading, Gtk.TextSearchFlags.TEXT_ONLY, None)
            if not found:
                break
            line_start = found[0].copy()
            line_start.set_line_offset(0)
            line_end = line_start.copy()
            line_end.forward_to_line_end()
            line_text = self.description_buffer.get_text(line_start, line_end, True).strip()
            if line_text == heading:
                self.description_view.scroll_to_iter(found[0], 0.08, False, 0.0, 0.0)
                break
            cursor = found[1]
        return False

    def _build_version(self):
        page = self._page()
        page.pack_start(self._title("Version, updates and self-check"), False, False, 0)
        page.pack_start(self._info(
            f"Version of the tool: {APP_VERSION}  ·  Version of the test engine: {ENGINE_VERSION}. "
            "An update of the window does not make the benchmark results obsolete; only a change of the test engine does."
        ), False, False, 0)
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.update_button = Gtk.Button(label="Install the latest version")
        self.update_button.get_style_context().add_class("suggested-action")
        self.update_button.connect("clicked", self.update_from_github)
        actions.pack_start(self.update_button, False, False, 0)
        self.self_check_button = Gtk.Button(label="Check the application")
        self.self_check_button.set_tooltip_text(
            "Checks the installation, the start of the window, the filters, the database, resuming, the reports and the "
            "checkers of the tests. It does not test the Ollama models and creates no benchmark campaign."
        )
        self.self_check_button.connect("clicked", self.start_self_check)
        actions.pack_start(self.self_check_button, False, False, 0)
        page.pack_start(actions, False, False, 0)
        page.pack_start(self._info(
            "The self-check tells whether the application works after a change or an update. It does not measure "
            "the models. “Install the latest version” installs the version published on GitHub if it is newer, then says "
            "whether a restart is needed."
        ), False, False, 0)
        try:
            changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        except OSError:
            changelog = "CHANGELOG.md is missing."
        changelog = re.sub(r"^# .*?(?:\n+|$)", "", changelog, count=1)
        self.version_view = self._text_view()
        self.version_view.get_style_context().add_class("documentation-view")
        self.version_buffer = self.version_view.get_buffer()
        self._set_markdown_text(self.version_view, self.version_buffer, changelog)
        page.pack_start(self._scroller(self.version_view, 520, expand=True), True, True, 0)
        return page

    def update_from_github(self, *_args):
        """Fetch and fast-forward the installed Git checkout after a clean-tree check."""
        if self.busy or self.operation_busy:
            return
        self._set_busy(True, "Checking for updates on GitHub…")
        self.update_button.set_sensitive(False)
        self.status.set_text("Looking for a new version published on GitHub…")
        threading.Thread(target=self._update_worker, daemon=True).start()

    def _update_worker(self):
        try:
            outcome = update_from_github(ROOT, APP_VERSION, RUNNING_PROGRAM)
        except Exception as exc:
            outcome = UpdateOutcome("The check for an update failed", str(exc), failed=True)
        GLib.idle_add(self._update_done, outcome)

    def _update_done(self, outcome):
        self._set_busy(False)
        self.update_button.set_sensitive(True)
        self.log(f"{outcome.title} · " + " ".join(outcome.body.split()))
        if self._closing():
            self._close_when_idle()
            return False
        self.message(outcome.title, outcome.body, outcome.failed)
        return False

    # ------------------------------- Shared ------------------------------
    def refresh_all(self, remote_catalog=False, notify=True, background=False):
        if self.busy or self.operation_busy:
            return
        self._refresh_notify = bool(notify)
        self._refresh_background = bool(background and remote_catalog)
        label = "the official Ollama library and the installed models" if remote_catalog else "the models installed in Ollama"
        self.log(f"Refreshing {label}.")
        if self._refresh_background:
            # The daily startup catalogue scan is asynchronous and must not lock Run.
            self.status.set_text("Reading the Ollama library in the background…")
        else:
            self._set_busy(True, f"Refreshing {label}…")
        self._sync_busy_actions()
        threading.Thread(target=self._refresh_worker, args=(remote_catalog,), daemon=True).start()

    def _refresh_worker(self, remote_catalog):
        message = ""
        found = None
        install_error = None
        # Synchronize the local daemon first, independently of external catalogue availability.
        try:
            found = installed_models()
            GLib.idle_add(self._show_installed, found)  # at once: reading the library can take minutes
            self._learn_model_reasoning(found)
        except Exception as exc:
            install_error = str(exc)
        if remote_catalog:
            try:
                payload = read_catalog()
                discovered, stats = discover_catalog(payload.get("models", []))
                merged, counts = merge_catalog(payload, discovered, stats)
                write_catalog(USER_CATALOG_FILE, merged)
                message = (
                    f"Official Ollama library read: {stats['families_seen']} families, "
                    f"{stats['families_scanned']} tag pages read, {stats['tag_pages_failed']} failures. "
                    f"{counts['added']} new tags added, {counts['updated']} entries updated; "
                    f"{counts['total']} tags in the catalogue. "
                )
                removed = merged.get("discovery", {}).get("removed_mlx", 0)
                if removed:
                    message += (f"{removed} MLX variant(s) removed: they only run on a Mac with an "
                                "Apple chip. ")
                if stats.get("no_chat"):
                    message += (f"{len(stats['no_chat'])} families left out: they only make decisions and do not "
                                "write text. ")
            except Exception as exc:
                message = f"The Ollama library cannot be read ({exc}); the previous local catalogue is kept. "
        GLib.idle_add(self._refresh_done, found, message, install_error)

    def _show_installed(self, found):
        """Shows the installed models before the end of the refresh."""
        self.installed = found
        self._populate_catalog()
        self._populate_run_models()
        self._update_run_actions()
        return False

    def _refresh_done(self, found, message, error):
        # None means the Ollama query failed: preserve the last known installation state.
        background = self._refresh_background
        self._refresh_background = False
        if not background and not self.queue_active:  # during a test, the busy state belongs to the queue
            self._set_busy(False)
        if found is not None:
            self.installed = found
        catalog_error = None
        try:
            catalog_payload = read_catalog()
            self.catalog = catalog_payload["models"]
            self.catalog_refresh_due = catalog_refresh_due(catalog_payload)
        except Exception as exc:
            catalog_error = str(exc)
        self._populate_catalog()
        self._populate_run_models()
        self._update_model_information()
        notify = self._refresh_notify and not self._closing()
        self._refresh_notify = False
        can_update_status = not self.busy and not self.operation_busy
        if error:
            summary = f"Ollama cannot be queried: {error}. The previous state of the installed models is kept."
            if can_update_status:
                self.status.set_text("Ollama not available · previous state kept")
            self.log("Refresh failed: " + summary)
            if notify:
                self.message("Refresh not possible", summary, True)
        else:
            count = len(self.installed)
            summary = (
                f"Ollama answered correctly. {format_integer(count)} installed model(s) found.\n\n"
                "The list of installed models and the tables of Run and LLM have been refreshed. "
                "The boxes already ticked are kept for the models still installed."
            )
            if message:
                summary += "\n\n" + message.strip()
                self.log(message.strip())
            if catalog_error:
                summary += "\n\nThe local catalogue could not be read again: " + catalog_error
            if can_update_status:
                self.status.set_text(f"Refresh finished · {count} installed models.")
            self.log(f"Refresh finished · {format_integer(count)} installed models found.")
            if notify:
                self.message("Refresh finished", summary)
        self._update_run_actions()
        self._sync_busy_actions()
        if self._closing():
            self._close_when_idle()  # closing requested during the refresh
        return False

    def _writes_text(self, name):
        """False for a model that Ollama refuses to talk with (decisions, embeddings): it cannot be tested."""
        capabilities = self.installed.get(name, {}).get("capabilities")
        if capabilities:
            return "completion" in capabilities
        return not any(item.get("no_chat") for item in self.catalog if item["name"] == name)

    def _populate_run_models(self):
        if not hasattr(self, "run_store"):
            return
        previous = {row[2] for row in self.run_store if row[0]}
        self.run_store.clear()
        for name in sorted(self.installed, key=str.casefold):
            model = next((m for m in self.catalog if m["name"] == name), None)
            metadata = model or {}
            self.run_store.append([
                name in previous,
                str(metadata.get("family") or "Other"),
                name,
                format_parameters(metadata.get("parameters") or "—"),
                format_gb(metadata.get("disk_gb", 0)) if metadata.get("disk_gb") is not None else "—",
                format_gb(metadata.get("ram_gb", 0)) if metadata.get("ram_gb") is not None else "—",
                str(metadata.get("publisher") or "—"),
                self._format_release(metadata.get("release") or "—"),
                format_context(metadata.get("context") or "—"),
                *self._tested_cells(name)
            ])
        self._refresh_queue()

    def _sync_busy_actions(self):
        self._layout_footer()
        available = not self.busy and not self.operation_busy
        for name in ("update_button", "self_check_button"):
            button = getattr(self, name, None)
            if button is not None:
                button.set_sensitive(available)
        self._update_run_actions()
        self._update_catalog_actions()
        if hasattr(self, "delete_report_button"):
            selected = self._selected_result() if hasattr(self, "results_tree") else None
            self.delete_report_button.set_sensitive(bool(selected and selected[11]) and not self.history_delete_busy)
        refresh_available = available and not self._refresh_background
        for name in ("refresh_models_button", "refresh_catalog_button"):
            button = getattr(self, name, None)
            if button is not None:
                button.set_sensitive(refresh_available)

    def _set_busy(self, value, message=""):
        self.busy = value
        if value:
            self._busy_started_at = time.monotonic()
            self._progress_current = None
            self._progress_total = None
            self._progress_eta_seconds = None
            self._progress_global = None
            self._progress_event_at = None
            self._quiet_wait = ""
            self.progress.set_fraction(0)
            self.progress.pulse()
            self.progress_text.set_text("Running · elapsed 0s")
            if not self._pulse_source:
                self._pulse_source = GLib.timeout_add(1000, self._pulse_progress)
        else:
            if self._pulse_source:
                GLib.source_remove(self._pulse_source)
                self._pulse_source = 0
            self.progress.set_fraction(0)
            self.progress_text.set_text("")
            self._busy_started_at = None
            self._progress_current = None
            self._progress_total = None
            self._progress_eta_seconds = None
            self._progress_global = None
            self._progress_event_at = None
            self._quiet_wait = ""
        if message:
            self.status.set_text(message)
        self._sync_busy_actions()

    _pulse_source = 0

    def _pulse_progress(self):
        if not self.busy:
            self._pulse_source = 0
            return False
        if self._progress_total is None and self._progress_global is None:
            self.progress.pulse()
        self._refresh_progress_text()
        if self.queue_active:
            self._refresh_queue()
        return True

    @staticmethod
    def _previous_activity_log():
        return ACTIVITY_LOG_FILE.with_name(ACTIVITY_LOG_FILE.name + ".1")

    def _load_activity_log(self):
        lines = []
        for path in (ACTIVITY_LOG_FILE, self._previous_activity_log()):
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines() + lines
            except OSError:
                pass
            if len(lines) >= 500:
                break
        if lines:
            return "\n".join(reversed(lines[-500:])) + "\n"
        return "Log of the actions of the application: start, refreshes, tests started or resumed, operations."

    def log(self, message, download=False):
        # Activity log records timestamped application actions, never engine stdout.
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{stamp}] {message}\n"
        try:
            ACTIVITY_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with ACTIVITY_LOG_FILE.open("a", encoding="utf-8") as handle:
                handle.write(entry)
                full = handle.tell() >= ACTIVITY_LOG_BYTES
            if full:
                os.replace(ACTIVITY_LOG_FILE, self._previous_activity_log())
        except OSError:
            pass
        if hasattr(self, "technical_buffer"):
            start = self.technical_buffer.get_start_iter()
            self.technical_buffer.insert(start, entry)
            self.technical_output.scroll_to_iter(
                self.technical_buffer.get_start_iter(), 0.0, False, 0.0, 0.0
            )
        if download:
            self._say_download(str(message)[:120])
        else:
            self.status.set_text(str(message)[:120])

    def message(self, title, body, error=False, action=None):
        """Message box; action = (label, function) adds a button next to Close."""
        dialog = Gtk.MessageDialog(
            transient_for=self, modal=True,
            message_type=Gtk.MessageType.ERROR if error else Gtk.MessageType.INFO,
            buttons=Gtk.ButtonsType.OK if action is None else Gtk.ButtonsType.NONE, text=title
        )
        dialog.format_secondary_text(str(body))
        if action is not None:
            dialog.add_button("Close", Gtk.ResponseType.CLOSE)
            dialog.add_button(action[0], Gtk.ResponseType.ACCEPT)
            dialog.set_default_response(Gtk.ResponseType.ACCEPT)
        answer = dialog.run()
        dialog.destroy()
        if action is not None and answer == Gtk.ResponseType.ACCEPT:
            action[1]()

    def _smoke_exit(self):
        try:
            assert self.chart_x_axis.get_active_id() == "quality"
            assert self.chart_y_axis.get_active_id() == "gen_tps"
            assert self.queue_tree is not None and self.technical_output is not None
            assert self.summary_family is not self.chart_family and self.chart_family is not self.detail_family
            saved_before = self.preferences.get("sort", {}).get("summary")
            restored = False
            if saved_before:
                state = self.results_sort.get_sort_column_id()
                assert state[0] == int(saved_before["column"])
                expected = Gtk.SortType.DESCENDING if saved_before.get("order") == "desc" else Gtk.SortType.ASCENDING
                assert state[1] == expected
                restored = True
            self.results_sort.set_sort_column_id(5, Gtk.SortType.DESCENDING)
            saved = json.loads(PREFERENCES_FILE.read_text(encoding="utf-8"))
            assert saved.get("sort", {}).get("summary", {}).get("column") == 5
            print("LLB_SMOKE_OK tabs=5 history=filters+chart version=ready sort=persistent "
                  f"sortrestore={'ok' if restored else 'initial'} outputs=2 queue=ready", flush=True)
        except Exception as exc:
            print(f"LLB_SMOKE_FAIL {type(exc).__name__}: {exc}", flush=True)
        self.destroy()
        return False


class SplashWindow(Gtk.Window):
    """Compact branded splash shown while GTK widgets and the catalogue are prepared."""

    def __init__(self):
        super().__init__(type=Gtk.WindowType.TOPLEVEL)
        self.set_title(f"{APP_NAME} — starting")
        self.set_decorated(False)
        self.set_resizable(False)
        self.set_default_size(470, 205)
        self.set_position(Gtk.WindowPosition.CENTER)
        self.set_type_hint(Gdk.WindowTypeHint.SPLASHSCREEN)
        self.set_keep_above(True)
        self.get_style_context().add_class("llb-splash")
        splash_css = Gtk.CssProvider()
        splash_css.load_from_data(
            b"window.llb-splash { background-color: #151e27; border: 1px solid #354957; } "
            b"window.llb-splash label { color: #dbe6f0; } "
            b"window.llb-splash progressbar trough { background-color: #263744; min-height: 12px; } "
            b"window.llb-splash progressbar progress { background-color: #258f87; min-height: 12px; }"
        )
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), splash_css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + 1
        )
        apply_application_icon(self)
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        outer.set_border_width(24)
        outer.set_halign(Gtk.Align.CENTER)
        outer.set_valign(Gtk.Align.CENTER)
        top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        logo_path = ROOT / "assets" / "local-llm-bench-v4.svg"
        if logo_path.exists():
            logo = Gtk.Image.new_from_file(str(logo_path))
            logo.set_pixel_size(64)
            top.pack_start(logo, False, False, 0)
        labels = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        title = Gtk.Label()
        title.set_markup(f"<span size='x-large' weight='bold' foreground='#edf4fa'>{APP_NAME}</span>")
        title.set_xalign(0)
        subtitle = Gtk.Label(label=f"v{APP_VERSION}  ·  test engine {ENGINE_VERSION}")
        subtitle.set_xalign(0)
        subtitle.get_style_context().add_class("body-copy")
        labels.pack_start(title, False, False, 0)
        labels.pack_start(subtitle, False, False, 0)
        top.pack_start(labels, True, True, 0)
        outer.pack_start(top, False, False, 0)
        self.progress = Gtk.ProgressBar()
        self.progress.set_show_text(True)
        self.progress.set_text("Preparing the window and the history…")
        outer.pack_start(self.progress, False, False, 0)
        self.add(outer)
        self._pulse = GLib.timeout_add(95, self._pulse_progress)

    def _pulse_progress(self):
        self.progress.pulse()
        return True

    def destroy(self):
        if getattr(self, "_pulse", 0):
            GLib.source_remove(self._pulse)
            self._pulse = 0
        super().destroy()


def acquire_instance_lock():
    """Lock held as long as the program runs; None if another window already holds it."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    handle = LOCK_FILE.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def main():
    if "--db-check" in sys.argv:
        db = BenchDatabase(DATABASE_FILE)
        print(json.dumps(db.counts(), ensure_ascii=False))
        return

    lock = acquire_instance_lock()
    if lock is None:
        dialog = Gtk.MessageDialog(modal=True, message_type=Gtk.MessageType.INFO, buttons=Gtk.ButtonsType.CLOSE,
                                   text=f"{APP_NAME} is already open")
        dialog.format_secondary_text("Only one window at a time can manage the queue of tests.")
        dialog.run()
        dialog.destroy()
        return

    splash = SplashWindow()
    splash.show_all()

    def build_main_window():
        try:
            win = MainWindow()
            win.show_all()
            if win.was_maximized:
                win.maximize()
            if "--self-check" in sys.argv:
                GLib.timeout_add(1200, lambda: (win.start_self_check(), False)[1])
        except Exception as exc:
            splash.destroy()
            dialog = Gtk.MessageDialog(
                modal=True, message_type=Gtk.MessageType.ERROR,
                buttons=Gtk.ButtonsType.CLOSE, text=f"{APP_NAME} could not start"
            )
            dialog.format_secondary_text(str(exc))
            dialog.run()
            dialog.destroy()
            Gtk.main_quit()
            return False
        splash.destroy()
        return False

    # Give GTK time to map and paint the splash before building the full UI.
    GLib.timeout_add(120, build_main_window)
    Gtk.main()


if __name__ == "__main__":
    main()
