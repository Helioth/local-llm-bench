#!/usr/bin/env python3
"""Behavioural GTK contract probe with isolated synthetic benchmark data."""
from __future__ import annotations

import configparser
import csv
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class CairoStub:
    class Extents:
        width = 120.0
        height = 14.0

    def __init__(self):
        self.font_sizes = []

    def __getattr__(self, name):
        if name == "text_extents":
            return lambda *_args, **_kwargs: self.Extents()
        if name == "set_font_size":
            return lambda size: self.font_sizes.append(size)
        return lambda *_args, **_kwargs: None


class FakeTooltip:
    def __init__(self):
        self.text = ""

    def set_text(self, value):
        self.text = value


def select_combo(combo, wanted):
    # Gtk.ComboBoxText.append(id, label) keeps IDs outside the visible model
    # column; prefer the public ID API and fall back to visible text options.
    if combo.set_active_id(str(wanted)):
        return
    model = combo.get_model()
    for index, row in enumerate(model):
        if str(row[0]) == wanted:
            combo.set_active(index)
            return
    options = [str(row[0]) for row in model]
    raise AssertionError(f"Option missing from the filter: {wanted}; options there: {options}")


FIXED_CHOICES = ("run_tested_filter", "run_engine_filter", "catalog_installed_filter", "catalog_tested_filter",
                 "chart_type", "chart_x_axis", "chart_y_axis")
HISTORY_CHOICES = ("summary_family", "summary_publisher", "summary_category", "chart_family", "chart_publisher",
                   "chart_category", "detail_family", "detail_publisher", "detail_model", "detail_category", "detail_phase")
SEARCHES = {"catalog_search": "llama", "results_search": "gemma", "detail_search": "mcq"}


def check_filter_persistence(source, llb_app, Gtk, history_page):
    """Every filter, search and display choice is saved and applied again by a new window."""
    import cairo

    def pump(window, rounds=12):
        for _ in range(rounds):
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            time.sleep(0.025)

    def ids(combo):
        return [row[1] for row in combo.get_model()]

    # Radar first, with all the models: the filters chosen afterwards could empty its legend.
    source.notebook.set_current_page(history_page)
    source.history_notebook.set_current_page(1)
    for name in ("chart_family", "chart_publisher", "chart_category"):
        getattr(source, name).set_active(0)
    for name in ("chart_ram_range", "chart_release_range"):
        slider = getattr(source, name, None)
        if slider is not None:
            slider.set_indices(0, len(slider.stops) - 1)
    source.chart_type.set_active_id("radar")
    pump(source)
    width, height = max(1000, source.history_chart.get_allocated_width()), max(460, source.history_chart.get_allocated_height())
    source._draw_history_chart(source.history_chart, cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)))
    x0, y0, x1, y1, _target = next(zone for zone in source.radar_legend if isinstance(zone[4], dict))
    press = SimpleNamespace(x=(x0 + x1) / 2, y=(y0 + y1) / 2, button=1, type=llb_app.Gdk.EventType.BUTTON_PRESS)
    if not source._radar_click(source.history_chart, press) or not source.radar_choices:
        raise AssertionError("A click in the legend of the radar chose nothing")
    expected_radar = dict(source.radar_choices)
    source.chart_type.set_active_id("scatter")

    expected = {}
    for name in FIXED_CHOICES:
        combo = getattr(source, name)
        choice = next(value for value in reversed(ids(combo)) if value and value != combo.get_active_id())
        combo.set_active_id(choice)
        expected[name] = choice
    for name in HISTORY_CHOICES:
        combo = getattr(source, name)
        if len(combo.get_model()) < 2:
            raise AssertionError(f"Menu {name} has no choice to save: the history of the probe is not loaded")
        combo.set_active(1)
        expected[name] = combo.get_active_text()
    for name, text in SEARCHES.items():
        getattr(source, name).set_text(text)

    source.notebook.set_current_page(history_page)
    source._save_geometry()  # done on closing: also saves the main tab
    restored = llb_app.MainWindow()
    restored.show_all()
    pump(restored, 4)
    if restored.notebook.get_current_page() != history_page:
        raise AssertionError(f"Main tab not restored: {restored.notebook.get_current_page()} != {history_page}")
    pump(restored)
    try:
        lost = [name for name in FIXED_CHOICES if getattr(restored, name).get_active_id() != expected[name]]
        lost += [name for name in HISTORY_CHOICES if getattr(restored, name).get_active_text() != expected[name]]
        lost += [name for name, text in SEARCHES.items() if getattr(restored, name).get_text() != text]
        if restored.history_notebook.get_current_page() != 1:
            lost.append("the tab of the History")
        if restored.radar_choices != expected_radar:
            lost.append("the models chosen in the legend of the radar")
        if lost:
            raise AssertionError("Choices not applied again after a restart: " + ", ".join(lost))
    finally:
        # Default values for the rest of the probe, saved too.
        for name, default in (("run_tested_filter", "all"), ("run_engine_filter", "all"),
                              ("catalog_installed_filter", "all"), ("catalog_tested_filter", "all"),
                              ("chart_type", "scatter"), ("chart_x_axis", "quality"), ("chart_y_axis", "gen_tps")):
            getattr(restored, name).set_active_id(default)
        for name in HISTORY_CHOICES:
            getattr(restored, name).set_active(0)
        for name in SEARCHES:
            getattr(restored, name).set_text("")
        restored.history_notebook.set_current_page(0)
        restored.preferences["radar_choices"] = {}
        restored._persist_preferences()
        pump(restored, 2)
        try:
            restored.disconnect_by_func(Gtk.main_quit)
        except (AttributeError, TypeError):
            pass
        restored.destroy()
    return len(FIXED_CHOICES) + len(HISTORY_CHOICES) + len(SEARCHES) + 2


def check_radar(window, llb_app):
    """The radar: six scores per model, choices in the legend, hovering, test type, long list."""
    import cairo

    def draw():
        width, height = window.history_chart.get_size_request()
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, max(1000, width), max(460, height))
        window._draw_history_chart(window.history_chart, cairo.Context(surface))
        return {point["model"] for point, _vertices in window.radar_lines}

    def legend_ink():
        """Ink of each name of the legend in the drawn picture: total difference from the background of its area."""
        # The drawing follows the size given to the widget: the picture must hold all of it.
        chart = window.history_chart
        width = max(1000, chart.get_size_request()[0], chart.get_allocated_width())
        height = max(460, chart.get_size_request()[1], chart.get_allocated_height())
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        window._draw_history_chart(window.history_chart, cairo.Context(surface))
        surface.flush()
        data, stride = bytes(surface.get_data()), surface.get_stride()
        ink = {}
        for x0, y0, x1, y1, target in window.radar_legend:
            if not isinstance(target, dict):
                continue
            pixels = [data[row * stride + col * 4: row * stride + col * 4 + 3]
                      for row in range(int(y0) + 1, int(y1) - 1) for col in range(int(x0) + 1, int(x1) - 1)]
            background = max(set(pixels), key=pixels.count)
            ink[target["model"]] = sum(abs(a - b) for pixel in pixels for a, b in zip(pixel, background))
        return ink

    def click(target):
        x0, y0, x1, y1, _target = next(
            zone for zone in window.radar_legend
            if (zone[4]["model"] if isinstance(zone[4], dict) else zone[4]) == target)
        press = SimpleNamespace(x=(x0 + x1) / 2, y=(y0 + y1) / 2, button=1, type=llb_app.Gdk.EventType.BUTTON_PRESS)
        if not window._radar_click(window.history_chart, press):
            raise AssertionError(f"A click on {target} in the legend of the radar is ignored")
        return draw()

    everything = {point["model"] for point in window.history_chart_points}
    window.chart_type.set_active_id("radar")
    if window.chart_x_axis.get_sensitive() or window.chart_y_axis.get_sensitive():
        raise AssertionError("The X and Y axes stay active although the radar does not use them")
    if draw() != everything or len(everything) != 2:
        raise AssertionError(f"The radar does not show all the models: {window.radar_lines}")
    styles = [window.radar_styles[model] for model in sorted(everything)]
    if styles[0][:2] == styles[1][:2]:
        raise AssertionError("Two models of the radar have the same colour and the same shape")

    # Each vertex is at the distance from the centre that matches its score, in the order of the axes.
    point, vertices = next(line for line in window.radar_lines if line[0]["model"] == "gemma3:4b")
    if len(vertices) != 6 or [window.chart_metric_labels[key] for key in llb_app.CHART_SCORES] != [
            "Final score (%)", "Code score (%)", "Quality score (%)", "Reasoning score (%)",
            "Instructions score (%)", "Speed score (%)"]:
        raise AssertionError("The axes of the radar are not the six scores")
    known = [(key, place) for key, place in zip(llb_app.CHART_SCORES, vertices) if place is not None]
    (_key, (top_x, top_y)), = [item for item in known if item[0] == "final"]
    code_x, code_y = dict(known)["code"]
    # Final is vertical, code at 60°: the two vertices give the centre and the radius.
    radius = (code_x - top_x) / (point["code"] / 100 * 3 ** 0.5 / 2)
    center_y = top_y + radius * point["final"] / 100
    for key, (x, y) in known:
        distance = ((x - top_x) ** 2 + (y - center_y) ** 2) ** 0.5
        if abs(distance - radius * point[key] / 100) > 0.5:
            raise AssertionError(f"Vertex {key} of the radar is not to scale: {distance}, {point[key]}")

    tooltip = FakeTooltip()
    if not window._chart_query_tooltip(window.history_chart, code_x, code_y, False, tooltip):
        raise AssertionError("No tooltip on a line of the radar")
    for text in ("Family", "Publisher", "Final score: ", "Code score: ", "Quality score: ", "Reasoning score: ",
                 "Instructions score: ", "Speed score: "):
        if text not in tooltip.text:
            raise AssertionError(f"“{text}” missing from the tooltip of the radar: {tooltip.text}")
    ink_before = legend_ink()
    window._radar_pointer(code_x, code_y)
    if window.radar_hover != "gemma3:4b":
        raise AssertionError(f"Hovering does not bring the right line forward: {window.radar_hover}")
    # Like the lines, the legend only keeps the hovered model sharp.
    ink_hover = legend_ink()
    if len(ink_before) < 2 or not all(ink_before.values()):
        raise AssertionError(f"Legend of the radar not found in the picture: {ink_before}")
    if ink_hover["gemma3:4b"] < 0.9 * ink_before["gemma3:4b"]:
        raise AssertionError(f"The legend of the hovered model fades: {ink_before} → {ink_hover}")
    faded = {model: round(ink_hover[model] / ink_before[model], 2) for model in ink_before if model != "gemma3:4b"}
    if not all(ratio < 0.4 for ratio in faded.values()):
        raise AssertionError(f"The other names of the legend do not fade while hovering: {faded}")
    window._radar_pointer(None, None)
    if window.radar_hover is not None:
        raise AssertionError("The model stays forward when the pointer leaves the chart")
    if legend_ink() != ink_before:
        raise AssertionError("The legend stays faded when the pointer leaves the chart")

    if click("gemma3:4b") != everything - {"gemma3:4b"} or click("gemma3:4b") != everything:
        raise AssertionError("The legend of the radar does not hide, then show a model again")
    if click("hide") or click("show") != everything:
        raise AssertionError("“Hide all” and “Show all” do not act on the whole radar")

    # A test type only changes the score it belongs to: quality stays global.
    select_combo(window.chart_category, "Maths")
    typed = next(p for p in window.history_chart_points if p["model"] == "gemma3:4b")
    if (round(typed["quality"], 1), round(typed["reasoning"], 1)) != (92.0, 60.0) or (
            window.chart_metric_labels["quality"], window.chart_metric_labels["reasoning"]) != (
            "Quality score (%)", "Maths score (%)"):
        raise AssertionError(f"The test type does not change the right score of the radar: {typed}")
    draw()
    select_combo(window.chart_category, "All")

    # Long list: best first, stable colour, the whole legend within reach, a missing score accepted.
    window.radar_choices.clear()
    original, sample = window.db.chart_results, window.db.chart_results()[0]
    many = [dict(sample, model_name=f"modele-{index:02d}:1b", final_pct=90.0 - index) for index in range(40)]
    many[1]["speed_pct"] = many[39]["final_pct"] = None
    window.db.chart_results = lambda **_options: many
    try:
        window._refresh_history_chart()
        best = {f"modele-{index:02d}:1b" for index in range(llb_app.RADAR_DEFAULT_MODELS)}
        if draw() != best:
            raise AssertionError(f"The radar does not show the best final scores first: {window.radar_lines}")
        if len({(color, shape) for color, shape, _dash in window.radar_styles.values()}) != 40:
            raise AssertionError("Some models of the radar share the same colour and the same shape")
        # At the smallest size asked for, with short then very long names, the whole legend fits.
        width, height = window.history_chart.get_size_request()
        for suffix in ("", "-a-really-very-long-model-name-indeed:q4_K_M"):
            listed = [dict(point, model=point["model"] + suffix) for point in window.history_chart_points]
            window.radar_styles.update({point["model"]: window.radar_styles[point["model"].removesuffix(suffix)]
                                        for point in listed})
            window.radar_legend = []
            window._draw_radar(cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)), width, height, listed)
            zones = window.radar_legend
            if len(zones) != 42 or any(zone[0] < 0 or zone[2] > width or zone[1] < 0 or zone[3] > height for zone in zones):
                raise AssertionError(f"Part of the legend of the radar is outside the chart: {zones[-3:]}")
        window._refresh_history_chart(reload=False)
        draw()
        if click("modele-30:1b") != best | {"modele-30:1b"}:
            raise AssertionError("A model added to the radar replaces another one")
        style = window.radar_styles["modele-30:1b"]
        window._in_chart_ranges, in_ranges = (lambda _meta: False), window._in_chart_ranges
        try:
            window._refresh_history_chart(reload=False)
        finally:
            window._in_chart_ranges = in_ranges
        if draw() or window.radar_styles["modele-30:1b"] != style:
            raise AssertionError("A filter changes the identity of a model or leaves lines on the radar")
    finally:
        window.db.chart_results = original
        window.radar_choices.clear()
    window.chart_type.set_active_id("scatter")
    if not window.chart_x_axis.get_sensitive() or window.radar_legend and draw() or window.history_chart.get_size_request()[1] != 220:
        raise AssertionError("The scatter plot does not get its axes back after the radar")


def write_fixture(db, root):
    out = root / "gui-contract-fixture"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(
        "# GUI contract fixture\n\n_Generated on 2026-12-17 10:00_\n",
        encoding="utf-8"
    )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "gemma3:4b", "llama3.2:3b"])
        writer.writerow(["composite", 0.84, 0.79])
        writer.writerow(["quality_pct", 92, 81])
        writer.writerow(["code_pct", 95, 62])
        writer.writerow(["gen_tps", 20, 15])
        writer.writerow(["prompt_tps", 105, 88])
        writer.writerow(["ttft_s", 0.25, 0.42])
    records = [
        {"key": "gemma-mcq", "phase": "quality", "model": "gemma3:4b",
         "id": "mcq1", "name": "mcq1", "cat": "knowledge", "score": 0.92,
         "gen_tps": 12.0, "prompt_tps": 100.0, "wall": 2.0, "content": "D"},
        {"key": "llama-mcq", "phase": "quality", "model": "llama3.2:3b",
         "id": "mcq1", "name": "mcq1", "cat": "knowledge", "score": 0.81,
         "gen_tps": 9.0, "prompt_tps": 80.0, "wall": 3.0, "content": "B"},
        {"key": "gemma-code", "phase": "quality", "model": "gemma3:4b",
         "id": "code1", "name": "code1", "cat": "code", "score": 1.0,
         "gen_tps": 12.0, "prompt_tps": 100.0, "wall": 2.0, "content": "print(42)"},
        {"key": "llama-maths", "phase": "quality", "model": "llama3.2:3b",
         "id": "math1", "name": "math1", "cat": "maths", "score": 0.8,
         "gen_tps": 9.0, "prompt_tps": 80.0, "wall": 3.0, "content": "42"},
        {"key": "gemma-maths", "phase": "quality", "model": "gemma3:4b",
         "id": "math1", "name": "math1", "cat": "maths", "score": 0.6,
         "gen_tps": 12.0, "prompt_tps": 100.0, "wall": 2.0, "content": "41"},
        {"key": "gemma-logic", "phase": "quality", "model": "gemma3:4b",
         "id": "logic1", "name": "logic1", "cat": "logic", "score": 0.8,
         "gen_tps": 12.0, "prompt_tps": 100.0, "wall": 2.0, "content": "Bob"},
        {"key": "gemma-instr", "phase": "quality", "model": "gemma3:4b",
         "id": "instr1", "name": "instr1", "cat": "instructions", "score": 1.0,
         "gen_tps": 12.0, "prompt_tps": 100.0, "wall": 2.0, "content": "{}"},
        {"key": "ctx|gemma3:4b|5898|0.85", "phase": "ctx", "model": "gemma3:4b",
         "name": "ctx5898", "size": 5898, "depth": 0.85, "score": 0.0,
         "gen_tps": 12.0, "prompt_tps": 100.0, "wall": 90.0, "content": "?"},
        {"key": "gemma-speed", "phase": "speed", "model": "gemma3:4b",
         "id": "speed1", "name": "speed1", "gen_tps": 20.0,
         "prompt_tps": 105.0, "ttft": 0.25, "wall": 1.2},
        {"key": "llama-speed", "phase": "speed", "model": "llama3.2:3b",
         "id": "speed1", "name": "speed1", "gen_tps": 15.0,
         "prompt_tps": 88.0, "ttft": 0.42, "wall": 1.7},
    ]
    with (out / "raw.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    import llb_app
    from llb_versions import ENGINE_VERSION
    db.record_folder(out, llb_app.APP_VERSION, status="completed", engine_version=ENGINE_VERSION)
    return out

def computer_slowness():
    """1 on a fast computer, 2 on one that runs Python half as fast (small processor, power saving…).

    The time limits of this probe are multiplied by it: they are there to catch slow code, not slow computers.
    """
    started = time.perf_counter()
    for _ in range(5_000_000):
        pass
    return max(1.0, (time.perf_counter() - started) / 0.1)


def main():
    from probe_isolation import require_isolated_home
    require_isolated_home('gui_contract_probe.py')
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk, Gdk
    import llb_app
    from llb_database import BenchDatabase

    Path(llb_app.RUNS_DIR).mkdir(parents=True, exist_ok=True)
    db = BenchDatabase(llb_app.DATABASE_FILE)
    write_fixture(db, Path(llb_app.RUNS_DIR))

    # Prevent an asynchronous real Ollama refresh: this probe tests only the GUI
    # and its database contract, never downloads or modifies a model.
    original_refresh = llb_app.MainWindow.refresh_all
    llb_app.MainWindow.refresh_all = lambda *_args, **_kwargs: None
    splash = llb_app.SplashWindow()
    splash.show_all()
    if splash.get_decorated() or splash.get_default_size() != (470, 205):
        raise AssertionError("The splash screen does not have the expected size or look")
    if llb_app.APP_NAME not in splash.get_title() or not splash.progress.get_text():
        raise AssertionError("The splash screen does not show the name and the loading state")
    splash.destroy()

    slowness = computer_slowness()
    constructor_started = time.perf_counter()
    window = llb_app.MainWindow()
    constructor_seconds = time.perf_counter() - constructor_started
    if constructor_seconds > 2.0 * slowness:
        raise AssertionError(f"Building the window is too slow: {constructor_seconds:.2f}s")
    window.show_all()
    # As high as a real screen allows, so that each split can move independently.
    screen = Gdk.Screen.get_default()
    workarea = screen.get_monitor_workarea(screen.get_primary_monitor())
    window.resize(min(1500, workarea.width), min(1100, workarea.height))
    # The pointer starts in the middle of the screen: a tooltip would cover the pixels read below.
    Gdk.Display.get_default().get_default_seat().get_pointer().warp(screen, screen.get_width() - 1, screen.get_height() - 1)
    while Gtk.events_pending():
        Gtk.main_iteration_do(False)
    if not window.get_resizable():
        raise AssertionError("The main window must stay resizable and maximisable")
    if window.get_titlebar().get_decoration_layout() != "menu:minimize,maximize,close":
        raise AssertionError("The title bar does not offer minimise/maximise/close")
    actual_width, actual_height = window.get_size()
    if actual_height > workarea.height or actual_width > workarea.width:
        raise AssertionError(f"The restored geometry goes beyond the screen: {actual_width}x{actual_height} / {workarea.width}x{workarea.height}")
    if window.history_initialized:
        raise AssertionError("The History was loaded before its tab was opened")
    started = time.perf_counter()
    window.notebook.set_current_page(2)
    while not window.history_initialized and time.perf_counter() - started < 2 * slowness:
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        time.sleep(0.01)
    history_load_s = time.perf_counter() - started
    if not window.history_initialized:
        raise AssertionError(f"Opening the History for the first time does not load it in {history_load_s:.2f}s")
    if not hasattr(window, "delete_report_button"):
        raise AssertionError("The button that deletes a report from the Overview is missing")
    if "Delete the selected result" not in window.delete_report_button.get_label():
        raise AssertionError("The button of the Overview does not say that it deletes the selected result")
    if "files" not in window.delete_report_button.get_tooltip_text().casefold():
        raise AssertionError("The tooltip does not say what happens to the files on the disk")

    # Run table metadata and enabled-action color contract.
    window.installed = {"gemma3:4b": {}, "llama3.2:3b": {}, "lfm3:1.7b": {}}
    window._populate_run_models()
    run_titles = [column.get_title() for column in window.run_tree.get_columns()]
    required_run_titles = ["Selection", "Family", "Model / tag", "Parameters", "Disk", "RAM", "Publisher", "Release", "Context",
                           "Tested", "Score", "Test engine"]
    if run_titles != required_run_titles:
        raise AssertionError(f"Wrong columns in Run: {run_titles}")
    if window.run_store.iter_n_children(None) != 3:
        raise AssertionError("The installed models are not all in Run")
    # Tested (Run): the finished campaign of the fixture covers gemma3:4b and llama3.2:3b, not lfm3:1.7b.
    run_tested = {str(row[2]): str(row[9]) for row in window.run_store}
    if run_tested != {"gemma3:4b": "Yes", "llama3.2:3b": "Yes", "lfm3:1.7b": "No"}:
        raise AssertionError(f"Wrong Tested column in Run: {run_tested}")
    # Test engine (1.18.0): “Up to date” without a number, otherwise the version; nothing for a model never tested.
    run_engines = {str(row[2]): str(row[10]) for row in window.run_store}
    if run_engines != {"gemma3:4b": "Up to date", "llama3.2:3b": "Up to date", "lfm3:1.7b": "—"}:
        raise AssertionError(f"Wrong Test engine column in Run: {run_engines}")
    # Score (2.1.0): the one of the Overview, nothing for a model never tested.
    overview_scores = {str(row[0]): str(row[5]) for row in window.results_store}
    run_scores = {str(row[2]): str(row[11]) for row in window.run_store}
    if run_scores != {**overview_scores, "lfm3:1.7b": ""} or not any("%" in score for score in run_scores.values()):
        raise AssertionError(f"Wrong Score column in Run: {run_scores}, Overview: {overview_scores}")
    if [row[14] for row in window.results_store] != ["Up to date", "Up to date"]:
        raise AssertionError(f"Wrong Test engine column in the Overview: {[row[14] for row in window.results_store]}")
    window._populate_catalog()
    catalogue_names = {str(row[2]) for row in window.catalog_store}
    for required_model in ("granite4.2:3b", "nemotron-3-nano:4b", "aya-expanse:8b"):
        if required_model not in catalogue_names:
            raise AssertionError(f"Expected model missing from the catalogue: {required_model}")
    catalog_titles = [column.get_title() for column in window.catalog_tree.get_columns()]
    if catalog_titles != ["Selection", "Family", "Model / tag", "Parameters", "Disk", "RAM", "Publisher", "Installed",
                          "Release", "Context", "Tested", "Score"]:
        raise AssertionError(f"Wrong columns in LLM: {catalog_titles}")
    catalog_rows = {str(row[2]): row for row in window.catalog_store}
    for name in ("gemma3:4b", "llama3.2:3b"):
        if name not in catalog_rows or catalog_rows[name][8] != "Yes":
            raise AssertionError(f"The tested tag {name} is not marked Tested")
    if catalog_rows.get("lfm3:1.7b", [None] * 9)[8] != "No":
        raise AssertionError("A tag never benchmarked is wrongly marked Tested")
    catalog_scores = {name: row[14] for name, row in catalog_rows.items() if row[14]}
    if catalog_scores != overview_scores:
        raise AssertionError(f"Wrong Score column in LLM: {catalog_scores}, Overview: {overview_scores}")
    # Best score first: the models never tested come after all the others.
    window.catalog_sort.set_sort_column_id(14, Gtk.SortType.DESCENDING)
    best = [llb_app.numeric_sort_key(row[14]) for row in window.catalog_sort]
    known = [score for score in best if score is not None]
    if not known or best[:len(known)] != sorted(known, reverse=True):
        raise AssertionError(f"Sorting by Score does not put the best models first: {best[:5]}")
    window.catalog_sort.set_sort_column_id(9, Gtk.SortType.ASCENDING)
    if not any(float(row[5].split()[0].replace(",", ".")) > 24.0 for row in window.catalog_store):
        raise AssertionError("The catalogue does not list the very big models (a size limit is back)")

    select_combo(window.catalog_installed_filter, "yes")
    visible = [row for row in window.catalog_filter]
    if not visible or any(row[7] != "Yes" for row in visible):
        raise AssertionError("The filter Installed=Installed does not work")
    select_combo(window.catalog_tested_filter, "yes")
    visible = [row for row in window.catalog_filter]
    if not visible or any(row[8] != "Yes" for row in visible):
        raise AssertionError("The filter Tested=Tested does not work")
    select_combo(window.catalog_tested_filter, "no")
    visible = [row for row in window.catalog_filter]
    if not visible or any(row[8] != "No" for row in visible):
        raise AssertionError("The filter Tested=Never tested does not work")
    select_combo(window.catalog_installed_filter, "all")
    select_combo(window.catalog_tested_filter, "all")

    def is_green(button):
        return button.get_style_context().has_class("suggested-action")

    def assert_selected_row_highlight(tree, table_name):
        page = {"Run": 0, "Catalogue": 1, "Overview": 2, "Details": 2}[table_name]
        window.notebook.set_current_page(page)
        if table_name == "Overview":
            window.history_notebook.set_current_page(0)
        elif table_name == "Details":
            window.history_notebook.set_current_page(2)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        model = tree.get_model()
        path = Gtk.TreePath.new_from_indices([0])
        tree_iter = model.get_iter(path)
        if tree_iter is None:
            raise AssertionError(f"Table {table_name} has no row to select")
        selection = tree.get_selection()
        selection.unselect_all()
        selection.select_path(path)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        if not selection.iter_is_selected(tree_iter):
            raise AssertionError(f"The row of {table_name} is not really selected in GTK")
        tree.queue_draw()
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        time.sleep(0.06)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        rendered_cells = 0
        for column in tree.get_columns():
            for renderer in column.get_cells():
                column.cell_set_cell_data(model, tree_iter, False, False)
                if not renderer.get_property("cell-background-set"):
                    raise AssertionError(
                        f"Cell {column.get_title()} of table {table_name} is not highlighted"
                    )
                if renderer.find_property("foreground-set") and not renderer.get_property("foreground-set"):
                    raise AssertionError(
                        f"The text of {column.get_title()} in {table_name} has no contrast"
                    )
                rendered_cells += 1
            # A column beyond the edge of the window is not drawn: bring it on screen first.
            visible = tree.get_visible_rect()
            if not visible.x <= column.get_x_offset() < visible.x + visible.width - 4:
                tree.scroll_to_cell(path, column, False, 0.0, 0.0)
                for _ in range(3):
                    while Gtk.events_pending():
                        Gtk.main_iteration_do(False)
                    time.sleep(0.02)
            # Verify the actual rendered pixel at the right edge of each cell, not just GTK properties.
            area = tree.get_cell_area(path, column)
            bin_window = tree.get_bin_window()
            # CellRendererText may leave the unused right-hand side of a wide,
            # expanding column unpainted. Sample the padded left edge of its actual
            # render area; renderer background state above checks the full cell.
            sample_x = area.x + min(2, max(1, area.width - 1))
            if sample_x < 0 or sample_x >= bin_window.get_width() - 1:
                continue
            sample_y = min(max(1, area.y + area.height // 2), bin_window.get_height() - 2)
            limit = time.monotonic() + 3 * slowness  # a busy computer draws the row a little later
            while True:
                pixel = Gdk.pixbuf_get_from_window(bin_window, sample_x, sample_y, 1, 1)
                if pixel is None:
                    raise AssertionError(f"The rendering of column {column.get_title()} cannot be read ({table_name})")
                rgb = tuple(pixel.get_pixels()[:3])
                highlighted = rgb[1] > 100 and rgb[1] - rgb[0] > 30 and rgb[2] - rgb[0] > 25
                if highlighted or time.monotonic() > limit:
                    break
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.02)
            if not highlighted:
                raise AssertionError(
                    f"The pixel really rendered in {table_name}/{column.get_title()} is not highlighted: {rgb}, "
                    f"area=({area.x},{area.y},{area.width},{area.height}), bin=({bin_window.get_width()},{bin_window.get_height()}), "
                    f"sample=({sample_x},{sample_y})"
                )
        if rendered_cells < len(tree.get_columns()):
            raise AssertionError(f"Not all the columns of {table_name} were checked")

    # Every Gtk.Paned separator must be user-resizable and persisted independently.
    if window.history_notebook.get_n_pages() != 3:
        raise AssertionError("The History must have three tabs: Overview, Chart and Individual results")
    history_tabs = [window.history_notebook.get_tab_label_text(window.history_notebook.get_nth_page(i))
                    for i in range(window.history_notebook.get_n_pages())]
    if history_tabs != ["Overview", "Chart", "Individual results"]:
        raise AssertionError(f"Wrong History tabs: {history_tabs}")
    # 1.17.0: Run has two separators, queue | installed models | output.
    panes = (("run-outputs", window.run_paned), ("run-queue", window.run_queue_paned), ("llm", window.llm_paned),
             ("history-summary", window.history_summary_paned), ("history", window.history_paned))
    for key, paned in panes:
        if not isinstance(paned, Gtk.Paned):
            raise AssertionError(f"Screen {key} has no resizable split view")
        original_position = max(220, paned.get_position())
        paned.set_position(original_position + 23)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        saved = window.preferences.get("paned_positions", {}).get(key)
        if saved != paned.get_position() or saved == original_position:
            raise AssertionError(f"The position of the separator of {key} is not saved: {saved}")
        paned.set_position(original_position)
    saved_panes = json.loads(llb_app.PREFERENCES_FILE.read_text(encoding="utf-8")).get("paned_positions", {})
    if not {key for key, _paned in panes}.issubset(saved_panes):
        raise AssertionError(f"The separators are not saved separately: {saved_panes}")
    # A window that opens small, then goes full screen, does not move the separators (1.17.0).
    size_before, places = window.get_size(), {key: paned.get_position() for key, paned in panes}
    for size in ((size_before[0], 760), (size_before[0], 1150), size_before):
        window.resize(*size)
        for _ in range(12):
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            time.sleep(0.02)
        kept = {key: window.preferences["paned_positions"][key] for key, _paned in panes}
        if kept != places:
            raise AssertionError(f"Changing the size of the window ({size}) moves the separators: {places} → {kept}")
    if {key: paned.get_position() for key, paned in panes} != places:
        raise AssertionError("The separators do not go back to their place when the window gets its size back")
    for key, paned in panes:
        first = paned.get_child1()
        if isinstance(first, Gtk.ScrolledWindow):
            raise AssertionError(f"The upper pane {key} is itself scrollable")
        if paned.child_get_property(first, "shrink"):
            raise AssertionError(f"The upper pane {key} can shrink and scroll its commands away")
    for tree, area in ((window.queue_tree, window.run_queue_paned.get_child1()),
                       (window.run_tree, window.run_queue_paned.get_child2())):
        run_scroll = tree.get_parent()
        if not isinstance(run_scroll, Gtk.ScrolledWindow) or not run_scroll.get_vexpand():
            raise AssertionError("In Run, the area of the table must take the height of the split")
        expand, fill, _padding, _pack_type = area.query_child_packing(run_scroll)
        if not expand or not fill:
            raise AssertionError("The height of the Run table does not follow the separator")
    llm_scroll = window.catalog_tree.get_parent()
    expand, fill, _padding, _pack_type = window.llm_paned.get_child1().query_child_packing(llm_scroll)
    if not expand or not fill:
        raise AssertionError("The LLM list does not follow the separator")

    # The first output pane must preserve the benchmark's real progress line.
    if window.output_notebook.get_tab_label_text(window.output_notebook.get_nth_page(0)) != "Benchmark output":
        raise AssertionError("The first output tab is not called Benchmark output")
    if window.run_output.get_wrap_mode() != Gtk.WrapMode.NONE or not window.run_output.get_monospace():
        raise AssertionError("Benchmark output must be monospaced and keep the columns of the progress")
    if window.run_output.get_pango_context().get_font_description().get_family() != "DejaVu Sans Mono":
        raise AssertionError("Benchmark output does not use an explicitly monospaced font")
    if window.output_notebook.get_tab_label_text(window.output_notebook.get_nth_page(1)) != "Activity log":
        raise AssertionError("The second output tab is not called Activity log")
    sample_progress = "  [ 45/73] ████████████░░░░░░░░ ETA 47m00s instr10     1.00 ✔ · 30.8s · 226 tok · 6 table rows\n"
    window.run_buffer.set_text("")
    window._append_run_line(sample_progress)
    rendered_progress = window.run_buffer.get_text(
        window.run_buffer.get_start_iter(), window.run_buffer.get_end_iter(), True
    )
    if rendered_progress != sample_progress:
        raise AssertionError(f"Benchmark output reformats the native output of the benchmark: {rendered_progress!r}")
    window._set_busy(True, "Test in progress")
    window._update_progress_from_output(sample_progress)
    if abs(window.progress.get_fraction() - 45 / 73) > 0.001:
        raise AssertionError("The progress bar does not use the n/total ratio of the engine")
    progress_text = window.progress_text.get_text()
    if "61%" not in progress_text or "elapsed" not in progress_text or "left 47m00s" not in progress_text:
        raise AssertionError(f"The progress text does not show percentage/time/time left: {progress_text!r}")
    global_event = {
        "state": "update", "fraction": 0.37, "done_seconds": 80.0,
        "elapsed_seconds": 123, "remaining_seconds": 124.2,
        "active_estimate_seconds": 12, "active_elapsed_seconds": 0,
        "completed_units": 13, "total_units": 96,
        "stage": "quality", "model": "granite4.2:3b", "unit": "code · granite"
    }
    marker_line = "@@LLB_PROGRESS " + json.dumps(global_event, ensure_ascii=False) + "\n"
    window._append_run_line(marker_line)
    if abs(window.progress.get_fraction() - 0.37) > 0.001:
        raise AssertionError("The bar does not use the weighted overall progress of the engine")
    global_text = window.progress_text.get_text()
    if "37%" not in global_text or "elapsed 2m03s" not in global_text or "left" not in global_text:
        raise AssertionError(f"Overall progress / clock second by second missing: {global_text!r}")
    rendered_after_marker = window.run_buffer.get_text(
        window.run_buffer.get_start_iter(), window.run_buffer.get_end_iter(), True
    )
    if "@@LLB_PROGRESS" in rendered_after_marker:
        raise AssertionError("The JSON progress events pollute Benchmark output")
    window._set_busy(False)

    window._model_progress_values, window._model_progress_weights = [0.0, 0.0], [1.0, 1.0]
    info_before_download_progress = window.model_info_buffer.get_text(
        window.model_info_buffer.get_start_iter(), window.model_info_buffer.get_end_iter(), True
    )
    # The download has its own bar: it must not touch that of the benchmark.
    benchmark_fraction_before_download = window.progress.get_fraction()
    window.download_progress_row.show()
    while Gtk.events_pending():
        Gtk.main_iteration_do(False)
    if (not window.download_progress.get_visible() or not window.download_progress_text.get_visible()
            or window.download_progress.get_allocated_width() <= 1
            or window.download_progress.get_allocated_height() <= 1):
        raise AssertionError("The download row is visible but its bar or its label stays hidden")
    window._set_model_download_progress(0, 2, "alpha:1b", "50.0%")
    if abs(window.download_progress.get_fraction() - 0.25) > 0.001:
        raise AssertionError("The progress of the first model is not related to the whole batch")
    if abs(window.progress.get_fraction() - benchmark_fraction_before_download) > 0.001:
        raise AssertionError("The progress of the download changes that of the benchmark")
    window._set_model_download_progress(0, 2, "alpha:1b", "success 100.0%")
    window._set_model_download_progress(1, 2, "beta:1b", "25.0%")
    if abs(window.download_progress.get_fraction() - 0.625) > 0.001:
        raise AssertionError("The overall progress does not add up the work of the different models")
    window._set_model_download_progress(1, 2, "beta:1b", "success 100.0%")
    if (abs(window.download_progress.get_fraction() - 1.0) > 0.001
            or "100%" not in window.download_progress_text.get_text()
            or "2/2" not in window.download_progress_text.get_text()):
        raise AssertionError("The download bar does not reach 100% when all the models are finished")
    info_after_download_progress = window.model_info_buffer.get_text(
        window.model_info_buffer.get_start_iter(), window.model_info_buffer.get_end_iter(), True
    )
    if info_after_download_progress != info_before_download_progress:
        raise AssertionError("The download events pollute the details of the selected models")
    window._layout_footer()
    if window.download_progress_row.get_visible() or window.progress_row.get_visible():
        raise AssertionError("A progress bar is shown although nothing runs")

    # Simulate the per-model completion callback: Installed and Run must update before the batch ends.
    window._model_step_done("gemma3:4b", "pull", {"gemma3:4b": {"digest": "sha256:probe", "size": 1, "modified": "now"}})
    gemma_row = next(row for row in window.catalog_store if str(row[2]) == "gemma3:4b")
    if str(gemma_row[7]) != "Yes" or not any(str(row[2]) == "gemma3:4b" for row in window.run_store):
        raise AssertionError("Installed / Run is not refreshed as soon as one model is finished")
    history_before_rm = {str(item.get("model_name")) for item in window.db.results(latest_only=True)}
    window._model_step_done("gemma3:4b", "rm", {})
    if any(str(row[2]) == "gemma3:4b" for row in window.run_store):
        raise AssertionError("A removal does not take the model out of Run at once")
    # Removing a model must never erase its test history.
    history_after_rm = {str(item.get("model_name")) for item in window.db.results(latest_only=True)}
    if "gemma3:4b" not in history_after_rm or history_after_rm != history_before_rm:
        raise AssertionError(f"The removal changed the history: {history_before_rm} → {history_after_rm}")
    if "gemma3:4b" not in window.db.tested_models() or "gemma3:4b" not in window.tested_models:
        raise AssertionError("The removal lost the Tested state of the model")
    gemma_row = next(row for row in window.catalog_store if str(row[2]) == "gemma3:4b")
    if str(gemma_row[7]) != "No" or str(gemma_row[8]) != "Yes":
        raise AssertionError("Catalogue after a removal: Installed must be No and Tested stay Yes")
    window.installed = {"gemma3:4b": {}, "llama3.2:3b": {}, "lfm3:1.7b": {}}
    window._populate_catalog()
    window._populate_run_models()
    if next(str(row[9]) for row in window.run_store if str(row[2]) == "gemma3:4b") != "Yes":
        raise AssertionError("A reinstalled model does not get Tested = Yes back in Run")

    window.log("Internal check of the application")
    after_app_log = window.run_buffer.get_text(
        window.run_buffer.get_start_iter(), window.run_buffer.get_end_iter(), True
    )
    activity_log = window.technical_buffer.get_text(
        window.technical_buffer.get_start_iter(), window.technical_buffer.get_end_iter(), True
    )
    if after_app_log != sample_progress:
        raise AssertionError(f"The internal messages of the application pollute Benchmark output: {after_app_log!r} != {sample_progress!r}")
    if "Internal check of the application" not in activity_log or "45/73" in activity_log:
        raise AssertionError("Activity log must hold the dated actions, without copying the output of the engine")
    persisted_log = llb_app.ACTIVITY_LOG_FILE.read_text(encoding="utf-8")
    if "Internal check of the application" not in persisted_log:
        raise AssertionError("Activity log does not keep the actions after a restart")
    if "Internal check of the application" not in window._load_activity_log():
        raise AssertionError("Activity log does not load the archived actions again")
    window.log("Order of the log — action A")
    window.log("Order of the log — action B")
    live_activity = window.technical_buffer.get_text(
        window.technical_buffer.get_start_iter(), window.technical_buffer.get_end_iter(), True
    )
    loaded_activity = window._load_activity_log()
    if live_activity.index("Order of the log — action B") > live_activity.index("Order of the log — action A"):
        raise AssertionError("Activity log does not put the new actions at the top")
    if loaded_activity.index("Order of the log — action B") > loaded_activity.index("Order of the log — action A"):
        raise AssertionError("Activity log does not load the lines most recent first")

    window._refresh_test_details(reset_page=True)
    detail_summary = window.detail_status.get_text()
    if "results with these filters" not in detail_summary or "size of the database" not in detail_summary:
        raise AssertionError(f"The summary of the individual results does not have the expected form: {detail_summary!r}")

    assert_selected_row_highlight(window.run_tree, "Run")
    assert_selected_row_highlight(window.catalog_tree, "Catalogue")

    for catalog_row in window.catalog_store:
        catalog_row[0] = False
    window.catalog_tree.get_selection().unselect_all()
    window._update_catalog_actions()
    if window._selected_catalog_rows():
        raise AssertionError("Highlighting a row is mistaken for its tick box")
    if is_green(window.uninstall_button):
        raise AssertionError("Remove is green without a ticked box")
    message_capture = []
    original_message = window.message
    window.message = lambda title, body, error=False: message_capture.append((title, body, error))
    try:
        window.uninstall_selected()
    finally:
        window.message = original_message
    if not message_capture or "No model" not in message_capture[0][0]:
        raise AssertionError("Without a ticked box, the removal does not say that one must be ticked")
    candidate_index = next((i for i, row in enumerate(window.catalog_store) if row[2] == "gemma3:4b"), None)
    if candidate_index is None:
        raise AssertionError("The synthetic model to tick is missing from the catalogue")
    window.catalog_store[candidate_index][7] = "Yes"
    store_path = Gtk.TreePath.new_from_indices([candidate_index])
    filter_path = window.catalog_filter.convert_child_path_to_path(store_path)
    sorted_path = window.catalog_sort.convert_child_path_to_path(filter_path)
    window._toggle_catalog_model(None, str(sorted_path))
    if [row[2] for row in window._selected_catalog_rows()] != ["gemma3:4b"]:
        raise AssertionError("The Selection box alone must define the list of the ticked models")
    if not is_green(window.uninstall_button):
        raise AssertionError("Remove is not shown as active when an installed model is ticked")
    window._toggle_catalog_model(None, str(sorted_path))
    if window._selected_catalog_rows() or is_green(window.uninstall_button):
        raise AssertionError("Remove stays active after the model is unticked")

    if not window.refresh_models_button.get_tooltip_text():
        raise AssertionError("Refresh the installed models has no tooltip")
    for button in (window.refresh_models_button, window.select_all_button, window.metric_help_button,
                   window.update_button, window.self_check_button):
        if not button.get_sensitive() or not is_green(button):
            raise AssertionError(f"A button that is always available is not green: {button.get_label()}")
    # Run tab (1.17.0): the running of the queue is checked by gui_queue_probe.py; here, its state at rest.
    queue_titles = [column.get_title() for column in window.queue_tree.get_columns()]
    if queue_titles != ["No.", "Model / tag", "State", "Progress", "Time left", "Expected end", "Result or note"]:
        raise AssertionError(f"Wrong columns in the queue: {queue_titles}")
    for button in (window.run_button, window.stop_after_button, window.stop_button, window.queue_up_button,
                   window.queue_down_button, window.queue_remove_button, window.queue_retry_button,
                   window.queue_clear_button, window.queue_add_button, window.queue_next_button):
        if button.get_sensitive() or is_green(button):
            raise AssertionError(f"Button active with an empty queue and nothing ticked: {button.get_label()}")
        if not button.get_tooltip_text():
            raise AssertionError(f"Button of the queue without a tooltip: {button.get_label()}")
    if not window.queue_status.get_text().startswith("Queue empty"):
        raise AssertionError(f"The empty queue does not say what to do: {window.queue_status.get_text()}")
    if not is_green(window.refresh_catalog_button):
        raise AssertionError("Refresh catalogue + Ollama is not green")
    catalog_tags = {row[2] for row in window.catalog_store}
    for name in ("granite4.2:3b", "nemotron-3-nano:4b", "nemotron-mini:4b",
                 "aya-expanse:8b", "qwen2.5-coder:7b", "deepseek-coder:1.3b",
                 "deepseek-coder:6.7b", "qwen2.5:7b", "qwen3.5:9b"):
        if name not in catalog_tags:
            raise AssertionError(f"The catalogue of the window does not show {name}")
    if any(row[0] for row in window.run_store):
        raise AssertionError("Some models are ticked beforehand in Run")
    window.run_store[0][0] = True
    window._update_run_actions()
    for button in (window.queue_add_button, window.queue_next_button):
        if not button.get_sensitive() or not is_green(button):
            raise AssertionError(f"One ticked model must be enough: {button.get_label()}")
    if window.run_button.get_sensitive():
        raise AssertionError("Start the queue is active although the queue is empty")
    window.run_store[0][0] = False
    window._update_run_actions()
    window.select_all_run_models()
    if not all(row[0] for row in window.run_store) or not is_green(window.select_all_button):
        raise AssertionError("Select all does not select all the models or is not green")
    if window.select_all_button.get_label() != "Select none":
        raise AssertionError("The button does not become Select none when all the boxes are ticked")
    window.select_all_run_models()
    if any(row[0] for row in window.run_store) or window.select_all_button.get_label() != "Select all":
        raise AssertionError("The button does not untick everything or does not become Select all again")
    window.select_all_run_models()
    window._toggle_run_model(None, "0")
    if window.select_all_button.get_label() != "Select all":
        raise AssertionError("Unticking a box by hand does not bring back the label Select all")
    if not window.run_tree.get_selection().get_selected_rows()[1]:
        raise AssertionError("The Selection box does not highlight its whole row")
    window.select_all_run_models()
    window._set_busy(True)
    if window.run_button.get_sensitive() or window.self_check_button.get_sensitive() or window.update_button.get_sensitive():
        raise AssertionError("The competing actions stay available during an operation")
    if window.stop_button.get_sensitive() or is_green(window.stop_button):
        raise AssertionError("Stop now is active outside the queue, during the self-check")
    window._set_busy(False)
    if not window.self_check_button.get_sensitive() or not window.update_button.get_sensitive():
        raise AssertionError("The actions of Version are not active again after the operation")
    if not window.documentation_toc_buttons or any(not is_green(button) for button in window.documentation_toc_buttons):
        raise AssertionError("The buttons of the Information contents are not green")
    # End of a test: _benchmark_done calls refresh_results, which must turn Tested to Yes in Run without
    # touching the ticked boxes; deleting this test from the history turns it back to No.
    run_checks_before = {str(row[2]): bool(row[0]) for row in window.run_store}
    with window.db.connect() as sql:
        sql.execute(
            "INSERT INTO benchmark_runs(run_id,run_date,llb_version,engine_version,status,models_json,out_dir,source,system_json) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            ("probe-tested-run", "2026-12-17T11:00:00", llb_app.APP_VERSION, "1.2.0", "completed",
             '["lfm3:1.7b"]', "/nonexistent/probe-tested-run", "llb", "{}")
        )
        sql.execute("INSERT INTO benchmark_results(run_id,model_name) VALUES(?,?)", ("probe-tested-run", "lfm3:1.7b"))
    window.refresh_results()
    if next(str(row[9]) for row in window.run_store if str(row[2]) == "lfm3:1.7b") != "Yes":
        raise AssertionError("A finished test does not update the Tested column of Run")
    # The same model tested again with the same engine: only its score changes, and it must follow in both tabs.
    with window.db.connect() as sql:
        sql.execute("UPDATE benchmark_results SET composite=0.425 WHERE run_id='probe-tested-run'")
    window.refresh_results()
    followed = [row[column] for store, column in ((window.run_store, 11), (window.catalog_store, 14))
                for row in store if row[2] == "lfm3:1.7b"]
    if followed != [llb_app.score_text(42.5)] * 2:
        raise AssertionError(f"A new score does not reach Run and LLM: {followed}")
    if {str(row[2]): bool(row[0]) for row in window.run_store} != run_checks_before:
        raise AssertionError("Refreshing Tested changed the ticked boxes of Run")

    # Filters Tested and Test engine of the installed models (1.18.0): gemma and llama up to date, lfm3 from an older engine.
    if next(row[10] for row in window.run_store if row[2] == "lfm3:1.7b") != "1.2.0":
        raise AssertionError("A test of an older engine does not show its version in Run")
    if next(row[14] for row in window.results_store if row[0] == "lfm3:1.7b") != "1.2.0":
        raise AssertionError("A test of an older engine does not show its version alone in the Overview")
    window.installed["qwen2.5:7b"] = {}
    window._populate_run_models()
    recent, old, never = {"gemma3:4b", "llama3.2:3b"}, {"lfm3:1.7b"}, {"qwen2.5:7b"}
    for tested, engine, expected in (("all", "all", recent | old | never), ("yes", "all", recent | old), ("no", "all", never),
                                     ("all", "yes", recent), ("all", "no", old | never), ("yes", "no", old), ("no", "yes", set())):
        select_combo(window.run_tested_filter, tested)
        select_combo(window.run_engine_filter, engine)
        shown = {row[2] for row in window.run_sort}
        if shown != expected:
            raise AssertionError(f"Filters Tested={tested}, Test engine={engine}: {shown} instead of {expected}")
    if window.select_all_button.get_sensitive():
        raise AssertionError("Select all is active on an empty table")
    # Select all and the box only touch the rows shown; hiding a row unticks it.
    select_combo(window.run_tested_filter, "yes")
    select_combo(window.run_engine_filter, "no")
    for row in window.run_store:
        row[0] = False
    window.select_all_run_models()
    if {row[2] for row in window.run_store if row[0]} != old or window.select_all_button.get_label() != "Select none":
        raise AssertionError("Select all ticks models hidden by the filters")
    window._toggle_run_model(None, "0")
    if window._selected_run_models():
        raise AssertionError("The box of a filtered table does not match its row")
    window._toggle_run_model(None, "0")
    select_combo(window.run_engine_filter, "yes")
    if window._selected_run_models() or any(row[0] for row in window.run_store):
        raise AssertionError("A model hidden by a filter stays ticked")
    select_combo(window.run_engine_filter, "all")
    # A test that ends changes the filter row at once.
    select_combo(window.run_tested_filter, "no")
    window.tested_models = {**window.tested_models, "qwen2.5:7b": llb_app.ENGINE_VERSION}
    window._update_run_tested_column()
    if len(window.run_sort):
        raise AssertionError("A model that has just been tested stays among the never tested ones")
    select_combo(window.run_tested_filter, "all")
    del window.installed["qwen2.5:7b"]
    window._populate_run_models()
    window.db.delete_run("probe-tested-run")
    window.refresh_results()
    if next(str(row[9]) for row in window.run_store if str(row[2]) == "lfm3:1.7b") != "No":
        raise AssertionError("Deleting a test from the history does not turn Tested back to No in Run")
    if any(row[column] for store, column in ((window.run_store, 11), (window.catalog_store, 14))
           for row in store if row[2] == "lfm3:1.7b"):
        raise AssertionError("Deleting a test from the history leaves its score in Run or LLM")

    # Models that do not write text (2.2.1): not offered in LLM, unless installed. Run lists every installed model
    # (2.2.3): such a model can be uninstalled there, but not tested. The size of a model never hides it.
    def offered():
        window._populate_catalog()
        return {str(row[2]): row for row in window.catalog_store}

    decision, listed = "kev:4b-q4_K_M", offered()
    if decision in listed or decision not in {item["name"] for item in window.catalog}:
        raise AssertionError("LLM offers a model that Ollama refuses to talk with")
    if {item["name"] for item in window.catalog if not item.get("no_chat")} != set(listed):
        raise AssertionError("LLM hides models that can be tested")
    installed_before = dict(window.installed)
    window.installed[decision] = {"capabilities": ["decision"]}
    listed = offered()
    window._populate_run_models()
    run_names = {str(row[2]) for row in window.run_store}
    if decision not in listed or listed[decision][7] != "Yes":
        raise AssertionError("An installed model that cannot be tested can no longer be removed in LLM")
    if run_names != set(window.installed):
        raise AssertionError(f"Run does not list every installed model: {run_names}")
    if window.run_uninstall_button.get_sensitive():
        raise AssertionError("Uninstall is active in Run without a ticked box")
    warnings, removals = [], []
    window.message = lambda title, body, *_rest: warnings.append(f"{title} {body}")
    window._uninstall = removals.append
    try:
        for ticked in ({decision}, {decision, "gemma3:4b"}):
            for row in window.run_store:
                row[0] = row[2] in ticked
            window._update_run_actions()
            if not all(button.get_sensitive() for button in (window.queue_add_button, window.run_uninstall_button)):
                raise AssertionError("A model that cannot be tested must not grey out the buttons of Run")
            window.run_uninstall_button.clicked()
            window.queue_add_button.clicked()
    finally:
        del window.message, window._uninstall
    if [set(names) for names in removals] != [{decision}, {decision, "gemma3:4b"}]:
        raise AssertionError(f"Uninstall of Run does not act on the ticked models: {removals}")
    if len(warnings) != 2 or not all("cannot be tested" in text and decision in text for text in warnings) \
            or "gemma3:4b" in warnings[1]:
        raise AssertionError(f"No clear warning for a model that cannot be tested: {warnings}")
    if [item["model"] for item in window.queue.items] != ["gemma3:4b"]:
        raise AssertionError(f"The queue takes a model that cannot be tested, or not the others: {window.queue.items}")
    window.queue.remove([item["id"] for item in window.queue.items])
    window._refresh_queue()
    window.installed = installed_before
    window._populate_run_models()
    window._populate_catalog()

    # RAM and Release sliders of the LLM tab (after the measurement above, which they would distort).
    def ram_of(row):
        return float(row[5].split()[0].replace(",", "."))

    def pump_events():
        for _ in range(4):
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            time.sleep(0.02)

    def saved_preferences():
        return json.loads(llb_app.PREFERENCES_FILE.read_text(encoding="utf-8"))

    def drag(slider, from_index, to_x):
        slider._on_press(slider, SimpleNamespace(button=1, x=slider.x_for(from_index)))
        slider._on_motion(slider, SimpleNamespace(x=to_x))
        slider._on_release(slider, SimpleNamespace(button=1, x=to_x))
        pump_events()

    def visible_ram():
        return [ram_of(row) for row in window.catalog_filter]

    page_before = window.notebook.get_current_page()
    window.notebook.set_current_page(1)
    pump_events()
    slider = window.catalog_ram_range
    stops = slider.stops
    total = len(window.catalog_store)
    if stops[-1] < max(ram_of(row) for row in window.catalog_store) or slider.values() != (0, stops[-1]):
        raise AssertionError("The RAM slider does not cover the whole range 0 – biggest model at start")
    if len(visible_ram()) != total:
        raise AssertionError("The RAM slider hides models on its full range")
    if slider.get_allocated_width() < 200:
        raise AssertionError("The RAM slider is too narrow to be used")
    drag(slider, slider.high, slider.x_for(stops.index(4)))
    rams = visible_ram()
    if not rams or len(rams) >= total or max(rams) > 4 or slider.values() != (0, 4):
        raise AssertionError("The filter RAM max does not work")
    if saved_preferences().get("catalog_ram_max") != 4 or "catalog_ram_min" in saved_preferences():
        raise AssertionError("The setting RAM max is not saved")
    drag(slider, slider.low, slider.x_for(stops.index(2)))
    rams = visible_ram()
    if not rams or min(rams) < 2 or max(rams) > 4 or window.catalog_ram_value.get_text() != "2 – 4 GB":
        raise AssertionError("The filter RAM min does not work")
    if (saved_preferences().get("catalog_ram_min"), saved_preferences().get("catalog_ram_max")) != (2, 4):
        raise AssertionError("The range RAM min – max is not saved")
    drag(slider, slider.low, slider.get_allocated_width())
    if slider.low != slider.high:
        raise AssertionError("The RAM min handle can go beyond the RAM max handle")
    slider.active = "low"
    slider._on_key(slider, SimpleNamespace(keyval=Gdk.KEY_Left))
    if slider.values() != (3, 4):
        raise AssertionError("The RAM slider does not answer the keyboard")
    slider._on_key(slider, SimpleNamespace(keyval=Gdk.KEY_Home))
    slider._on_key(slider, SimpleNamespace(keyval=Gdk.KEY_Up))
    slider._on_key(slider, SimpleNamespace(keyval=Gdk.KEY_End))
    pump_events()
    if len(visible_ram()) != total or {"catalog_ram_min", "catalog_ram_max"} & set(saved_preferences()):
        raise AssertionError("The RAM slider brought back to its ends does not remove the bounds")

    def visible_ages():
        return [llb_app.release_age_days(row[9]) for row in window.catalog_filter]

    release = window.catalog_release_range
    release_stops = release.stops
    known_ages = [age for age in (llb_app.release_age_days(row[9]) for row in window.catalog_store) if age is not None]
    if release.values() != (0, release_stops[-1]) or release_stops[-1] < max(known_ages):
        raise AssertionError("The Release slider does not cover the whole range at start")
    if release.get_allocated_width() < 200:
        raise AssertionError("The Release slider is too narrow to be used")
    drag(release, release.high, release.x_for(release_stops.index(365)))
    ages = visible_ages()
    if not ages or None in ages or max(ages) > 365 or len(ages) >= total:
        raise AssertionError("The filter Release max does not work")
    drag(release, release.low, release.x_for(release_stops.index(60)))
    ages = visible_ages()
    if not ages or min(ages) < 60 or max(ages) > 365 or window.catalog_release_value.get_text() != "2 mo – 1 y":
        raise AssertionError("The filter Release min does not work")
    if (saved_preferences().get("catalog_release_min"), saved_preferences().get("catalog_release_max")) != (60, 365):
        raise AssertionError("The Release range is not saved")
    drag(release, release.high, release.get_allocated_width())
    drag(release, release.low, 0)
    if len(visible_ram()) != total or {"catalog_release_min", "catalog_release_max"} & set(saved_preferences()):
        raise AssertionError("The Release slider brought back to its ends does not remove the bounds")

    # RAM and Release sliders of the chart (1.17.0): same gestures, applied to the tested models only.
    window.notebook.set_current_page(2)
    window.history_notebook.set_current_page(1)
    pump_events()

    def charted():
        return {point["model"] for point in window.history_chart_points}

    everything = charted()
    facts = {name: window._chart_range_values(window._model_metadata(name)) for name in everything}
    if len(everything) < 2:
        raise AssertionError(f"The chart does not show the models of the fixture: {everything}")
    for name in ("chart_ram", "chart_release"):
        chart_slider = getattr(window, f"{name}_range")
        values = {model: fact[name] for model, fact in facts.items()}
        if chart_slider.values() != (0, chart_slider.stops[-1]) or chart_slider.stops[-1] < max(values.values()):
            raise AssertionError(f"{name} does not cover all the tested models at first")
        if chart_slider.get_allocated_width() < 150:  # two sliders share the row of the filters
            raise AssertionError(f"{name} is too narrow to be used: {chart_slider.get_allocated_width()}")
        # The last stop that leaves out the biggest (or the oldest) of the tested models.
        limit = max(stop for stop in chart_slider.stops if stop < max(values.values()))
        drag(chart_slider, chart_slider.high, chart_slider.x_for(chart_slider.stops.index(limit)))
        if charted() != {model for model, value in values.items() if value <= limit}:
            raise AssertionError(f"{name} max = {limit} does not filter the chart: {charted()}; {values}")
        if saved_preferences().get(f"{name}_max") != limit or f"{name}_min" in saved_preferences():
            raise AssertionError(f"The setting {name} max is not saved")
        drag(chart_slider, chart_slider.high, chart_slider.get_allocated_width())
        floor = min(stop for stop in chart_slider.stops if stop > min(values.values()))
        drag(chart_slider, chart_slider.low, chart_slider.x_for(chart_slider.stops.index(floor)))
        if charted() != {model for model, value in values.items() if value >= floor}:
            raise AssertionError(f"{name} min = {floor} does not filter the chart: {charted()}; {values}")
        drag(chart_slider, chart_slider.low, 0)
        if charted() != everything or {f"{name}_min", f"{name}_max"} & set(saved_preferences()):
            raise AssertionError(f"{name} brought back to its ends does not remove the bounds")
    window.history_notebook.set_current_page(0)
    window.notebook.set_current_page(page_before)
    pump_events()


    try:
        xid = window.get_window().get_xid()
        wm_class = subprocess.run(
            ["xprop", "-id", hex(xid), "WM_CLASS"],
            capture_output=True, text=True, check=True
        ).stdout
        if '"local-llm-bench", "LocalLLMBench"' not in wm_class:
            raise AssertionError("The GTK WM_CLASS does not match StartupWMClass: " + wm_class)
        desktop_path = Path.home() / ".local/share/applications/local-llm-bench.desktop"
        desktop = configparser.ConfigParser(interpolation=None)
        if not desktop.read(desktop_path, encoding="utf-8"):
            raise AssertionError("No desktop launcher after install.sh")
        entry = desktop["Desktop Entry"]
        if entry.get("StartupWMClass") not in wm_class:
            raise AssertionError("The StartupWMClass of the menu does not match the GTK WM_CLASS")
        if str(ROOT / "llb_app.py") not in entry.get("Exec", ""):
            raise AssertionError("The launcher does not point to the current folder")
        menu_icon = Path(entry.get("Icon", ""))
        if not menu_icon.is_absolute() or not menu_icon.is_file():
            raise AssertionError("The launcher does not refer to a real PNG file")
        if menu_icon.read_bytes() != (ROOT / "assets/icons/local-llm-bench-256.png").read_bytes():
            raise AssertionError("The PNG of the menu differs from the source icon")
        if not window.get_icon_list():
            raise AssertionError("The GTK window gives no icon to the window manager")
        icon_svg = (ROOT / "assets/local-llm-bench-v4.svg").read_text(encoding="utf-8")
        if 'stop-color="#101b2a"' not in icon_svg or 'stroke="#4ecfc4"' not in icon_svg or 'fill="url(#bar)"' not in icon_svg:
            raise AssertionError("The current identity (neural network + bar chart on dark blue) is missing")
        if "596168" in icon_svg or "ffffff" in icon_svg or "gear" in icon_svg.casefold():
            raise AssertionError("The former identity (grey wheel on white) is still there")
        window_icons = window.get_icon_list()
        icon_sizes = {pixbuf.get_width() for pixbuf in window_icons}
        if not {16, 32, 48, 64, 128, 256}.issubset(icon_sizes):
            raise AssertionError(f"The window did not get the pixbufs of every size: {icon_sizes}")
        icon_pixbuf = max(window_icons, key=lambda pixbuf: pixbuf.get_width())
        pixels = icon_pixbuf.get_pixels()
        channels, stride = icon_pixbuf.get_n_channels(), icon_pixbuf.get_rowstride()
        scale = icon_pixbuf.get_width() / 128
        def icon_pixel(x, y):
            offset = int(y * scale) * stride + int(x * scale) * channels
            return tuple(pixels[offset:offset+3])
        background = icon_pixel(32, 8)
        chart_bar = icon_pixel(108, 60)
        if max(background) > 90 or not (chart_bar[1] > 100 and chart_bar[2] > 90):
            raise AssertionError(f"The GTK pixbuf does not show the dark and turquoise icon: {background}, {chart_bar}")

        for table_name, tree in (
            ("Run", window.run_tree),
            ("Catalogue", window.catalog_tree),
            ("Overview", window.results_tree),
            ("Details", window.test_detail_tree),
        ):
            if not tree.get_headers_visible():
                raise AssertionError(f"The headers of table {table_name} are hidden")
            for column in tree.get_columns()[1:]:
                header = column.get_widget()
                if header is None or not header.get_tooltip_text():
                    raise AssertionError(
                        f"Tooltip missing in table {table_name}: {column.get_title()}"
                    )
        summary_tips = {
            column.get_title(): column.get_widget().get_tooltip_text()
            for column in window.results_tree.get_columns() if column.get_widget()
        }
        for title in (*llb_app.SCORE_COLUMNS, "Generation tok/s"):
            if not summary_tips.get(title):
                raise AssertionError(f"Tooltip missing in the overview: {title}")
        # The current calculation only: no history of the formulas in the tooltips.
        for title, tip in summary_tips.items():
            if re.search(r"\b[12]\.\d+\.\d+\b|composite|reanaly", tip):
                raise AssertionError(f"The tooltip of {title} tells the history of the versions: {tip}")
        for column in window.results_tree.get_columns():
            if column.get_title() not in llb_app.SCORE_COLUMNS:
                continue
            if (abs(column.get_cells()[0].get_property("xalign") - 0.5) > 0.01
                    or abs(column.get_widget().get_xalign() - 0.5) > 0.01):
                raise AssertionError(f"Column {column.get_title()} is not centred")
        if not window.metric_help_button.get_tooltip_text():
            raise AssertionError("The help button on the figures has no tooltip")
        for widget in (window.chart_x_axis, window.chart_y_axis, window.chart_type):
            if not widget.get_tooltip_text():
                raise AssertionError("Tooltip missing on a control of the chart")
        def applied_tags(buffer):
            names = set()
            for offset in range(buffer.get_char_count()):
                names.update(tag.get_property("name")
                             for tag in buffer.get_iter_at_offset(offset).get_tags())
            return names

        description_text = window.description_buffer.get_text(
            window.description_buffer.get_start_iter(),
            window.description_buffer.get_end_iter(), True
        )
        version_text = window.version_buffer.get_text(
            window.version_buffer.get_start_iter(),
            window.version_buffer.get_end_iter(), True
        )
        changelog_disk = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        if not next((line for line in changelog_disk.splitlines() if line.startswith("## ")), "").startswith(
                f"## {llb_app.APP_VERSION} — "):
            raise AssertionError(f"The history of the versions does not start with the installed version {llb_app.APP_VERSION}")
        if "llb-h2" not in applied_tags(window.description_buffer):
            raise AssertionError("The sections of the documentation are not formatted")
        if "llb-h2" not in applied_tags(window.version_buffer):
            raise AssertionError("The sections of the changelog are not formatted")
        tag_table = window.description_buffer.get_tag_table()
        font_sizes = {
            name: tag_table.lookup(f"llb-{name}").get_property("size")
            for name in ("h1", "h2", "h3", "body", "bullet")
        }
        if not (font_sizes["h1"] > font_sizes["h2"] > font_sizes["h3"] > font_sizes["body"]):
            raise AssertionError(f"Wrong hierarchy of the title sizes: {font_sizes}")
        if font_sizes["bullet"] < font_sizes["body"]:
            raise AssertionError(f"Text of the bullets too small: {font_sizes}")
        if hasattr(window, "results_summary"):
            raise AssertionError("The redundant count line is back under the History title")
        if hasattr(window, "chart_status"):
            raise AssertionError("The redundant hint is back under the filters of the chart")
        if description_text.lstrip().startswith("Description of the tests"):
            raise AssertionError("The main title of the documentation is repeated in the scrolling area")
        if version_text.lstrip().startswith("Changelog"):
            raise AssertionError("The main title of the changelog is repeated in the scrolling area")
        required_toc = {"Overall organisation", "1. Speed", "4. System resource measurements",
                        "5. Statistical analysis and final score"}
        if not required_toc.issubset(set(window.documentation_toc)):
            raise AssertionError(f"Incomplete contents list: {window.documentation_toc}")
        if any("Judg" in heading or "Robust" in heading for heading in window.documentation_toc):
            raise AssertionError(f"The contents list still mentions a phase removed in 1.10.0: {window.documentation_toc}")

        class ScrollCapture:
            def __init__(self):
                self.iter = None

            def scroll_to_iter(self, iterator, *_args):
                self.iter = iterator.copy()

        original_description_view = window.description_view
        scroll_capture = ScrollCapture()
        window.description_view = scroll_capture
        window._scroll_document_to_heading(None, "1. Speed")
        if scroll_capture.iter is None:
            raise AssertionError("The link of the contents list does not find the section “1. Speed”")
        heading_start = scroll_capture.iter.copy()
        heading_start.set_line_offset(0)
        heading_end = heading_start.copy()
        heading_end.forward_to_line_end()
        heading_text = window.description_buffer.get_text(heading_start, heading_end, True).strip()
        if heading_text != "1. Speed":
            raise AssertionError(f"The contents list does not lead to the exact title: {heading_text!r}")
        window.description_view = original_description_view

        if window.chart_x_axis.get_active_id() != "quality":
            raise AssertionError("The default X axis is not the quality score")
        if window.chart_y_axis.get_active_id() != "gen_tps":
            raise AssertionError("The default Y axis is not the generation speed")
        expected_axes = ["Final score (%)", "Code score (%)", "Quality score (%)", "Reasoning score (%)",
                         "Instructions score (%)", "Speed score (%)", "Generation speed (tok/s)", "Prompt reading speed (tok/s)", "First-token latency (ms)",
                         "Average time of a test (s)"]
        for combo in (window.chart_x_axis, window.chart_y_axis):
            if [str(row[0]) for row in combo.get_model()] != expected_axes:
                raise AssertionError("The axes of the chart do not offer the six scores and the four measurements")
        if window.results_filter.iter_n_children(None) != 2:
            raise AssertionError("The overview does not show the two finished models")
        versions = {row[4] for row in window.results_store}
        engines = {row[14] for row in window.results_store}
        if versions != {llb_app.APP_VERSION}:
            raise AssertionError(f"Tool version missing or wrong: {versions}")
        if engines != {"Up to date"}:
            raise AssertionError(f"Engine version badly shown or mistaken for that of the tool: {engines}")
        if window.open_report_button.get_sensitive():
            raise AssertionError("Open the report is active without a selected row")
        result_path = Gtk.TreePath.new_from_indices([0])
        window.results_tree.get_selection().select_path(result_path)
        selected_rows = window.results_tree.get_selection().get_selected_rows()[1]
        if not selected_rows or not window._selected_result():
            raise AssertionError("The clicked row of the history does not look selected")
        if (window.delete_report_button.get_label() != "Delete the selected result…"
                or not window.delete_report_button.get_sensitive()):
            raise AssertionError("Delete the selected result is not visible and active after a selection")
        # Deleting from the database does not depend on an Ollama download.
        window.operation_busy = True
        window._sync_busy_actions()
        if not window.delete_report_button.get_sensitive():
            raise AssertionError("An Ollama download needlessly disables the deletion of the history")
        window.operation_busy = False
        window._sync_busy_actions()
        assert_selected_row_highlight(window.results_tree, "Overview")
        selected_report = window._selected_result()[10]
        if selected_report and Path(selected_report).exists():
            if not window.open_report_button.get_sensitive() or not window.open_report_button.get_style_context().has_class("suggested-action"):
                raise AssertionError("Open the report is not green after a row of the history is selected")
        if not window.metric_help_button.get_sensitive() or not window.metric_help_button.get_style_context().has_class("suggested-action"):
            raise AssertionError("The help on the figures is not green although it can always be clicked")
        code_columns = [column for column in window.results_tree.get_columns()
                        if column.get_title() == "Code"]
        if not code_columns:
            raise AssertionError("The Code column is missing from the Overview")
        code_header = code_columns[0].get_widget()
        if "13 programming tests" not in code_header.get_tooltip_text():
            raise AssertionError("The Code tooltip does not describe the tests taken into account")
        if any(str(row[15]) != "95.0%" for row in window.results_store if str(row[0]) == "gemma3:4b"):
            raise AssertionError("Code score not imported or wrong in the Overview")
        summary_titles = [column.get_title() for column in window.results_tree.get_columns()]
        if summary_titles[-7:-1] != ["Score", "Code", "Quality", "Reasoning", "Instructions", "Speed"]:
            raise AssertionError("The six scores do not follow each other in the Overview: " + ", ".join(summary_titles))
        # gemma3:4b: reasoning (60 + 80) / 2; instructions (100 + 0) / 2, long context included;
        # speed (40 + 100 + 100 + 100) / 4 = 85; score 0.5 × 95 + 0.1 × (92 + 70 + 50) + 0.2 × 85.
        # Values read in the cells shown, under the title of each column.
        shown = {}
        for row in window.results_sort:
            for column in window.results_tree.get_columns():
                if column.get_title() in llb_app.SCORE_COLUMNS:
                    column.cell_set_cell_data(window.results_sort, row.iter, False, False)
                    shown.setdefault(row[0], {})[column.get_title()] = column.get_cells()[0].get_property("text")
        if shown["gemma3:4b"] != {"Score": "85.7%", "Code": "95.0%", "Quality": "92.0%", "Reasoning": "70.0%",
                                  "Instructions": "50.0%", "Speed": "85.0%"}:
            raise AssertionError(f"Wrong scores in the Overview: {shown['gemma3:4b']}")
        # llama3.2:3b has no test of instructions: this score and the final score are unknown.
        if (shown["llama3.2:3b"]["Instructions"], shown["llama3.2:3b"]["Score"]) != ("—", "—"):
            raise AssertionError(f"A score without a test should be “—”: {shown['llama3.2:3b']}")
        # Each score column sorts on its own value; “—” comes before any score.
        sort_before = window.results_sort.get_sort_column_id()
        for column in window.results_tree.get_columns():
            title = column.get_title()
            if title not in llb_app.SCORE_COLUMNS:
                continue
            window.results_sort.set_sort_column_id(column.get_sort_column_id(), Gtk.SortType.ASCENDING)
            order = [row[0] for row in window.results_sort]
            wanted = sorted(shown, key=lambda model: -1.0 if shown[model][title] == "—" else float(shown[model][title][:-2]))
            if order != wanted:
                raise AssertionError(f"Column {title} does not sort by value: {order}")
        window.results_sort.set_sort_column_id(
            0 if sort_before[0] is None else sort_before[0], sort_before[1] or Gtk.SortType.ASCENDING)
        publisher_at = summary_titles.index("Publisher")
        if summary_titles[publisher_at + 1:publisher_at + 4] != ["Parameters", "Disk", "RAM"]:
            raise AssertionError("Parameters, Disk and RAM do not follow Publisher in the Overview: "
                                 + ", ".join(summary_titles))
        gemma_catalog = next(item for item in window.catalog if item["name"] == "gemma3:4b")
        for row in window.results_store:
            if str(row[0]) == "gemma3:4b" and (
                    row[17] != llb_app.format_parameters(gemma_catalog["parameters"])
                    or row[18] != llb_app.format_gb(gemma_catalog["disk_gb"])
                    or row[19] != llb_app.format_gb(gemma_catalog["ram_gb"])):
                raise AssertionError("Parameters / Disk / RAM of the Overview do not come from the catalogue")
        if llb_app.FINAL_FORMULA not in summary_tips["Score"]:
            raise AssertionError("The Score tooltip does not give the formula")
        for key, label in llb_app.SCORE_LABELS.items():
            if llb_app.SCORE_FORMULAS[key] not in summary_tips[label]:
                raise AssertionError(f"The {label} tooltip does not describe its calculation")
        if any("/100" in str(row[5]) for row in window.results_store):
            raise AssertionError("The suffix /100 is still shown in the Score value")

        select_combo(window.summary_category, "Code")
        visible = [row[0] for row in window.results_sort]
        if visible != ["gemma3:4b"]:
            raise AssertionError(f"The category filter of the Overview does not work: {visible}")
        select_combo(window.summary_category, "All")
        select_combo(window.summary_family, "Llama")
        visible = [row[0] for row in window.results_sort]
        if visible != ["llama3.2:3b"]:
            raise AssertionError(f"The family filter of the Overview does not work: {visible}")
        select_combo(window.summary_family, "All")
        select_combo(window.summary_publisher, "Google")
        visible = [row[0] for row in window.results_sort]
        if visible != ["gemma3:4b"]:
            raise AssertionError(f"The publisher filter of the Overview does not work: {visible}")

        # Each history sub-tab must have independent filter widgets and data.
        overall_point = next(point for point in window.history_chart_points if point["model"] == "gemma3:4b")
        select_combo(window.chart_category, "Code")
        chart_models = {point["model"] for point in window.history_chart_points}
        if chart_models != {"gemma3:4b"}:
            raise AssertionError(f"The category filter of the chart lets models through: {chart_models}")
        # The test type changes the points, not only the models shown.
        code_point = window.history_chart_points[0]
        measures = ("quality", "speed", "gen_tps", "prompt_tps", "ttft_ms", "wall_s", "code", "final")
        for point, wanted in ((overall_point, (92.0, 85.0, 20.0, 105.0, 250.0, 1.2, 95.0, 85.7)),
                              (code_point, (100.0, 74.7, 12.0, 100.0, None, 2.0, 95.0, 85.7))):
            values = tuple(None if point[key] is None else round(point[key], 1) for key in measures)
            if values != wanted or (point["x"], point["y"]) != (point["quality"], point["gen_tps"]):
                raise AssertionError(f"The test type does not update the chart correctly: {values}, expected {wanted}")
        labels = window.chart_metric_labels
        if (labels["quality"], labels["gen_tps"], labels["final"]) != (
                "Code score (%)", "Generation speed · Code (tok/s)", "Final score (%)"):
            raise AssertionError(f"The axes do not name the test type: {labels}")
        select_combo(window.chart_x_axis, "code")
        code_points = {point["model"]: point["x"] for point in window.history_chart_points}
        if code_points != {"gemma3:4b": 95.0}:
            raise AssertionError(f"The X axis Code score does not use the code score: {code_points}")
        # The type Maths also changes the axis of the reasoning score, to which it belongs.
        select_combo(window.chart_x_axis, "reasoning")
        select_combo(window.chart_category, "All")
        seen = [(next(p["x"] for p in window.history_chart_points if p["model"] == "gemma3:4b"),
                 window.chart_metric_labels["reasoning"])]
        select_combo(window.chart_category, "Maths")
        seen.append((next(p["x"] for p in window.history_chart_points if p["model"] == "gemma3:4b"),
                     window.chart_metric_labels["reasoning"]))
        if [(round(x, 1), label) for x, label in seen] != [(70.0, "Reasoning score (%)"), (60.0, "Maths score (%)")]:
            raise AssertionError(f"The test type does not change the axis of the reasoning score: {seen}")
        if window.chart_metric_labels["following"] != "Instructions score (%)":
            raise AssertionError("The type Maths renames a score it does not belong to")
        select_combo(window.chart_category, "Code")
        select_combo(window.chart_x_axis, "quality")
        if window.summary_family.get_active_text() != "All":
            raise AssertionError("The filter of the chart changed that of the Overview")
        select_combo(window.detail_category, "Code")
        if window.detail_total != 1:
            raise AssertionError(f"The filter of the details does not give one row: {window.detail_total}")
        select_combo(window.detail_family, "Llama")
        if window.detail_total != 0:
            raise AssertionError("The Family and Category filters of the details do not combine")
        select_combo(window.detail_category, "All")
        select_combo(window.detail_family, "All")
        select_combo(window.detail_publisher, "All")
        select_combo(window.detail_model, "All")
        select_combo(window.detail_phase, "All")
        window.detail_search.set_text("")
        window._refresh_test_details(reset_page=True)
        if window.test_detail_store.iter_n_children(None) < 1:
            raise AssertionError("The details show no row after the filters are reset")
        first_path = Gtk.TreePath.new_from_indices([0])
        window.test_detail_tree.get_selection().select_path(first_path)
        selected_id = window._selected_test_result_id()
        if selected_id is None or not window.delete_test_button.get_sensitive():
            raise AssertionError("Selecting a test does not enable its deletion")
        if not window.test_detail_tree.get_selection().get_selected_rows()[1]:
            raise AssertionError("The row of the selected test does not stay selected")
        assert_selected_row_highlight(window.test_detail_tree, "Details")

        # One exact visual identity per family: all family points and its legend
        # entry must have the same marker shape AND color.
        select_combo(window.chart_category, "All")
        original_points = window.history_chart_points
        window.history_chart_points = [
            dict(original_points[0], model="gemma3:1b", family="Gemma"),
            dict(original_points[1], model="gemma3:4b", family="Gemma"),
            dict(original_points[0], model="qwen3:4b", family="Qwen"),
        ]
        marker_calls = []
        original_marker = window._draw_chart_marker
        window._draw_chart_marker = (
            lambda _cr, _x, _y, _radius, shape, fill, *_rest:
            marker_calls.append((shape, fill))
        )
        try:
            window._draw_history_chart(window.history_chart, CairoStub())
        finally:
            window._draw_chart_marker = original_marker
        family_shapes = window.chart_family_shapes
        family_colors = window.chart_family_colors
        if (family_shapes["Gemma"], family_colors["Gemma"]) == (family_shapes["Qwen"], family_colors["Qwen"]):
            raise AssertionError("Two different families share the same look")
        expected = [
            (family_shapes[p["family"]], family_colors[p["family"]])
            for p in window.history_chart_points
        ]
        if expected[0] != expected[1] or expected[0] == expected[2]:
            raise AssertionError("Variants of one family, or different families, have the wrong look")
        if marker_calls[:len(expected)] != expected:
            raise AssertionError(f"The points do not match the legend exactly: {marker_calls} != {expected}")
        legend = marker_calls[len(expected):]
        for family in sorted({p["family"] for p in window.history_chart_points}, key=str.casefold):
            pair = (family_shapes[family], family_colors[family])
            if pair not in legend:
                raise AssertionError(f"Legend symbol missing for {family}: {pair}")
        window.history_chart_points = original_points
        chart_font_probe = CairoStub()
        window._draw_history_chart(window.history_chart, chart_font_probe)
        if not {14, 15, 16}.issubset(set(chart_font_probe.font_sizes)):
            raise AssertionError(f"Figures, legends and axes too small: {chart_font_probe.font_sizes}")

        # Render the chart through real Cairo as well as the deterministic stub.
        import cairo
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1000, 460)
        context = cairo.Context(surface)
        window._draw_history_chart(window.history_chart, context)
        surface.flush()
        if not any(surface.get_data()):
            raise AssertionError("The real Cairo rendering of the chart is empty")

        # Two charts, the scatter plot first: tooltip of the scatter plot, then the radar.
        if [row[0] for row in window.chart_type.get_model()] != ["Scatter plot", "Radar of the scores"] or (
                window.chart_type.get_active_id() != "scatter"):
            raise AssertionError("The chart does not offer the scatter plot, by default, and the radar")
        window._draw_history_chart(window.history_chart, CairoStub())
        if len(window.chart_point_positions) != len(window.history_chart_points):
            raise AssertionError("The points of the scatter plot are not all drawn")
        px, py, point = window.chart_point_positions[0]
        tooltip = FakeTooltip()
        if not window._chart_query_tooltip(window.history_chart, px, py, False, tooltip):
            raise AssertionError("No tooltip on the scatter plot")
        if point["model"] not in tooltip.text or "Family" not in tooltip.text or "Publisher" not in tooltip.text:
            raise AssertionError(f"Incomplete tooltip: {tooltip.text}")
        check_radar(window, llb_app)

        # Verify that the explanatory popup is callable and contains the definitions.
        dialog_capture = {}

        class DialogProbe:
            def __init__(self, **_kwargs):
                self.secondary = ""

            def format_secondary_text(self, value):
                self.secondary = value
                dialog_capture["secondary"] = value

            def run(self):
                return Gtk.ResponseType.CLOSE

            def destroy(self):
                pass

        original_dialog = llb_app.Gtk.MessageDialog
        try:
            llb_app.Gtk.MessageDialog = DialogProbe
            window._show_metric_help()
            help_text = dialog_capture.get("secondary", "")
        finally:
            llb_app.Gtk.MessageDialog = original_dialog
        for term in ("Score:", "Code:", "Quality:", "Reasoning:", "Instructions:", "Speed:", "Generation speed:", "First-token latency:", "Time:"):
            if term not in help_text:
                raise AssertionError(f"Definition missing from the help: {term}")

        # Persist resized widths independently for every table.
        width_cases = (
            ("queue", 0, window.queue_tree),
            ("run", 0, window.run_tree),
            ("catalog", 1, window.catalog_tree),
            ("summary", 2, window.results_tree),
            ("details", 2, window.test_detail_tree),
        )
        expected_widths = {}
        for index, (key, outer_page, tree) in enumerate(width_cases):
            window.notebook.set_current_page(outer_page)
            if key == "summary":
                window.history_notebook.set_current_page(0)
            elif key == "details":
                window.history_notebook.set_current_page(2)
            for _ in range(4):
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
            column_index = min(1, len(tree.get_columns()) - 1)
            column = tree.get_columns()[column_index]
            column.set_sizing(Gtk.TreeViewColumnSizing.FIXED)
            column.set_fixed_width(230 + index * 17)
            column.set_resizable(True)
            for _ in range(4):
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.02)
            # The width-change signal is debounced by the application.
            time.sleep(0.30)
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            saved_width = window.preferences.get("column_widths", {}).get(key, {}).get(str(column_index))
            if not saved_width:
                raise AssertionError(f"The column width is not saved for {key}")
            expected_widths[key] = (column_index, int(saved_width))

        # Persist a distinct sort column and direction for each of the four tables.
        sort_cases = (
            (window.run_sort, "run", 2, Gtk.SortType.DESCENDING),
            (window.catalog_sort, "catalog", 5, Gtk.SortType.ASCENDING),
            (window.results_sort, "summary", 6, Gtk.SortType.DESCENDING),
            (window.test_detail_sort, "details", 4, Gtk.SortType.ASCENDING),
        )
        for sortable, _key, column, order in sort_cases:
            sortable.set_sort_column_id(column, order)
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)
        preferences = json.loads(llb_app.PREFERENCES_FILE.read_text(encoding="utf-8"))
        for _sortable, key, column, order in sort_cases:
            expected_order = "desc" if order == Gtk.SortType.DESCENDING else "asc"
            actual = preferences.get("sort", {}).get(key, {})
            if actual.get("column") != column or actual.get("order") != expected_order:
                raise AssertionError(f"Sort order not saved ({key}): {actual}")

        window.catalog_ram_range.set_indices(window.catalog_ram_range.stops.index(1),
                                             window.catalog_ram_range.stops.index(8))
        window.catalog_release_range.set_indices(0, window.catalog_release_range.stops.index(730))
        window.chart_ram_range.set_indices(0, 2)
        expected_chart_range = window.chart_ram_range.bounds()
        # Recreate the full window from the same HOME and verify restored values.
        second = llb_app.MainWindow()
        second.show_all()
        for _ in range(6):
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
        for key, outer_page, _tree in width_cases:
            second.notebook.set_current_page(outer_page)
            if key == "summary":
                second.history_notebook.set_current_page(0)
            elif key == "details":
                second.history_notebook.set_current_page(2)
            for _ in range(12):
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.025)
            column_index, expected_width = expected_widths[key]
            restored_width = int({
                "queue": second.queue_tree,
                "run": second.run_tree,
                "catalog": second.catalog_tree,
                "summary": second.results_tree,
                "details": second.test_detail_tree
            }[key].get_columns()[column_index].get_width())
            if abs(restored_width - expected_width) > 2:
                raise AssertionError(
                    f"Column width not restored for {key}: {restored_width} != {expected_width}"
                )

        restored_rams = [float(row[5].split()[0].replace(",", ".")) for row in second.catalog_filter]
        if (second.catalog_ram_range.values() != (1, 8) or not restored_rams
                or min(restored_rams) < 1 or max(restored_rams) > 8):
            raise AssertionError("The filter RAM min – max is not restored after reopening")
        restored_ages = [llb_app.release_age_days(row[9]) for row in second.catalog_filter]
        if (second.catalog_release_range.values() != (0, 730) or not restored_ages
                or None in restored_ages or max(restored_ages) > 730):
            raise AssertionError("The Release filter is not restored after reopening")
        if second.chart_ram_range.bounds() != expected_chart_range:
            raise AssertionError(f"The RAM filter of the chart is not restored: {second.chart_ram_range.bounds()}")
        window.chart_ram_range.set_indices(0, len(window.chart_ram_range.stops) - 1)
        window.catalog_ram_range.set_indices(0, len(window.catalog_ram_range.stops) - 1)
        window.catalog_release_range.set_indices(0, len(window.catalog_release_range.stops) - 1)

        for key, paned in (("run-outputs", second.run_paned), ("run-queue", second.run_queue_paned),
                           ("llm", second.llm_paned),
                           ("history-summary", second.history_summary_paned),
                           ("history", second.history_paned)):
            expected_position = int(saved_panes[key])
            if abs(paned.get_position() - expected_position) > 2:
                raise AssertionError(
                    f"The separator {key} did not go back to its saved position: "
                    f"{paned.get_position()} != {expected_position}"
                )
        for _sortable, key, column, order in sort_cases:
            restored_sort = getattr(second, {
                "run": "run_sort", "catalog": "catalog_sort",
                "summary": "results_sort", "details": "test_detail_sort"
            }[key]).get_sort_column_id()
            if restored_sort[0] != column or restored_sort[1] != order:
                raise AssertionError(
                    f"Sort order not restored after reopening ({key}): {restored_sort}"
                )
        history_page = next(outer for key, outer, _tree in width_cases if key == "summary")
        remembered = check_filter_persistence(second, llb_app, Gtk, history_page)
        try:
            second.disconnect_by_func(Gtk.main_quit)
        except (AttributeError, TypeError):
            pass
        second.destroy()
        # Seed a dedicated final fixture after all filter/sort/persistence probes.
        # Earlier UI interactions may legitimately remove other synthetic rows;
        # the delete workflow must always receive one explicit, fresh report.
        delete_fixture = Path(llb_app.RUNS_DIR) / "gui-contract-delete-fixture"
        delete_fixture.mkdir(parents=True, exist_ok=True)
        (delete_fixture / "report.md").write_text(
            "# GUI delete fixture\n\n_Generated on 2026-12-17 10:05_\n",
            encoding="utf-8"
        )
        with (delete_fixture / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "gemma3:4b", "llama3.2:3b"])
            writer.writerow(["composite", 0.81, 0.77])
            writer.writerow(["quality_pct", 89, 83])
            writer.writerow(["gen_tps", 18, 14])
        with (delete_fixture / "raw.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "key": "gui-delete|gemma3:4b|delete-action-probe",
                "phase": "quality", "model": "gemma3:4b",
                "id": "delete-action-probe", "name": "delete-action-probe",
                "cat": "code", "score": 0.89, "wall": 1.4,
                "content": "synthetic answer to delete"
            }) + "\n")
        imported = window.db.record_folder(
            delete_fixture, llb_app.APP_VERSION, status="completed", engine_version=llb_app.ENGINE_VERSION
        )
        if imported < 1:
            raise AssertionError("The report used for the deletion was not imported")

        # Exercise the real delete button path, including the confirmation dialog,
        # then require the individual-test table and aggregate history to refresh.
        select_combo(window.detail_category, "All")
        select_combo(window.detail_family, "All")
        select_combo(window.detail_publisher, "All")
        select_combo(window.detail_model, "All")
        select_combo(window.detail_phase, "All")
        window.detail_search.set_text("")
        window._refresh_test_details(reset_page=True)
        if not any(str(row[3]) == "delete-action-probe" for row in window.test_detail_store):
            raise AssertionError(
                "The test result of this campaign is not visible in the table of the details"
            )
        delete_model = window.test_detail_tree.get_model()
        delete_iter = delete_model.get_iter_first()
        while delete_iter is not None and str(delete_model.get_value(delete_iter, 3)) != "delete-action-probe":
            delete_iter = delete_model.iter_next(delete_iter)
        if delete_iter is None:
            raise AssertionError("The row to delete cannot be selected")
        delete_path = delete_model.get_path(delete_iter)
        window.test_detail_tree.get_selection().select_path(delete_path)
        delete_id = window._selected_test_result_id()
        before_test_count = window.db.counts()["tests"]
        delete_dialog_seen = []
        class ConfirmDeleteDialog:
            def __init__(self, **_kwargs):
                pass
            def format_secondary_text(self, _value):
                pass
            def run(self):
                delete_dialog_seen.append(True)
                return Gtk.ResponseType.OK
            def destroy(self):
                pass
        original_dialog = llb_app.Gtk.MessageDialog
        try:
            llb_app.Gtk.MessageDialog = ConfirmDeleteDialog
            window.delete_selected_test()
        finally:
            llb_app.Gtk.MessageDialog = original_dialog
        if not delete_dialog_seen:
            raise AssertionError("Delete the selected test does not ask for a confirmation")
        for _ in range(120):
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            if window.db.counts()["tests"] < before_test_count:
                break
            time.sleep(0.02)
        if window.db.counts()["tests"] >= before_test_count:
            raise AssertionError("The confirmed button did not delete the test")
        if any(int(row[0]) == int(delete_id) for row in window.test_detail_store):
            raise AssertionError("The deleted test stays visible in the details")
        if window.delete_test_button.get_sensitive():
            raise AssertionError("Delete stays active after the deletion")

        # Overview deletion: one line = one model in one campaign (1.7.0). The confirmation
        # also offers the whole campaign; a re-import must not resurrect a deleted line.
        for combo in (window.summary_family, window.summary_publisher, window.summary_category):
            combo.set_active(0)      # “All”: filters left active above
        window.results_search.set_text("")
        window.refresh_results()
        if window.results_store.iter_n_children(None) < 1:
            raise AssertionError("The test campaign disappeared before the check of its deletion")
        window.history_notebook.set_current_page(0)
        first = [row for row in window.results_sort]
        fixture_run_id = str(first[0][11])
        campaign_details = window.db.run_details(fixture_run_id)
        folder_on_disk = Path(campaign_details["out_dir"])
        copy_run_id = "gui-contract-copy"
        window.db.record_folder(folder_on_disk, llb_app.APP_VERSION, status="completed", run_id=copy_run_id)

        def select_summary(run_id, model=None):
            window.refresh_results()
            for index, row in enumerate(window.results_sort):
                if str(row[11]) == run_id and (model is None or str(row[0]) == model):
                    window.results_tree.get_selection().select_path(Gtk.TreePath.new_from_indices([index]))
                    selected = window._selected_result()
                    if not selected or str(selected[11]) != run_id:
                        raise AssertionError("The Overview does not pass on the identifier of the selected campaign")
                    if not window.delete_report_button.get_sensitive():
                        raise AssertionError("The Delete button is not enabled after a selection")
                    return str(selected[0])
            raise AssertionError(f"Row of the Overview not found: {run_id} {model or ''}")

        def confirm_delete(response):
            seen = {"text": "", "buttons": []}

            class ConfirmRunDeleteDialog:
                def __init__(self, **kwargs):
                    seen["title"] = kwargs.get("text", "")
                def format_secondary_text(self, value):
                    seen["text"] = str(value)
                def add_button(self, label, _response):
                    seen["buttons"].append(label)
                def set_default_response(self, value):
                    seen["default"] = value
                def run(self):
                    return response
                def destroy(self):
                    pass
            original_dialog = llb_app.Gtk.MessageDialog
            try:
                llb_app.Gtk.MessageDialog = ConfirmRunDeleteDialog
                window.delete_report_button.clicked()
            finally:
                llb_app.Gtk.MessageDialog = original_dialog
            for _ in range(120):
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                if not window.history_delete_busy:
                    break
                time.sleep(0.02)
            if seen.get("default") != Gtk.ResponseType.CANCEL or "are kept" not in seen["text"]:
                raise AssertionError("The confirmation of the deletion is not safe (Cancel by default, files kept)")
            return seen

        def models_of(run_id):
            return {r["model_name"] for r in window.db.results(latest_only=False) if r["run_id"] == run_id}

        # 1) The whole campaign (copy with 2 models): the copy disappears, the original stays whole.
        select_summary(copy_run_id)
        seen = confirm_delete(Gtk.ResponseType.APPLY)
        if not any("the whole campaign (2 models)" in label for label in seen["buttons"]):
            raise AssertionError("The confirmation does not offer to delete the whole campaign")
        if "will take the place" not in seen["text"]:
            raise AssertionError("The confirmation does not announce the older result that replaces the row")
        if window.db.run_details(copy_run_id) is not None or len(models_of(fixture_run_id)) != 2:
            raise AssertionError("“Delete the whole campaign” did not delete exactly the chosen campaign")

        # 2) One row: only this model disappears from the campaign, even after another import.
        deleted_model = select_summary(fixture_run_id)
        seen = confirm_delete(Gtk.ResponseType.OK)
        remaining = models_of(fixture_run_id)
        if deleted_model in remaining or len(remaining) != 1 or window.db.run_details(fixture_run_id) is None:
            raise AssertionError("Delete the selected result does not delete exactly one row")
        if any(str(row[0]) == deleted_model and str(row[11]) == fixture_run_id for row in window.results_store):
            raise AssertionError("The deleted row stays visible in the Overview")
        window.db.record_folder(folder_on_disk, llb_app.APP_VERSION, status="completed")
        if models_of(fixture_run_id) != remaining:
            raise AssertionError("A deleted result comes back after its campaign folder is imported again")
        if any(row["model_name"] == deleted_model and row["run_id"] == fixture_run_id
               for row in window.db.test_results(model_names=[deleted_model])):
            raise AssertionError("The detailed tests of the deleted result stay in the history")

        # 3) Last row of the campaign: no “whole campaign” choice, the empty campaign is deleted.
        select_summary(fixture_run_id)
        seen = confirm_delete(Gtk.ResponseType.OK)
        if any("the whole campaign" in label for label in seen["buttons"]):
            raise AssertionError("“The whole campaign” is offered although only one model is left")
        if window.db.run_details(fixture_run_id) is not None:
            raise AssertionError("The campaign without any result left is not deleted")
        if not folder_on_disk.is_dir() or not (folder_on_disk / "raw.jsonl").exists():
            raise AssertionError("Deleting from the Overview erased raw files on the disk")
        if window.delete_report_button.get_sensitive():
            raise AssertionError("The delete button stays active without a selected result")
        final_log = window._load_activity_log()
        for expected in (f"Deletion of the campaign requested from the Overview · {copy_run_id}",
                         f"Deletion of the result requested from the Overview · {deleted_model} · {fixture_run_id}",
                         "empty campaign deleted"):
            if expected not in final_log:
                raise AssertionError("Deletion from the Overview not written in Activity log: " + expected)

        # Downloads (1.8.0): Cancel button, automatic stop, closing during a download, against a fake
        # Ollama server that sends endless events.
        import functools
        import llb_ollama
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class FakeOllama(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                model = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")["model"]
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                completed = 0
                try:
                    for _ in range(600):
                        time.sleep(0.03)
                        completed += 0 if model.startswith("frozen") else 40_000
                        self.wfile.write((json.dumps({"status": "pulling abc", "digest": "sha256:abc",
                                                      "total": 10**9, "completed": 10**6 + completed}) + "\n").encode())
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        fake_server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=fake_server.serve_forever, daemon=True).start()
        original_host, original_pull = llb_app.OLLAMA_HOST, llb_app.pull_model
        original_pause = llb_app.DOWNLOAD_RESUME_PAUSE
        reported = []
        original_message = window.message

        def wait_operation(target, limit=10.0):
            deadline = time.monotonic() + limit
            while target.operation_busy and time.monotonic() < deadline:
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.02)
            while Gtk.events_pending():
                Gtk.main_iteration_do(False)
            if target.operation_busy:
                raise AssertionError("The download did not stop")

        try:
            llb_app.OLLAMA_HOST = f"http://127.0.0.1:{fake_server.server_address[1]}"
            window.message = lambda title, body, error=False, action=None: reported.append((title, str(body), action))
            window.notebook.set_current_page(1)
            if window.cancel_download_button.get_visible():
                raise AssertionError("Cancel the download is visible without a download")
            window._model_operation(["endless:1b", "queued:1b"], "pull")
            for _ in range(60):
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.02)
            if not (window.cancel_download_button.get_visible() and window.cancel_download_button.get_sensitive()):
                raise AssertionError("Cancel the download is not offered during a download")
            if ("/s" not in window.download_progress_text.get_text()
                    or not window.download_progress.get_visible()
                    or window.download_progress.get_allocated_width() <= 1):
                raise AssertionError("The speed of the download is not shown in its own bar: "
                                     + window.download_progress_text.get_text())
            started_cancel = time.monotonic()
            window.cancel_download_button.clicked()
            wait_operation(window, 5.0)
            log = window._load_activity_log()
            if (time.monotonic() - started_cancel > 3 or reported
                    or "Download cancelled · endless:1b" not in log
                    or "Downloads not started after the cancellation · queued:1b" not in log
                    or "download cancelled" not in window.status.get_text().casefold()
                    or window.cancel_download_button.get_visible()):
                raise AssertionError(f"Wrong cancellation: {window.status.get_text()} {reported}")

            llb_app.pull_model = functools.partial(llb_ollama.pull_model, stall_seconds=0.6, poll_seconds=0.05)
            llb_app.DOWNLOAD_RESUME_PAUSE = 0.05
            window._model_operation(["frozen:1b"], "pull")
            wait_operation(window, 8.0)
            if not reported or "stopped automatically" not in reported[-1][1]:
                raise AssertionError(f"A frozen download is not stopped automatically: {reported}")
            log = window._load_activity_log()
            if "Download stopped automatically · frozen:1b" not in log:
                raise AssertionError("The automatic stop is not written in Activity log")
            # 1.24.0: three automatic resumptions before the failure, then a button to resume again.
            if ("Automatic resumption 1/3 · frozen:1b" not in log or "Automatic resumption 3/3 · frozen:1b" not in log
                    or "3 automatic resumptions without success" not in reported[-1][1]):
                raise AssertionError(f"The automatic resumptions are missing: {reported[-1][1]}")
            action = reported[-1][2]
            if not action or action[0] != "Resume now":
                raise AssertionError(f"Resume now is not offered: {reported[-1]}")
            if not window.status.get_text().startswith("Download finished · 0/1 model installed · 1 failed"):
                raise AssertionError("The status bar does not say that the batch is finished: "
                                     + window.status.get_text())
            if window.download_progress_row.get_visible():
                raise AssertionError("The download bar stays after the end of the batch")
            if "Install resumes them" not in window.status.get_text():
                raise AssertionError("The status bar does not say how to resume: " + window.status.get_text())
            failures = len(reported)
            action[1]()
            if not window.operation_busy:
                raise AssertionError("Resume now does not start the download again")
            wait_operation(window, 8.0)
            if len(reported) != failures + 1 or "Resumption requested · frozen:1b" not in window._load_activity_log():
                raise AssertionError(f"Resume now does not start frozen:1b again: {reported[failures:]}")
            llb_app.pull_model = original_pull

            closing = llb_app.MainWindow()
            # No Gtk.main() loop in the probe: do not call main_quit on destruction.
            closing.disconnect_by_func(Gtk.main_quit)
            closed = []
            closing.connect("destroy", lambda *_args: closed.append(True))
            closing._model_operation(["endless:1b"], "pull")
            for _ in range(20):
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.02)

            class YesDialog:
                def __init__(self, **_kwargs):
                    pass
                def format_secondary_text(self, value):
                    if "Cancel and close" not in value:
                        raise AssertionError("Closing does not explain that the download is cancelled")
                def run(self):
                    return Gtk.ResponseType.YES
                def destroy(self):
                    pass
            original_dialog = llb_app.Gtk.MessageDialog
            try:
                llb_app.Gtk.MessageDialog = YesDialog
                if closing._on_delete_event() is not True:
                    raise AssertionError("Closing does not wait for the end of the cancellation")
            finally:
                llb_app.Gtk.MessageDialog = original_dialog
            deadline = time.monotonic() + 5
            while not closed and time.monotonic() < deadline:
                while Gtk.events_pending():
                    Gtk.main_iteration_do(False)
                time.sleep(0.02)
            if not closed:
                raise AssertionError("Closing during a download does not close the window after the cancellation")
        finally:
            llb_app.OLLAMA_HOST, llb_app.pull_model = original_host, original_pull
            llb_app.DOWNLOAD_RESUME_PAUSE = original_pause
            window.message = original_message
            fake_server.shutdown()
            fake_server.server_close()

        print("GUI_CONTRACT_PROBE_OK wmclass=matched icon=present tooltips=attached "
              "summary_filters=behavioural chart_filter=no_leak chart_tooltips=scatter+radar radar=legend_toggle "
              "detail_filters=independent metric_help=callable sort=all_four_tables_saved "
              f"filters_saved={remembered} "
              f"splash=shown history=deferred+first-open({history_load_s:.2f}s) "
              f"constructor={constructor_seconds:.2f}s toc=linked delete=selected downloads=cancel+watchdog+resume+close "
              "versioning=separate marker_shapes=distinct",
              flush=True)
        return 0
    finally:
        # MainWindow connects destroy to Gtk.main_quit; this probe drives
        # GTK synchronously without entering Gtk.main(), so detach that
        # handler before disposing the test window.
        try:
            window.disconnect_by_func(Gtk.main_quit)
        except (AttributeError, TypeError):
            pass
        window.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
