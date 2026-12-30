#!/usr/bin/env python3
"""Self-check of Local LLM Benchmark: does the application work on this computer?

Runs the regression tests, starts the real window in a virtual screen with a temporary HOME, and
checks the files delivered with the application. Everything is local: no model is benchmarked, no
network service is contacted, and the user's settings and history are never touched.

    python3 self_check.py

Exit codes: 0 every check passed (some may be skipped), 2 at least one failed, 130 interrupted.
The report is written in qa_reports/latest.json and qa_reports/latest.md.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "qa_reports"
MARKS = {"passed": "OK", "failed": "FAILED", "skipped": "SKIPPED"}


class Skipped(Exception):
    """The check cannot run here (optional tool missing): neither a success nor a failure."""


def run_in_group(cmd, *, timeout, cwd=None, env=None):
    """subprocess.run(capture_output=True, text=True) that stops the whole process group on a timeout.

    subprocess.run only kills the process it started (SIGKILL): the clean-up of xvfb-run then does not
    run, and the Xvfb server it started stays orphaned. Here the command has its own process group; on
    a timeout (or an interruption) the whole group gets SIGTERM, then SIGKILL, Xvfb included.
    """
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except BaseException:
        stop_group(proc)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def stop_group(proc):
    """Stops the process group of proc (SIGTERM, then SIGKILL) and waits for proc."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # what is left of the group, even if its leader is gone
    except ProcessLookupError:
        pass
    proc.communicate()


def run_check(name, function):
    try:
        status, detail = "passed", str(function())
    except Skipped as exc:
        status, detail = "skipped", str(exc)
    except Exception as exc:
        status, detail = "failed", f"{type(exc).__name__}: {exc}"
    print(f"[CHECK] {MARKS[status]:7} · {name} — {detail}", flush=True)
    return {"name": name, "status": status, "detail": detail}


# ------------------------------- program and data ------------------------------
def check_syntax():
    files = sorted([*ROOT.glob("*.py"), *(ROOT / "tests").glob("*.py")])
    for path in files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    shell = run_in_group(["bash", "-n", str(ROOT / "install.sh")], timeout=10)
    if shell.returncode:
        raise AssertionError(shell.stderr[-1500:])
    return f"{len(files)} Python files and install.sh"


def check_unit_tests():
    result = run_in_group([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT, timeout=900)
    output = result.stdout + result.stderr
    if result.returncode:
        raise AssertionError(output[-6000:])
    ran = re.search(r"^Ran (\d+) tests? in .*$", output, re.M)
    return f"{ran.group(0) if ran else 'tests run'} · {output.strip().splitlines()[-1]}"


def check_catalogue():
    models = json.loads((ROOT / "models_catalog.json").read_text(encoding="utf-8"))["models"]
    names = [item["name"] for item in models]
    if len(names) < 20 or len(names) != len(set(names)):
        raise AssertionError("the catalogue is too short or holds the same name twice")
    required = ("name", "parameters", "publisher", "release", "url", "disk_gb", "ram_gb", "family")
    for item in models:
        missing = [key for key in required if not item.get(key)]
        if missing:
            raise AssertionError(f"{item.get('name')}: missing {', '.join(missing)}")
        if float(item["ram_gb"]) < float(item["disk_gb"]) * 0.8:
            raise AssertionError(f"{item['name']}: less memory than the size of the model")
    return f"{len(models)} models, complete and without duplicates"


def check_versions():
    version = re.search(r'^APP_VERSION = "([^"]+)"', (ROOT / "llb_app.py").read_text(encoding="utf-8"), re.M).group(1)
    entries = re.findall(r"^## (\d+\.\d+\.\d+)\b", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
    if not entries or entries[0] != version:
        raise AssertionError(f"version {version}, but CHANGELOG.md starts with {entries[0] if entries else 'nothing'}")
    if entries != sorted(entries, key=lambda text: tuple(map(int, text.split("."))), reverse=True):
        raise AssertionError("the versions of CHANGELOG.md are not in decreasing order")
    return f"version {version}, first in the changelog"


def check_personal_paths():
    """No path of somebody's personal folder in the files delivered with the application."""
    pattern = re.compile(r"/home/(?!user\b|u/)[A-Za-z0-9_.-]+")
    found = []
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if path.suffix not in (".py", ".md", ".sh", ".json", ".yml") or relative.parts[0] in (".git", "qa_reports"):
            continue
        found += [f"{relative}: {match}" for match in pattern.findall(path.read_text(encoding="utf-8"))]
    if found:
        raise AssertionError("; ".join(found[:5]))
    return "no personal path in the delivered files"


# ---------------------------------- real window --------------------------------
def isolated_run(script, *options, marker, timeout, before=None, repeat=1):
    """Runs a program of the application in a virtual screen, with a temporary HOME. Returns its outputs."""
    if not shutil.which("xvfb-run"):
        raise Skipped("xvfb-run is not installed (package xvfb, or xorg-x11-server-Xvfb)")
    outputs = []
    with tempfile.TemporaryDirectory(prefix="llb-check-home-", ignore_cleanup_errors=True) as home:
        env = {**os.environ, "HOME": home, "XDG_CONFIG_HOME": f"{home}/.config", "XDG_DATA_HOME": f"{home}/.local/share",
               "XDG_STATE_HOME": f"{home}/.local/state", "OLLAMA_HOST": "http://127.0.0.1:9",
               "LC_ALL": "C.UTF-8"}  # the figures expected by the probes have a decimal point
        if before:
            result = run_in_group(before, cwd=home, env=env, timeout=30)
            if result.returncode:
                raise AssertionError((result.stdout + result.stderr)[-3000:])
        for _ in range(repeat):
            result = run_in_group(["xvfb-run", "-a", "-s", "-screen 0 1920x1200x24 -extension RANDR", sys.executable, str(ROOT / script),
                                   *options], cwd=home, env=env, timeout=timeout)
            outputs.append(result.stdout + result.stderr)
            if result.returncode or marker not in outputs[-1]:
                raise AssertionError(outputs[-1][-6000:])
    return outputs


def check_window_start():
    outputs = isolated_run("llb_app.py", "--smoke-test", marker="LLB_SMOKE_OK tabs=5", timeout=40, repeat=2)
    if "sortrestore=ok" not in outputs[1]:
        raise AssertionError("the second start does not restore the sort order: " + outputs[1][-2000:])
    return "two starts, five tabs, sort order restored"


def check_window_life_cycle():
    isolated_run("tests/gui_lifecycle_probe.py", marker="GUI_LIFECYCLE_PROBE_OK", timeout=60)
    return "Ollama stopped, catalogue unreachable, closing during a test"


def check_window_queue():
    isolated_run("tests/gui_queue_probe.py", marker="GUI_QUEUE_PROBE_OK scenarios=16", timeout=180)
    return "16 scenarios: order, stop, resume, failures, downloads during a test, quiet machine, postponed speed"


def check_window_recovery():
    isolated_run("tests/gui_recovery_probe.py", marker="GUI_RECOVERY_PROBE_OK scenarios=13", timeout=180)
    return "13 scenarios: damaged settings, late answers, database failures, closing at bad moments"


def check_window_behaviour():
    marker = "GUI_CONTRACT_PROBE_OK"
    output, = isolated_run("tests/gui_contract_probe.py", marker=marker, timeout=90,
                           before=["bash", str(ROOT / "install.sh")])
    return next(line for line in output.splitlines() if marker in line)


# --------------------------------- this computer -------------------------------
def check_menu_entry():
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    entry = data_home / "applications/local-llm-bench.desktop"
    if not entry.is_file():
        raise Skipped("the application is not in the menu: run install.sh to add it")
    text = entry.read_text(encoding="utf-8")
    icon = re.search(r"^Icon=(.+)$", text, re.M)
    if f'"{ROOT / "llb_app.py"}"' not in text:
        raise Skipped("the menu entry opens another copy of the application")
    if not icon or not Path(icon.group(1)).is_file():
        raise AssertionError("the icon of the menu entry does not exist")
    return str(entry)


def check_tools():
    """Tools of the programming tests: without them, the answers are kept but not marked."""
    import bench_localllm as engine
    vamos = Path(os.path.expanduser(engine.VAMOS_VENV)) / "bin/vamos"
    tools = {"bwrap": shutil.which("bwrap"), "bash": shutil.which("bash"), "gfortran": shutil.which("gfortran"),
             "vasmm68k_mot": engine.vasm_path(), "vamos": vamos.is_file()}
    missing = [name for name, found in tools.items() if not found]
    if missing:
        raise Skipped(f"missing: {', '.join(missing)} (see “Programming tests” in README.md)")
    detail = engine.code_check([("1", 1)])("```python\npass\n```")[1]
    if engine.checker_unavailable(detail):
        raise Skipped(f"bubblewrap is installed, but this system refuses to run it: {detail}")
    return ", ".join(tools)


CHECKS = (
    ("Syntax of the program", check_syntax),
    ("Regression tests", check_unit_tests),
    ("Model catalogue", check_catalogue),
    ("Version and changelog", check_versions),
    ("Personal paths", check_personal_paths),
    ("Start of the window", check_window_start),
    ("Life cycle of the window", check_window_life_cycle),
    ("Queue in the real window", check_window_queue),
    ("Failures and closing in the real window", check_window_recovery),
    ("Behaviour of the window", check_window_behaviour),
    ("Menu entry", check_menu_entry),
    ("Tools of the programming tests", check_tools),
)


def write_report(results):
    """Writes the last report; returns the numbers of passed, failed and skipped checks."""
    counts = {status: sum(item["status"] == status for item in results) for status in MARKS}
    report = {"date": datetime.now().astimezone().isoformat(timespec="seconds"), **counts, "checks": results}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [f"# Self-check — {report['date']}", "",
             f"{counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped.", "",
             "| Check | Result | Detail |", "|---|---|---|"]
    for item in results:
        detail = " ".join(item["detail"].replace("|", "/").split())
        lines.append(f"| {item['name']} | {MARKS[item['status']]} | {detail} |")
    (REPORTS / "latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def main():
    counts = write_report([run_check(name, function) for name, function in CHECKS])
    print(f"\n[CHECK] {counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped · "
          f"report: {REPORTS / 'latest.md'}", flush=True)
    return 2 if counts["failed"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("[CHECK] Interrupted: no result.", flush=True)
        sys.exit(130)
