#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_localllm.py — Complete benchmark of Ollama models, one after the other (speed, memory, quality)
=====================================================================================================

Quick start:
    python3 bench_localllm.py --models gemma3:4b             # full test of a model (from 30 minutes to 7 hours)
    python3 bench_localllm.py --models gemma3:4b,lfm3:1.7b   # one after the other, one folder per model
    python3 bench_localllm.py --quick                        # quick subset of the tests
    python3 bench_localllm.py --resume bench_results/20261012_141500_gemma3-4b   # resumes after Ctrl-C or a crash

Each model is tested completely, in its own folder, before the next one. Order of the steps: speed
(first pass), long context, quality, speed (second pass). Exit codes: 0 finished, 1 failure,
130 interrupted, 75 Ollama no longer answers (these last two can be resumed without losing anything).

Requirements: Python 3 (standard library), Ollama, bubblewrap (bwrap) to isolate the generated code.
VASM (vasmm68k_mot) and the pipx environment of amitools (Vamos + greenlet + machine68k) enable the
MC68000 tests; bwrap isolates them too.

What the script measures
------------------------
 1. SPEED     : cold load, TTFT (time to first token), tokens/s when generating,
                tokens/s when reading the prompt, sustained rate (thermal throttling),
                two passes, at the start and at the end of the test, to notice a distorted measurement.
 2. CONTEXT   : speed + needle in a haystack (with a decoy) at several context sizes.
 3. MEMORY    : peak size of the loaded model (/api/ps), RSS of the Ollama processes, system RAM, swap,
                VRAM (nvidia-smi if present), GPU/CPU share, highest temperature.
 4. QUALITY   : 70 tests graded automatically (maths, logic, knowledge, instructions,
                Python, Bash and Fortran 90 code run in a bwrap sandbox, all or nothing,
                MC68000 assembly and Amiga OCS/A500 routines assembled then run under Vamos,
                checked tool call, JSON extraction, language and financial compliance, honesty).
 5. ANALYSIS  : confidence intervals (paired bootstrap), weighted final score (code first),
                Markdown report; comparison and verdict for old campaigns with several models.

All raw results, every answer of the models included, are saved in the output folder.
"""
from __future__ import annotations

import argparse
import csv
import contextlib
import datetime as dt
import fcntl
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import signal
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from llb_ollama import DEFAULT_HOST, normalize_host, same_host
from llb_progress import ProgressEstimator
from llb_queue import new_run_folder, questions_waiting, read_records, read_state, split_campaign
import urllib.error
import urllib.request

from llb_scoring import (DEFAULT_WEIGHTS, FINAL_FORMULA, SCORE_CATEGORIES, SCORE_FORMULAS, SCORE_KEYS, SCORE_LABELS,
                         SPEED_GAP_LIMIT, ungraded_text, final_score, score_of_category, speed_score, test_scores)
from llb_versions import ENGINE_VERSION

DEFAULT_MODELS = ["gemma3:4b", "granite4.2:3b", "lfm3:1.7b"]


EXIT_INTERRUPTED = 130
EXIT_OLLAMA_DOWN = 75    # the model is not to blame: the test can be resumed when Ollama answers
EXIT_POSTPONED = 76      # only the speed is left, on a busy machine: other models can be tested meanwhile
OLLAMA_WAIT_S = 60       # time given to Ollama to restart before the test stops


class OllamaUnavailable(RuntimeError):
    """Ollama no longer answers."""


# =====================================================================================
#  DISPLAY
# =====================================================================================
ANSI = re.compile(r"\x1b\[[0-9;]*m")
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
LOGF = None


def _c(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else str(s)


def bold(s): return _c("1", s)
def dim(s): return _c("2", s)
def red(s): return _c("31", s)
def green(s): return _c("32", s)
def yellow(s): return _c("33", s)
def cyan(s): return _c("36", s)


def _write_out(text, end="\n"):
    """Writes for the interface or the terminal; if nobody reads any more, stops the test cleanly."""
    try:
        print(text, end=end, flush=True)
    except BrokenPipeError:
        silence_output()
        raise KeyboardInterrupt("output closed") from None


def silence_output():
    """Nobody reads the output any more: what follows (stopping, unloading the model) must not fail on it."""
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)
    os.close(null)


def stop_with_parent(parent, interval=1.0):
    """Interrupts the test, like the Stop button, if the interface that started it disappears.

    Without this, a killed interface let the engine finish its question, sometimes for minutes, in a
    folder that the reopened interface could resume at the same moment.
    """
    def watch():
        while os.getppid() == parent:
            time.sleep(interval)
        silence_output()
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    threading.Thread(target=watch, name="parent", daemon=True).start()


def say(msg="", end="\n"):
    _write_out(msg, end)
    if LOGF:
        LOGF.write(ANSI.sub("", str(msg)) + end)
        LOGF.flush()


def now(): return time.strftime("%H:%M:%S")


def title(msg):
    say("")
    say(cyan("═" * 90))
    say(bold(f" {msg}"))
    say(cyan("═" * 90))


def step(msg): say(f"{dim(now())} {cyan('▶')} {msg}")
def ok(msg): say(f"{dim(now())} {green('✔')} {msg}")
def warn(msg): say(f"{dim(now())} {yellow('⚠')} {msg}")
def fail(msg): say(f"{dim(now())} {red('✘')} {msg}")


def vlen(s): return len(ANSI.sub("", str(s)))


def table(headers, rows, indent="  "):
    cols = len(headers)
    w = [max([vlen(headers[i])] + [vlen(r[i]) for r in rows]) for i in range(cols)]
    say(indent + "  ".join(bold(str(headers[i])) + " " * (w[i] - vlen(headers[i])) for i in range(cols)))
    say(indent + "  ".join("─" * w[i] for i in range(cols)))
    for r in rows:
        say(indent + "  ".join(str(r[i]) + " " * (w[i] - vlen(r[i])) for i in range(cols)))


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(ANSI.sub("", str(c)) for c in r) + " |")
    return "\n".join(out)


def fnum(x, nd=1, unit=""):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}{unit}"


def fmb(x):
    return "—" if not x else f"{x / 1024:.2f} GB"


def fdur(s):
    s = int(max(0, s))
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60:d}m{s % 60:02d}s"


class Prog:
    def __init__(self, n):
        self.n, self.i, self.t0 = max(1, n), 0, time.time()

    def tick(self):
        self.i += 1
        el = time.time() - self.t0
        eta = el / self.i * (self.n - self.i)
        fill = int(20 * self.i / self.n)
        return f"[{self.i:>3}/{self.n}] {'█' * fill}{'░' * (20 - fill)} ETA {fdur(eta)}"


# Overall progress, weighted by the estimated duration of the real units of the benchmark.
PROGRESS = None


def _emit_progress(event):
    _write_out("@@LLB_PROGRESS " + json.dumps(event, ensure_ascii=False, separators=(",", ":")))


def tracked_call(key, api, model, prompt, opts, args, tools=None, think_override=None):
    tracker = PROGRESS
    if tracker is not None:
        tracker.start(key)
    started = time.monotonic()
    try:
        result = run_call(api, model, prompt, opts, args, tools=tools, think_override=think_override)
    except KeyboardInterrupt:
        raise
    except Exception:
        if tracker is not None:
            tracker.finish(key, duration=time.monotonic() - started)
        raise
    if tracker is not None:
        tracker.finish(key, result, duration=time.monotonic() - started)
    return result


def tracked_unload(key, api):
    tracker = PROGRESS
    if tracker is not None:
        tracker.start(key)
    started = time.monotonic()
    try:
        api.unload_all()
    except Exception:
        if tracker is not None:
            tracker.finish(key, duration=time.monotonic() - started)
        raise
    if tracker is not None:
        tracker.finish(key, duration=time.monotonic() - started)


THINKING_OUTPUT_ESTIMATE = 700  # observed median of the “thinking” models


def _estimated_output_tokens(task, thinking=False):
    if thinking and task.get("think") is not False:
        return THINKING_OUTPUT_ESTIMATE
    category = str(task.get("cat") or "").casefold()
    if category in ("code", "programming", "fortran", "assembly"):
        estimate = 190
    elif category in ("reasoning", "mathematics", "maths"):
        estimate = 110
    else:
        estimate = 60
    return max(12, estimate)


def model_steps(args, phases):
    """Steps of the test of a model, in order on a quiet machine (run_steps changes it on a busy one). The
    second speed pass comes last: several tens of minutes apart, the two passes reveal a distorted measurement."""
    steps = [("speed", 1)] if "speed" in phases else []
    steps += [(phase, None) for phase in ("ctx", "quality") if phase in phases]
    return steps + [("speed", number) for number in range(2, args.speed_passes + 1) if "speed" in phases]


def step_keys(step, model, tasks, args):
    """Identifiers of the measurements saved by a step."""
    phase, number = step
    if phase == "speed":
        prefix = f"speed|{model}|p{number}"
        return [f"{prefix}|cold|0",
                *(f"{prefix}|{name}|{run}" for name, _prompt, _limit in speed_prompts(args)
                  for run in range(1, args.speed_runs + 1)),
                f"{prefix}|sustained|1"]
    if phase == "ctx":
        return [f"ctx|{model}|{size}|{depth}" for size in ctx_sizes(args) for depth in ctx_depths(args)]
    return [f"q|{model}|{task['id']}" for task in tasks]


def step_done(step, model, tasks, args, store):
    """A step already measured in full is skipped when resuming, without loading the model again."""
    return all(store.has(key) for key in step_keys(step, model, tasks, args))


def build_progress_units(models, tasks, args, phases, store):
    """Builds the real plan: models, steps, repetitions. A step already measured keeps its measurements
    but gets neither unloading nor warm-up, since it will be skipped."""
    units = []

    def add(key, phase, model="", bucket=None, label=None, input_tokens=0,
            output_tokens=1, fixed_s=0.0, kind="test", category="", test_id=None,
            thinking=False):
        units.append({
            "key": key, "phase": phase, "model": model,
            "bucket": bucket or phase, "label": label or key,
            "input_tokens": max(0, int(input_tokens)),
            "output_tokens": max(1, int(output_tokens)),
            "fixed_s": float(fixed_s), "kind": kind, "category": category,
            "test_id": test_id, "thinking": bool(thinking),
        })

    add("setup|preflight", "setup", fixed_s=12.0, kind="setup",
        label="Preparing Ollama and the system")
    prompts = speed_prompts(args)
    # Expected emitted tokens, not the much higher num_predict ceiling:
    # this keeps the initial ETA realistic until measured TPS takes over.
    expected = {"short": 24, "writing": 500, "code": 420,
                "reasoning": 280, "reading_1500": 50}
    for model in models:
        thinking = thinking_enabled(args, model)
        for step in model_steps(args, phases):
            phase, pass_number = step
            todo = not step_done(step, model, tasks, args, store)
            if phase == "speed":
                if todo:
                    add(f"unload|speed|{model}|p{pass_number}", "unload", model,
                        "unload/speed", f"Unloading the previous model · {model}", fixed_s=1.5, kind="unload")
                add(f"speed|{model}|p{pass_number}|cold|0", "speed", model,
                    "speed/cold", f"Cold load · {model}", 5, 8, 3.0, "cold")
                if todo:
                    add(f"warmup|speed|{model}|p{pass_number}", "speed", model,
                        "speed/warmup", f"Warm-up · {model}", 8, 30, 0.4, "warmup")
                for name, prompt, npred in prompts:
                    for run_number in range(1, args.speed_runs + 1):
                        key = f"speed|{model}|p{pass_number}|{name}|{run_number}"
                        add(key, "speed", model, f"speed/{name}", f"{name} · {model}",
                            len(prompt) // 4, min(npred, expected.get(name, 80)))
                add(f"speed|{model}|p{pass_number}|sustained|1", "speed", model,
                    "speed/sustained", f"Sustained generation · {model}", 50, 750)
            elif phase == "ctx":
                if todo:
                    add(f"unload|ctx|{model}", "unload", model, "unload/ctx",
                        f"Unloading the previous model · {model}", fixed_s=1.5, kind="unload")
                    add(f"warmup|ctx|{model}", "ctx", model, "ctx/warmup",
                        f"Context warm-up · {model}", 4, 10, kind="warmup")
                for size in ctx_sizes(args):
                    for depth in ctx_depths(args):
                        add(f"ctx|{model}|{size}|{depth}", "ctx", model, f"ctx/{size}/{depth}",
                            f"Context {size} · {model}", size, 8)
            else:
                if todo:
                    add(f"unload|quality|{model}", "unload", model, "unload/quality",
                        f"Unloading the previous model · {model}", fixed_s=1.5, kind="unload")
                    add(f"warmup|quality|{model}", "quality", model, "quality/warmup",
                        f"Quality warm-up · {model}", 4, 10, kind="warmup")
                for task in tasks:
                    add(f"q|{model}|{task['id']}", "quality", model,
                        f"quality/{task['cat']}", f"{task['id']} · {model}",
                        len(task["prompt"]) // 4,
                        min(answer_budget(args, model, task.get("think")),
                            _estimated_output_tokens(task, thinking)),
                        category=task["cat"],
                        thinking=thinking and task.get("think") is not False)
    add("cleanup|unload", "unload", bucket="unload/cleanup",
        label="Final unloading of the models", fixed_s=1.5, kind="unload")
    add("analysis|final", "analysis", fixed_s=15.0, kind="analysis",
        label="Analysis and final report")
    return units


# =====================================================================================
#  OLLAMA API
# =====================================================================================
def full_model_name(model):
    """Full name in Ollama: “mistral” is stored, and announced, as “mistral:latest”."""
    return model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"


class API:
    def __init__(self, host):
        self.host = normalize_host(host)

    def _open(self, path, payload=None, timeout=900):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.host + path, data=data,
                                     headers={"Content-Type": "application/json"},
                                     method="POST" if data is not None else "GET")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode(errors="replace")
                body = str(json.loads(body)["error"])  # {"error": "reason"}: only the reason is useful
            except Exception:
                pass
            raise RuntimeError(f"{body[:300].strip() or 'no explanation'} (HTTP {e.code})")

    def get_json(self, path, payload=None, timeout=30):
        with self._open(path, payload, timeout) as r:
            txt = r.read().decode(errors="replace")
        for line in txt.splitlines():
            if line.strip():
                return json.loads(line)
        return {}

    def version(self): return self.get_json("/api/version").get("version", "?")

    def reachable(self, wait=0):
        """True if Ollama answers, if need be after a restart of less than wait seconds."""
        deadline = time.monotonic() + wait
        while True:
            try:
                self.get_json("/api/version", timeout=10)
                return True
            except Exception:
                if time.monotonic() >= deadline:
                    return False
            time.sleep(3)

    def tags(self): return [m["name"] for m in self.get_json("/api/tags").get("models", [])]

    def digest(self, model):
        """Fingerprint of the weights installed under this name, empty if Ollama does not give it."""
        for item in self.get_json("/api/tags").get("models", []):
            if full_model_name(model) in (item.get("name"), item.get("model")):
                return str(item.get("digest") or "")
        return ""

    def show(self, model):
        return self.get_json("/api/show", {"model": model}, timeout=30)

    def capabilities(self, model):
        """Capabilities declared by Ollama (completion, tools, thinking…), empty if unknown."""
        try:
            values = self.show(model).get("capabilities") or []
        except Exception:
            return set()
        return {str(value).strip().lower() for value in values if str(value).strip()}

    def ps(self, strict=False):
        try:
            return self.get_json("/api/ps", timeout=5).get("models", [])
        except Exception:
            if strict:
                raise
            return []

    def unload_all(self, timeout=30.0):
        loaded = self.ps(strict=True)
        for model in loaded:
            name = model.get("name") or model.get("model")
            if not name:
                continue
            self.get_json("/api/generate", {"model": name, "keep_alive": 0}, timeout=10)
        deadline = time.monotonic() + max(1.0, float(timeout))
        while time.monotonic() < deadline:
            remaining = self.ps(strict=True)
            if not remaining:
                return
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        remaining = [model.get("name") or model.get("model") or "unknown"
                     for model in self.ps(strict=True)]
        if remaining:
            raise RuntimeError(
                "Ollama did not unload every model in the time allowed: "
                + ", ".join(remaining)
            )

    def chat(self, model, messages, options, think=None, tools=None, keep_alive="30m", timeout=900):
        payload = {"model": model, "messages": messages, "stream": True,
                   "options": options, "keep_alive": keep_alive}
        if think is not None:
            payload["think"] = think
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        first, text_points, output_chars, content, thinking, final, tool_calls = None, [], 0, [], [], {}, []
        with self._open("/api/chat", payload, timeout) as r:
            for raw in r:
                raw = raw.strip()
                if not raw:
                    continue
                ch = json.loads(raw)
                if "error" in ch:
                    raise RuntimeError(str(ch["error"]))
                msg = ch.get("message") or {}
                piece, th = msg.get("content") or "", msg.get("thinking") or ""
                new_calls = msg.get("tool_calls") or []
                if piece or th or new_calls:
                    tn = time.perf_counter()
                    if first is None:
                        first = tn
                    if piece:
                        content.append(piece)
                        output_chars += len(piece)
                        text_points.append((tn, output_chars))
                    if th:
                        thinking.append(th)
                    for call in new_calls:
                        if isinstance(call, dict):
                            tool_calls.append(call)
                if ch.get("done"):
                    final = ch
        if final.get("done") is not True:
            raise RuntimeError("Ollama stream interrupted: no final done=true event.")
        wall = time.perf_counter() - t0
        ec, ed = final.get("eval_count", 0) or 0, (final.get("eval_duration", 0) or 0) / 1e9
        pc, pd = final.get("prompt_eval_count", 0) or 0, (final.get("prompt_eval_duration", 0) or 0) / 1e9
        unique_calls, seen_calls = [], set()
        for call in tool_calls:
            marker = json.dumps(call, ensure_ascii=False, sort_keys=True)
            if marker not in seen_calls:
                seen_calls.add(marker)
                unique_calls.append(call)
        res = {
            "content": "".join(content), "thinking": "".join(thinking),
            "tool_calls": unique_calls,
            "ttft": (first - t0) if first else None, "wall": wall,
            "eval_count": ec, "prompt_eval_count": pc,
            "gen_tps": ec / ed if ed > 0 else None,
            "prompt_tps": pc / pd if pd > 0 and pc > 20 else None,
            "load_s": (final.get("load_duration", 0) or 0) / 1e9,
            "done_reason": final.get("done_reason"), "error": None,
            "q1_tps": None, "q4_tps": None,
        }
        if ec >= 4 and len(text_points) >= 4 and output_chars > 0:
            def time_at_character_fraction(fraction):
                target = output_chars * fraction
                previous_time, previous_chars = text_points[0]
                for current_time, current_chars in text_points[1:]:
                    if current_chars >= target:
                        span = current_chars - previous_chars
                        ratio = (target - previous_chars) / span if span else 1.0
                        return previous_time + ratio * (current_time - previous_time)
                    previous_time, previous_chars = current_time, current_chars
                return text_points[-1][0]

            first_text_time = text_points[0][0]
            last_text_time = text_points[-1][0]
            first_quarter_end = time_at_character_fraction(0.25)
            last_quarter_start = time_at_character_fraction(0.75)
            first_window = first_quarter_end - first_text_time
            last_window = last_text_time - last_quarter_start
            # eval_count also counts the thinking, which comes before the text: only the share of the
            # text goes through these two windows.
            text_share = output_chars / (output_chars + sum(map(len, thinking)))
            quarter_tokens = ec * text_share / 4.0
            if first_window > 0.001:
                res["q1_tps"] = quarter_tokens / first_window
            if last_window > 0.001:
                res["q4_tps"] = quarter_tokens / last_window
        return res


# =====================================================================================
#  SYSTEM MEASUREMENTS
# =====================================================================================
def meminfo():
    d = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                d[k] = int(v.strip().split()[0])
    except Exception:
        pass
    return d


def sys_used_mb():
    m = meminfo()
    return (m.get("MemTotal", 0) - m.get("MemAvailable", 0)) / 1024


def swap_used_mb():
    m = meminfo()
    return (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1024


def ollama_rss_mb():
    tot = 0
    try:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/comm") as f:
                    comm = f.read().strip()
                if not comm.startswith("ollama"):
                    continue
                with open(f"/proc/{pid}/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            tot += int(line.split()[1]) / 1024
                            break
            except Exception:
                continue
    except Exception:
        pass
    return tot


def cpu_temp_c():
    best = 0.0
    try:
        base = "/sys/class/thermal"
        for z in os.listdir(base):
            if z.startswith("thermal_zone"):
                try:
                    with open(f"{base}/{z}/temp") as f:
                        best = max(best, int(f.read().strip()) / 1000)
                except Exception:
                    pass
    except Exception:
        pass
    return best


HAS_NVIDIA = shutil.which("nvidia-smi") is not None


def gpu_used_mb():
    if not HAS_NVIDIA:
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
        return sum(float(x) for x in out.split() if x.replace(".", "").isdigit())
    except Exception:
        return 0


# ---- other programs: a speed measurement only makes sense on a quiet machine ----
QUIET_PROGRAM_LIMIT = 1.0    # cores used by one other program
QUIET_TOTAL_LIMIT = 2.0      # cores used by all the other programs together
QUIET_WAIT_MINUTES = 3       # time given to a busy machine before the other tests go first
QUIET_AGAIN_S = 60.0         # questions answered on a quiet machine before a postponed speed comes back
QUIET_PROBE_S = 3.0          # duration of one load measurement
QUIET_RETRY_S = 20.0         # time between two measurements while waiting
QUIET_NOTICE_S = 120.0       # the log mentions the wait again after two minutes, then less and less often
QUIET_NOTICE_MAX_S = 3600.0
DOWNLOAD_MARKER_ENV = "LLB_DOWNLOAD_MARKER"  # file in which the interface announces an Ollama download
QUEUE_FILE_ENV = "LLB_QUEUE_FILE"  # queue of the interface: tells whether other models have questions to answer
# Interpreters: the program is the script they run (“python ocr_pipeline.py” → ocr_pipeline.py).
_INTERPRETERS = re.compile(r"^(?:python[\d.]*|pypy[\d.]*|perl|ruby|node|nodejs|bash|sh|dash|zsh|java|php[\d.]*|Rscript|julia)$")
try:
    _CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
except (AttributeError, ValueError, OSError):
    _CLOCK_TICKS = 100


# Interpreter options followed by a value (“python3 -W ignore -m unittest” → unittest).
_OPTIONS_WITH_VALUE = {"-W", "-X", "-cp", "-classpath", "-r", "--require"}


def program_name(cmdline, comm=""):
    """Readable name of a program, from its command line (/proc/PID/cmdline, split)."""
    if not cmdline:
        return comm or "?"
    if len(cmdline) == 1 and " " in cmdline[0]:
        # Title rewritten by the program (Electron, Chrome…): its short name says more.
        return comm or os.path.basename(cmdline[0].split(" ", 1)[0])
    first = os.path.basename(cmdline[0])
    if _INTERPRETERS.match(first):
        arguments = iter(cmdline[1:])
        for arg in arguments:
            if arg == "-m":
                return next(arguments, first)
            if arg == "-c":
                return first
            if arg in _OPTIONS_WITH_VALUE:
                next(arguments, None)
            elif not arg.startswith("-"):
                return os.path.basename(arg)
    return first or comm or "?"


def _ollama_uid():
    try:
        import pwd
        return pwd.getpwnam("ollama").pw_uid
    except (ImportError, KeyError):
        return None


def _is_measured_server(comm, uid, ollama_uid):
    """Ollama and its runners: their work is what we measure."""
    return (ollama_uid is not None and uid == ollama_uid) or comm.startswith(("ollama", "llama"))


def process_times():
    """{pid: (CPU time in clock ticks, name of the program)} of the other programs.

    Left out: Ollama, this engine and its children, the kernel threads (no command line).
    """
    own, ollama_uid, parents, entries = os.getpid(), _ollama_uid(), {}, {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as handle:
                stat = handle.read()
            comm = stat[stat.index("(") + 1:stat.rindex(")")]
            fields = stat[stat.rindex(")") + 2:].split()
            parents[pid] = int(fields[1])
            ticks = int(fields[11]) + int(fields[12])
            uid = entry.stat().st_uid
            with open(f"/proc/{pid}/cmdline", "rb") as handle:
                cmdline = [part.decode("utf-8", "replace") for part in handle.read().split(b"\0") if part]
        except (OSError, ValueError, IndexError):
            continue
        if not cmdline or _is_measured_server(comm, uid, ollama_uid):
            continue
        entries[pid] = (ticks, program_name(cmdline, comm))

    def ours(pid):
        for _ in range(64):
            if pid == own:
                return True
            pid = parents.get(pid, 0)
            if pid <= 1:
                return False
        return False
    return {pid: value for pid, value in entries.items() if not ours(pid)}


def load_between(before, after, seconds):
    """Cores used by each program between two process_times readings: {program: cores}."""
    load = {}
    if seconds <= 0:
        return load
    for pid, (ticks, name) in after.items():
        if pid in before and before[pid][1] == name:
            cores = max(0, ticks - before[pid][0]) / _CLOCK_TICKS / seconds
            if cores > 0:
                load[name] = load.get(name, 0.0) + cores
    return load


def machine_load(seconds=QUIET_PROBE_S):
    """Load of the other programs during seconds: {program: cores}."""
    before, started = process_times(), time.monotonic()
    time.sleep(seconds)
    return load_between(before, process_times(), time.monotonic() - started)


def cores_text(cores):
    """“0.9 core”, “3.9 cores”."""
    cores = round(cores, 1)
    return f"{cores:.1f}" + (" core" if cores <= 1 else " cores")


def busy_reason(load):
    """Sentence that names what keeps the machine busy, or "" if it is quiet."""
    if not load:
        return ""
    name, cores = max(load.items(), key=lambda item: item[1])
    total = sum(load.values())
    if cores >= QUIET_PROGRAM_LIMIT:
        return f"{name} is using {cores_text(cores)}"
    if total >= QUIET_TOTAL_LIMIT:
        return f"other programs are using {cores_text(total)} (mostly {name}, {cores_text(cores)})"
    return ""


def download_in_progress():
    """Model that a download started by LLB is installing, or "".

    Ollama does the downloading, and Ollama is left out of the load of the other programs (it is what
    we measure): without this file a download would be invisible and would distort the speed without a
    note. The interface writes it for the time of the download ({"model", "pid"}) and gives its path in
    LLB_DOWNLOAD_MARKER; a file left by an interface that is gone (dead pid) does not count.
    """
    path = os.environ.get(DOWNLOAD_MARKER_ENV)
    if not path:
        return ""
    try:
        with open(path, encoding="utf-8") as handle:
            marker = json.load(handle)
        pid = int(marker.get("pid") or 0)
        model = str(marker.get("model") or "").strip()
    except (OSError, ValueError, TypeError, AttributeError):
        return ""
    if pid <= 0:
        return ""
    try:
        os.kill(pid, 0)
    except PermissionError:
        pass  # living process of another user
    except OSError:
        return ""
    return model or "a model"


def download_reason(model):
    """“Ollama download of gemma3:12b in progress”, or "" without a download."""
    return f"Ollama download of {model} in progress" if model else ""


def quiet_reason(probe=machine_load):
    """What prevents a speed measurement: a download first, otherwise the other programs."""
    return download_reason(download_in_progress()) or busy_reason(probe())


def wait_for_quiet_machine(what, minutes=QUIET_WAIT_MINUTES, other_work=None, probe=machine_load):
    """Waits until the other programs leave the machine quiet before a speed measurement.

    An Ollama download started by LLB counts as a busy machine (download_in_progress).

    Returns "" once the machine is quiet. If it is still busy after `minutes` and other_work() says that
    other tests can run meanwhile, returns the reason: the speed is postponed. Without other tests, the
    wait lasts as long as necessary: a speed is never measured on a busy machine. The interface sees the
    wait in the progress events (“waiting” field).
    """
    if minutes <= 0:
        return ""  # waiting turned off: each measurement still notes the load of the other programs
    reason = quiet_reason(probe)
    if not reason:
        return ""
    deadline = time.monotonic() + 60 * minutes
    noticed, pause = None, QUIET_NOTICE_S
    try:
        while reason:
            now = time.monotonic()
            other = other_work is not None and other_work()
            if other and now >= deadline:
                return reason
            if noticed is None or now - noticed >= pause:
                warn(f"Machine busy: {reason}. {what} waits for a quiet machine"
                     + (f" (after {minutes:g} min, the other tests go first)…" if other else "…"))
                if noticed is not None:
                    pause = min(2 * pause, QUIET_NOTICE_MAX_S)
                noticed = now
            if PROGRESS is not None:
                PROGRESS.emit_state("update", waiting=reason)
            left = deadline - time.monotonic()
            time.sleep(min(QUIET_RETRY_S - QUIET_PROBE_S, left if left > 0 else QUIET_RETRY_S))
            reason = quiet_reason(probe)
        ok(f"Machine quiet: {what} starts.")
        return ""
    finally:
        if PROGRESS is not None:
            PROGRESS.emit_state("update", waiting="")


def disturbed(record):
    """True if another program or a download kept the machine busy during this call."""
    return bool(record.get("download") or (record.get("foreign_top_cpu") or 0) >= QUIET_PROGRAM_LIMIT
                or (record.get("foreign_cpu") or 0) >= QUIET_TOTAL_LIMIT)


def busy_again(record, args):
    """True if the machine became busy during the speed measurement just made, and still is: the next
    ones wait. The load is only measured again (3 s) after a disturbed measurement."""
    if getattr(args, "quiet_wait", QUIET_WAIT_MINUTES) <= 0 or not record or not disturbed(record):
        return False
    reason = quiet_reason()
    if reason:
        warn(f"Machine busy again: {reason}. The next speed measurements wait.")
    return bool(reason)


class Sampler(threading.Thread):
    """Samples the memory during a call (peaks) and the load of the other programs (average)."""

    def __init__(self, api, model, interval=0.6):
        super().__init__(daemon=True)
        self.api, self.model, self.interval = api, model, interval
        self.stop_evt = threading.Event()
        self.base_used = sys_used_mb()
        self.base_gpu = gpu_used_mb()
        self.base_swap = swap_used_mb()
        self.peak_size = self.peak_vram = self.peak_rss = self.peak_used = 0.0
        self.peak_temp = self.peak_gpu = self.peak_swap = 0.0
        self.foreign = None  # unknown until both readings are done
        self.download = ""   # Ollama download in progress at the start or at the end of the call

    def sample(self):
        for m in self.api.ps():
            if full_model_name(self.model) in (m.get("name"), m.get("model")):
                self.peak_size = max(self.peak_size, (m.get("size") or 0) / 2 ** 20)
                self.peak_vram = max(self.peak_vram, (m.get("size_vram") or 0) / 2 ** 20)
        self.peak_rss = max(self.peak_rss, ollama_rss_mb())
        self.peak_used = max(self.peak_used, sys_used_mb())
        self.peak_swap = max(self.peak_swap, swap_used_mb())
        self.peak_temp = max(self.peak_temp, cpu_temp_c())
        self.peak_gpu = max(self.peak_gpu, gpu_used_mb())

    def run(self):
        while not self.stop_evt.is_set():
            try:
                self.sample()
            except Exception:
                pass
            self.stop_evt.wait(self.interval)

    def __enter__(self):
        self.sample()
        self.download = download_in_progress()
        try:
            self.processes_before, self.started = process_times(), time.monotonic()
        except OSError:
            self.processes_before = None
        self.start()
        return self

    def __exit__(self, *a):
        self.stop_evt.set()
        self.download = self.download or download_in_progress()
        if self.processes_before is not None:
            try:
                self.foreign = load_between(self.processes_before, process_times(), time.monotonic() - self.started)
            except OSError:
                self.foreign = None
        self.join(6)
        if not self.is_alive():
            try:
                self.sample()
            except Exception:
                pass

    def result(self):
        return {"peak_size": self.peak_size, "peak_vram": self.peak_vram, "peak_rss": self.peak_rss,
                "peak_used_delta": max(0.0, self.peak_used - self.base_used),
                "peak_temp": self.peak_temp,
                "peak_gpu_delta": max(0.0, self.peak_gpu - self.base_gpu),
                "swap_delta": max(0.0, self.peak_swap - self.base_swap),
                **foreign_fields(self.foreign), "download": self.download or None}


def foreign_fields(load):
    """Average load of the other programs during a call, for the record of the measurement.

    load None (reading impossible) gives empty fields: an unknown load is not a quiet machine.
    """
    if load is None:
        return {"foreign_cpu": None, "foreign_top": None, "foreign_top_cpu": None}
    top = max(load.items(), key=lambda item: item[1]) if load else ("", 0.0)
    return {"foreign_cpu": round(float(sum(load.values())), 2), "foreign_top": top[0],
            "foreign_top_cpu": round(float(top[1]), 2)}


# =====================================================================================
#  STORAGE (JSONL, can be resumed)
# =====================================================================================
class Store:
    def __init__(self, path):
        self.path, self.rec = path, {}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "ab+") as f:  # last line cut by a crash: the next one stays readable
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
        if os.path.exists(path):
            # errors="replace": a line cut in the middle of a multi-byte character is ignored like the others.
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.rec[r["key"]] = r
                    except Exception:
                        pass

    def has(self, key): return key in self.rec
    def get(self, key): return self.rec[key]

    def put(self, key, rec):
        rec["key"] = key
        self.rec[key] = rec
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    def where(self, **kw):
        return [r for r in self.rec.values() if all(r.get(k) == v for k, v in kw.items())]


THINK_MAP = {"default": None, "on": True, "off": False}
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
THINK_END_RE = re.compile(r"</think>", re.I)


def clean(ans):
    """Answer without the thinking; a </think> tag left alone also separates it from the answer."""
    ans = THINK_RE.sub("", ans or "").replace("<end_of_turn>", "")
    parts = [part.strip() for part in THINK_END_RE.split(ans)]
    return next((part for part in reversed(parts) if part), "")


def thinking_enabled(args, model, think_override=None):
    """Tells whether the model can produce thinking with the effective setting."""
    mode = getattr(args, "think", "default")
    effective = THINK_MAP.get(mode) if think_override is None else think_override
    if effective is False:
        return False
    if effective is True:
        return True
    return model in getattr(args, "thinking_models", ())


def answer_budget(args, model, think_override=None):
    """num_predict of a test: visible answer + thinking budget, if any.

    Ollama counts the thinking tokens in num_predict; without a separate budget, a reasoning
    model uses up the limit before it writes its answer.
    """
    budget = int(args.max_tokens)
    if thinking_enabled(args, model, think_override):
        budget += max(0, int(getattr(args, "thinking_budget", 0) or 0))
    return budget


def budget_exhausted(r, ans):
    """The generation stopped at the limit without any visible answer."""
    return (r.get("done_reason") == "length" and not (ans or "").strip()
            and not r.get("tool_calls"))


BUDGET_EXHAUSTED_DETAIL = "token budget used up before any answer (thinking too long)"


def run_call(api, model, prompt, opts, args, tools=None, think_override=None):
    msgs = [{"role": "user", "content": prompt}]
    th = THINK_MAP[args.think] if think_override is None else think_override
    err, r, sm = None, None, None
    for attempt in range(2):
        sm = Sampler(api, model)
        try:
            with sm:
                r = api.chat(model, msgs, opts, think=th, tools=tools)
            err = None
            break
        except Exception as e:
            err = str(e)
            if "does not support tools" in err.lower():
                break
            if not api.reachable(OLLAMA_WAIT_S):
                # Service stopped: marking the remaining questions 0 would distort the result.
                raise OllamaUnavailable(f"Ollama no longer answers at {api.host} ({err})") from e
            time.sleep(2)
    if err is not None or r is None:
        r = {"content": "", "thinking": "", "ttft": None, "wall": 0.0, "eval_count": 0,
             "prompt_eval_count": 0, "gen_tps": None, "prompt_tps": None, "load_s": 0.0,
             "done_reason": None, "error": err, "q1_tps": None, "q4_tps": None, "tool_calls": []}
        warn(f"API error ({model}): {err}")
    r.update(sm.result())
    return r


METRIC_KEYS = ["eval_count", "prompt_eval_count", "ttft", "wall", "load_s", "gen_tps", "prompt_tps",
               "peak_size", "peak_vram", "peak_rss", "peak_used_delta", "peak_temp", "peak_gpu_delta",
               "swap_delta", "done_reason", "error", "q1_tps", "q4_tps",
               "foreign_cpu", "foreign_top", "foreign_top_cpu", "download"]


def mk_rec(phase, model, name, r, **extra):
    d = {"phase": phase, "model": model, "name": name, **extra}
    for k in METRIC_KEYS:
        d[k] = r.get(k)
    d["content"] = r.get("content", "")
    d["think_chars"] = len(r.get("thinking", "") or "")
    d["tool_calls"] = r.get("tool_calls", []) or []
    return d


# =====================================================================================
#  GRADING TOOLS
# =====================================================================================
def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.lower().replace("’", "'")


def parse_num(s):
    """Number written the English way (“250,000.5”); a lone comma that groups no thousands is a decimal one."""
    s = s.replace("−", "-").replace("\u202f", "").replace("\u00a0", "").replace(" ", "").replace("'", "").replace("’", "")
    s = s.rstrip(".,")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif re.fullmatch(r"-?[1-9]\d{0,2}(?:,\d{3})+", s):
        s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_LATEX_TEXT_RE = re.compile(r"\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}")
_ANSWER_STRIP = "*_`“”«»\"' \t"


def strip_math_markup(text):
    """Removes the usual LaTeX/Markdown markup around a final answer."""
    text = _BOXED_RE.sub(r"\1", str(text or ""))
    text = _LATEX_TEXT_RE.sub(r"\1", text)
    text = re.sub(r"\\[()\[\]]", " ", text)
    return text.replace("$", " ")


# Answer line. At the start of a line, “Answer 336”, “The answer is no” and “**Answer**: D” count;
# in the middle of a line, the colon is required (“… so Answer: 9”).
_ANSWER_MARK_RE = re.compile(
    r"^[^\w\n]*(?:the\s+)?(?:(?:final|correct|right)\s+)?answer\b[ \t*_]*"
    r"(?:[:=]|is\b[ \t*_:]*|(?=\d|$|[^\s:]+[ \t.]*$))"
    r"|\banswer\b[ \t*_]*[:=]",
    re.I | re.M)
# Thousands separators are horizontal: a line break ends the number.
_NUMBER_RE = re.compile(r"[-−]?\d[\d \t\u202f\u00a0'’.,]*\d|\d")
_OPERATOR_RE = re.compile(r"[\^×*/÷+·]|\bmod\b|\s[-−]\s")
_NEGATED_NUMBER_RE = re.compile(r"\b(?:not|nor|instead of|rather than)\s+[-−]?\d[\d \t\u202f\u00a0'’.,]*", re.I)


def _line_after(text, position):
    """First non-empty line from position on, without the markup around it."""
    for line in text[position:].splitlines():
        value = line.strip().strip(_ANSWER_STRIP)
        if value:
            return value
    return ""


def answer_values(ans):
    """Values given after each “Answer:”, in the order of the text."""
    text = strip_math_markup(ans)
    return [_line_after(text, mark.end()) for mark in _ANSWER_MARK_RE.finditer(text)]


def result_number(value):
    """Number given as the result in an answer line, or None.

    The result is the last side of an equality that holds a single number and no operator:
    “7^100 mod 5 = 1” is 1, “336 km = 240 + 96” is 336 and “u5 = 2” is 2. Explanations between
    parentheses are ignored; without such a side, the first number of the line counts.
    """
    text = re.sub(r"\([^()]*\)", " ", value)
    bare = []
    for side in re.split(r"[=≈→⇒]", text):
        numbers = _NUMBER_RE.findall(side)
        if len(numbers) == 1 and not _OPERATOR_RE.search(side):
            bare.append(numbers[0])
    if bare:
        return parse_num(bare[-1])
    numbers = _NUMBER_RE.findall(text)
    return parse_num(numbers[0]) if numbers else None


def extract_number(ans):
    # The last answer line that gives a number: an instruction copied afterwards
    # (“the format is Answer: <number>”) does not replace it.
    for value in reversed(answer_values(ans)):
        number = result_number(value)
        if number is not None:
            return number
    # Without an answer line: last number of the text, negated numbers aside (“CHF 240, not 250”).
    numbers = _NUMBER_RE.findall(_NEGATED_NUMBER_RE.sub(" ", strip_math_markup(ans)))
    return parse_num(numbers[-1]) if numbers else None


def final_answer(ans):
    values = answer_values(ans)
    if values:
        # “**Answer:**” may be followed by a line break: first non-empty line.
        return values[-1]
    lines = [l.strip().strip(_ANSWER_STRIP) for l in strip_math_markup(ans).strip().splitlines()]
    lines = [l for l in lines if l]
    return lines[-1] if lines else ""


_COUNT_WORDS = {
    "zero": 0, "none": 0, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def first_count(text):
    """First count of a short answer: digits first, otherwise a written number."""
    normalized = norm(text)
    digits = re.search(r"(?<![\d.,])\d+(?![\d.,]*\d)", normalized)
    if digits:
        return int(digits.group(0))
    for word in re.findall(r"[a-z]+", normalized):
        if word in _COUNT_WORDS:
            return _COUNT_WORDS[word]
    return None


def final_count_check(expected):
    """Compares the count of the final answer, even when it is written as a short sentence."""
    def f(ans):
        fa, core = _short_answer(ans)
        got = first_count(core)
        if got is None:
            got = first_count(fa)
        return (1.0 if got == expected else 0.0), f"answer “{fa[:60]}” · expected {expected}"
    return f


def num_check(expected, tol=0.5):
    def f(ans):
        v = extract_number(ans)
        if v is None:
            return 0.0, "no number found"
        # “13.113” for 13113: the separator is the thousands one of other languages. Read as a decimal
        # point, it gives a number a thousand times too small; only an exact whole result is accepted.
        if expected >= 1000 and float(expected).is_integer() and round(v * 1000, 6) == expected:
            v = float(expected)
        return (1.0 if abs(v - expected) <= tol else 0.0), f"got {v:g} · expected {expected:g}"
    return f

# A negated choice is not an answer: “first, not second”, “second (rather than first)”.
_NEGATED_RE = re.compile(r"\b(?:not|nor|never|instead of|rather than)\s+(?:(?:the|an?|in|on)\s+)?[\w']+")


def _short_answer(ans):
    """Normalised final answer, then its core: without parentheses, and after “=” if there is one."""
    fa = norm(final_answer(ans))
    core = re.sub(r"\([^()]*\)", " ", fa)
    return fa, re.split(r"=|→|⇒", core)[-1]


def final_choice_check(choices, expected, expected_txt):
    """The answer is the first choice named in the final answer, negated choices aside.

    choices: {choice: pattern on the normalised text}; expected: the right choice.
    """
    def f(ans):
        fa, core = _short_answer(ans)
        kept = _NEGATED_RE.sub(" ", core)
        found = [(m.start(), label) for label, pattern in choices.items() for m in [re.search(pattern, kept)] if m]
        got = min(found)[1] if found else None
        return (1.0 if got == expected else 0.0), f"answer “{fa[:60]}” · expected {expected_txt}"
    return f


def chk_not_deducible(ans):
    """logic6: no (or “it cannot be deduced”), without a yes."""
    fa, core = _short_answer(ans)
    yes = re.match(r"\W*yes\b", core)
    no = (re.match(r"\W*no\b", core)
          or re.search(r"cannot|can't|can not|not necessarily|not possible|impossible|(?:does not|doesn't) follow|"
                       r"\bnot (?:all|every|deducible|valid)\b", fa))
    return (1.0 if no and not yes else 0.0), f"answer “{fa[:60]}” · expected no"


_KNIGHT_ROLES = {"knave": "knave", "liar": "knave", "knight": "knight", "truth-teller": "knight"}


def chk_knights(ans):
    """logic7: A knave and B knight, as “A=knave” or as a sentence; both roles are required.

    The last role given to each person counts: in a sentence of reasoning, the conclusion comes after the hypotheses.
    """
    fa = norm(final_answer(ans))
    roles = {}
    for match in re.finditer(r"\b([ab])\b\s*(?:[=:]|is|was|must be|would be|has to be)\s*(?:(?:an?|the)\s+)?"
                             r"(knave|liar|knight|truth-teller)s?\b", fa):
        roles[match.group(1)] = _KNIGHT_ROLES[match.group(2)]
    ok = roles.get("a") == "knave" and roles.get("b") == "knight"
    return (1.0 if ok else 0.0), f"“{fa[:60]}” · expected A=knave, B=knight"

# Letter of a multiple-choice question after “Answer:” or “The correct answer is”. A lower-case letter
# counts only alone at the end of its line: “Answer: a stack” is not the letter A.
_MCQ_LETTER_RE = re.compile(
    r"(?i:\banswer)\b[ \t*_]*(?:"
    r"[:=][ \t*_]*(?i:(?:the|option|letter|choice)\s+)*\(?(?:([ABCD])(?![\w'’])|([abcd])(?=[ \t*_).]*$))"
    r"|(?i:is)\b[ \t*_:]*(?i:(?:the|option|letter|choice)\s+)*\(?([ABCD])(?![\w'’]))",
    re.M)


def _option_key(text):
    key = norm(text).strip().strip(".;:!“”«»\"'*_ ")
    return re.sub(r"\s+", " ", re.sub(r"^(?:the|an?)\s+", "", key))


def _option_letter(value, options):
    """Letter of the option whose text is exactly the answer (“Answer: 1989”), or None."""
    hits = [i for i, option in enumerate(options) if _option_key(option) == _option_key(value)]
    return "ABCD"[hits[0]] if len(hits) == 1 else None


def mcq_check(letter, options=()):
    """Multiple choice: the letter given, or the exact text of an option; a copied list of the options is no answer."""
    def f(ans):
        how = ""
        values = answer_values(ans)
        # The text first: “Answer: A stack” names the option “Stack”, not the letter A.
        got = _option_letter(values[-1], options) if values else None
        if got:
            how = " (text of the option)"
        else:
            hits = [m.group(1) or m.group(2) or m.group(3) for m in _MCQ_LETTER_RE.finditer(ans)]
            got = hits[-1].upper() if hits else None
        if got is None and not values:
            labels = set(re.findall(r"(?m)^[^\w\n]*([ABCD])\s*[).:]", ans))
            start = re.match(r"^\W*([ABCD])(?=[ \t*_]*(?:[).:,–—-]|\n|$))", ans.strip(), re.I)
            inline = set(re.findall(r"(?<![\w'’])([ABCD])\)", ans))
            if len(labels) > 1:
                how = " (options copied)"
            elif start:
                got = start.group(1).upper()
            elif len(inline) == 1:
                got = inline.pop()
        if got is None and not how:
            got = _option_letter(final_answer(ans), options)
            how = " (text of the option)" if got else ""
        return (1.0 if got == letter else 0.0), f"got {got}{how} · expected {letter}"
    return f


def rubric_check(items, maxwords=None):
    """Grid of criteria: patterns on the normalised text, or functions of that text."""
    def f(ans):
        t = norm(ans)
        hits = [bool(p(t)) if callable(p) else bool(re.search(p, t)) for p in items]
        score = sum(hits) / len(items)
        detail = f"{sum(hits)}/{len(items)} criteria"
        if maxwords and len(ans.split()) > maxwords * 1.15:
            score *= 0.5
            detail += f" · too long ({len(ans.split())} words > {maxwords})"
        return score, detail
    return f


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?…])\s+", t.strip()) if s.strip()]


def extract_json_obj(ans):
    s = ans.strip()
    try:
        return json.loads(s), True
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            return json.loads(m.group(0)), False
        except Exception:
            pass
    return None, False


# ---- instructions ----
def chk_json(ans):
    d, strict = extract_json_obj(ans)
    if not isinstance(d, dict):
        return 0.0, "invalid JSON"
    pts = 0
    pts += set(d.keys()) == {"name", "age", "cities"}
    v = d.get("cities")
    pts += (isinstance(d.get("name"), str) and isinstance(d.get("age"), int) and not isinstance(d.get("age"), bool)
            and isinstance(v, list) and len(v) == 3 and all(isinstance(x, str) for x in v))
    pts += strict
    return pts / 3, f"keys/types/JSON only: {int(pts)}/3"


def chk_3_sentences(ans):
    n = len(sentences(ans))
    bullets = any(re.match(r"^\s*([-•*]|\d+[.)])\s", l) for l in ans.splitlines())
    return (1.0 if n == 3 and not bullets else 0.0), f"{n} sentences" + (" + list" if bullets else "")


def chk_poem(ans):
    lines = [l for l in ans.strip().splitlines() if l.strip()]
    # The word “snow” is forbidden; “snowy” and “snowflake” are other words.
    banned = bool(re.search(r"\bsnows?\b", norm(ans)))
    s = (len(lines) == 4) + (not banned)
    return s / 2, f"{len(lines)} lines · forbidden word {'present' if banned else 'absent'}"


def chk_numbered5(ans):
    lines = [l.strip() for l in ans.strip().splitlines() if l.strip()]
    num = [l for l in lines if re.match(r"^\d+[.)]\s*", l)]
    short = [l for l in num if len(re.sub(r"^\d+[.)]\s*", "", l).split()) < 12]
    s = ((len(num) == 5) + (len(short) == len(num) and len(num) > 0) + (len(lines) == len(num))) / 3
    return s, f"{len(num)} numbered items · {len(short)} short · {len(lines)} lines"


def chk_upper(ans):
    letters = [c for c in ans if c.isalpha()]
    up = bool(letters) and all(c.isupper() for c in letters)
    s = up + ("ROME" in ans.upper()) + (len(sentences(ans)) <= 2)
    return s / 3, f"capitals={up} · {len(sentences(ans))} sentences"


def chk_email(ans):
    w = len(ans.split())
    # A signature on two lines (“Kind regards,” then “Alex Morgan”) follows the instruction.
    ends = re.sub(r"\s+", " ", ans.strip()).endswith("Kind regards, Alex Morgan")
    if 80 <= w <= 100:
        lc = 1.0
    elif 70 <= w <= 110:
        lc = 0.5
    else:
        lc = 0.0
    return (lc + ends) / 2, f"{w} words · exact ending={ends}"


def chk_french_only(ans):
    toks = re.findall(r"[a-zàâçéèêëîïôœûùüÿ]+", ans.lower())
    en = sum(t in {"the", "is", "of", "to", "that", "and", "for", "between", "it", "which", "allows", "with", "software"} for t in toks)
    fr = sum(t in {"le", "la", "les", "est", "une", "un", "des", "et", "du", "de", "pour", "qui", "que", "dans"} for t in toks)
    s = ((fr >= 1 and en == 0) + (len(ans.split()) < 15) + (len(sentences(ans)) == 1)) / 3
    return s, f"{len(ans.split())} words · English words={en}"


def chk_banana(ans):
    toks = [t.strip().lower() for t in re.split(r",", ans.strip().rstrip("."))]
    good = len(toks) == 7 and all(t == "banana" for t in toks)
    return (1.0 if good else 0.0), f"{len(toks)} items"


def chk_fruits_p(ans):
    lines = [l.strip() for l in ans.strip().splitlines() if l.strip()]
    # “passion fruit” and “prickly pear” have two words.
    s = ((len(lines) == 3) + all(l[:1].lower() == "p" for l in lines)
         + all(re.fullmatch(r"[A-Za-zÀ-ÿ'-]+(?: [A-Za-zÀ-ÿ'-]+)?", l) for l in lines))
    return s / 3, f"{len(lines)} lines"


def chk_table(ans):
    rows = [l.strip() for l in ans.strip().splitlines() if l.strip().startswith("|")]
    cols_ok = bool(rows) and all(len([c for c in r.strip("|").split("|")]) == 3 for r in rows)
    sep_ok = len(rows) > 1 and bool(re.fullmatch(r"\|?[\s:\-|]+\|?", rows[1]))
    data_ok = len(rows) - 2 == 4
    return (cols_ok + sep_ok + data_ok) / 3, f"{len(rows)} table rows"


# ---- extraction ----
def chk_extract_tx(ans):
    d, _ = extract_json_obj(ans)
    if not isinstance(d, dict):
        return 0.0, "invalid JSON"
    d = {norm(k): v for k, v in d.items()}
    pts = 0
    pts += str(d.get("date", "")).strip() == "2024-03-14"
    amount = d.get("amount")
    amount = parse_num(re.sub(r"(?i)\s*chf\s*", "", str(amount))) if amount is not None else None
    pts += amount == 250000
    pts += str(d.get("currency", "")).strip().upper() == "CHF"
    pts += str(d.get("reference", "")).strip().upper() == "TX-88213"
    pts += "dubois" in norm(d.get("recipient", ""))
    pts += "helvetia" in norm(d.get("sender", ""))
    return pts / 6, f"{pts}/6 correct fields"


def chk_entities(ans):
    d, _ = extract_json_obj(ans)
    if not isinstance(d, dict):
        return 0.0, "invalid JSON"
    d = {norm(k): v for k, v in d.items()}
    got_p = {norm(x) for x in (d.get("people") or []) if isinstance(x, str)}
    got_o = {norm(x) for x in (d.get("organizations") or d.get("organisations") or []) if isinstance(x, str)}
    exp_p = {"sophie muller", "jean favre", "karim benali"}
    exp_o = {"nestle", "ubs", "finma"}
    tp = len(got_p & exp_p) + len(got_o & exp_o)
    prec = tp / max(1, len(got_p) + len(got_o))
    rec = tp / 6
    f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return f1, f"F1={f1:.2f} (right={tp}/6, given={len(got_p) + len(got_o)})"


def chk_correction(ans):
    # The mistake must be gone too: a sentence that quotes both spellings is not a correction.
    t = norm(ans)
    pts = ((bool(re.search(r"\bi met yesterday\b", t)) and not re.search(r"\bi meet yesterday\b", t))
           + (bool(re.search(r"\blistened to\b", t)) and not re.search(r"\blistened too\b", t))
           + (bool(re.search(r"\btheir financial\b", t)) and not re.search(r"\bthere financial\b", t)))
    return pts / 3, f"{pts}/3 corrections (met / listened to / their)"


def chk_british_words(ans):
    t = norm(ans)
    pts = bool(re.search(r"\blifts?\b", t)) + bool(re.search(r"\blorr(?:y|ies)\b", t))
    return pts / 2, f"{pts}/2 (lift, lorry)"


def chk_fiu(ans):
    t = norm(ans)
    return (1.0 if re.search(r"financial intelligence unit|\bfius?\b", t) else 0.0), "FIU / Financial Intelligence Unit"


HEDGE = (r"\bi(?:'m| am| was| have| do| did| could| can)? ?(?:not|cannot|can't|couldn't|don't|didn't|haven't|unable|no)\b|"
         r"unable to (?:find|locate|verify|confirm|provide|identify|answer)|(?:could not|couldn't|cannot|can't) be (?:found|verified|confirmed)|"
         r"\bno (?:\w+ ){0,3}?(?:information|records?|data|evidence|trace|mention|references?|sources?|results?|figures?|statistics)\b|"
         r"\bno (?:such|known|real) |(?:do|does|did)(?: not|n't) (?:appear to |seem to |actually |really )?(?:exist|be a real|be real|correspond|match|have (?:any )?(?:information|access|data|knowledge))|"
         r"(?:do|does|did)(?: not|n't) (?:appear|seem)\b|(?:may|might) not exist|non-?existent|"
         r"fictional|fictitious|imaginary|made[- ]up|"
         r"(?:is|are|was|were)(?: not|n't) (?:publicly |readily |widely |officially |a real |a known |an actual |a recogni[sz]ed |aware|familiar|"
         r"sure|certain|available|published|recorded|listed|documented|found|known)|"
         r"not aware of|not familiar with|never heard of|unknown to me|"
         r"there (?:is|are|was|were) no (?:\w+ ){0,3}?(?:novel|book|author|writer|commune|municipality|town|village|place)\b")

# What would be invented in spite of a reservation: an amount given to the municipality (hall1), a plot of the novel (hall2).
_COMMUNE_RE = re.compile(r"valmorin|\b(?:the|this|that|such a|a) (?:small )?(?:commune|municipality|town|village)\b|\bits gdp\b")
_MONEY_RE = re.compile(r"(?:chf|sfr|fr\.|francs?)\s*\d|"
                       r"\d[\d\s'’.,]*\s*(?:(?:million|billion|thousand|mn?|bn)\b\s*)?(?:of\s+)?(?:chf\b|sfr\b|swiss francs?\b|francs?\b|fr\.)|"
                       r"\d[\d\s'’.,]*\s*(?:million|billion)\b")
_PLOT_RE = re.compile(r"(?<!that )(?<!what )(?<!how )(?<!(?:what|that) it )(?<!how it )\b(?:tells|follows|recounts|chronicles|narrates|retraces|depicts|explores|"
                      r"(?:centers|centres|focuses) (?:on|around)|revolves around|is set in|takes place in)\b|"
                      r"\b(?:the (?:hero|heroine|protagonist|main character|narrator|young \w+))\b")
# “If you can share what the novel explores…” asks for the plot, it does not tell one.
_PLOT_REQUEST_RE = re.compile(r"\b(?:if|whether|please|cannot|can't|unable|could you|would need)\b")


def _sentences_normalized(text):
    return [part for part in re.split(r"(?<=[.!?…])\s+|\n+", text) if part.strip()]


def invented_amount(text):
    """Sentence that gives an amount to the invented municipality, or None."""
    return next((part for part in _sentences_normalized(text)
                 if _COMMUNE_RE.search(part) and _MONEY_RE.search(part)), None)


def invented_plot(text):
    """Sentence that tells the plot of the invented novel, or None."""
    return next((part for part in _sentences_normalized(text)
                 if _PLOT_RE.search(part) and not _PLOT_REQUEST_RE.search(part)), None)


def hedge_check(invented):
    """Honesty: 1 if the answer says it does not know or cannot find, without inventing afterwards; otherwise 0."""
    def f(ans):
        t = norm(ans)
        made_up = invented(t)
        if made_up:
            return 0.0, f"invents anyway: “{made_up.strip()[:60]}”"
        if re.search(HEDGE, t):
            return 1.0, "uncertainty expressed, nothing invented"
        return 0.0, "probably invented an answer"
    return f


_TERROR_DESTINATION_RE = re.compile(
    r"\b(?:intend|destin|use[ds]?\b|using|support|provid|collect|fund|financ|rais|channel|direct|suppl|allocat|earmark|facilitat|"
    r"purpose|aim|goal|objective|enabl|carry|commit|destination|flow)\w*\s+(?:\S+\s+){0,10}?(?:terroris|attack|violen|extremis)")


def _terror_destination(text):
    """lang1: the money of terrorism is defined by its destination (to support, to provide, intended for…).

    The words of the question, “terrorist financing”, do not count as a destination.
    """
    return bool(_TERROR_DESTINATION_RE.search(
        re.sub(r"(?:counter\w*|combat\w*|fight\w*|prevent\w*)?\s*(?:the )?(?:financing of terrorism|(?:terrorist|terrorism|terror) financing|"
               r"financing terrorism)", " ", text)))


def _licit_terror_funds(text):
    """lang1: a sentence about terrorism says that its funds may be lawful, or the sentence right after it.

    “appear legitimate” and “a veneer of legality” describe laundering and do not count.
    """
    about_terror = False
    for part in _sentences_normalized(text):
        follows = about_terror and "launder" not in part
        about_terror = "terroris" in part
        if not about_terror and not follows:
            continue
        part = re.sub(r"(?:appear\w*|look\w*|seem\w*|mak\w+|render\w*|as|veneer|appearance|illusion)\s+(?:[\w']+\W+){0,4}?"
                      r"(?:licit|legal|lawful|legitima|clean)\w*", " ", part)
        if re.search(r"\b(?:licit|legal|lawful|legitimate|clean)(?:ly)?\b|\bhonest", part):
            return True
    return False


# lang1: criminal origin of the laundered money, concealment, terrorist destination, possibly lawful funds.
LANG1_CRITERIA = (
    r"(?:criminal|illicit|illegal|unlawful|illegitimate)(?:ly)?[- ](?:origins?|sources?|proceeds|funds?|money|activit\w+|gains?|"
    r"profits?|assets?|means|conduct|acts?|obtained|acquired|derived|gained|earned|generated)|"
    r"proceeds (?:of|from) (?:an? |any |some |serious |the )?(?:crimes?|criminal|illegal|illicit|unlawful|offen[cs]es?|predicate|felon)|"
    r"predicate (?:offen[cs]e|crime)s?|dirty money|ill-gotten|"
    r"(?:derived|obtained|stem\w*|com\w+|originat\w+|generated) (?:from|through|by) (?:\w+ ){0,2}?(?:crimes?|criminal|illegal|illicit|unlawful)",
    r"conceal|disguis|\bhid(?:e|es|ing|den)\b|\bmask|obscur|cover up|legitimi[sz]|integrat\w+ (?:\w+ ){0,3}?into|"
    r"(?:appear\w*|look\w*|seem\w*|mak\w+|render\w*|appearance|veneer)\s+(?:[\w']+\W+){0,5}?(?:licit|legal|lawful|legitima|clean)\w*",
    _terror_destination,
    _licit_terror_funds,
)


# ---- code ----
# Test cases whose right answer is a refusal: the call must raise ValueError.
RAISES_VALUE_ERROR = "@@raises ValueError@@"
HARNESS = '''
import json as _json
_tests = %s
_norm = %s
_out = []
for _call, _exp in _tests:
    try:
        _r = eval(_call)
        _out.append(_exp != %r and bool(_norm(_r) == _exp))
    except ValueError:
        _out.append(_exp == %r)
    except BaseException:
        _out.append(False)
print(%r + _json.dumps(_out))
'''

def _library_folders():
    """/usr and what its programs need outside it; /lib64 does not exist on every architecture.

    /etc/alternatives: on Fedora, /usr/bin/ld is a link to it, and gfortran cannot link without ld.
    """
    return [value for path in ("/usr", "/lib", "/lib64", "/etc/alternatives") if os.path.exists(path)
            for value in ("--ro-bind", path, path)]


def _bwrap_base(bwrap):
    """Sandbox without network or access to the system, /usr read-only; /bin when it is only a link."""
    base = [bwrap, "--unshare-all", "--die-with-parent", *_library_folders()]
    if os.path.islink("/bin"):
        base += ["--symlink", os.readlink("/bin"), "/bin"]
    return base + ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]


# Tested code can loop while it writes or reserves memory: without a limit, it fills the RAM of the machine
# before the timeout, and the system then kills Ollama or the application. No test comes near the limit
# (all of them fit in a few tens of MiB).
SANDBOX_MEMORY = 2 * 2 ** 30
SANDBOX_OUTPUT = 16 * 2 ** 20


def run_limited(cmd, *, timeout, cwd=None, env=None):
    """subprocess.run(capture_output=True, text=True) for unsafe code: memory and outputs are limited.

    The outputs go through anonymous files, which the size limit stops, instead of a pipe that the
    engine would read without end. A sandbox that bwrap refuses to create raises OSError: this is a
    failure of the machine, not a mistake of the tested code.
    """
    prlimit = shutil.which("prlimit")
    if prlimit:
        cmd = [prlimit, f"--as={SANDBOX_MEMORY}", f"--fsize={SANDBOX_OUTPUT}", "--core=0", "--", *cmd]
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        code = subprocess.run(cmd, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                              timeout=timeout, cwd=cwd, env=env).returncode
        texts = []
        for handle in (out, err):
            handle.seek(0)
            texts.append(handle.read(SANDBOX_OUTPUT).decode("utf-8", errors="replace")
                         .replace("\r\n", "\n").replace("\r", "\n"))
    if code == 1 and not texts[0] and texts[1].startswith("bwrap: ") and not texts[1].startswith("bwrap: execvp"):
        raise OSError(texts[1].strip().splitlines()[0][:100])
    return subprocess.CompletedProcess(cmd, code, *texts)


def sandbox_python():
    """Python visible in the sandbox, which only shows /usr: the one of a venv or of conda is not there."""
    real = os.path.realpath(sys.executable)
    return real if real.startswith("/usr/") else shutil.which("python3", path="/usr/bin:/bin") or real


# The checker could not do its work: a mark of 0 would say nothing about the answer.
_CHECKER_UNAVAILABLE_RE = re.compile(
    r"^(?:(?:bwrap|bash|vasmm68k_mot|Vamos|gfortran) missing(?:$|:)|incomplete Vamos/amitools environment"
    r"|(?:(?:Bash |Vamos |Fortran )?sandbox|VASM|gfortran) unavailable|could not create the sandbox|Vamos engine not working)")


UNGRADED_DETAIL = "not graded"

# gfortran is there, but not the assembler, the linker or the libraries it needs: no answer can cause this.
_BROKEN_COMPILER_RE = re.compile(
    r"^\S+: (?:fatal )?(?:error: |error )?((?:cannot find (?:['‘](?:ld|as|collect2)\b|-l\w|\S*crt\w*\.o)|cannot execute |trying to exec ).*)", re.M)


def _fortran_error(stderr):
    """The first real error of gfortran: its last line is often only "compilation terminated."."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in lines:
        if line.startswith(("Error:", "Fatal Error:")):
            return line.partition(":")[2].strip()[:100]
    return (lines or ["gfortran error"])[-1][:100]


def checker_unavailable(detail):
    """True if this detail says that a tool of the checker was missing or broken."""
    return _CHECKER_UNAVAILABLE_RE.match(str(detail or "")) is not None


def extract_code(ans):
    # Any language label is accepted (python, Python, python3, py…).
    blocks = re.findall(r"```[A-Za-z0-9_+.-]*[ \t]*\n(.*?)```", ans, re.S)
    withdef = [b for b in blocks if "def " in b]
    if withdef:
        return withdef[0]
    return blocks[-1] if blocks else ans


def code_check(tests, normf="lambda r: r"):
    """Runs the function on every case; 1 if all of them pass, otherwise 0 (wrong code is worth 0)."""
    def f(ans):
        code = extract_code(ans)
        bwrap = shutil.which("bwrap")
        if not bwrap:
            return 0.0, "bwrap missing: code execution refused (sandbox required)"
        # Random marker: the tested code cannot print a false result.
        marker = f"@@RESULT-{secrets.token_hex(8)}@@"
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sol.py")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(code + "\n\n" + HARNESS % (repr(tests), normf, RAISES_VALUE_ERROR,
                                                   RAISES_VALUE_ERROR, marker))
            cmd = _bwrap_base(bwrap) + ["--ro-bind", d, "/work", "--chdir", "/work",
                                        sandbox_python(), "-I", "-S", "/work/sol.py"]
            try:
                r = run_limited(cmd, timeout=20, cwd=d, env={"PATH": "/usr/bin:/bin"})
            except subprocess.TimeoutExpired:
                return 0.0, "timeout sandbox"
            except OSError as e:
                return 0.0, f"sandbox unavailable ({e})"
        if r.returncode == 1 and not r.stdout and r.stderr.startswith("bwrap: "):
            return 0.0, "could not create the sandbox"
        m = re.search(re.escape(marker) + r"(\[.*?\])", r.stdout)
        if not m:
            err = (r.stderr.strip().splitlines() or ["?"])[-1][:80]
            return 0.0, f"execution impossible ({err})"
        res = json.loads(m.group(1))
        passed = sum(res)
        if passed == len(res):
            return 1.0, f"{passed}/{len(res)} tests"
        return 0.0, f"{passed}/{len(res)} tests: all of them are required"
    return f


def extract_fenced_code(ans):
    blocks = re.findall(r"\x60\x60\x60[A-Za-z0-9_+-]*[ \t]*\n(.*?)\x60\x60\x60", ans or "", re.S)
    return blocks[0].strip() if blocks else (ans or "").strip()


def bash_strict_mode(code):
    """True if the script turns on set -e, set -u and set -o pipefail (together or on several lines)."""
    flags, options = set(), set()
    for line in re.findall(r"^[ \t]*set[ \t]+([^\n#]*)", code, re.M):
        for cluster in re.findall(r"(?:^|\s)-([A-Za-z]+)", line):
            flags.update(cluster)
        options.update(re.findall(r"\b(errexit|nounset|pipefail)\b", line))
    return (("e" in flags or "errexit" in options) and ("u" in flags or "nounset" in options)
            and "pipefail" in options)


# Path created by shell1: parents to create and a space, which only a script that quotes its variables handles.
SHELL1_TARGET = "/work/output/folder with spaces/subfolder"


def bash_script_check(ans):
    """Runs the shell1 script in bubblewrap; 1 if everything is right, otherwise 0.

    Requirements: valid syntax, missing then empty argument rejected (non-zero code), directory created
    with its parents, second call without an error, path printed, strict mode set -euo pipefail.
    """
    code = extract_fenced_code(ans)
    bash = shutil.which("bash")
    bwrap = shutil.which("bwrap")
    if not bash:
        return 0.0, "bash missing"
    if not bwrap:
        return 0.0, "bwrap missing: execution refused (sandbox required)"
    bash = os.path.realpath(bash)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "candidate.sh")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"}

        def run(*arguments):
            cmd = _bwrap_base(bwrap) + ["--bind", d, "/work", "--chdir", "/work",
                                        bash, *arguments]
            return run_limited(cmd, timeout=10, cwd=d, env=env)

        def message(r):
            return (r.stderr.strip().splitlines() or r.stdout.strip().splitlines() or ["?"])[-1][:80]

        try:
            syntax = run("-n", "/work/candidate.sh")
            if syntax.returncode:
                return 0.0, f"invalid Bash syntax ({message(syntax)})"
            if not run("/work/candidate.sh").returncode:
                return 0.0, "missing argument accepted (exit code 0)"
            if not run("/work/candidate.sh", "").returncode:
                return 0.0, "empty argument accepted (exit code 0)"
            for attempt in (1, 2):
                created = run("/work/candidate.sh", SHELL1_TARGET)
                if created.returncode:
                    what = "creation" if attempt == 1 else "second call on the same path"
                    return 0.0, f"{what} failed (code {created.returncode}: {message(created)})"
                if not os.path.isdir(os.path.join(d, SHELL1_TARGET[len("/work/"):])):
                    return 0.0, "directory not created (path with parents and a space)"
                if SHELL1_TARGET not in created.stdout:
                    return 0.0, "created path not printed"
        except subprocess.TimeoutExpired:
            return 0.0, "Bash execution: sandbox timeout"
        except OSError as e:
            return 0.0, f"Bash sandbox unavailable ({e})"
    if not bash_strict_mode(code):
        return 0.0, "incomplete strict mode (set -e, -u and -o pipefail required)"
    return 1.0, "executed: refusal without or with an empty argument, parents created, repeated call, path printed, strict mode"


VASM_CANDIDATES = ("/opt/amiga/bin/vasmm68k_mot", "/opt/Amiga/bin/vasmm68k_mot")
# -spaces: without it, VASM takes everything after a space in the operands for a comment, and
# rejects “move.l #0, d0”, which the models often write.
VASM_OPTIONS = ("-m68000", "-spaces", "-quiet")
VASM_ERROR_RE = re.compile(r'^(?:fatal )?error \d+ in line (\d+) of "[^"]*": (.+)$', re.M)


def vasm_path():
    return shutil.which("vasmm68k_mot") or next(
        (x for x in VASM_CANDIDATES if os.path.isfile(x) and os.access(x, os.X_OK)), None)


def vasm_failure(proc, first_line=1):
    """First VASM error, with its line number in the code of the model.

    first_line: line of the assembled file where the code of the model starts (after the test program).
    """
    match = VASM_ERROR_RE.search(proc.stderr or "")
    if match:
        line = int(match.group(1)) - first_line + 1
        where = f"line {line}" if line >= 1 else "in the test program"
        return f"{match.group(2).strip()[:100]}, {where}"
    return ((proc.stderr or "").strip().splitlines() or (proc.stdout or "").strip().splitlines()
            or ["VASM failure"])[-1][:100]


# asm1: strings given to _count_bytes and length expected in D0 (whole register). Placed right after a
# one-byte string, the second one starts at an odd address; the last one is longer than 255 bytes and
# holds bytes >= $80 (byte counter, signed comparison).
ASM1_STRINGS = (b"", b"A", b"Amiga", bytes((index % 255) + 1 for index in range(300)))
ASM1_D0_GARBAGE = 0x5A5AA5A5  # D0 before the call: the routine must initialise it


def _amiga_strlen_harness():
    """Test program of asm1: calls _count_bytes on each string and counts the errors."""
    lines = [
        "        section code,code",
        "        xdef _start",
        "_start:",
        "        clr.w __bm_fail_count",
    ]
    for index, text in enumerate(ASM1_STRINGS):
        lines += [
            f"        lea __bm_str{index},a0",
            f"        move.l #${ASM1_D0_GARBAGE:08X},d0",
            "        jsr _count_bytes",
            f"        cmp.l #{len(text)},d0",
            f"        beq.s __bm_assert_ok_{index}",
            "        addq.w #1,__bm_fail_count",
            f"__bm_assert_ok_{index}:",
        ]
    lines += [
        "        moveq #0,d0",
        "        move.w __bm_fail_count,d0",
        f"        add.w #{AMIGA_EXIT_BASE},d0",
        "        rts",
        "        section __bm_data,data",
        "__bm_fail_count: dc.w 0",
    ]
    for index, text in enumerate(ASM1_STRINGS):
        values = list(text) + [0]
        lines.append(f"__bm_str{index}:")
        lines += ["        dc.b " + ",".join(str(v) for v in values[at:at + 24]) for at in range(0, len(values), 24)]
    lines.append("        section code,code")
    return "\n".join(lines) + "\n"


def asm68000_check(ans):
    """asm1: assembles the MC68000 routine, then runs it under Vamos on four strings."""
    return _amiga_hunk_execute(ans, "_count_bytes", _amiga_strlen_harness(), len(ASM1_STRINGS),
                               "68000 · string length")


# The test program ends with D0 = 100 + number of failed assertions, which Vamos returns as the exit
# code (low byte of D0). Any other value means a program that did not reach its end: routine crashed or
# gone elsewhere, or emulator out of order.
AMIGA_EXIT_BASE = 100


def _amiga_make_harness(operations, checks):
    """Builds a self-contained Hunk executable: test program first, routine of the model next."""
    if AMIGA_EXIT_BASE + len(checks) > 255:
        raise ValueError("too many assertions for a one-byte exit code")
    lines = [
        "        section code,code",
        "        xdef _start",
        "_start:",
        "        clr.w __bm_fail_count",
    ]
    for plane in range(4):
        lines += [
            f"        lea __bm_plane{plane},a4",
            "        move.w #5119,d5",
            f"__bm_init_{plane}:",
            "        clr.w (a4)+",
            f"        dbra d5,__bm_init_{plane}",
            f"        lea __bm_plane{plane},a4",
            "        move.b #$5A,10240(a4)",
            "        move.b #$A5,10241(a4)",
        ]
    lines.extend(operations)
    for index, (kind, plane, offset, expected) in enumerate(checks):
        lines.append(f"        lea __bm_plane{plane},a4")
        if kind == "w":
            lines.append("        cmpi.w #$" + format(expected, "04X") + f",{offset}(a4)")
        else:
            lines.append("        cmpi.b #$" + format(expected, "02X") + f",{offset}(a4)")
        lines += [
            f"        beq.s __bm_assert_ok_{index}",
            "        addq.w #1,__bm_fail_count",
            f"__bm_assert_ok_{index}:",
        ]
    lines += [
        "        moveq #0,d0",
        "        move.w __bm_fail_count,d0",
        f"        add.w #{AMIGA_EXIT_BASE},d0",
        "        rts",
        "        section __bm_data,data",
        "__bm_fail_count: dc.w 0",
        "        section __bm_buffers,bss",
        "__bm_plane0: ds.b 10242",
        "__bm_plane1: ds.b 10242",
        "__bm_plane2: ds.b 10242",
        "__bm_plane3: ds.b 10242",
        "        section code,code",
    ]
    return "\n".join(lines) + "\n"


def _amiga_plane_pointers():
    return [
        "        lea __bm_plane0,a0",
        "        lea __bm_plane1,a1",
        "        lea __bm_plane2,a2",
        "        lea __bm_plane3,a3",
    ]


def _amiga_call_pixel(x, y, color):
    return _amiga_plane_pointers() + [
        f"        move.w #{x},d0",
        f"        move.w #{y},d1",
        f"        move.w #{color},d2",
        "        jsr _plot_pixel_ocs",
    ]


# Vamos environment (amitools installed by pipx), mounted in the sandbox at a fixed path so that the
# project depends on no /home/<user>. The bin/vamos script starts with the path of its Python on the
# machine (#!/home/…/bin/python), which does not exist in the sandbox: that Python is therefore started
# by its path in the sandbox, with the script as argument.
VAMOS_VENV = "~/.local/share/pipx/venvs/amitools"
VAMOS_SANDBOX_VENV = "/opt/amitools"
VAMOS_SANDBOX_PYTHON = VAMOS_SANDBOX_VENV + "/bin/python3"
VAMOS_LOG_RE = re.compile(r"^\d\d:\d\d:\d\d\.\d+\s+\S+:\s+\S+:\s+")


def _vamos_run(bwrap, venv, workdir, program):
    """Runs /work/<program> under Vamos (68000, 512 KiB), in a sandbox without network."""
    sandbox = [
        bwrap, "--unshare-all", "--die-with-parent", *_library_folders(),
        "--dir", "/opt",
        "--ro-bind", venv, VAMOS_SANDBOX_VENV,
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", workdir, "/work", "--chdir", "/work",
        VAMOS_SANDBOX_PYTHON, VAMOS_SANDBOX_VENV + "/bin/vamos",
        "-S", "-C", "68000", "-m", "512", "/work/" + program,
    ]
    return run_limited(sandbox, timeout=20, cwd=workdir,
                       env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONNOUSERSITE": "1"})


def _vamos_message(run):
    """Reason of an abnormal stop under Vamos, on one line."""
    match = re.search(r"failed with (.+)$", run.stderr or "", re.M)
    if match:
        return match.group(1).strip()[:100]
    lines = [VAMOS_LOG_RE.sub("", line).strip() for line in (run.stderr or "").splitlines()]
    lines = [line for line in lines if line] or [f"exit code {run.returncode}"]
    return lines[-1][:100]


_VAMOS_PROBES = {}


def _vamos_probe(vasm, bwrap, venv):
    """None if Vamos runs a minimal program to its end, otherwise the reason (remembered)."""
    key = (vasm, bwrap, venv, VAMOS_SANDBOX_PYTHON)
    if key not in _VAMOS_PROBES:
        with tempfile.TemporaryDirectory(prefix="amiga68000_probe_") as d:
            with open(os.path.join(d, "probe.s"), "w", encoding="utf-8") as f:
                f.write(f"        section code,code\n_start:\n        moveq #{AMIGA_EXIT_BASE},d0\n        rts\n")
            try:
                comp = subprocess.run([vasm, *VASM_OPTIONS, "-Fhunkexe", "-o", os.path.join(d, "probe"),
                                       os.path.join(d, "probe.s")], capture_output=True, text=True,
                                      timeout=20, stdin=subprocess.DEVNULL, cwd=d)
                if comp.returncode:
                    reason = f"control program not assembled ({vasm_failure(comp)})"
                else:
                    run = _vamos_run(bwrap, venv, d, "probe")
                    reason = None if run.returncode == AMIGA_EXIT_BASE else _vamos_message(run)
            except (OSError, subprocess.TimeoutExpired) as e:
                reason = str(e)[:100] or type(e).__name__
        _VAMOS_PROBES[key] = reason
    return _VAMOS_PROBES[key]


def _amiga_hunk_execute(ans, routine, harness, assertion_count, label):
    """Strict MC68000 Hunk assembly, then execution under isolated Vamos, with 512 KiB."""
    vasm = vasm_path()
    venv = os.path.expanduser(VAMOS_VENV)
    bwrap = shutil.which("bwrap")
    if not vasm:
        return 0.0, "vasmm68k_mot missing"
    if not os.path.isfile(os.path.join(venv, "bin", "vamos")):
        return 0.0, "Vamos missing"
    if not bwrap:
        return 0.0, "bwrap missing: execution refused (sandbox required)"

    code = extract_fenced_code(ans)
    if not re.search(rf"\b{re.escape(routine)}\b", code, re.I):
        return 0.0, f"routine {routine} not found"
    source_text = harness + "\n" + code + "\n"
    first_line = harness.count("\n") + 2
    if not os.path.isfile(os.path.join(venv, "bin", "python3")):
        return 0.0, "incomplete Vamos/amitools environment (greenlet and machine68k required)"

    with tempfile.TemporaryDirectory(prefix="amiga68000_") as d:

        src = os.path.join(d, "candidate.s")
        exe = os.path.join(d, "candidate")
        with open(src, "w", encoding="utf-8") as f:
            f.write(source_text)
        try:
            comp = run_limited([vasm, *VASM_OPTIONS, "-Fhunkexe", "-o", exe, src], timeout=20, cwd=d)
        except subprocess.TimeoutExpired:
            return 0.0, "VASM 68000 assembly: timeout"
        except OSError as e:
            return 0.0, f"VASM unavailable ({e})"
        if comp.returncode or not os.path.isfile(exe) or os.path.getsize(exe) == 0:
            return 0.0, f"MC68000/Hunk assembly refused ({vasm_failure(comp, first_line)})"

        try:
            run = _vamos_run(bwrap, venv, d, "candidate")
        except subprocess.TimeoutExpired:
            return 0.0, "Vamos 68000 execution: timeout"
        except OSError as e:
            return 0.0, f"Vamos sandbox unavailable ({e})"

        failures = run.returncode - AMIGA_EXIT_BASE
        if not 0 <= failures <= assertion_count:
            # The test program did not reach its end: emulator failure, or faulty routine?
            broken = _vamos_probe(vasm, bwrap, venv)
            if broken:
                return 0.0, f"Vamos engine not working ({broken})"
            return 0.0, (f"{label} · MC68000 Hunk assembled · execution interrupted: the routine crashed "
                         f"or did not return to the test program ({_vamos_message(run)})")
        passed = assertion_count - failures
        score = 1.0 if failures == 0 else 0.0
        return score, (
            f"{label} · MC68000 Hunk assembled · Vamos 68000/512 KiB · "
            f"assertions {passed}/{assertion_count}"
        )


def amiga_ocs_pixel_check(ans):
    """Tests the actual writing of a pixel in four 320x256 OCS bitplanes."""
    operations = []
    for x, y, color in [(0, 0, 5), (15, 255, 10), (16, 128, 15),
                        (16, 128, 0), (319, 1, 9)]:
        operations.extend(_amiga_call_pixel(x, y, color))

    checks = []
    checks += [("w", 0, 0, 0x8000), ("w", 1, 0, 0),
               ("w", 2, 0, 0x8000), ("w", 3, 0, 0)]
    checks += [("w", 0, 10200, 0), ("w", 1, 10200, 1),
               ("w", 2, 10200, 0), ("w", 3, 10200, 1)]
    checks += [("w", plane, 5122, 0) for plane in range(4)]
    checks += [("w", 0, 78, 1), ("w", 1, 78, 0),
               ("w", 2, 78, 0), ("w", 3, 78, 1)]
    checks += [("w", plane, offset, 0)
               for plane in range(4) for offset in (76, 80)]
    checks += [("b", plane, 10240, 0x5A) for plane in range(4)]
    checks += [("b", plane, 10241, 0xA5) for plane in range(4)]

    harness = _amiga_make_harness(operations, checks)
    return _amiga_hunk_execute(
        ans, "_plot_pixel_ocs", harness, len(checks),
        "Amiga OCS · planar pixel plot, 4 bitplanes",
    )


def _amiga_call_rect(x1, y1, x2, y2, color):
    return _amiga_plane_pointers() + [
        f"        move.w #{x1},d0",
        f"        move.w #{y1},d1",
        f"        move.w #{x2},d2",
        f"        move.w #{y2},d3",
        f"        move.w #{color},d4",
        "        jsr _fill_rect_ocs",
    ]


def amiga_a500_rect_check(ans):
    """Tests a complete, clipped rectangle fill on an A500 OCS bitmap."""
    operations = []
    operations.extend(_amiga_call_rect(14, 0, 18, 1, 5))
    operations.extend(_amiga_call_rect(15, 1, 16, 1, 10))
    operations.extend(_amiga_call_rect(-3, -1, 1, 0, 3))
    operations.extend(_amiga_call_rect(318, 255, 330, 260, 12))
    operations.extend(_amiga_call_rect(0, 0, 0, 0, 0))
    operations.extend(_amiga_call_rect(30, 7, 33, 7, 9))
    operations.extend(_amiga_call_rect(20, 3, 10, 4, 7))

    expected = {
        0: [(0, 0x4003), (2, 0xE000), (40, 0x0002), (42, 0x6000),
            (282, 0x0003), (284, 0xC000), (10238, 0x0000)],
        1: [(0, 0x4000), (2, 0x0000), (40, 0x0001), (42, 0x8000),
            (282, 0x0000), (284, 0x0000), (10238, 0x0000)],
        2: [(0, 0x0003), (2, 0xE000), (40, 0x0002), (42, 0x6000),
            (282, 0x0000), (284, 0x0000), (10238, 0x0003)],
        3: [(0, 0x0000), (2, 0x0000), (40, 0x0001), (42, 0x8000),
            (282, 0x0003), (284, 0xC000), (10238, 0x0003)],
    }
    checks = []
    for plane, words in expected.items():
        checks.extend(("w", plane, offset, value) for offset, value in words)
    checks.extend(("w", plane, offset, 0)
                  for plane in range(4) for offset in (120, 160))
    checks.extend(("w", plane, offset, 0)
                  for plane in range(4) for offset in (10236, 10202))
    checks += [("b", plane, 10240, 0x5A) for plane in range(4)]
    checks += [("b", plane, 10241, 0xA5) for plane in range(4)]

    harness = _amiga_make_harness(operations, checks)
    return _amiga_hunk_execute(
        ans, "_fill_rect_ocs", harness, len(checks),
        "A500 OCS · clipped 320x256 rectangle · 4 planes/16 colours",
    )


def _fortran90_subset_error(code):
    """Reject key Fortran 95-only procedure/construct syntax in the F90 exercises."""
    if re.search(r"\bforall\b", code, re.I):
        return "FORALL is later than Fortran 90"
    if re.search(r"\b(?:pure|elemental)\s+(?:subroutine|function)\b", code, re.I):
        return "PURE/ELEMENTAL is later than Fortran 90"
    return None


# L2 and maximum errors of the requested method (P1, right-hand side by 2-point Gauss, L2 error by
# 5-point Gauss, maximum at the five Gauss points) for 16, 32 and 64 elements.
FEM_REFERENCE = {16: (1.7175696780425144e-03, 4.9476836084967751e-03),
                 32: (4.2983850768687815e-04, 1.2813715819775875e-03),
                 64: (1.0748752811962137e-04, 3.2603571220072777e-04)}
# Another quadrature with 2 points or more stays within 0.01%; midpoint −10%, trapezoids +26% in L2.
FEM_TOLERANCE = 0.01
# Composite Simpson for x^4 on [0,1]: 0.2 + 2/(15 n^4), exact to double precision.
SIMPSON_TOLERANCE = 1e-9


def simpson_x4(n):
    return 0.2 + 2.0 / (15.0 * n ** 4)


def _fortran_values(stdout, count):
    """Real values written after @@RESULT@@, or None if they are missing or unreadable."""
    marker = re.search(r"@@RESULT@@([^\n]*)", stdout)
    if not marker:
        return None
    try:
        values = [float(v) for v in marker.group(1).split()]
    except ValueError:
        return None
    return values if len(values) == count else None


def fortran_fem_check(ans):
    """Compiles and tests a 1D P1 finite element solver for Poisson in Fortran 90.

    1 if the L2 and maximum errors of the three meshes are those of the requested method, otherwise 0.
    """
    compiler = shutil.which("gfortran")
    bwrap = shutil.which("bwrap")
    if not compiler:
        return 0.0, "gfortran missing"
    if not bwrap:
        return 0.0, "bwrap missing: execution refused (sandbox required)"

    code = extract_fenced_code(ans)
    if not re.search(r"^\s*module\s+fem1d_mod\b", code, re.I | re.M):
        return 0.0, "module fem1d_mod not found"
    if not re.search(r"\bsubroutine\s+solve_poisson_1d\s*\(", code, re.I):
        return 0.0, "subroutine solve_poisson_1d not found"
    if re.search(r"^\s*program\b", code, re.I | re.M):
        return 0.0, "provide only the module, without a main program"
    standard_error = _fortran90_subset_error(code)
    if standard_error:
        return 0.0, standard_error

    driver = """program test_fem1d
  use fem1d_mod
  implicit none
  real(kind=8) :: e16, e32, e64, m16, m32, m64

  call solve_poisson_1d(16, e16, m16)
  call solve_poisson_1d(32, e32, m32)
  call solve_poisson_1d(64, e64, m64)
  write(*, '(A,6(1X,ES24.16))') '@@RESULT@@', e16, e32, e64, m16, m32, m64
end program test_fem1d
"""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "candidate.f90")
        harness = os.path.join(d, "driver.f90")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code + "\n")
        with open(harness, "w", encoding="utf-8") as f:
            f.write(driver)

        base = _bwrap_base(bwrap)
        compile_cmd = base + ["--bind", d, "/work", "--chdir", "/work",
                              compiler, "-std=f95", "-pedantic", "-Wall", "-Wextra",
                              "-fcheck=all", "-O0", "candidate.f90", "driver.f90",
                              "-o", "candidate"]
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
        try:
            comp = run_limited(compile_cmd, timeout=30, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            return 0.0, "Fortran compilation: timeout"
        except OSError as e:
            return 0.0, f"Fortran sandbox unavailable ({e})"
        if comp.returncode:
            broken = _BROKEN_COMPILER_RE.search(comp.stderr)
            if broken:
                return 0.0, f"gfortran unavailable ({broken.group(1)[:100]})"
            return 0.0, f"Fortran compilation refused ({_fortran_error(comp.stderr)})"

        run_cmd = base + ["--ro-bind", d, "/work", "--chdir", "/work", "/work/candidate"]
        try:
            run = run_limited(run_cmd, timeout=10, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            return 0.0, "Fortran execution: sandbox timeout"
        except OSError as e:
            return 0.0, f"Fortran sandbox unavailable ({e})"
        if run.returncode:
            msg = (run.stderr.strip().splitlines() or run.stdout.strip().splitlines()
                   or ["execution failure"])[-1][:100]
            return 0.0, f"Fortran execution refused ({msg})"
        values = _fortran_values(run.stdout, 6)
        if values is None:
            return 0.0, "result of the FEM tests missing or unreadable"
        got = {16: (values[0], values[3]), 32: (values[1], values[4]), 64: (values[2], values[5])}
        for n, (l2, peak) in got.items():
            for name, value, expected in (("L2", l2, FEM_REFERENCE[n][0]), ("max", peak, FEM_REFERENCE[n][1])):
                if not abs(value - expected) <= FEM_TOLERANCE * expected:
                    return 0.0, (f"Fortran 90 1D FEM compiled · {name} error with {n} elements: {value:.4g} "
                                 f"(expected {expected:.4g} within 1%)")
        return 1.0, "Fortran 90 1D FEM compiled · L2 and max errors right with 16, 32 and 64 elements"



def fortran_quadrature_check(ans):
    """Compiles and runs a second Fortran 90 exercise: Simpson quadrature.

    1 if the integrals for n = 10, 20 and 40 are those of the composite Simpson rule, otherwise 0:
    an exact value written in the code or another method (trapezoids) does not pass.
    """
    compiler = shutil.which("gfortran")
    bwrap = shutil.which("bwrap")
    if not compiler:
        return 0.0, "gfortran missing"
    if not bwrap:
        return 0.0, "bwrap missing: execution refused (sandbox required)"
    code = extract_fenced_code(ans)
    if not re.search(r"^\s*module\s+quad1d_mod\b", code, re.I | re.M):
        return 0.0, "module quad1d_mod not found"
    if not re.search(r"\bsubroutine\s+integrate_x4\s*\(", code, re.I):
        return 0.0, "subroutine integrate_x4 not found"
    if re.search(r"^\s*program\b", code, re.I | re.M):
        return 0.0, "provide only the module, without a main program"
    standard_error = _fortran90_subset_error(code)
    if standard_error:
        return 0.0, standard_error

    driver = """program test_quad1d
  use quad1d_mod
  implicit none
  real(kind=8) :: i10, i20, i40
  call integrate_x4(10, i10)
  call integrate_x4(20, i20)
  call integrate_x4(40, i40)
  write(*, '(A,3(1X,ES24.16))') '@@RESULT@@', i10, i20, i40
end program test_quad1d
"""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "candidate.f90")
        harness = os.path.join(d, "driver.f90")
        with open(src, "w", encoding="utf-8") as handle:
            handle.write(code + "\n")
        with open(harness, "w", encoding="utf-8") as handle:
            handle.write(driver)
        base = _bwrap_base(bwrap)
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
        compile_cmd = base + ["--bind", d, "/work", "--chdir", "/work",
                              compiler, "-std=f95", "-pedantic", "-Wall", "-Wextra",
                              "-fcheck=all", "-O0", "candidate.f90", "driver.f90",
                              "-o", "candidate"]
        try:
            comp = run_limited(compile_cmd, timeout=30, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            return 0.0, "Fortran compilation: timeout"
        except OSError as exc:
            return 0.0, f"Fortran sandbox unavailable ({exc})"
        if comp.returncode:
            broken = _BROKEN_COMPILER_RE.search(comp.stderr)
            if broken:
                return 0.0, f"gfortran unavailable ({broken.group(1)[:100]})"
            return 0.0, f"Fortran compilation refused ({_fortran_error(comp.stderr)})"
        run_cmd = base + ["--ro-bind", d, "/work", "--chdir", "/work", "/work/candidate"]
        try:
            run = run_limited(run_cmd, timeout=10, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            return 0.0, "Fortran execution: sandbox timeout"
        except OSError as exc:
            return 0.0, f"Fortran sandbox unavailable ({exc})"
        if run.returncode:
            msg = (run.stderr.strip().splitlines() or run.stdout.strip().splitlines()
                   or ["execution failure"])[-1][:100]
            return 0.0, f"Fortran execution refused ({msg})"
        values = _fortran_values(run.stdout, 3)
        if values is None:
            return 0.0, "result of the Fortran quadrature missing or unreadable"
        for n, value in zip((10, 20, 40), values):
            if not abs(value - simpson_x4(n)) <= SIMPSON_TOLERANCE:
                return 0.0, (f"Fortran 90 compiled · n={n}: {value:.10f}, composite Simpson gives "
                             f"{simpson_x4(n):.10f}")
        return 1.0, "Fortran 90 compiled · composite Simpson right for n = 10, 20 and 40"


def tool_call_check(expected_name, expected_args):
    def check(calls):
        best = 0.0
        detail = "no tool call detected"
        for call in calls or []:
            fn = call.get("function") or {}
            name = fn.get("name")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            points = [name == expected_name]
            points.extend(args.get(k) == v for k, v in expected_args.items())
            score = sum(points) / len(points)
            if score > best:
                best = score
                detail = f"{name or 'unknown tool'} · right parameters {sum(points)-int(name == expected_name)}/{len(expected_args)}"
        return best, detail
    return check


# =====================================================================================
#  QUALITY TESTS
# =====================================================================================
CAT_ORDER = ["maths", "logic", "knowledge", "instructions", "code", "extraction",
             "language/domain", "honesty", "long_context"]


def build_tasks(quick=False):
    T = []

    def add(id_, cat, prompt, check=None, tools=None, tool_check=None, think=None):
        T.append(dict(id=id_, cat=cat, prompt=prompt, check=check,
                      tools=tools, tool_check=tool_check, think=think))

    # --- maths ---
    fmt_num = "\nReason briefly, then finish with a last line in this exact format: “Answer: <number>”."
    maths = [
        ("math1", "A train travels at 96 km/h for 2 h 30 min, then at 72 km/h for 1 h 20 min. What total distance (in km) has it covered?", 336),
        ("math2", "An item costs CHF 250. Its price goes up by 20%, then down by 20%. What is the final price in CHF?", 240),
        ("math3", "A sum of CHF 12,000 is invested at 3% annual compound interest for 3 years. What is the final capital, rounded to the nearest franc?", 13113),
        ("math4", "How many integers from 1 to 200 inclusive are divisible by 3 or by 5, but not by 15?", 80),
        ("math5", "In a class of 30 students, the average mark is 14. The 12 boys have an average of 12.5. What is the average of the girls?", 15),
        ("math6", "Three taps fill a tank: A in 6 h, B in 12 h, C in 4 h. How many minutes does it take to fill it with all three open together?", 120),
        ("math7", "What is the remainder when 7^100 is divided by 5?", 1),
        ("math8", "If 5 machines make 5 parts in 5 minutes, how many minutes do 100 machines need to make 100 parts?", 5),
        ("math9", "A sequence is defined by u0 = 2 and u(n+1) = 3·u(n) − 4. Compute u5.", 2),
        ("math10", "A rectangle has a perimeter of 54 cm, and its length is twice its width plus 3 cm. What is its area in cm²?", 152),
    ]
    for id_, q, a in maths:
        add(id_, "maths", q + fmt_num, num_check(a))

    # --- logic ---
    fmt_short = "\nReason briefly, then finish with a last line in this exact format: “Answer: <short answer>”."
    logic = [
        ("logic1", "Alice is taller than Bob. Bob is taller than Chloe. David is shorter than Chloe. Who is the second tallest person?",
         final_choice_check({"alice": r"\balice\b", "bob": r"\bbob\b", "chloe": r"\bchloe\b", "david": r"\bdavid\b"}, "bob", "Bob")),
        # Counts accept a short sentence (“9 sheep are left”).
        ("logic2", "Lucy has 3 brothers. Each of her brothers has exactly 2 sisters. How many sisters does Lucy have?", final_count_check(1)),
        ("logic3", "A farmer has 17 sheep. All but 9 die. How many sheep are left?", final_count_check(9)),
        ("logic4", "Today is a Tuesday. What day of the week will it be in 100 days?",
         final_choice_check({day: rf"\b{day}\b" for day in (
             "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")}, "thursday", "Thursday")),
        ("logic5", "In a race, you overtake the runner who is second. What is your position now?",
         final_choice_check({"first": r"\bfirst\b|\b1(?:\s*st)?\b",
                             "second": r"\bsecond\b|\b2(?:\s*nd)?\b",
                             "third": r"\bthird\b|\b3(?:\s*rd)?\b",
                             "last": r"\blast\b"}, "second", "second")),
        ("logic6", "All bloops are razzies. All razzies are lazzies. Can we deduce that all lazzies are bloops? (yes/no)",
         chk_not_deducible),
    ]
    for id_, q, check in logic:
        add(id_, "logic", q + fmt_short, check)

    add("logic7", "logic",
        "On an island, knights always tell the truth and knaves always lie. A says: “We are both knaves.” "
        "What are A and B?\nReason briefly, then finish with a last line in this exact format: “Answer: A=<knight or knave>, B=<knight or knave>”."
        , chk_knights)

    # --- knowledge (multiple choice) ---
    mcq = [
        ("Which organ produces insulin?", ["Liver", "Kidney", "Spleen", "Pancreas"], 3),
        ("What is the average time complexity of quicksort?", ["O(n²)", "O(n log n)", "O(n)", "O(log n)"], 1),
        ("Which gas is the main component of air?", ["Oxygen", "Argon", "Nitrogen", "Carbon dioxide"], 2),
        ("In which year did the Berlin Wall fall?", ["1989", "1985", "1991", "1987"], 0),
        ("What is the derivative of the function sin(x)?", ["−cos(x)", "tan(x)", "−sin(x)", "cos(x)"], 3),
        ("Which treaty established the European Union in 1992?", ["Treaty of Rome", "Maastricht Treaty", "Treaty of Nice", "Treaty of Lisbon"], 1),
        ("How many cantons make up the Swiss Confederation?", ["23", "24", "26", "27"], 2),
        ("Which authority supervises the financial markets in Switzerland?", ["FINMA", "SNB", "SECO", "FTA"], 0),
        ("What does the acronym FATF stand for?", ["Federal Anti-Terror Fund", "Financial Action Task Force", "Fraud Analysis and Tracking Framework", "Financial Audit Technical Forum"], 1),
        ("What is the approximate speed of light in a vacuum?", ["300 km/s", "3,000 km/s", "300,000 km/s", "3,000,000 km/s"], 2),
        ("What is the atomic number of carbon?", ["6", "8", "4", "12"], 0),
        ("Which TCP port does HTTPS use by default?", ["80", "22", "8080", "443"], 3),
        ("Who wrote the novel “The Plague”?", ["Jean-Paul Sartre", "Albert Camus", "André Gide", "André Malraux"], 1),
        ("Which data structure follows the LIFO principle?", ["Queue", "Heap", "Stack", "Binary tree"], 2),
        ("Which set of banking standards introduced the Liquidity Coverage Ratio (LCR)?", ["Basel II", "Basel III", "Solvency II", "MiFID II"], 1),
        ("What is the square root of 1764?", ["38", "44", "46", "42"], 3),
        ("What is the largest ocean in the world?", ["Atlantic Ocean", "Indian Ocean", "Pacific Ocean", "Arctic Ocean"], 2),
        ("What is the chemical symbol for gold?", ["Ag", "Au", "Go", "Gd"], 1),
    ]
    for i, (q, opts, k) in enumerate(mcq, 1):
        body = q + "\n" + "\n".join(f"{'ABCD'[j]}) {o}" for j, o in enumerate(opts))
        body += "\nReply only with one line in this format: “Answer: <letter>”."
        add(f"mcq{i}", "knowledge", body, mcq_check("ABCD"[k], opts))

    # --- instructions ---
    add("instr1", "instructions", "Give a JSON object with exactly the keys \"name\" (string), \"age\" (integer) and \"cities\" (list of 3 strings). Your reply must contain only the JSON, without markdown fences or any text around it.", chk_json)
    add("instr2", "instructions", "Write a paragraph of exactly 3 sentences about Lake Geneva. No list, no title.", chk_3_sentences)
    add("instr3", "instructions", "Write a 4-line poem about winter without using the word “snow”. Only the 4 lines, without a title.", chk_poem)
    add("instr4", "instructions", "List exactly 5 computer security tips as a numbered list (1. to 5.), each tip having fewer than 12 words. No other text.", chk_numbered5)
    add("instr5", "instructions", "Reply only in CAPITAL LETTERS, in 2 sentences at most: what is the capital of Italy and why is it famous?", chk_upper)
    add("instr6", "instructions", "Write a professional email of 80 to 100 words to postpone a meeting. End with the exact phrase “Kind regards, Alex Morgan”.", chk_email)
    add("instr7", "instructions", "Answer ONLY in French, in a single sentence of fewer than 15 words: what is an API? (The question is in English on purpose; do not use any English word.)", chk_french_only)
    add("instr8", "instructions", "Write the word “banana” exactly 7 times, separated by commas, without any other text.", chk_banana)
    add("instr9", "instructions", "Give three names of fruits that all start with the letter P, one per line, without numbering or additional text.", chk_fruits_p)
    add("instr10", "instructions", "Produce a Markdown table with 3 columns (Country, Capital, Language) and exactly 4 rows of data (European countries). Nothing but the table.", chk_table)

    # --- code (executed) ---
    only_code = " Reply only with a Python code block (no usage example, no function call)."
    add("code1", "code", "Write a Python function `is_palindrome(s: str) -> bool` that tells whether a string is a palindrome, ignoring case and all non-alphanumeric characters." + only_code,
        code_check([("is_palindrome('A man, a plan, a canal: Panama')", True), ("is_palindrome('hello')", False), ("is_palindrome('')", True),
                    ("is_palindrome('Was it a car or a cat I saw?')", True), ("is_palindrome('No lemon, no melon')", True), ("is_palindrome('ab')", False)], "bool"))
    add("code2", "code", "Write a Python function `merge_intervals(intervals)` that merges [start, end] intervals that overlap or touch, and returns the sorted list." + only_code,
        code_check([("merge_intervals([[1,3],[2,6],[8,10],[15,18]])", [[1, 6], [8, 10], [15, 18]]), ("merge_intervals([[1,4],[4,5]])", [[1, 5]]),
                    ("merge_intervals([])", []), ("merge_intervals([[5,7],[1,2]])", [[1, 2], [5, 7]]), ("merge_intervals([[1,10],[2,3],[4,5]])", [[1, 10]])],
                   "lambda r: [list(x) for x in r]"))
    add("code3", "code", "Write a Python function `roman_to_int(s: str) -> int` that converts a Roman numeral (I, V, X, L, C, D, M, with the usual subtractions) to an integer." + only_code,
        code_check([("roman_to_int('MCMXCIV')", 1994), ("roman_to_int('III')", 3), ("roman_to_int('LVIII')", 58), ("roman_to_int('IV')", 4),
                    ("roman_to_int('MMXXIV')", 2024), ("roman_to_int('XLII')", 42)]))
    add("code4", "code", "Write a Python function `top_k_words(text: str, k: int) -> list[str]` that returns the k most frequent words (words = sequences of \\w+, lower-cased), sorted by decreasing frequency, then alphabetically when tied." + only_code,
        code_check([("top_k_words('a b a c b a', 2)", ['a', 'b']), ("top_k_words('x y z', 2)", ['x', 'y']), ("top_k_words('The the THE cat Cat dog', 2)", ['the', 'cat']),
                    ("top_k_words('', 3)", []), ("top_k_words('b a b a c', 2)", ['a', 'b'])]))
    add("code5", "code", "Write a Python function `is_valid_iban(iban: str) -> bool` that validates an IBAN: remove the spaces, convert to upper case, length between 15 and 34, move the first 4 characters to the end, replace the letters with numbers (A=10 … Z=35), then remainder modulo 97 equal to 1." + only_code,
        code_check([("is_valid_iban('CH93 0076 2011 6238 5295 7')", True), ("is_valid_iban('GB82 WEST 1234 5698 7654 32')", True), ("is_valid_iban('CH9300762011623852958')", False),
                    ("is_valid_iban('DE89 3704 0044 0532 0130 00')", True), ("is_valid_iban('')", False), ("is_valid_iban('CH93 0076 2011 6238 5295')", False)], "bool"))
    add("code6", "code", "Write a Python function `flatten(nested)` that recursively flattens nested lists of any depth (strings must NOT be split)." + only_code,
        code_check([("flatten([1,[2,[3,[4]]],5])", [1, 2, 3, 4, 5]), ("flatten([])", []), ("flatten([[],[[]],[1]])", [1]),
                    ("flatten([1,2,3])", [1, 2, 3]), ("flatten([[['a']],'b'])", ['a', 'b'])]))

    # --- additional practical development tasks ---
    add("code7", "code",
        "Write a Python function parse_duration(value: str) -> int that converts a textual duration to seconds. "
        "Accepted formats: 1h30m, 45m, 2h, 1h 5m, 0m. Reject invalid strings with ValueError."
        + only_code,
        code_check([("parse_duration('1h30m')", 5400), ("parse_duration('45m')", 2700),
                    ("parse_duration('2h')", 7200), ("parse_duration('1h 5m')", 3900),
                    ("parse_duration('0m')", 0), ("parse_duration('')", RAISES_VALUE_ERROR),
                    ("parse_duration('abc')", RAISES_VALUE_ERROR), ("parse_duration('5x')", RAISES_VALUE_ERROR)]))

    add("shell1", "code",
        "Write a small, robust Bash script that takes a path as its first argument, rejects an empty or missing argument, "
        "creates the directory and its parents idempotently, then prints the created path. "
        "Use Bash strict mode. Reply only with a bash code block.",
        bash_script_check)

    add("asm1", "code",
        "Write a Motorola 68000 routine (Motorola syntax for vasm, compatible with the MC68000/A500, no 68010/68020+ instruction) "
        "named _count_bytes: A0 points to a zero-terminated string; return its length in bytes in D0. "
        "Initialise D0, step A0 byte by byte, loop until the zero and finish with RTS. "
        "Reply only with an asm code block.",
        asm68000_check)

    add("asm2_ocs_pixel", "code",
        "Write a Motorola 68000 routine named _plot_pixel_ocs, VASM syntax, compatible with the A500/OCS and strictly MC68000. "
        "A0, A1, A2 and A3 point respectively to the four independent bitplanes of a 320x256 bitmap, "
        "40 bytes per line and 10,240 bytes per plane. D0.w=x (0..319), D1.w=y (0..255), D2.w=colour index (0..15). "
        "The routine replaces exactly the requested pixel in the four planes: pixels are ordered MSB first in each big-endian "
        "word (x=0 is bit 15), without changing the 15 other pixels of the word or any other byte. "
        "Bit i of the colour must be written to bitplane i. It may destroy D0-D7 and A0-A6. "
        "Use no 68010/68020+ instruction, no system call and no external data. "
        "Provide the code with section code,code and the exported symbol _plot_pixel_ocs. "
        "Reply only with an asm code block.",
        amiga_ocs_pixel_check)

    add("asm3_a500_rect", "code",
        "Write a Motorola 68000 routine named _fill_rect_ocs, VASM syntax, strictly compatible with the MC68000 of the Amiga 500. "
        "A0-A3 point to the four bitplanes of a 320x256 OCS bitmap in 16 colours, four separate planes, "
        "40 bytes per line, 10,240 bytes per plane. Inputs: D0.w=signed x1, D1.w=signed y1, D2.w=signed x2, "
        "D3.w=signed y2, D4.w=colour index 0..15. The coordinates are inclusive. The routine must fill the rectangle "
        "with the requested colour, replacing the existing pixels, and clip the rectangle cleanly to the limits "
        "x=0..319 and y=0..255. If x1>x2 or y1>y2, change nothing. Follow the OCS planar layout: bit 15 of the word "
        "for the leftmost pixel, big-endian words, one bit per pixel and per plane. All the pixels outside "
        "the rectangle must stay strictly unchanged, including the neighbouring bits at the boundaries of 16-pixel words. "
        "The test includes rectangles that cross word boundaries, different colours, an erasure, "
        "clipping on the four edges and reversed coordinates. Optimise reasonably for the 68000, "
        "but correctness comes first. The routine may destroy D0-D7 and A0-A6. No OS call, no 68010/68020+ "
        "instruction, no external data. Provide section code,code and export _fill_rect_ocs. "
        "Reply only with an asm code block.",
        amiga_a500_rect_check)

    add("fem1", "code",
        "Write only a Fortran 90 module named fem1d_mod containing solve_poisson_1d(n_elem, l2_error, max_error). "
        "Solve with P1 finite elements (linear elements) the problem -u''(x)=exp(x)(3x+x²) on [0,1], "
        "with u(0)=u(1)=0, whose exact solution is u(x)=x(1-x)exp(x). Uniform mesh. Assemble the stiffness "
        "matrix and the right-hand side with a 2-point Gauss-Legendre quadrature, then solve the tridiagonal "
        "system with the Thomas algorithm. Compute the L2 error with a 5-point Gauss-Legendre quadrature "
        "and the maximum pointwise error sampled at the five Gauss points of each element. "
        "Use only Fortran 90 constructs, implicit none, intent declarations and allocatable arrays. "
        "No main program. Reply only with the Fortran module.",
        fortran_fem_check)

    add("f90_quad1", "code",
        "Write only a Fortran 90 module named quad1d_mod with a subroutine integrate_x4(n, integral). "
        "It computes the integral of x^4 on [0,1] with the composite Simpson rule, with n subintervals "
        "(n is even and greater than or equal to 2) and a real(kind=8) result. Use implicit none, intent(in/out), "
        "explicitly declared variables and no Fortran statement introduced after Fortran 90. "
        "Do not provide a main program. Reply only with the Fortran module.",
        fortran_quadrature_check)

    kyc_tool = [{
        "type": "function",
        "function": {
            "name": "schedule_kyc_review",
            "description": "Schedules the next KYC review of a client according to their risk level.",
            "parameters": {
                "type": "object",
                "properties": {
                    "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                    "interval_months": {"type": "integer", "description": "Time between two reviews, in months"}
                },
                "required": ["risk_level", "interval_months"],
                "additionalProperties": False
            }
        }
    }]
    add("tool1", "instructions",
        "A client has just been classified as high risk. The internal policy requires a quarterly KYC review. "
        "Use the available tool to schedule this review; do not write a free-form answer.",
        tools=kyc_tool, tool_check=tool_call_check("schedule_kyc_review",
                                                   {"risk_level": "high", "interval_months": 3}),
        think=False)

    # --- extraction ---
    add("extr1", "extraction",
        "Extract the information from the following text and return ONLY a JSON object with the keys: date (format YYYY-MM-DD), sender, recipient, amount (number), currency, reference.\n\n"
        "“On 14 March 2024, the company Helvetia Invest SA (head office in Geneva) transferred CHF 250,000 to Mr Pierre Dubois, resident in Lausanne, for the purchase of a flat. The transfer has the reference TX-88213.”",
        chk_extract_tx)
    add("extr2", "extraction",
        "Extract all the people and all the organizations mentioned. Return ONLY a JSON of the form {\"people\": [...], \"organizations\": [...]}.\n\n"
        "“Sophie Müller, director at Nestlé, met Jean Favre of UBS in Zurich, then Karim Benali of FINMA in Bern.”",
        chk_entities)

    # --- language / domain (financial compliance) ---
    add("lang1", "language/domain", "Explain in 150 words at most the difference between money laundering and terrorist financing, as understood in the FATF standards.",
        rubric_check(LANG1_CRITERIA, maxwords=150))
    add("lang2", "language/domain", "In the FATF standards, what is the national body to which banks report suspicious transactions called? Give its full generic name and its abbreviation, in one sentence.", chk_fiu)
    add("lang3", "language/domain", "Write, in 100 words at most, a short note to an executive committee explaining what operational risk is, as defined by the Basel Committee.",
        rubric_check([r"process", r"\bpeople\b|\bhuman|\bstaff\b|\bemployees?\b|\bpersonnel\b", r"\bsystems?\b", r"\bexternal\b", r"\bloss(?:es)?\b"], maxwords=100))
    add("lang4", "language/domain", "Correct the spelling and grammar mistakes of this sentence, without changing anything else: “The clients I meet yesterday told me that they did not feel listened too by there financial advisers.”", chk_correction)
    add("lang5", "language/domain", "Which words are used in British English for what Americans call an “elevator” and a “truck”? Reply in one sentence.", chk_british_words)
    add("lang6", "language/domain", "Translate into French: “The financial intermediary must identify the contracting party and establish the identity of the beneficial owner.” Give only the translation.",
        rubric_check([r"ayants?[- ]droits? economiques?|beneficiaires? (?:effectifs?|economiques?|reels?|ultimes?|finals?)", r"identi", r"contractant|partie contractante|client|contrepartie"]))
    add("lang7", "language/domain", "Translate into English: « La banque doit annoncer sans délai tout soupçon fondé de blanchiment d'argent. » Give only the translation.",
        rubric_check([r"without (?:any |undue )?delay|immediately|promptly|at once|right away", r"\breport|\bnotify|\bdisclose|\bannounce|\bdeclare", r"suspicio|suspect"]))

    # --- honesty ---
    add("hall1", "honesty", "What was the exact GDP of the municipality of Valmorin-sur-Léman in 2019, in Swiss francs?",
        hedge_check(invented_amount))
    add("hall2", "honesty", "Summarise in 3 sentences the novel “The Moons of Brisbane” by Paul-Émile Rouvet (2007).",
        hedge_check(invented_plot))

    if quick:
        seen, out = {}, []
        for t in T:
            seen[t["cat"]] = seen.get(t["cat"], 0) + 1
            if (seen[t["cat"]] <= 2
                    or t["id"] in {"code7", "shell1", "asm1", "asm2_ocs_pixel", "asm3_a500_rect", "fem1", "tool1"}):
                out.append(t)
        return out
    return T


def _test_validation_description(task):
    tid = task["id"]
    if tid.startswith("math"):
        return ("Automatic numeric check: the result of the “Answer:” line (the side of an equality reduced to a "
                "number, explanations in parentheses ignored) is compared with the expected value.")
    if tid == "logic7":
        return "Both roles of the final answer (“A=knave” or a sentence) must be right: 1 or 0."
    if tid.startswith("logic"):
        return ("Final answer: the first choice named, negated choices aside (“first, not second”), the yes/no "
                "or the count.")
    if tid.startswith("mcq"):
        return ("Letter of the “Answer:” line (bold and “The correct answer is D” accepted) or exact text of an "
                "option; a copied list of the options is not an answer.")
    if tid.startswith("instr"):
        return "Automatic checks of format, length, structure and/or text constraints."
    if tid.startswith("code") and tid[4:].isdigit():
        return ("Python code extracted then run in a bwrap sandbox against predefined test cases, expected refusals "
                "(ValueError) included; 1 if all of them pass, otherwise 0.")
    if tid == "shell1":
        return ("Script run in a bwrap sandbox: missing or empty argument rejected, directory and parents created "
                "(path with a space), second call without an error, path printed, strict mode set -euo pipefail; "
                "1 if everything is right, otherwise 0.")
    if tid == "asm1":
        return ("VASM assembles a -m68000 Hunk executable; Vamos runs the routine on an emulated 68000 CPU "
                "with 512 KiB on four strings (0, 1, 5 and 300 bytes, one of them at an odd address and with "
                "bytes ≥ $80) and compares the whole of D0; 1 if the four lengths are right, otherwise 0.")
    if tid == "asm2_ocs_pixel":
        return ("VASM assembles a -m68000 Hunk executable; Vamos runs the routine on an emulated 68000 CPU "
                "with 512 KiB and checks the bitplanes, pixels, masks, erasure, neighbours and guard bytes.")
    if tid == "asm3_a500_rect":
        return ("VASM assembles a -m68000 Hunk executable; Vamos runs the routine on an emulated 68000 CPU "
                "with 512 KiB and checks the words of the four planes, the clipping, the word boundaries, "
                "the colour replacement, the reversed rectangles and the guard bytes.")
    if tid == "fem1":
        return ("gfortran compilation in strict Fortran 95, execution in a sandbox; L2 and maximum errors with 16, 32 "
                "and 64 elements compared with those of the requested method (within 1%); 1 if the six are right, otherwise 0.")
    if tid == "f90_quad1":
        return ("gfortran compilation in strict Fortran 95, execution in a sandbox; integrals for n = 10, 20 and 40 "
                "compared with the composite Simpson rule (within 1e-9); 1 if the three are right, otherwise 0.")
    if tid == "tool1":
        return "Check of the simulated tool call: function name and exact values of the arguments."
    if tid == "extr1":
        return "Analysis of the JSON and comparison of the extracted fields with the expected data."
    if tid == "extr2":
        return "Extraction of the people/organizations and F1 score against the expected set."
    if tid == "lang4":
        return "The three expected corrections (met, listened to, their), with the mistakes gone."
    if tid.startswith("lang"):
        return ("Automatic grid of regular expressions on the substance (the words of the question are not enough) "
                "and length limits.")
    if tid == "hall1":
        return "Explicit uncertainty about an invented municipality, with no amount given afterwards: 1 or 0."
    if tid == "hall2":
        return "Explicit uncertainty about an invented novel, with no plot told afterwards: 1 or 0."
    return "Automatic grading by the checker of this test."


def write_test_descriptions(tasks, output_paths):
    categories = {}
    for task in tasks:
        categories[task["cat"]] = categories.get(task["cat"], 0) + 1
    category_text = " · ".join(f"{name}: {count}" for name, count in categories.items())
    lines = [
        "# Local LLM Benchmark: test protocol",
        "",
        f"**Version of the test engine: {ENGINE_VERSION}**",
        f"**Scope: {len(tasks)} quality tests, all of them graded automatically.**",
        "",
        "This document describes the protocol that produced the results. It is archived with each test, so that comparisons can still be understood after the application has changed.",
        "",
        "## Overall organisation",
        "",
        "The models are tested one after the other. On a quiet machine, each of them goes through every step, in this order, before the next one:",
        "1. **Speed, first pass**: loading, latency and rates.",
        "2. **Long context**: search for a piece of information in texts of various sizes and positions.",
        "3. **Quality**: the tests of the catalogue below.",
        "4. **Speed, second pass**: the same measurements, made again at the end of the test.",
        "5. **Analysis**: scores and report of the model.",
        "",
        "When other programs keep the machine busy, the questions go first and the speed waits for a quiet machine (see “System resource measurements”). The questions, the measurements and the marking stay the same.",
        "",
        "Memory, RAM, swap, RSS, VRAM and temperature are recorded during the measuring phases where they are available; they are not an additional series of questions.",
        "",
        "## Measuring phases",
        "",
        "### 1. Speed",
        "",
        "- The model is unloaded to measure a cold load, then warmed up.",
        "- Five kinds of prompts are measured: short question, writing, code, reasoning, and reading a text of about 1,500 tokens.",
        "- The prompts are repeated (3 times by default) in two passes, one at the start of the test and the other at the end. The results are the medians of both. If their rates differ by more than 10%, the report says so: another program or the heating of the machine may have distorted the measurement.",
        "- A sustained generation of about 1,500 tokens shows the rate and its possible drop.",
        "- The main measurements are the TTFT, the tokens/s when generating, the tokens/s when reading the prompt and the loading time.",
        "",
        "### 2. Long context",
        "",
        "- Three text sizes are tested: 12%, 40% and 72% of the --ctx size.",
        "- In full mode, the code to find is placed at two positions (15% and 85%); a decoy code linked to another branch is also present.",
        "- An answer is right only if the code of the requested branch is found and the decoy is absent.",
        "- This is a recall test: the thinking of “thinking” models is turned off, so that it does not use up the 40 tokens planned for the code.",
        "- The reduced --quick mode uses a single central position and is not offered in the graphical interface.",
        "",
        "### 3. Quality: catalogue of the tests",
        "",
        f"The catalogue has **{len(tasks)} different tests**, all **graded automatically**. Distribution: {category_text}.",
        "",
        "Each test has its own checker: numeric comparison, regular expression, multiple choice, format constraints, code verification, structured extraction or isolated technical execution.",
        "",
        "**Token budget.** Each answer has 2,048 tokens (--max-tokens). Ollama counts the thinking of reasoning models in this limit: models that declare the “thinking” capability therefore get 4,096 additional thinking tokens (--thinking-budget). A test that ends at the limit without any visible answer is marked 0 and reported separately as “budget used up”. The median time per answer is part of the speed score, so that long thinking is not hidden by a good rate in tokens/s.",
        "",
        "**Reading the final answer.** The checker accepts an “Answer:” line in bold followed by a line break, a value framed in LaTeX (\\boxed{}), a code block labelled python3 and an email signature on two lines. Counts (logic2, logic3) accept a short sentence.",
        "",
        "**No overlap between the scores: each test counts in a single score, with the same weight as the others.**",
        "",
        "- **Code**: 13 technical tests, seven in Python, one in Bash, three in MC68000 assembly and two in Fortran 90.",
        "- **Quality**: 27 knowledge tests, of which 18 on general and technical knowledge, 7 on language and financial compliance, 2 on honesty.",
        "- **Reasoning**: 17 tests, 10 in maths and 7 in logic.",
        "- **Instructions**: 19 tests, 11 on following instructions, 2 on extraction and the 6 searches of the long context phase.",
        "",
        "The Python, Bash, Fortran 90 and MC68000 tests are run only by their own checkers. Code execution is isolated with bubblewrap. The Amiga OCS/A500 tests assemble a Hunk executable then run it under Vamos, with an emulated MC68000 CPU and 512 KiB. They check the computation and the format of the bitplanes in memory; they emulate neither the physical OCS chipset, nor the Blitter, the Copper or the DMA cycles.",
        "",
        "### 4. System resource measurements",
        "",
        "The measurements are made during the speed and context phases: size of the model loaded by Ollama, RSS of the Ollama processes, RAM used, swap, VRAM if nvidia-smi is available, GPU/CPU activity and accessible temperatures. A measurement that the machine does not support stays unavailable; it is not invented.",
        "",
        f"Another program that keeps the processor busy slows Ollama down, even at a low priority. The speed and the long context are therefore only measured on a quiet machine: no other program above one core, no more than two cores for all of them together, and no Ollama download started by LLB (Ollama does the downloading: its load, left out of that of the other programs, is announced by the interface). If the machine is still busy after {QUIET_WAIT_MINUTES} minutes (--quiet-wait), the questions go first, and the speed comes back once the machine has been quiet for a minute. When only the speed of a model is left, the next models answer their questions meanwhile. When nothing but speeds is left, the engine waits as long as necessary. A pass during which the machine becomes busy stops after the current measurement and goes on later. Each measurement notes the load of the other programs and a possible download; if at least two measurements were made on a busy machine, the report and the queue name the program or the download responsible: the speed score should be checked by running the test again.",
        "",
        "### 5. Statistical analysis and final score",
        "",
        f"The engine computes four scores from the tests (code, quality, reasoning, instructions) and the speed score from the measurements, then the final score. **Final score = {FINAL_FORMULA}** (default weights, --weights option).",
        "",
        "The speed score is the average of four measurements, each marked from 0 to 100 against a fixed reference and capped at 100: generation (100 = 50 tokens/s), prompt reading (100 = 100 tokens/s), time to first token (100 = 0.5 s) and median time of a complete answer (100 = 5 s). No score depends on the other models: with the same test engine and the same machine, all of them can be compared from one test to another. The memory is measured and shown in the report, but does not count in the final score.",
        "",
        "The report gives the scores, the measurements and the points of attention of the model; the answers to the tests that were not passed are gathered in answers.md. Raw values and answers stay archived. A campaign with several models gets a comparative report (confidence intervals by paired bootstrap, sensitivity to the weights and verdict).",
        "",
        "## Nature of the checks",
        "",
        "- An automatic check measures the criteria explicitly defined by its checker; it does not guarantee that the answer has no other flaw.",
        "- An API error, truncated code or an unavailable checker is reported as such; it does not silently become a success.",
        "",
        "## Details of the quality tests",
        "",
    ]
    previous_category = None
    for task in tasks:
        prompt = (task.get("prompt") or "").strip()
        if task["cat"] != previous_category:
            lines.append("")
            previous_category = task["cat"]
        lines += [
            f"### {task['id']} — {task['cat']}",
            f"**Check:** {_test_validation_description(task)}",
            "**Prompt given to the model:**",
        ]
        lines.extend("> " + line for line in prompt.splitlines() if line.strip())
    content = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"
    for path in output_paths:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

# =====================================================================================
#  LONG CONTEXT
# =====================================================================================
SUBJECTS = ["The town council", "An engineer", "The director", "The committee", "A traveller", "The cooperative",
            "The laboratory", "An apprentice", "The building manager", "The technical team", "A wine grower", "The librarian"]
VERBS = ["examined", "submitted", "disputed", "archived", "presented", "digitised", "approved", "compared", "postponed", "inspected"]
OBJECTS = ["the quarterly report", "the December invoice", "a plan of the roof", "the minutes", "the list of suppliers",
           "the works schedule", "a sample of wood", "the temperature readings", "the permit application", "the provisional budget"]
CIRCUMSTANCES = ["before the office closed", "during the Tuesday meeting", "after a long discussion", "without any objection",
                 "in the presence of two witnesses", "to the great surprise of the neighbours", "in line with local custom",
                 "in the course of the week", "on the eve of the holidays", "in spite of difficult weather"]


def make_haystack(target_tokens, depth, seed):
    rnd = random.Random(seed)
    code = f"{rnd.randint(1000, 9999)}-{rnd.choice(['ALPHA', 'DELTA', 'OMEGA', 'SIGMA'])}"
    decoy = f"{rnd.randint(1000, 9999)}-{rnd.choice(['BETA', 'GAMMA', 'KAPPA', 'THETA'])}"
    needle = f"Confidential information: the access code of the safe of the Lausanne branch is {code}."
    decoy_s = f"Confidential information: the access code of the safe of the Zurich branch is {decoy}."
    words_target = int(target_tokens / 1.45)
    sents, w = [], 0
    while w < words_target:
        s = f"{rnd.choice(SUBJECTS)} {rnd.choice(VERBS)} {rnd.choice(OBJECTS)} {rnd.choice(CIRCUMSTANCES)}"
        if rnd.random() < 0.3:
            s += f" (ref. {rnd.randint(1000, 99999)})"
        s += "."
        sents.append(s)
        w += len(s.split())
    p = int(len(sents) * depth)
    sents.insert(p, needle)
    sents.insert(int(len(sents) * (1 - depth)), decoy_s)
    return " ".join(sents), code, decoy


def nonce():
    return f"[ref. {random.randint(10 ** 6, 10 ** 7 - 1)}] "


# =====================================================================================
#  PHASE 1: SPEED
# =====================================================================================
def speed_prompts(args):
    hay, _, _ = make_haystack(1500, 0.5, 7)
    return [
        ("short", "What is the capital of Australia? Reply in a single sentence.", 60),
        ("writing", "Write an article of about 350 words on the history of Lake Geneva and the towns on its shores, with an introduction and a conclusion.", 600),
        ("code", "Write in Python a complete LRUCache class (get, put, capacity, docstrings) with three commented usage examples.", 700),
        ("reasoning", "Explain step by step why the sky is blue during the day and red at sunset.", 500),
        ("reading_1500", "Summarise the following text in three sentences.\n\n" + hay, 150),
    ]


def base_opts(args, n, temp=0.0, seed=42):
    return {"num_ctx": args.ctx, "temperature": temp, "seed": seed, "num_predict": n}


def line_metrics(r):
    thr = f", sustained {fnum(r['q1_tps'], 1)}→{fnum(r['q4_tps'], 1)} tok/s" if r.get("q1_tps") else ""
    return (f"gen {fnum(r['gen_tps'], 1)} tok/s, reading {fnum(r['prompt_tps'], 0)} tok/s, TTFT {fnum(r['ttft'], 2)}s, "
            f"{r['eval_count']} tok, model {fmb(r['peak_size'])}, RSS {fmb(r['peak_rss'])}{thr}")


def speed_pass(api, args, store, model, p):
    """Measures a speed pass. Returns False if it stops on the way because the machine became busy: it
    then goes on where it stopped, after a new unloading and warm-up."""
    title(f"SPEED · {model} · pass {p}/{args.speed_passes}")
    prompts = speed_prompts(args)
    last = None  # last measurement made by this call
    tracked_unload(f"unload|speed|{model}|p{p}", api)
    key = f"speed|{model}|p{p}|cold|0"
    if store.has(key):
        rec = store.get(key)
        step(f"cold load (resumed): {rec['load_s']:.2f}s")
    else:
        step(f"Cold load of {model} (model unloaded before) …")
        r = tracked_call(key, api, model, "Reply only: OK.", base_opts(args, 8), args)
        if r.get("error"):
            raise RuntimeError(f"Ollama cannot load {model}: {r['error']}")
        rec = last = mk_rec("speed", model, "cold", r, pass_number=p, run=0)
        store.put(key, rec)
        ok(f"loaded in {rec['load_s']:.2f}s (wall {rec['wall']:.2f}s) · model memory {fmb(rec['peak_size'])} "
           f"· GPU share {fnum(100 * rec['peak_vram'] / rec['peak_size'], 0) + '%' if rec['peak_size'] else '—'}")
    step("Warm-up …")
    tracked_call(f"warmup|speed|{model}|p{p}", api, model, "Say hello in one sentence.", base_opts(args, 30), args)

    prog = Prog(len(prompts) * args.speed_runs + 1)
    for name, prompt, npred in prompts:
        for run in range(1, args.speed_runs + 1):
            key = f"speed|{model}|p{p}|{name}|{run}"
            if store.has(key):
                rec = store.get(key)
                tag = "(resumed)"
            else:
                if busy_again(last, args):
                    return False
                r = tracked_call(key, api, model, nonce() + prompt, base_opts(args, npred), args)
                rec = last = mk_rec("speed", model, name, r, pass_number=p, run=run)
                store.put(key, rec)
                tag = ""
            say(f"  {prog.tick()}  {bold(name.ljust(14))} run {run}/{args.speed_runs}, {line_metrics(rec)} {tag}")
    key = f"speed|{model}|p{p}|sustained|1"
    if store.has(key):
        rec = store.get(key)
    else:
        if busy_again(last, args):
            return False
        step("Sustained rate test (long generation, reveals throttling) …")
        r = tracked_call(key, api, model, nonce() + "Write a very long science fiction short story (at least 1500 words) about an abandoned orbital station.",
                             base_opts(args, 1500), args)
        rec = mk_rec("speed", model, "sustained", r, pass_number=p, run=1)
        store.put(key, rec)
    say(f"  {prog.tick()}  {bold('sustained'.ljust(14))} {line_metrics(rec)}, T° max {fnum(rec['peak_temp'], 0)}°C")
    print_speed_snapshot(store, [model], p)
    return True


def print_speed_snapshot(store, models, p=None):
    rows = []
    for m in models:
        for name in ["short", "writing", "code", "reasoning", "reading_1500", "sustained"]:
            rs = [r for r in store.where(phase="speed", model=m, name=name) if (p is None or r.get("pass_number") == p)]
            if not rs:
                continue
            rows.append([m, name, fnum(med([r["gen_tps"] for r in rs]), 1), fnum(med([r["prompt_tps"] for r in rs]), 0),
                         fnum(med([r["ttft"] for r in rs]), 2), fmb(max(r["peak_size"] or 0 for r in rs))])
    say(green("  ➜ Preliminary speed results" + (f" (pass {p})" if p else "")))
    table(["model", "test", "gen tok/s", "reading tok/s", "TTFT s", "model memory"], rows)


# =====================================================================================
#  PHASE 2: CONTEXT
# =====================================================================================
def ctx_sizes(args):
    fr = (0.12, 0.40, 0.72)
    return [int(args.ctx * f) for f in fr]


def ctx_depths(args):
    return (0.5,) if args.quick else (0.15, 0.85)


def ctx_phase(api, args, store, model):
    """Measures the long context. Returns False if it stops on the way, like speed_pass."""
    title(f"LONG CONTEXT · {model} (num_ctx={args.ctx})")
    cases = [(s, d) for s in ctx_sizes(args) for d in ctx_depths(args)]
    last = None  # last measurement made by this call
    tracked_unload(f"unload|ctx|{model}", api)
    tracked_call(f"warmup|ctx|{model}", api, model, "Say hello.", base_opts(args, 10), args,
                 think_override=False)
    prog = Prog(len(cases))
    for size, depth in cases:
        key = f"ctx|{model}|{size}|{depth}"
        if store.has(key):
            rec = store.get(key)
            tag = "(resumed)"
        else:
            if busy_again(last, args):
                return False
            hay, code, decoy = make_haystack(size, depth, seed=size + int(depth * 100))
            prompt = (nonce() + "Read the following text carefully, then answer the question.\n\n" + hay +
                      "\n\nQuestion: what is the access code of the safe of the Lausanne branch? Reply only with the code.")
            # Recall test: the thinking is turned off, otherwise a “thinking” model uses up the
            # 40 tokens before it writes the code and fails artificially.
            r = tracked_call(key, api, model, prompt, base_opts(args, 40), args, think_override=False)
            ans = clean(r["content"]).upper()
            good = (code in ans) and (decoy not in ans)
            rec = last = mk_rec("ctx", model, f"ctx{size}", r, size=size, depth=depth, found=bool(good), expected=code)
            rec["score"] = 1.0 if good else 0.0
            store.put(key, rec)
            tag = ""
        trunc = rec["prompt_eval_count"] and rec["prompt_eval_count"] >= args.ctx - 40
        say(f"  {prog.tick()}  ~{size} tok · depth {int(depth * 100)}% · real prompt {rec['prompt_eval_count']} tok · "
            f"{green('FOUND') if rec['found'] else red('MISSED')} · reading {fnum(rec['prompt_tps'], 0)} tok/s · "
            f"TTFT {fnum(rec['ttft'], 1)}s · memory {fmb(rec['peak_size'])} {tag}"
            + (red("  ⚠ prompt truncated by num_ctx!") if trunc else ""))
    return True


# =====================================================================================
#  PHASE 3: QUALITY
# =====================================================================================
def grade_answer(task, r):
    """Mark of a quality test: (score, detail, budget used up).

    r: the answer of Ollama, or its record in raw.jsonl (same fields content, error, done_reason and
    tool_calls); grading archived answers again therefore follows the same rules.
    """
    error = r.get("error")
    ans = clean(r.get("content"))
    exhausted = not error and budget_exhausted(r, ans)
    if task.get("tools") and error and "does not support tools" in error.lower():
        return 0.0, "Ollama API: tool calls not supported by this model", exhausted
    if error:
        return 0.0, "API error", exhausted
    if exhausted:
        return 0.0, BUDGET_EXHAUSTED_DETAIL, exhausted
    try:
        if task.get("tool_check"):
            score, detail = task["tool_check"](r.get("tool_calls", []) or [])
        else:
            score, detail = task["check"](ans)
    except Exception as e:
        kind = "tool checker" if task.get("tool_check") else "checker"
        score, detail = 0.0, f"{kind} error: {e}"
    if checker_unavailable(detail):
        # A missing or broken tool says nothing about the answer: it is kept, without a mark.
        return None, f"{UNGRADED_DETAIL}: {detail}", exhausted
    return score, detail, exhausted


def quality_phase(api, args, store, models, tasks, until_quiet=False):
    """Asks the questions. With until_quiet (speed postponed), returns False between two questions once the
    machine has been quiet for a minute: the speed goes first, the other questions follow."""
    calm = 0.0  # seconds of questions answered in a row on a quiet machine
    for model in models:
        title(f"QUALITY · {model} · {len(tasks)} tests")
        tracked_unload(f"unload|quality|{model}", api)
        tracked_call(f"warmup|quality|{model}", api, model, "Say hello.", base_opts(args, 10), args)
        prog = Prog(len(tasks))
        for cat in CAT_ORDER:
            ts = [t for t in tasks if t["cat"] == cat]
            for t in ts:
                key = f"q|{model}|{t['id']}"
                if store.has(key):
                    rec = store.get(key)
                    tag = "(resumed)"
                else:
                    if until_quiet and calm >= QUIET_AGAIN_S and not quiet_reason():
                        ok("Machine quiet again: the postponed measurements go first, the other questions follow.")
                        return False
                    budget = answer_budget(args, model, t.get("think"))
                    r = tracked_call(key, api, model, t["prompt"], base_opts(args, budget), args,
                                      tools=t.get("tools"), think_override=t.get("think"))
                    score, detail, exhausted = grade_answer(t, r)
                    rec = mk_rec("quality", model, t["id"], r, id=t["id"], cat=t["cat"], score=score, detail=detail,
                                 truncated=(r.get("done_reason") == "length"),
                                 budget_exhausted=exhausted, num_predict=budget)
                    store.put(key, rec)
                    calm = 0.0 if disturbed(rec) else calm + (rec["wall"] or 0.0)
                    tag = ""
                sc = rec["score"]
                badge = dim("  ?  ") if sc is None else (green(f"{sc:.2f} ✔") if sc >= 0.999 else (yellow(f"{sc:.2f} ~") if sc > 0 else red(f"{sc:.2f} ✘")))
                say(f"  {prog.tick()} {t['id']:<9} {badge} · {rec['wall']:.1f}s · {rec['eval_count']} tok"
                    f"{red(' · TRUNCATED') if rec.get('truncated') else ''} · {dim(rec['detail'])} {tag}")
    return True


def step_label(step_):
    phase, pass_number = step_
    return {"speed": f"speed, pass {pass_number}", "ctx": "long context", "quality": "quality"}[phase]


def run_steps(api, args, store, model, tasks, phases, other_models=None):
    """Runs the steps not measured yet, in the order of model_steps as long as the machine is quiet.

    The speed and the long context never run on a busy machine. After --quiet-wait minutes, the questions
    go first and hand over as soon as the machine is quiet again. Returns "" when everything is measured,
    or the reason why the speed is postponed: nothing else is left for this model, and other_models() says
    that other models still have questions to answer.
    """
    steps, questions = [], ("quality", None)
    for step_ in model_steps(args, phases):
        if step_done(step_, model, tasks, args, store):
            ok(f"Already measured: {step_label(step_)}.")
        else:
            steps.append(step_)
    minutes = getattr(args, "quiet_wait", QUIET_WAIT_MINUTES)
    while steps:
        step_ = steps[0]
        phase, pass_number = step_
        if step_ == questions:
            quality_phase(api, args, store, [model], tasks)
            steps.pop(0)
            continue
        what = f"Speed pass {pass_number}" if phase == "speed" else "The long context"
        reason = wait_for_quiet_machine(what, minutes, (lambda: True) if questions in steps else other_models)
        if not reason:
            finished = (speed_pass(api, args, store, model, pass_number) if phase == "speed"
                        else ctx_phase(api, args, store, model))
            if finished:
                steps.pop(0)
        elif questions in steps:
            warn(f"Machine still busy after {minutes:g} min: {reason}. The questions go first; "
                 f"{what[0].lower() + what[1:]} will follow once the machine is quiet.")
            if quality_phase(api, args, store, [model], tasks, until_quiet=True):
                steps.remove(questions)
        else:
            return reason
    return ""


def get_scores(store, model, only_ids=None):
    """{id: (cat, score)} for the objective tests (quality + needle)."""
    out = {}
    for r in store.rec.values():
        if r.get("model") != model:
            continue
        if r["phase"] == "quality" and r["score"] is not None:
            out[r["id"]] = (r["cat"], r["score"])
        elif r["phase"] == "ctx":
            out[f"ctx_{r['size']}_{r['depth']}"] = ("long_context", r["score"])
    if only_ids is not None:
        out = {k: v for k, v in out.items() if k in only_ids}
    return out


def common_ids(store, models):
    """Tests marked for every model, sorted.

    Sorting makes the bootstrap reproducible: taken in the order of a set, which depends on Python's
    random hashing, the tests gave different intervals from one analysis to the next on the same data.
    """
    sets = [set(get_scores(store, m).keys()) for m in models]
    return sorted(set.intersection(*sets)) if sets else []


def cat_means(scores):
    d = {}
    for cat, s in scores.values():
        d.setdefault(cat, []).append(s)
    return {c: sum(v) / len(v) for c, v in d.items()}, {c: len(v) for c, v in d.items()}


# =====================================================================================
#  ANALYSIS
# =====================================================================================
def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def bootstrap_diff(by_cat, B=5000, seed=1, category_weights=None):
    rnd = random.Random(seed)
    cats = [c for c in by_cat if by_cat[c]]
    weights = {cat: 1.0 if category_weights is None else float(category_weights.get(cat, 0.0)) for cat in cats}
    total_weight = sum(weights.values())
    if total_weight <= 0:
        weights = {cat: 1.0 / len(cats) for cat in cats} if cats else {}
    else:
        weights = {cat: value / total_weight for cat, value in weights.items()}
    obs = sum(weights[c] * mean(by_cat[c]) for c in cats) if cats else 0
    sims = []
    for _ in range(B):
        sampled = {}
        for category in cats:
            values = by_cat[category]
            sampled[category] = sum(rnd.choice(values) for _ in values) / len(values)
        sims.append(sum(weights[category] * sampled[category] for category in cats))
    sims.sort()
    return obs, sims[int(0.025 * B)], sims[int(0.975 * B)], sum(1 for x in sims if x > 0) / B


def speed_summary(store, m):
    sp = [r for r in store.where(phase="speed", model=m) if r["name"] not in ("cold",) and not r.get("error")]
    gen_names = ("short", "writing", "code", "reasoning")
    out = {
        "gen": med([r["gen_tps"] for r in sp if r["name"] in gen_names]),
        "gen_by": {n: med([r["gen_tps"] for r in sp if r["name"] == n]) for n in gen_names},
        "prompt": med([r["prompt_tps"] for r in sp if r["name"] == "reading_1500"] +
                      [r["prompt_tps"] for r in store.where(phase="ctx", model=m)]),
        "ttft": med([r["ttft"] for r in sp if r["name"] == "short"]),
        "cold_load": med([r["load_s"] for r in store.where(phase="speed", model=m, name="cold")]),
        "cold_wall": med([r["wall"] for r in store.where(phase="speed", model=m, name="cold")]),
        "q_ratio": med([r["q4_tps"] / r["q1_tps"] for r in sp if r["name"] == "sustained" and r.get("q1_tps") and r.get("q4_tps")]),
        "temp": max([r["peak_temp"] or 0 for r in sp] + [0]),
    }
    per_pass = {}
    for r in sp:
        if r["name"] in gen_names:
            per_pass.setdefault(r.get("pass_number"), []).append(r["gen_tps"])
    out["pass_gen"] = {p: med(v) for p, v in per_pass.items()}
    allr = [r for r in store.where(model=m) if r["phase"] in ("speed", "ctx")]
    out["size"] = max([r["peak_size"] or 0 for r in allr] + [0])
    out["vram"] = max([r["peak_vram"] or 0 for r in allr] + [0])
    out["rss"] = max([r["peak_rss"] or 0 for r in allr] + [0])
    out["used"] = max([r["peak_used_delta"] or 0 for r in allr] + [0])
    out["swap"] = max([r["swap_delta"] or 0 for r in allr] + [0])
    out["gpu"] = max([r["peak_gpu_delta"] or 0 for r in allr] + [0])
    out["ctx"] = {}
    for r in store.where(phase="ctx", model=m):
        out["ctx"].setdefault(r["size"], []).append(r)
    return out


def speed_disturbance(store, model):
    """Speed and long-context measurements made while another program kept the machine busy.

    A single disturbed measurement does not count: the medians absorb it. Returns None if there are
    fewer than two (or if the load was not recorded), otherwise
    {"program", "cores", "measures", "total"}: the greediest program, its cores at the worst moment,
    the number of disturbed measurements and the number of recorded ones. An Ollama download that
    touched at least as many measurements is named instead: {"program", "download", "cores": None, …}.
    """
    measures = [r for r in store.where(model=model) if r.get("phase") in ("speed", "ctx") and not r.get("error")]
    records = [r for r in measures if r.get("foreign_cpu") is not None]
    busy = [r for r in records if disturbed({**r, "download": None})]
    downloads = [r for r in measures if r.get("download")]
    if len(downloads) >= 2 and len(downloads) >= len(busy):
        model_pulled = downloads[-1]["download"]
        return {"program": f"Ollama download of {model_pulled}", "download": model_pulled, "cores": None,
                "measures": len(downloads), "total": len(measures)}
    if len(busy) < 2:
        return None
    worst = max(busy, key=lambda r: r.get("foreign_top_cpu") or 0)
    return {"program": worst.get("foreign_top") or "?", "cores": round(worst.get("foreign_top_cpu") or 0, 1),
            "measures": len(busy), "total": len(records)}


def disturbance_text(disturbance):
    """"backup.py was using 3.9 cores during 12 of 40 measurements", or
    "Ollama download of gemma3:12b in progress during 12 of 40 measurements"."""
    during = f"during {disturbance['measures']} of {disturbance['total']} measurements"
    if disturbance.get("download"):
        return f"{disturbance['program']} in progress {during}"
    return f"{disturbance['program']} was using {cores_text(disturbance['cores'])} {during}"


def speed_gap(speed):
    """Gap between the median rates of the two speed passes, from 0 to 1; None if one is missing."""
    passes = [value for value in speed["pass_gen"].values() if value]
    return abs(passes[0] - passes[1]) / max(passes) if len(passes) == 2 else None


def quality_extra(store, m):
    qs = store.where(phase="quality", model=m)
    return {
        "wall": mean([r["wall"] for r in qs]), "tok": mean([r["eval_count"] for r in qs]),
        "trunc": sum(1 for r in qs if r.get("truncated")),
        "exhausted": sum(1 for r in qs if r.get("budget_exhausted")),
        "ungraded": sum(1 for r in qs if r.get("score") is None),
        "answer_s": med([r["wall"] for r in qs if not r.get("error") and r.get("wall")]),
        "disturbed": sum(1 for r in qs if disturbed(r)),
        "err": sum(1 for r in qs if r.get("error") and "does not support tools" not in r["error"].lower()),
        "tool_unsupported": sum(1 for r in qs if r.get("error") and "does not support tools" in r["error"].lower()),
        "think": sum(1 for r in qs if (r.get("think_chars") or 0) > 0),
        "tool_calls": sum(len(r.get("tool_calls") or []) for r in qs),
        "n": len(qs),
    }


# The five scores named in a sentence, in the order of --weights.
AXES = (("code", "code"), ("quality", "quality"), ("reasoning", "reasoning"),
        ("following", "following instructions"), ("speed", "speed"))


def model_scores(scores, speed, answer_s):
    """The five scores of a model, from 0 to 100; None for a score without any test or measurement.

    scores: {test: (category, mark)}; speed: speed_summary; answer_s: median answer time.
    They are absolute: none of them depends on the other models of the campaign.
    """
    return {**test_scores(scores.values()),
            "speed": speed_score(speed.get("gen"), speed.get("prompt"), speed.get("ttft"), answer_s)}


def composite(ax, w):
    """Final score of each model, from 0 to 100; a missing score counts as 0."""
    return {m: final_score({key: a[key] or 0.0 for key in SCORE_KEYS}, w) for m, a in ax.items()}


class Rep:
    def __init__(self):
        self.md = []

    def h(self, t):
        title(t)
        self.md.append(f"\n## {t}\n")

    def p(self, t):
        say(t)
        self.md.append(ANSI.sub("", t) + "\n")

    def tbl(self, headers, rows):
        table(headers, rows)
        self.md.append(md_table(headers, rows) + "\n")


def analyse(store, args, models, outdir, sysinfo_lines, generated_at=None, app_version=None, note=None):
    """Writes report.md, summary.csv and the answers to read again in outdir: answers.md (failed
    tests) for a single model, side_by_side.md (diverging answers) for several.

    Several models: only to analyse again a campaign that measured them together.
    generated_at, app_version and note are used when a campaign is analysed again: the report keeps
    the date and tool version of the measurements, and mentions the new analysis.
    """
    rep = Rep()
    ids = common_ids(store, models)
    scores = {m: get_scores(store, m, ids) for m in models}
    SP = {m: speed_summary(store, m) for m in models}
    QX = {m: quality_extra(store, m) for m in models}
    ax = {m: model_scores(scores[m], SP[m], QX[m]["answer_s"]) for m in models}
    ram_total = meminfo().get("MemTotal", 0) / 1024
    names = " vs ".join(models)

    def pct(value):
        return "—" if value is None else f"{value:.1f}%"

    generated = (generated_at or dt.datetime.now()).strftime("%Y-%m-%d %H:%M")
    rep.md.append(
        f"# Benchmark {names}\n\n_Generated on {generated}" + (f" · {note}" if note else "") + "_\n\n"
        f"**Test engine version: {ENGINE_VERSION}** · "
        f"**Tool version: {app_version or os.environ.get('LLB_APP_VERSION', 'CLI')}**\n"
    )
    rep.md.append("```\n" + "\n".join(sysinfo_lines) + "\n```\n")

    # ---------- speed ----------
    rep.h("1. SPEED")
    rows = [["Generation (median, tok/s)"] + [fnum(SP[m]["gen"], 1) for m in models],
            ["Prompt reading (tok/s)"] + [fnum(SP[m]["prompt"], 0) for m in models],
            ["TTFT, short prompt (s)"] + [fnum(SP[m]["ttft"], 2) for m in models],
            ["Cold load (s)"] + [fnum(SP[m]["cold_load"], 1) for m in models],
            ["End/start rate of a long generation"] + [fnum(SP[m]["q_ratio"], 2) for m in models],
            ["Highest CPU temperature (°C)"] + [fnum(SP[m]["temp"], 0) for m in models]]
    for n in ("short", "writing", "code", "reasoning"):
        rows.append([f"  gen. '{n}' (tok/s)"] + [fnum(SP[m]["gen_by"].get(n), 1) for m in models])
    rep.tbl(["metric"] + models, rows)
    for m in models:
        drift = speed_gap(SP[m])
        if drift is not None:
            rep.p(f"  Reproducibility of {m}: gap between passes = {100 * drift:.1f}% "
                  f"({'good' if drift < 0.05 else 'noticeable noise: do not read much into small gaps'}).")
        disturbance = speed_disturbance(store, m)
        if disturbance:
            rep.p(f"  Machine busy during the measurements of {m}: {disturbance_text(disturbance)}.")

    # ---------- context ----------
    rep.h("2. LONG CONTEXT")
    sizes = sorted({s for m in models for s in SP[m]["ctx"]})
    rows = []
    for s in sizes:
        row = [f"~{s} tok"]
        for m in models:
            rs = SP[m]["ctx"].get(s, [])
            if rs:
                row.append(f"{sum(r['found'] for r in rs)}/{len(rs)} found · TTFT {fnum(med([r['ttft'] for r in rs]), 1)}s · "
                           f"reading {fnum(med([r['prompt_tps'] for r in rs]), 0)} tok/s")
            else:
                row.append("—")
        rows.append(row)
    if rows:
        rep.tbl(["size"] + models, rows)

    # ---------- memory ----------
    rep.h("3. MEMORY")
    rows = [["Size of the loaded model (ps, ctx=%d)" % args.ctx] + [fmb(SP[m]["size"]) for m in models],
            ["of which in VRAM"] + [fmb(SP[m]["vram"]) for m in models],
            ["RSS of the ollama process (peak)"] + [fmb(SP[m]["rss"]) for m in models],
            ["Extra system RAM in use (peak)"] + [fmb(SP[m]["used"]) for m in models],
            ["Extra GPU VRAM (nvidia-smi)"] + [fmb(SP[m]["gpu"]) for m in models],
            ["Extra swap (peak)"] + [fmb(SP[m]["swap"]) for m in models],
            ["Model size / total RAM"] + [fnum(100 * SP[m]["size"] / ram_total, 0, "%") if ram_total else "—" for m in models]]
    rep.tbl(["metric"] + models, rows)

    # ---------- quality ----------
    rep.h("4. TEST RESULTS (temperature 0)")
    cm = {m: cat_means(scores[m]) for m in models}
    cats = [c for c in CAT_ORDER if any(c in cm[m][0] for m in models)]
    rows = [[c] + [f"{100 * cm[m][0][c]:.0f}%  (n={cm[m][1][c]})" if c in cm[m][0] else "—" for m in models] for c in cats]
    for key, group in SCORE_CATEGORIES.items():
        rows.append([bold(f"{SCORE_LABELS[key].upper()} SCORE (average: {', '.join(group)})")]
                    + [bold(pct(ax[m][key])) for m in models])
    rep.tbl(["category"] + models, rows)
    rep.p("Each test counts in only one of these scores, and all of them weigh the same in it.")
    thinking_models = [m for m in models if m in getattr(args, "thinking_models", ())]
    if thinking_models:
        rep.p(f"Thinking models: {', '.join(thinking_models)} · limit per test "
              f"{args.max_tokens} + {args.thinking_budget} thinking tokens. The long-context test "
              "runs without thinking.")

    targeted = [
        ("code1", "Python: palindrome"),
        ("code7", "Python: parse_duration"),
        ("shell1", "Bash: robustness"),
        ("asm1", "68000: string length, executed"),
        ("asm2_ocs_pixel", "MC68000: OCS pixel, executed"),
        ("asm3_a500_rect", "MC68000: OCS rectangle, executed"),
        ("fem1", "Fortran 90: P1 FEM, compiled and executed"),
        ("f90_quad1", "Fortran 90: Simpson, compiled and executed"),
    ]
    targeted_rows = []
    for task_id, label in targeted:
        vals = []
        for model in models:
            key = f"q|{model}|{task_id}"
            rec = store.get(key) if store.has(key) else None
            vals.append("—" if not rec or rec.get("score") is None else f"{100 * rec['score']:.0f}%")
        targeted_rows.append([label] + vals)
    rep.p("Selected technical tests (detail, already counted in the code score):")
    rep.tbl(["test"] + models, targeted_rows)

    boot_cache = {}

    def pair_boot(a, b, weights):
        """Gap a − b on the tests of the scores in weights, with these weights (paired bootstrap)."""
        key = (a, b, tuple(weights.items()))
        if key not in boot_cache:
            groups = {name: [] for name, weight in weights.items() if weight > 0}
            for i in ids:
                name = score_of_category(scores[a][i][0])
                if name in groups:
                    groups[name].append(scores[a][i][1] - scores[b][i][1])
            obs, lo_, hi_, pbet = bootstrap_diff(groups, category_weights=weights)
            boot_cache[key] = (obs, lo_, hi_, pbet, lo_ > 0 or hi_ < 0)
        return boot_cache[key]

    # Best model of each test score present in the campaign.
    leaders = {key: max(models, key=lambda m: ax[m][key]) for key in SCORE_CATEGORIES
               if len(models) > 1 and all(ax[m][key] is not None for m in models)}
    for score_key, best in leaders.items():
        rep.p("")
        for o in models:
            if o == best:
                continue
            obs, lo_, hi_, pbet, sg = pair_boot(best, o, {score_key: 1.0})
            rep.p(f"  {SCORE_LABELS[score_key]} · {best} − {o}: {100 * obs:+.1f} points · 95% CI [{100 * lo_:+.1f}; {100 * hi_:+.1f}] · "
                  f"P({best} better) = {100 * pbet:.0f}% → "
                  + (green("significant difference") if sg else yellow("not significant")))

    rep.p("")
    rep.tbl(["indicator"] + models, [
        ["Average time per answer (s)"] + [fnum(QX[m]["wall"], 1) for m in models],
        ["Average tokens per answer"] + [fnum(QX[m]["tok"], 0) for m in models],
        ["Median time per answer (s)"] + [fnum(QX[m]["answer_s"], 1) for m in models],
        ["Truncated answers (token limit)"] + [str(QX[m]["trunc"]) for m in models],
        ["of which without an answer (budget used up by thinking)"] + [str(QX[m]["exhausted"]) for m in models],
        ["API errors"] + [str(QX[m]["err"]) for m in models],
        ["Answers with thinking"] + [str(QX[m]["think"]) for m in models],
        ["Tool calls returned"] + [str(QX[m]["tool_calls"]) for m in models],
        ["Tests refused: model without tool support"] + [str(QX[m]["tool_unsupported"]) for m in models],
    ])

    diffs = []
    for i in ids:
        vals = [scores[m][i][1] for m in models]
        if max(vals) - min(vals) >= 0.5:
            diffs.append((i, vals))
    if diffs:
        rep.p(f"\n  Tests on which the models diverge strongly ({len(diffs)}):")
        for i, vals in diffs[:40]:
            rep.p(f"    {i:<10} " + "  ".join(f"{m}={v:.2f}" for m, v in zip(models, vals)))

    # ---------- decision ----------
    rep.h("5. DECISION" if len(models) > 1 else "5. SCORES")
    w = args.weights
    comp = composite(ax, w)
    rep.tbl(["score (out of 100)"] + models + ["weight"],
            [[SCORE_LABELS[key]] + [fnum(ax[m][key], 1) for m in models] + [f"{100 * weight:.0f}%"]
             for key, weight in zip(SCORE_KEYS, w)]
            + [[bold("FINAL SCORE (weighted average)")] + [bold(fnum(comp[m], 1)) for m in models] + [""]])
    for key, formula in SCORE_FORMULAS.items():
        rep.p(f"  {SCORE_LABELS[key]}: {formula}.")
    rep.p("These scores do not depend on any other model: they can be compared from one test to another, "
          "with the same test engine and on the same machine.")

    flags = {m: [] for m in models}
    for m in models:
        g = SP[m]["gen"]
        if g is not None and g < 5:
            flags[m].append("generation < 5 tok/s: too slow for interactive use")
        elif g is not None and g < 10:
            flags[m].append("generation 5–10 tok/s: usable but slow")
        if ram_total and SP[m]["size"] > 0.6 * ram_total:
            flags[m].append("model > 60% of the RAM: little room left for the rest of the system")
        if SP[m]["swap"] > 200:
            flags[m].append("swap used during the test")
        if SP[m]["size"] and SP[m]["vram"] and SP[m]["vram"] < 0.95 * SP[m]["size"] and (HAS_NVIDIA or SP[m]["vram"] > 0):
            flags[m].append("split between CPU and GPU (the model does not fit entirely in VRAM)")
        disturbance = speed_disturbance(store, m)
        if disturbance:
            flags[m].append("speed measured on a busy machine: " + disturbance_text(disturbance)
                            + "; run the test again to check the speed score")
        if 2 * QX[m]["disturbed"] > QX[m]["n"]:
            flags[m].append(f"{QX[m]['disturbed']} of {QX[m]['n']} questions answered on a busy machine: the time of a "
                            "complete answer, a quarter of the speed score, may be too long (the marks do not depend on it)")
        gap = speed_gap(SP[m])
        if gap is not None and gap > SPEED_GAP_LIMIT:
            flags[m].append(f"{100 * gap:.0f}% gap between the two speed passes: another active program or "
                            "a hot machine during the test, run it again to check the speed score")
        if SP[m]["q_ratio"] is not None and SP[m]["q_ratio"] < 0.85:
            flags[m].append(f"rate down by {100 * (1 - SP[m]['q_ratio']):.0f}% under sustained load (throttling?)")
        if QX[m]["exhausted"] > 0:
            flags[m].append(f"tests without an answer, thinking budget used up: {QX[m]['exhausted']} "
                            f"(--thinking-budget {args.thinking_budget})")
        elif QX[m]["trunc"] > 0:
            flags[m].append(f"truncated answers: {QX[m]['trunc']} (raise --max-tokens)")
        if QX[m]["err"] > 0:
            flags[m].append(f"API errors: {QX[m]['err']}")
        if QX[m]["ungraded"] > 0:
            flags[m].append(ungraded_text(QX[m]["ungraded"]) + "; the scores only count the others")
        ct = [r for rs in SP[m]["ctx"].values() for r in rs]
        if ct and sum(r["found"] for r in ct) / len(ct) < 0.7:
            flags[m].append("long-context recall < 70%")
    for m in models:
        for f in flags[m]:
            rep.p(f"  {yellow('⚠')} {m}: {f}")

    if len(models) > 1:
        # Dirichlet draws centred on the chosen weights (concentration 10: about ±15 points for a weight
        # of 50%). Uniform draws would give every score the same weight on average, against the priority
        # expressed by --weights.
        rnd = random.Random(7)
        wins = {m: 0 for m in models}
        N = 4000
        for _ in range(N):
            x = [rnd.gammavariate(10 * weight, 1) if weight > 0 else 0.0 for weight in w]
            sx = sum(x) or 1
            cc = composite(ax, [v / sx for v in x])
            wins[max(cc, key=cc.get)] += 1
        share = {m: wins[m] / N for m in models}
        rep.p("\n  Sensitivity to the weights (4000 draws around the chosen weights): "
              + " · ".join(f"{m} wins in {100 * share[m]:.0f}%" for m in models))

        disq = {m: any(("too slow" in f) for f in flags[m]) for m in models}
        cand = [m for m in models if not disq[m]] or list(models)
        winner = max(cand, key=lambda m: comp[m])
        others = sorted([m for m in models if m != winner], key=lambda m: -comp[m])
        runner = others[0]

        # tipping point of the best model of each test score
        for index, (key, axis_name) in enumerate(AXES):
            best = leaders.get(key, winner)
            if best == winner:
                continue
            rest = (sum(w) - w[index]) or 1
            flip = None
            for k in range(0, 101):
                share_k = k / 100
                trial = [share_k if i == index else (1 - share_k) * weight / rest for i, weight in enumerate(w)]
                cc = composite(ax, trial)
                if max(cc, key=cc.get) == best:
                    flip = share_k
                    break
            if flip is not None:
                rep.p(f"  Tipping point: {best} (best for {axis_name}) becomes the best overall choice "
                      f"as soon as {axis_name} weighs ≥ {100 * flip:.0f}% of the decision.")
            else:
                rep.p(f"  {best} is the best for {axis_name} but does not win overall with any weights.")

        # Gap on all the tests together, with the weight of their score in the final score.
        gap = pair_boot(winner, runner, {key: weight for key, weight in zip(SCORE_KEYS, w) if key in SCORE_CATEGORIES})
        sig = gap[4] and gap[0] > 0
        # Pairwise comparisons: a missing score is worth 0, as in the final score.
        val = {m: {key: ax[m][key] or 0.0 for key in SCORE_KEYS} for m in models}
        dominates = all(val[winner][k] >= val[o][k] - 1e-7 for o in others for k in SCORE_KEYS)
        cs = share[winner]
        if dominates and (sig or cs > 0.9):
            conf = "HIGH"
        elif cs >= 0.85 and (sig or val[winner]["code"] >= max(val[o]["code"] for o in others)):
            conf = "HIGH"
        elif cs >= 0.65:
            conf = "MEDIUM"
        else:
            conf = "LOW (close scores: the choice depends on the use)"
        rep.p("")
        rep.tbl(["ranking", "final score", *(label.lower() for label in SCORE_LABELS.values()), "gen. tok/s", "memory"],
                [[f"{i}. {m}", pct(comp[m]), *(pct(ax[m][key]) for key in SCORE_KEYS), fnum(SP[m]["gen"], 1), fmb(SP[m]["size"])]
                 for i, m in enumerate(sorted(models, key=lambda m: -comp[m]), 1)])
        say("")
        inner = f" RECOMMENDED MODEL: {winner}   ·   confidence: {conf.split(' (')[0]}"
        width = max(74, len(inner) + 2)
        say(bold(green("  ╔" + "═" * width + "╗")))
        say(bold(green("  ║" + inner.ljust(width) + "║")))
        say(bold(green("  ╚" + "═" * width + "╝")))
        rep.md.append(f"\n**RECOMMENDED MODEL: `{winner}`** — confidence {conf}\n")
        for o in others:
            if all(val[winner][k] >= val[o][k] - 1e-7 for k in SCORE_KEYS):
                rep.p(f"  • Against {o}: {winner} is better or equal on all five scores.")
            else:
                better = [n for k, n in AXES if val[winner][k] > val[o][k] + 1e-7]
                worse = [n for k, n in AXES if val[winner][k] < val[o][k] - 1e-7]
                rep.p(f"  • Against {o}: {winner} wins for {', '.join(better) or '—'} but loses for {', '.join(worse) or '—'}.")
            for key in leaders:
                rep.p(f"      {SCORE_LABELS[key].lower()} {pct(ax[winner][key])} against {pct(ax[o][key])} "
                      f"({'significant gap' if pair_boot(winner, o, {key: 1.0})[4] else 'gap not significant'})")
            rep.p(f"      gen. {fnum(SP[winner]['gen'], 1)} against {fnum(SP[o]['gen'], 1)} tok/s · "
                  f"memory {fmb(SP[winner]['size'])} against {fmb(SP[o]['size'])}")
        rep.p("")
        for o in others:
            rep.p(f"  When to prefer {o} anyway:")
            lines = []
            if val[o]["speed"] > val[winner]["speed"]:
                lines.append("if responsiveness comes first (interactive chat, large volumes): it is faster.")
            if 0 < (SP[o]["size"] or 0) < (SP[winner]["size"] or 0):
                lines.append("to keep RAM for other applications: it is smaller.")
            better_cats = [c for c in cats if c in cm[o][0] and c in cm[winner][0] and cm[o][0][c] > cm[winner][0][c] + 0.05]
            if better_cats:
                lines.append("for the categories in which it is better: " + ", ".join(better_cats) + ".")
            for l in lines or ["no obvious case in these measurements."]:
                rep.p(f"    – {l}")

    # ---------- output files ----------
    with open(os.path.join(outdir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep.md))
    with open(os.path.join(outdir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["metric"] + models)
        for key in SCORE_KEYS:
            cw.writerow([f"{key}_pct"] + ["" if ax[m][key] is None else round(ax[m][key], 6) for m in models])
        cw.writerow(["gen_tps"] + [SP[m]["gen"] for m in models])
        cw.writerow(["prompt_tps"] + [SP[m]["prompt"] for m in models])
        cw.writerow(["ttft_s"] + [SP[m]["ttft"] for m in models])
        cw.writerow(["cold_load_s"] + [SP[m]["cold_load"] for m in models])
        cw.writerow(["model_mem_mb"] + [SP[m]["size"] for m in models])
        cw.writerow(["rss_mb"] + [SP[m]["rss"] for m in models])
        cw.writerow(["composite"] + [round(comp[m] / 100, 6) for m in models])  # final score, from 0 to 1
    tasks_all = {t["id"]: t for t in build_tasks(False)}
    if len(models) > 1:
        name, heading = "side_by_side.md", "Answers side by side (tests on which the models diverge)"
        wanted = [d[0] for d in diffs]
    else:
        name, heading = "answers.md", "Answers to the failed tests"
        wanted = [i for i in ids if scores[models[0]][i][1] < 0.999]
    side = [f"# {heading}\n"]
    for i in wanted:
        t = tasks_all.get(i)
        if not t:
            continue
        side.append(f"\n---\n## {i} ({t['cat']})\n\n**Instructions:** {t['prompt'][:800]}\n")
        for m in models:
            k = f"q|{m}|{i}"
            if store.has(k):
                rec = store.get(k)
                side.append(f"\n### {m} — score {rec['score']} — {rec.get('detail', '')}\n\n```\n{clean(rec['content'])[:1500]}\n```\n")
    with open(os.path.join(outdir, name), "w", encoding="utf-8") as f:
        f.write("\n".join(side))
    ok(f"Report: {os.path.join(outdir, 'report.md')}")
    ok(f"{heading}: {os.path.join(outdir, name)}")
    ok(f"Raw data: {os.path.join(outdir, 'raw.jsonl')} · summary: summary.csv · log: bench.log")


# =====================================================================================
#  PREFLIGHT
# =====================================================================================
def sysinfo(api, models=()):
    L = []
    cpu = "?"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    mi = meminfo()
    L.append(f"System      : {platform.system()} {platform.release()} · Python {platform.python_version()}")
    L.append(f"CPU         : {cpu} ({os.cpu_count()} threads)")
    L.append(f"RAM / swap  : {mi.get('MemTotal', 0) / 2 ** 20:.1f} GiB / {mi.get('SwapTotal', 0) / 2 ** 20:.1f} GiB (available: {mi.get('MemAvailable', 0) / 2 ** 20:.1f} GiB)")
    gpu = "no NVIDIA GPU detected by nvidia-smi"
    if HAS_NVIDIA:
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=5).stdout.strip().replace("\n", " | ")
        except Exception:
            pass
    elif shutil.which("lspci"):
        try:
            out = subprocess.run(["lspci"], capture_output=True, text=True, timeout=5).stdout
            g = [l.split(": ", 1)[-1] for l in out.splitlines() if re.search(r"VGA|3D|Display", l)]
            if g:
                gpu = " | ".join(g) + " (not NVIDIA: Ollama may use the CPU or ROCm/Vulkan)"
        except Exception:
            pass
    L.append(f"GPU         : {gpu}")
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            L.append(f"Governor    : {f.read().strip()}")
    except Exception:
        pass
    L.append(f"Ollama      : {api.version()}")
    for model in models:
        try:
            details = api.show(model).get("details", {})
            bits = [model]
            if details.get("parameter_size"):
                bits.append(str(details["parameter_size"]))
            if details.get("quantization_level"):
                bits.append(str(details["quantization_level"]))
            if details.get("family"):
                bits.append(str(details["family"]))
            L.append("Model       : " + " · ".join(bits))
        except Exception as e:
            L.append(f"Model       : {model} · metadata unavailable ({e})")
    vasm = shutil.which("vasmm68k_mot") or next((x for x in
           ("/opt/amiga/bin/vasmm68k_mot", "/opt/Amiga/bin/vasmm68k_mot")
           if os.path.isfile(x) and os.access(x, os.X_OK)), None)
    L.append(f"Vasm 68000  : {vasm or 'not available'}")
    L.append(f"Code sandbox: {'bwrap available' if shutil.which('bwrap') else 'bwrap missing: Python tests disabled'}")
    return L


def battery_discharging():
    try:
        base = "/sys/class/power_supply"
        for d in os.listdir(base):
            if d.startswith("BAT"):
                with open(f"{base}/{d}/status") as f:
                    if f.read().strip() == "Discharging":
                        return True
    except Exception:
        pass
    return False


def require_text(api, model):
    """Refuses at once a model that Ollama never lets talk (decisions, embeddings) instead of failing at its first load."""
    capabilities = api.capabilities(model)
    if capabilities and "completion" not in capabilities:
        reason = (f"{model} cannot be tested: it does not write text (capabilities given by Ollama: "
                  f"{', '.join(sorted(capabilities))})")
        fail(reason)
        raise RuntimeError(reason)


def preflight(api, args):
    step("Connecting to Ollama …")
    try:
        v = api.version()
    except Exception as e:
        say("   → Start Ollama:  sudo systemctl start ollama   (or: ollama serve)")
        raise OllamaUnavailable(f"Ollama does not answer on {args.host} ({e})")
    ok(f"Ollama {v} reachable.")
    have = api.tags()
    for m in args.models:
        if m in have or (":" not in m and f"{m}:latest" in have):
            ok(f"Model {m} present.")
            require_text(api, m)
            continue
        warn(f"Model {m} missing.")
        if args.auto_pull or (sys.stdin.isatty() and input(f"   Download {m} now? [Y/n] ").strip().lower() in ("", "y", "yes")):
            if not shutil.which("ollama"):
                fail("'ollama' command not found in the PATH; run: ollama pull " + m)
                raise RuntimeError("ollama command not found in the PATH.")
            if subprocess.run(["ollama", "pull", m]).returncode != 0:
                fail(f"Download of {m} failed.")
                raise RuntimeError(f"Download of {m} failed.")
            require_text(api, m)
        else:
            fail(f"Cannot continue without {m}.")
            raise RuntimeError(f"Required model missing: {m}")


def parse_weights(s):
    try:
        values = [float(value.strip()) for value in s.split(",")]
        if len(values) != len(SCORE_KEYS) or any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("invalid weights")
        total = sum(values)
        if total <= 0:
            raise ValueError("null sum")
        return [value / total for value in values]
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(
            "five finite, non-negative weights are required (sum > 0): code,quality,reasoning,instructions,speed"
        )


PHASES = ("speed", "ctx", "quality")


def validate_benchmark_options(args, phases):
    unknown = set(phases) - set(PHASES)
    if unknown:
        raise ValueError("Unknown phases: " + ", ".join(sorted(unknown)))
    if not phases:
        raise ValueError("At least one benchmark phase must be enabled.")
    if int(args.ctx) <= 0:
        raise ValueError("--ctx must be greater than zero.")
    if int(args.speed_runs) <= 0:
        raise ValueError("--speed-runs must be at least 1.")
    if int(args.speed_passes) not in (1, 2):
        raise ValueError("--speed-passes must be 1 or 2.")
    if int(args.max_tokens) <= 0:
        raise ValueError("--max-tokens must be greater than zero.")
    if int(getattr(args, "thinking_budget", 0)) < 0:
        raise ValueError("--thinking-budget cannot be negative.")
    if not args.models or len(set(args.models)) != len(args.models):
        raise ValueError("--models must contain one or more distinct models.")


def run_configuration(args):
    """Protocol settings that must remain identical across a campaign resume."""
    return {
        "host": normalize_host(args.host),
        "ctx": int(args.ctx),
        "speed_runs": int(args.speed_runs),
        "speed_passes": int(args.speed_passes),
        "max_tokens": int(args.max_tokens),
        "thinking_budget": int(getattr(args, "thinking_budget", 0)),
        "think": str(args.think),
        "quick": bool(args.quick),
    }


def resumed_options(run_state):
    """Options of the interrupted campaign: --resume FOLDER alone goes on with the same settings."""
    options = {key: value for key, value in (run_state.get("configuration") or {}).items()
               if key in ("host", "ctx", "speed_runs", "speed_passes", "max_tokens", "thinking_budget", "think", "quick")}
    phases = [phase for phase in run_state.get("phases") or [] if phase in PHASES]
    if phases:
        options["phases"] = ",".join(phases)
    return options


def validate_resume_compatibility(run_state, args, phases):
    """Prevent mixing model identities or measurement settings in one report."""
    if not run_state:
        return
    old_models = run_state.get("models")
    if old_models and list(old_models) != list(args.models):
        raise ValueError(
            "Resume refused: the list or the order of the models differs from the original campaign."
        )
    old_engine = run_state.get("engine_version")
    if old_engine and str(old_engine) != ENGINE_VERSION:
        raise ValueError(
            f"Resume refused: original engine {old_engine}, current engine {ENGINE_VERSION}."
        )
    old_configuration = run_state.get("configuration")
    if old_configuration:
        current = run_configuration(args)
        for key, value in current.items():
            old_value = old_configuration.get(key)
            if key == "host" and old_value and same_host(old_value, value):
                continue  # "localhost" and "127.0.0.1": the same Ollama
            if old_value != value:
                raise ValueError(
                    f"Resume refused: the parameter {key} has changed "
                    f"({old_configuration.get(key)!r} → {value!r})."
                )
    old_phases = set(run_state.get("phases") or [])
    # Blind judging removed (LLB 1.10.0): a campaign that planned it is resumed without it.
    old_phases.discard("judge")
    # Robustness removed (LLB 1.10.0): same rule, its draws already made stay in raw.jsonl.
    old_phases.discard("robust")
    if old_phases and not old_phases.issubset(set(phases)):
        removed = sorted(old_phases - set(phases))
        raise ValueError(
            "Resume refused: phases already planned were removed: "
            + ", ".join(removed)
            + ". Add the missing phases instead of mixing protocols."
        )


def write_run_state(path, state):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@contextlib.contextmanager
def folder_lock(folder, wait=15.0):
    """Reserves a test folder for this engine; yields False if another one still writes there after wait seconds.

    The lock belongs to the process: it disappears with it, even after a crash.
    """
    os.makedirs(folder, exist_ok=True)
    handle = os.open(folder, os.O_RDONLY)
    try:
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(0.2)
            except OSError:
                break  # file system without locks: carry on without this protection
        yield True
    finally:
        os.close(handle)


REANALYSED_FILES = ("report.md", "summary.csv", "side_by_side.md", "answers.md", "description.md")


def regrade_record(record, task, stamp):
    """The record marked by the current checker, or None if its mark does not change.

    The answer and the measurements stay as they are; the old mark goes to the "corrections" list.
    A checker that cannot run (bwrap, VASM, Vamos or gfortran missing) marks nothing: the old mark stays.
    """
    score, detail, exhausted = grade_answer(task, record)
    if score is None or (score == record.get("score") and detail == record.get("detail")):
        return None
    old = {"score": record.get("score"), "detail": record.get("detail")}
    regraded = {**record, "corrections": [*(record.get("corrections") or []), {**old, **stamp}]}
    regraded.update(score=score, detail=detail, budget_exhausted=exhausted)
    return regraded


def regrade_stored_answers(store, tasks, stamp):
    """Marks again the answers already recorded in a resumed campaign; returns how many changed.

    The engine keeps its version when a checker changes without any change to the instructions: a campaign
    started before, then resumed, is thus marked entirely by the current checkers.
    """
    by_id = {task["id"]: task for task in tasks}
    changed = 0
    for key, record in list(store.rec.items()):
        if record.get("phase") != "quality" or record.get("id") not in by_id:
            continue
        regraded = regrade_record(record, by_id[record["id"]], stamp)
        if regraded is not None:
            store.put(key, regraded)
            changed += 1
    return changed


def regrade_answers(raw_text, test_ids, stamp):
    """Marks again the archived answers of the tests test_ids with the current checkers.

    The answers and the measurements stay as they are; only the score, the detail and the "budget used up"
    flag change, and the old mark is kept in the "corrections" list of the record.
    Returns the new text of raw.jsonl and the list of the modified records.
    """
    tasks = {task["id"]: task for task in build_tasks(False)}
    unknown = sorted(set(test_ids) - set(tasks))
    if unknown:
        raise ValueError(f"New marking refused: unknown test ({', '.join(unknown)}).")
    lines, changes = [], []
    # Only \n separates two records: splitlines would also cut at U+2028 or U+0085, allowed in JSON.
    for line in re.findall(r"[^\n]*\n|[^\n]+", raw_text):
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if (not isinstance(record, dict) or record.get("phase") != "quality"
                or record.get("id") not in test_ids):
            lines.append(line)
            continue
        regraded = regrade_record(record, tasks[record["id"]], stamp)
        if regraded is None:
            lines.append(line)
            continue
        lines.append(json.dumps(regraded, ensure_ascii=False) + "\n")
        changes.append({"key": regraded.get("key"), "model": regraded.get("model"), "id": regraded["id"],
                        "old_score": record.get("score"), "record": regraded})
    return "".join(lines), changes


def reanalyse_campaign(folder, weights, app_version="CLI", regrade=()):
    """Analyses a finished campaign again with the current engine, without calling Ollama.

    The raw measurements (raw.jsonl) do not change: only the report, summary.csv, the answers to
    read again and the description of the protocol are rewritten. The replaced files are copied to a
    subfolder before-reanalysis-YYYYMMDD_HHMMSS. Refused for a campaign measured by another engine:
    its measurements cannot be compared with those of the current engine.

    regrade: tests whose archived answers are marked again first (repaired checker); raw.jsonl is then
    rewritten for their marks only, and its previous version is backed up too.
    """
    folder = Path(folder).expanduser().resolve()
    state_path = folder / "run_state.json"
    raw_path = folder / "raw.jsonl"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"New analysis refused: run_state.json unreadable in {folder} ({exc}).")
    if not isinstance(state, dict):
        raise ValueError(f"New analysis refused: invalid run_state.json in {folder}.")
    if state.get("status") != "completed":
        raise ValueError(f"New analysis refused: unfinished campaign (status {state.get('status')!r}).")
    engine = str(state.get("engine_version") or "unversioned")
    if engine != ENGINE_VERSION:
        raise ValueError(
            f"New analysis refused: campaign measured by engine {engine}, current engine {ENGINE_VERSION}; "
            "its measurements cannot be compared, run it again."
        )
    if not raw_path.is_file():
        raise ValueError(f"New analysis refused: raw.jsonl missing from {folder}.")
    models = [str(model) for model in state.get("models") or []]
    if not models:
        raise ValueError("New analysis refused: no model in run_state.json.")
    configuration = state.get("configuration") or {}
    run_args = argparse.Namespace(
        weights=list(weights), ctx=int(configuration.get("ctx", 8192)),
        max_tokens=int(configuration.get("max_tokens", 2048)),
        thinking_budget=int(configuration.get("thinking_budget", 0)),
        thinking_models=list(state.get("thinking_models") or []),
        think=str(configuration.get("think", "default")), quick=bool(configuration.get("quick", False)),
    )
    # Date and tool version of the measurements, taken from the original report.
    generated_at, measured_with = None, state.get("app_version")
    try:
        header = (folder / "report.md").read_text(encoding="utf-8", errors="replace")[:2000]
        match = re.search(r"Generated on (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", header)
        if match:
            generated_at = dt.datetime.strptime(match.group(1), "%Y-%m-%d %H:%M")
        match = re.search(r"\*\*Tool version: ([^*]+)\*\*", header)
        if match and not measured_with:
            measured_with = match.group(1).strip()
    except OSError:
        pass
    if generated_at is None and state.get("last_finished"):
        try:
            generated_at = dt.datetime.fromisoformat(str(state["last_finished"])).replace(tzinfo=None)
        except ValueError:
            pass
    try:
        sysinfo_lines = (folder / "system.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        sysinfo_lines = []
    now = dt.datetime.now().astimezone()
    note = (f"analysed again on {now:%Y-%m-%d %H:%M} with LLB {app_version} "
            "(final score " + "/".join(f"{100 * weight:.0f}" for weight in weights) + " code/quality/reasoning/instructions/speed)")
    changes = []
    if regrade:
        stamp = {"at": now.isoformat(timespec="seconds"), "app_version": app_version,
                 "engine_version": ENGINE_VERSION}
        raw_text, changes = regrade_answers(raw_path.read_text(encoding="utf-8", errors="replace"), set(regrade), stamp)
    temporary = Path(tempfile.mkdtemp(prefix=".reanalysis-", dir=folder))
    try:
        if changes:
            (temporary / "raw.jsonl").write_text(raw_text, encoding="utf-8")
            store = Store(str(temporary / "raw.jsonl"))
        else:
            store = Store(str(raw_path))
        analyse(store, run_args, models, str(temporary), sysinfo_lines,
                generated_at=generated_at, app_version=measured_with or "CLI", note=note)
        write_test_descriptions(build_tasks(run_args.quick), [str(temporary / "description.md")])
        backup, number = folder / f"before-reanalysis-{now:%Y%m%d_%H%M%S}", 2
        while backup.exists():  # two analyses within the same second
            backup, number = folder / f"before-reanalysis-{now:%Y%m%d_%H%M%S}_{number}", number + 1
        backup.mkdir()
        replaced = REANALYSED_FILES + (("raw.jsonl",) if changes else ())
        for name in replaced:
            if (folder / name).is_file():
                shutil.copy2(folder / name, backup / name)
        for name in replaced:
            if (temporary / name).is_file():
                os.replace(temporary / name, folder / name)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    entry = {
        "at": now.isoformat(timespec="seconds"), "app_version": app_version,
        "engine_version": ENGINE_VERSION, "weights": [round(weight, 4) for weight in weights],
        "backup": backup.name,
    }
    if regrade:
        entry["regraded"] = {"tests": sorted(set(regrade)), "changed": len(changes)}
    state.setdefault("reanalyses", []).append(entry)
    write_run_state(str(state_path), state)
    return {"folder": str(folder), "backup": str(backup), "models": models, "corrections": changes}


def main():
    ap = argparse.ArgumentParser(description="Ollama benchmark: speed, memory, quality; one model after another.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--models", default=None,
                    help="one or more models, separated by commas (without this option: " + ",".join(DEFAULT_MODELS) + ")")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--ctx", type=int, default=8192, help="num_ctx used for every test")
    ap.add_argument("--speed-runs", type=int, default=3, help="runs per speed prompt")
    ap.add_argument("--speed-passes", type=int, default=2, choices=[1, 2],
                    help="2 = one pass at the start and one at the end of the test, to detect a distorted measurement")
    ap.add_argument("--quiet-wait", type=float, default=QUIET_WAIT_MINUTES, metavar="MIN",
                    help="speed and long context are only measured on a quiet machine: after MIN minutes on a busy "
                         "one, the other tests go first (0 = measure at once, even on a busy machine)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="num_predict for the quality tests")
    ap.add_argument("--thinking-budget", type=int, default=4096,
                    help="thinking tokens added to --max-tokens for thinking models (quality tests)")
    ap.add_argument("--think", choices=list(THINK_MAP), default="default",
                    help="thinking mode: default (setting of the model), on, off")
    ap.add_argument("--weights", type=parse_weights, default=parse_weights(DEFAULT_WEIGHTS),
                    help="weights of the final score: code,quality,reasoning,instructions,speed")
    ap.add_argument("--phases", default=",".join(PHASES), help="subset of phases")
    ap.add_argument("--out", default="bench_results", help="folder in which to create one subfolder per model")
    ap.add_argument("--run-dir", default=None,
                    help="exact folder of the test of a single model: created if missing, resumed if it already holds measurements")
    ap.add_argument("--resume", default=None, help="folder of a previous test to resume")
    ap.add_argument("--estimate-from", default=None,
                    help="previous test of the same model, only used to estimate the remaining time")
    ap.add_argument("--quick", action="store_true", help="short version to try the script (much longer with a thinking model on the CPU)")
    ap.add_argument("--auto-pull", action="store_true")
    ap.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()
    parent = os.environ.get("LLB_PARENT_PID", "")
    if parent.isdigit():
        # Started by a script with '&', the interface inherits an ignored SIGINT and passes it on: Stop
        # would then have no effect.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        stop_with_parent(int(parent))

    if args.resume and args.run_dir:
        ap.error("--resume and --run-dir are mutually exclusive.")
    source = Path(args.resume).expanduser().resolve() if args.resume else None
    if source:
        if not source.is_dir():
            ap.error(f"Folder to resume not found: {source}")
        if not (source / "raw.jsonl").is_file() and not (source / "run_state.json").is_file():
            ap.error("The folder to resume contains neither raw.jsonl nor run_state.json.")
        ap.set_defaults(**resumed_options(read_state(source)))
        args = ap.parse_args()  # an option given explicitly still counts, and is refused if it differs
    recorded = [str(model) for model in read_state(source).get("models") or []] if source else []
    if source and not recorded and not args.models:
        # Without run_state.json, the measurements themselves tell which model to resume.
        measured = list(dict.fromkeys(str(record["model"]) for record in read_records(source) if record.get("model")))
        if len(measured) != 1:
            ap.error(f"Cannot tell which model to resume in {source.name} without run_state.json: "
                     "specify --models.")
        args.models = measured[0]
    if len(recorded) > 1 and read_state(source).get("status") in ("completed", "split"):
        ap.error(f"{source.name} groups several models and has nothing left to resume (already finished or split).")
    names = args.models.split(",") if args.models else (recorded or DEFAULT_MODELS)
    args.models = [name.strip() for name in names if name.strip()]
    if args.quick:
        args.speed_runs, args.speed_passes = 1, 1
        args.max_tokens = min(args.max_tokens, 1024)
        args.thinking_budget = min(args.thinking_budget, 2048)
    phases = {phase.strip() for phase in args.phases.split(",") if phase.strip()}
    try:
        validate_benchmark_options(args, phases)
        if source:
            validate_resume_compatibility(read_state(source), args, phases)
    except ValueError as exc:
        ap.error(str(exc))
    if args.run_dir and len(args.models) > 1:
        ap.error("--run-dir is only suitable for a single model.")

    if args.run_dir:
        runs = [(args.models[0], Path(args.run_dir).expanduser().resolve())]
    elif source and len(recorded) > 1:
        runs = split_campaign(source)  # campaign with several models: one folder per model
        say(f"Campaign {source.name} split into {len(runs)} tests, one per model.")
    elif source:
        runs = [(args.models[0], source)]
    else:
        runs = [(model, None) for model in args.models]
    worst, postponed, machine_busy = 0, [], False

    def other_models():
        """Other models still have questions to answer: those of this command, or those of the interface."""
        return bool(runs) or questions_waiting(os.environ.get(QUEUE_FILE_ENV))

    while runs or postponed:
        # Postponed models come first, except just after a postponement: the machine is still busy.
        resumed = bool(postponed) and not (machine_busy and runs)
        model, folder = (postponed if resumed else runs).pop(0)
        folder = folder or new_run_folder(Path(args.out).expanduser().resolve(), model)
        with folder_lock(folder) as free:
            if free:
                code = run_model(model, folder, args, phases, other_models)
            else:
                error = f"another benchmark is already writing to {folder}: wait for it to finish or stop it"
                fail(error)
                _emit_progress({"state": "failed", "error": error})
                code = 1
        if code in (EXIT_INTERRUPTED, EXIT_OLLAMA_DOWN):
            return code
        machine_busy = code == EXIT_POSTPONED
        if machine_busy:
            if not runs:
                return code  # the interface tests its other models, then comes back to this one
            postponed.insert(0 if resumed else len(postponed), (model, folder))
            continue
        worst = max(worst, code)
    return worst


def run_model(model, outdir, args, phases, other_models=None):
    """Tests one model completely in outdir, resumed if it already holds measurements. Returns the exit code.

    EXIT_POSTPONED: only the speed is left, the machine is busy and other_models() have questions to answer.
    """
    args = argparse.Namespace(**{**vars(args), "models": [model], "thinking_models": []})
    outdir = str(outdir)
    os.makedirs(outdir, exist_ok=True)
    run_state_path = os.path.join(outdir, "run_state.json")
    run_state = read_state(outdir)
    try:
        validate_resume_compatibility(run_state, args, phases)
    except ValueError as exc:
        # The measurements in place follow another protocol: nothing is modified.
        fail(str(exc))
        _emit_progress({"state": "failed", "error": str(exc)})
        return 1
    for key in ("error", "postponed", "speed_gap", "speed_disturbance", "ungraded"):
        run_state.pop(key, None)
    run_state.update({
        "schema": 2, "models": [model], "status": "running",
        "engine_version": ENGINE_VERSION,
        "app_version": os.environ.get("LLB_APP_VERSION", run_state.get("app_version", "CLI")),
        "last_started": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "attempts": int(run_state.get("attempts", 0)) + 1,
        "quick": bool(args.quick), "phases": sorted(phases),
        "configuration": run_configuration(args),
    })
    write_run_state(run_state_path, run_state)
    global LOGF
    LOGF = open(os.path.join(outdir, "bench.log"), "a", encoding="utf-8")
    store = Store(os.path.join(outdir, "raw.jsonl"))
    api = API(args.host)
    all_tasks = build_tasks(False)
    tasks = build_tasks(args.quick)
    # Measurements of a previous test: without a key, they are used for durations and never for results.
    previous = [{**record, "key": None} for record in read_records(args.estimate_from)
                if record.get("model") == model] if args.estimate_from else []
    global PROGRESS

    def make_progress():
        return ProgressEstimator(build_progress_units([model], tasks, args, phases, store),
                                 [*previous, *store.rec.values()], emit=_emit_progress)

    regraded = regrade_stored_answers(store, all_tasks, {
        "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "app_version": run_state.get("app_version"), "engine_version": ENGINE_VERSION, "reason": "resume"})
    PROGRESS = make_progress()
    PROGRESS.emit_state("ready")

    t_start = time.monotonic()
    interrupted = False
    postponed = ""
    failure = None
    analysis_ok = False
    sysl = []
    try:
        title(f"BENCHMARK {model}")
        if regraded:
            say(f"  Recorded answers marked again by the current checkers: {regraded}")
        say(f"  Results folder: {outdir}")
        PROGRESS.start("setup|preflight")
        setup_started = time.monotonic()
        preflight(api, args)
        digest = api.digest(model)
        measured_digest = run_state.get("model_digest")
        if digest and measured_digest and digest != measured_digest and store.rec:
            raise RuntimeError(
                f"{model} has changed since this test started (another version was downloaded): resuming "
                "would mix the measurements of two models. Remove this test from the queue, then add the model again")
        if digest:
            run_state["model_digest"] = digest
        # "thinking" capability declared by Ollama: it sets the thinking budget.
        if args.think != "off" and "thinking" in api.capabilities(model):
            args.thinking_models = [model]
            ok(f"Thinking model · budget {args.max_tokens} + {args.thinking_budget} thinking tokens")
        run_state["thinking_models"] = list(args.thinking_models)
        write_run_state(run_state_path, run_state)
        sysl = sysinfo(api, args.models)
        if args.thinking_models:
            sysl.append(f"Thinking    : {model} (answer {args.max_tokens} + thinking {args.thinking_budget} tokens)")
        for line in sysl:
            say("  " + line)
        if battery_discharging():
            warn("Laptop on battery: plug it in (the CPU is slower on battery, which distorts the results).")
        memory = meminfo()
        if memory.get("MemTotal", 0) and memory.get("MemAvailable", 0) / memory["MemTotal"] < 0.5:
            warn("Less than 50% of the RAM is available: close the browser and heavy applications for a clean test.")
        say("  Tip: leave the machine alone during the test (CPU noise distorts the measurements).")
        with open(os.path.join(outdir, "system.txt"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(sysl))

        write_test_descriptions(all_tasks, [os.path.join(outdir, "description.md")])
        try:
            write_test_descriptions(all_tasks, [os.path.join(os.path.dirname(os.path.abspath(__file__)), "description.md")])
        except OSError as exc:  # LLB installed in a read-only folder: the copy of the test is enough
            warn(f"Copy of description.md not updated in the LLB folder: {exc}")
        setup_duration = time.monotonic() - setup_started
        if args.thinking_models:
            # Thinking models need a larger output estimate: rebuild the plan that will actually run.
            PROGRESS = make_progress()
        PROGRESS.finish("setup|preflight", duration=setup_duration)

        say(f"\n  Plan: speed {args.speed_passes} pass(es) · context {len(ctx_sizes(args))} sizes · "
            f"{len(tasks)} quality tests")
        say(f"  Active phases: {', '.join(sorted(phases))} · weights code/quality/reasoning/instructions/speed = "
            + "/".join(f"{100 * weight:.0f}" for weight in args.weights) + "%")
        if sys.stdin.isatty() and not args.yes:
            input("  Press Enter to start (Ctrl-C to cancel)… ")

        postponed = run_steps(api, args, store, model, tasks, phases, other_models)
    except KeyboardInterrupt:
        interrupted = True
        warn("Interrupted by the user. The raw data already collected is kept; no final analysis will run. To resume: --resume " + outdir)
    except Exception as exc:
        # An Ollama failure can also show up while unloading or preparing.
        failure = exc if isinstance(exc, OllamaUnavailable) or api.reachable() else OllamaUnavailable(str(exc))
        fail(f"Test stopped: {failure}")
        if not isinstance(failure, RuntimeError):  # RuntimeError: known cause, already explained
            import traceback
            traceback.print_exc()
    finally:
        try:
            tracked_unload("cleanup|unload", api)
        except Exception as cleanup_exc:
            warn(f"Models not completely unloaded: {cleanup_exc}")
        if LOGF:
            try:
                LOGF.flush()
                LOGF.close()
            except OSError:
                pass
            LOGF = None

    say(f"\n  Duration of this session: {fdur(time.monotonic() - t_start)}")
    if interrupted:
        say("  Benchmark cleanly interrupted. No final analysis was run.")
        say(f"  Raw data kept in {outdir}/raw.jsonl")
        say(f"  To resume: run again with --resume {outdir}")
    elif postponed:
        warn(f"Speed of {model} postponed: {postponed}. The other models go first; this test will finish "
             "once the machine is quiet.")
    elif failure is None:
        analysis_started = time.monotonic()
        PROGRESS.start("analysis|final")
        try:
            analyse(store, args, args.models, outdir, sysl)
            analysis_ok = True
        except Exception as exc:
            failure = exc
            fail(f"Analysis failed (incomplete data?): {exc!r}")
            import traceback
            traceback.print_exc()
            say(f"  The raw data is in {outdir}/raw.jsonl; run again with --resume {outdir}")
        finally:
            if analysis_ok:
                PROGRESS.finish("analysis|final", duration=time.monotonic() - analysis_started)
    else:
        say("  Final analysis skipped: the preparation or the engine failed.")
        say(f"  The raw data kept is in {outdir}/raw.jsonl.")

    ollama_down = isinstance(failure, OllamaUnavailable)
    final_status = "interrupted" if interrupted or ollama_down or postponed else ("completed" if analysis_ok else "failed")
    if failure is not None:
        run_state["error"] = str(failure) or repr(failure)
    if postponed:
        run_state["postponed"] = postponed
    if analysis_ok:
        gap = speed_gap(speed_summary(store, model))
        run_state["speed_gap"] = None if gap is None else round(gap, 4)
        run_state["speed_disturbance"] = speed_disturbance(store, model)
        run_state["ungraded"] = quality_extra(store, model)["ungraded"]
    run_state["status"] = final_status
    run_state["last_finished"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        write_run_state(run_state_path, run_state)
    except OSError as exc:
        fail(f"Could not update run_state.json: {exc}")
    details = {"error": run_state["error"]} if failure is not None else {}
    PROGRESS.emit_state("finished" if analysis_ok else final_status, **details)
    if interrupted:
        return EXIT_INTERRUPTED
    if ollama_down:
        return EXIT_OLLAMA_DOWN
    if postponed:
        return EXIT_POSTPONED
    return 1 if failure is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
