#!/usr/bin/env python3
"""Fake engine of the GTK probes: same contract as bench_localllm.py (options, events, exit codes, files),
without a model. The name of the model chooses its behaviour:
  ok…     goes to the end in a fraction of a second;
  long…   stops at 20 measurements and waits for a file “continue” in LLB_FAKE_CONTROL;
  bad…    fails after 5 measurements, unless there is a file “repaired”;
  cut…    loses Ollama after 30 measurements, unless there is a file “ollama-back”;
  busy…   waits for a quiet machine after 10 measurements (field “waiting”) until there is a file “quiet”,
          then writes in run_state.json which program kept the machine busy;
  speed…  answers its 70 questions, then only misses its speed: as long as there is no file “quiet”, leaves its
          place to the other models of LLB_QUEUE_FILE (code 76), or waits if none has questions (LLB 2.2.0);
  refuse… refuses to resume without touching the folder, like the real engine facing another protocol.
Each launch is written in LLB_FAKE_CONTROL/launches.jsonl, the path received in LLB_DOWNLOAD_MARKER (download
announced by the window, LLB 1.26.0) in LLB_FAKE_CONTROL/download_marker.txt, and the pid of the window
received in LLB_PARENT_PID (1.27.0) in LLB_FAKE_CONTROL/parent.txt.
"""
import argparse
import csv
import json
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llb_queue import questions_waiting  # noqa: E402

TOTAL = 110
BUSY = "encoder.py is using 3.9 cores"
parser = argparse.ArgumentParser()
parser.add_argument("--models", required=True)
parser.add_argument("--run-dir", required=True)
parser.add_argument("--estimate-from", default="")
parser.add_argument("-y", action="store_true")
args = parser.parse_args()
model, run = args.models, Path(args.run_dir)
control = Path(os.environ["LLB_FAKE_CONTROL"])
stop = []
signal.signal(signal.SIGINT, lambda *_: stop.append(True))


def state(status, **details):
    (run / "run_state.json").write_text(json.dumps({
        "models": [model], "status": status, "engine_version": os.environ["LLB_FAKE_ENGINE_VERSION"],
        "thinking_models": [], "configuration": {}, "phases": ["ctx", "quality", "speed"], **details}), encoding="utf-8")


def event(name, done, **details):
    print("@@LLB_PROGRESS " + json.dumps({
        "state": name, "fraction": done / TOTAL, "done_seconds": done, "remaining_seconds": TOTAL - done,
        "elapsed_seconds": done, "completed_measures": done, "total_measures": TOTAL,
        "stage": "QUALITY", "model": model, "unit": "", **details}), flush=True)


run.mkdir(parents=True, exist_ok=True)
raw = run / "raw.jsonl"
done = len(raw.read_text(encoding="utf-8").splitlines()) if raw.exists() else 0
with (control / "launches.jsonl").open("a", encoding="utf-8") as handle:
    handle.write(json.dumps({"model": model, "folder": run.name, "from": done, "estimate_from": args.estimate_from}) + "\n")
(control / "download_marker.txt").write_text(os.environ.get("LLB_DOWNLOAD_MARKER", ""), encoding="utf-8")
(control / "parent.txt").write_text(os.environ.get("LLB_PARENT_PID", ""), encoding="utf-8")
if model.startswith("refuse"):
    event("failed", done, error="Resume refused: the parameter ctx has changed")
    sys.exit(1)
state("running")
print(f"FAKE_ENGINE_READY {model}", flush=True)
event("start", done)
waited = False
with raw.open("a", encoding="utf-8") as handle:
    while done < TOTAL:
        if model.startswith("busy") and done == 10 and not waited and not stop:
            event("update", done, waiting=BUSY)
            while not (control / "quiet").exists() and not stop:
                time.sleep(0.02)
            event("update", done, waiting="")
            waited = True
        if model.startswith("speed") and done == 70 and not (control / "quiet").exists() and not stop:
            if questions_waiting(os.environ["LLB_QUEUE_FILE"]):
                state("interrupted", postponed=BUSY)
                event("interrupted", done, waiting="")
                sys.exit(76)
            if not waited:
                event("update", done, waiting=BUSY)
                waited = True
            time.sleep(0.02)
            continue
        if waited and model.startswith("speed"):
            event("update", done, waiting="")
            waited = False
        if model.startswith("long") and done == 20 and not (control / "continue").exists() and not stop:
            time.sleep(0.02)
            continue
        if stop:
            state("interrupted")
            sys.exit(130)
        if model.startswith("bad") and done == 5 and not (control / "repaired").exists():
            state("failed", error="not enough memory")
            event("finished", done, error="not enough memory")
            sys.exit(1)
        if model.startswith("cut") and done == 30 and not (control / "ollama-back").exists():
            state("interrupted", error="Ollama no longer answers")
            event("finished", done, error="Ollama no longer answers")
            sys.exit(75)
        done += 1
        handle.write(json.dumps({"key": f"q|{model}|t{done}", "model": model, "phase": "quality", "cat": "code",
                                 "test": f"t{done}", "score": 1.0, "max": 1.0, "prompt": "p", "answer": "r",
                                 "wall": 30.0, "eval_count": 200, "ttft": 0.5}) + "\n")
        handle.flush()
        event("update", done)
        time.sleep(0.002)
with (run / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerows([["metric", model], ["composite", 0.75], ["quality_pct", 80.0], ["gen_tps", 10.0], ["model_mem_mb", 2000]])
(run / "report.md").write_text(f"# {model}\n\n_Generated on {datetime.now():%Y-%m-%d %H:%M}_\n", encoding="utf-8")
disturbance = {"program": "encoder.py", "cores": 3.9, "measures": 12, "total": 40} if model.startswith("busy") else None
state("completed", speed_gap=0.14 if model.startswith("ok-gap") else 0.02, speed_disturbance=disturbance)
event("finished", done)
