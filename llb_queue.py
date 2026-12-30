#!/usr/bin/env python3
"""Test queue of Local LLM Benchmark: one model after another, one folder per model.

The queue is a plain JSON file, rewritten at each change: closing the application or a power cut does
not lose it. The models stay in the order in which they are processed: first the finished and failed
ones, then the running one, then those that wait. Only the latter can be moved.
This module depends neither on GTK nor on Ollama.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid
from pathlib import Path

WAITING, RUNNING, DONE, FAILED = "waiting", "running", "done", "failed"
STATES = (WAITING, RUNNING, DONE, FAILED)
FULL_TEST = 110  # measurements of a full test: 34 for speed, 6 for the long context, 70 tests


# ------------------------------- Folders --------------------------------
def write_json(path, payload):
    """Replaces the file in one go: never a half-written file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def read_state(folder) -> dict:
    """run_state.json of a test folder, empty if it is missing or unreadable."""
    try:
        state = json.loads((Path(folder) / "run_state.json").read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def read_records(folder):
    """Valid measurements of raw.jsonl, in order; a line cut by a crash is ignored."""
    try:
        with (Path(folder) / "raw.jsonl").open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("key"):
                    yield record
    except OSError:
        return


def count_measures(folder) -> int:
    return len({record["key"] for record in read_records(folder)}) if folder else 0


def new_run_folder(root, model, now=None) -> Path:
    """Free name for the folder of a test: date, time and model. The folder is not created."""
    stamp = (now or dt.datetime.now()).strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", str(model)).strip("-.") or "modele"
    folder, number = Path(root) / f"{stamp}_{slug}", 2
    while folder.exists():
        folder, number = Path(root) / f"{stamp}_{slug}_{number}", number + 1
    return folder


def folder_in_use(folder, proc="/proc") -> bool:
    """True if a running test engine writes to this folder."""
    name = os.fsencode(str(Path(folder)))
    for entry in Path(proc).glob("[0-9]*/cmdline"):
        try:
            command = entry.read_bytes().split(b"\0")
        except OSError:
            continue
        if name in command and any(part.endswith(b"bench_localllm.py") for part in command):
            return True
    return False


def split_campaign(folder) -> list[tuple[str, Path]]:
    """Splits an unfinished campaign of several models into one folder per model.

    The measurements are copied as they are. The old folder stays in place, marked "split" so that it
    is not offered twice. Returns [(model, folder)], in the order of the campaign.
    """
    folder = Path(folder)
    state = read_state(folder)
    models = list(dict.fromkeys(str(model) for model in state.get("models") or []))
    lines = {model: [] for model in models}
    for record in read_records(folder):
        if record.get("model") in lines:
            lines[record["model"]].append(json.dumps(record, ensure_ascii=False) + "\n")
    stamp = re.match(r"\d{8}_\d{6}", folder.name)
    try:
        when = dt.datetime.strptime(stamp.group(0), "%Y%m%d_%H%M%S") if stamp else None
    except ValueError:  # eight digits that are not a date
        when = None
    # Split interrupted by a crash: the folders already complete are used, instead of existing twice.
    ready = {}
    for sibling in folder.parent.iterdir():
        part = read_state(sibling)
        if part.get("split_from") == folder.name and len(part.get("models") or []) == 1:
            ready.setdefault(str(part["models"][0]), sibling)
    created = []
    for model in models:
        if model in ready:
            created.append((model, ready[model]))
            continue
        target = new_run_folder(folder.parent, model, when)
        target.mkdir()
        (target / "raw.jsonl").write_text("".join(lines[model]), encoding="utf-8")
        write_json(target / "run_state.json", {
            **state, "models": [model], "status": "interrupted", "split_from": folder.name,
            "thinking_models": [name for name in state.get("thinking_models") or [] if name == model],
        })
        created.append((model, target))
    write_json(folder / "run_state.json", {
        **state, "status": "split", "split_into": [target.name for _model, target in created]})
    return created


def unfinished_runs(root, engine_version, known=()) -> list[tuple[str, Path]]:
    """Unfinished tests of a results folder, absent from the queue, that this engine can resume.

    A campaign of several models is split along the way. A test measured by another version of the
    engine, or still being written, is left as it is.
    """
    known = {str(Path(folder)) for folder in known if folder}
    found = []
    try:
        folders = sorted(path for path in Path(root).iterdir() if path.is_dir())
    except OSError:
        return []
    for folder in folders:
        state = read_state(folder)
        if (str(folder) in known or state.get("status") not in ("running", "interrupted", "failed")
                or str(state.get("engine_version")) != str(engine_version)
                or not state.get("models") or not count_measures(folder) or folder_in_use(folder)):
            continue
        if len(state["models"]) == 1:
            found.append((str(state["models"][0]), folder))
        else:
            found.extend(split_campaign(folder))
    # A split resumed after a crash returns a folder that the scan finds too: only once.
    return list(dict.fromkeys(found))


def questions_waiting(path) -> bool:
    """True if, after the running test, this queue has a model with more than its speed left to measure.

    Read by the engine while the machine is too busy for a speed measurement: it then leaves its place to
    that model. The file is read each time, since the queue can change during a test.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return not payload.get("stop_after") and any(
            row.get("state") == WAITING and not row.get("speed_only") for row in payload["items"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


# --------------------------------- Queue --------------------------------
class BenchQueue:
    """Ordered list of the tests to run. Each change is recorded at once."""

    def __init__(self, path):
        self.path = Path(path)
        self.items: list[dict] = []
        self.stop_after = False  # the queue stops after the running test: no other model will take its place
        self.problem = ""
        self._load()

    # Reading and writing
    def _load(self):
        if not self.path.exists():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            rows = payload["items"]
            items = [self._item(row) for row in rows if row.get("model") and row.get("state") in STATES]
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            # Damaged file: kept aside, the queue starts empty instead of preventing the start.
            self.problem = f"unreadable queue ({exc}), previous version kept in {self.path.name}.unreadable"
            try:
                os.replace(self.path, self.path.with_name(self.path.name + ".unreadable"))
            except OSError:
                pass
            return
        for item in items:
            if item["state"] == RUNNING:  # application stopped abruptly during this test
                item.update(state=WAITING, fraction=0.0, remaining_s=None)
            if item["state"] in (WAITING, FAILED) and item["folder"]:
                item["measured"] = count_measures(item["folder"])
        self.items = [item for item in items if item["state"] != WAITING] + \
                     [item for item in items if item["state"] == WAITING]

    @staticmethod
    def _item(values):
        return {
            "id": str(values.get("id") or uuid.uuid4().hex),
            "model": str(values["model"]),
            "state": values.get("state") or WAITING,
            "folder": str(values.get("folder") or ""),      # folder of the test, empty before the first start
            "measured": int(values.get("measured") or 0),   # measurements already made
            "total": int(values.get("total") or FULL_TEST),  # planned measurements
            "fraction": float(values.get("fraction") or 0.0),
            "remaining_s": values.get("remaining_s"),       # remaining time estimated by the engine when it stopped
            "finished_at": values.get("finished_at"),
            "note": str(values.get("note") or ""),          # result or reason of a failure
            "speed_only": bool(values.get("speed_only")),   # only the speed is left, it waits for a quiet machine
        }

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.path, {"version": 1, "stop_after": self.stop_after, "items": self.items})
        except OSError as exc:
            # Full disk, for instance: the queue goes on in memory and the application says so.
            self.problem = f"queue not saved ({exc})"

    # Consultation
    def get(self, item_id):
        return next((item for item in self.items if item["id"] == item_id), None)

    def waiting(self):
        return [item for item in self.items if item["state"] == WAITING]

    def running(self):
        return next((item for item in self.items if item["state"] == RUNNING), None)

    def next_item(self, machine_busy=False):
        """Next test to run. On a busy machine, the models that only miss their speed let the others go first."""
        waiting = self.waiting()
        ready = [item for item in waiting if not item["speed_only"]] if machine_busy else []
        return next(iter(ready or waiting), None)

    def folders(self):
        return [item["folder"] for item in self.items if item["folder"]]

    def _first_waiting(self):
        return next((i for i, item in enumerate(self.items) if item["state"] == WAITING), len(self.items))

    # Changes made by the user
    def add(self, models, first=False):
        """Adds models at the end, or right after the running test with first.

        A model never waits twice: already waiting, it is only moved forward with first; failed, it
        waits again and keeps its measurements; running, it is left alone.
        Returns (models placed, models already present and left where they are).
        """
        placed, present = [], []
        for model in dict.fromkeys(str(name) for name in models):
            # The running test, then the waiting one, come before an old failure of the same model.
            rows = {item["state"]: item for item in reversed(self.items) if item["model"] == model}
            old = rows.get(RUNNING) or rows.get(WAITING) or rows.get(FAILED)
            if old and (old["state"] == RUNNING or (old["state"] == WAITING and not first)):
                present.append(model)
                continue
            self.items = [item for item in self.items if item["model"] != model]
            placed.append({**old, "state": WAITING, "note": "", "finished_at": None} if old
                          else self._item({"model": model}))
        position = self._first_waiting() if first else len(self.items)
        self.items[position:position] = placed
        if placed:
            self.save()
        return [item["model"] for item in placed], present

    def restore(self, runs):
        """Puts back in the queue the unfinished tests found on the disk; the most advanced first."""
        waiting = {item["model"] for item in self.items if item["state"] in (WAITING, RUNNING)}
        restored = []
        for model, folder in runs:
            if model not in waiting:
                waiting.add(model)
                restored.append(self._item({"model": model, "folder": str(folder),
                                            "measured": count_measures(folder)}))
        restored.sort(key=lambda item: -item["measured"])
        if restored:
            position = self._first_waiting()
            self.items[position:position] = restored
            self.save()
        return [item["model"] for item in restored]

    def remove(self, item_ids):
        """Removes rows, except the running test. Returns the removed rows."""
        chosen = [item for item in self.items if item["id"] in set(item_ids) and item["state"] != RUNNING]
        if chosen:
            self.items = [item for item in self.items if item not in chosen]
            self.save()
        return chosen

    def clear_finished(self):
        return self.remove([item["id"] for item in self.items if item["state"] == DONE])

    def move(self, item_ids, step):
        """Moves the chosen models up (-1) or down (+1) by one place, among those that wait."""
        chosen, moved = set(item_ids), False
        start = self._first_waiting()
        order = range(start, len(self.items)) if step < 0 else range(len(self.items) - 1, start - 1, -1)
        for index in order:
            other = index + step
            if (self.items[index]["id"] in chosen and start <= other < len(self.items)
                    and self.items[other]["id"] not in chosen):
                self.items[index], self.items[other] = self.items[other], self.items[index]
                moved = True
        if moved:
            self.save()
        return moved

    def can_move(self, item_ids, step):
        """True if move would change the order."""
        chosen, waiting = set(item_ids), self.waiting()
        flags = [item["id"] in chosen for item in (waiting if step < 0 else waiting[::-1])]
        return any(flag and False in flags[:index] for index, flag in enumerate(flags))

    def retry(self, item_ids):
        """Puts failures back in the queue, at the end, with the measurements already made."""
        return self.add([item["model"] for item in self.items
                         if item["id"] in set(item_ids) and item["state"] == FAILED])[0]

    # Progress of a test
    def _update(self, item_id, **values):
        item = self.get(item_id)
        if item is not None:
            item.update(values)
            self.save()
        return item

    def set_stop_after(self, stop):
        self.stop_after = bool(stop)
        self.save()

    def start(self, item_id, folder):
        item = self.get(item_id)
        speed_only = item["speed_only"] and item["folder"] == str(folder)  # another folder: from scratch
        # The running test stays before those that wait, even if postponed ones were ahead of it.
        self.items.remove(item)
        self.items.insert(self._first_waiting(), item)
        return self._update(item_id, state=RUNNING, folder=str(folder), note="", speed_only=speed_only,
                            measured=count_measures(folder))

    def progress(self, item_id, measured, total, fraction, remaining_s):
        """Progress of the running test, kept in memory: writing it at each question would be useless,
        the number of measurements is counted again in the folder at startup."""
        item = self.get(item_id)
        if item is not None:
            item.update(measured=int(measured), total=int(total), fraction=float(fraction),
                        remaining_s=float(remaining_s))
        return item

    def release(self, item_id, note=""):
        """Test stopped before the end: it waits again, first in line, with its measurements."""
        item = self.get(item_id)
        return self._update(item_id, state=WAITING, note=note, measured=count_measures(item["folder"]))

    def postpone(self, item_id, note):
        """Only the speed is left and the machine is busy: the test waits again, after those already in the
        same situation and before the others. Postponed once more, it keeps its place: the first one."""
        item = self.get(item_id)
        self.items.remove(item)
        position = self._first_waiting()
        while not item["speed_only"] and position < len(self.items) and self.items[position]["speed_only"]:
            position += 1
        self.items.insert(position, item)
        return self._update(item_id, state=WAITING, speed_only=True, note=note,
                            measured=count_measures(item["folder"]))

    def finish(self, item_id, note=""):
        item = self.get(item_id)
        return self._update(item_id, state=DONE, note=note, fraction=1.0, remaining_s=0.0,
                            measured=count_measures(item["folder"]) or item["measured"], finished_at=self._now())

    def fail(self, item_id, reason):
        item = self.get(item_id)
        return self._update(item_id, state=FAILED, note=str(reason), finished_at=self._now(),
                            measured=count_measures(item["folder"]))

    @staticmethod
    def _now():
        return dt.datetime.now().astimezone().isoformat(timespec="seconds")


# ------------------------------- Durations ------------------------------
VERBOSE_TOKENS = 400  # above this, a model thinks before it answers (200 to 240 tokens without thinking)


def estimate_duration(model, size_gb, thinking, history):
    """Probable duration of a full test, in seconds, and whether it comes from the model itself.

    history: {model: {"seconds", "size_gb", "tokens"}}, the latest finished test of each model.
    A model already tested will take about the same time again. For another one, the median duration
    per GB of the models of the same kind (with or without thinking) is applied: an order of
    magnitude, not a promise. Returns (None, False) without any point of comparison.
    """
    own = history.get(model)
    if own and own.get("seconds"):
        return float(own["seconds"]), True
    if not size_gb:
        return None, False

    def ratios(kind):
        return sorted(item["seconds"] / item["size_gb"] for item in history.values()
                      if item.get("seconds") and item.get("size_gb")
                      and (kind is None or ((item.get("tokens") or 0) > VERBOSE_TOKENS) == kind))

    values = (ratios(thinking) if thinking is not None else []) or ratios(None)
    if not values:
        return None, False
    middle = len(values) // 2
    ratio = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return ratio * size_gb, False


def remaining_time(item, duration):
    """Remaining time of a row of the queue, in seconds; None if nothing can be said about it."""
    if item["state"] in (DONE, FAILED):
        return 0.0
    if item["remaining_s"] is not None and item["measured"]:
        return float(item["remaining_s"])
    if duration is None:
        return None
    if item["measured"]:
        return duration * max(0.0, 1.0 - item["measured"] / item["total"])
    return duration
