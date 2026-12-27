#!/usr/bin/env python3
"""Analyses finished campaigns again with the current engine, without running the models again.

When the calculation of the scores changes while the measurements do not (same engine version), this
script analyses each campaign again from its raw measurements (raw.jsonl) and carries the new scores
over to the SQLite history.

Usage:
    python3 llb_reanalyse.py               # every finished campaign of the history
    python3 llb_reanalyse.py --dry-run     # list what would be done, without changing anything
    python3 llb_reanalyse.py FOLDER ...    # chosen campaigns
    python3 llb_reanalyse.py --regrade asm1,asm2_ocs_pixel
                                           # first mark the archived answers of these tests again
    python3 llb_reanalyse.py --regrade all
                                           # first mark every archived answer again

The replaced files (report.md, summary.csv, side_by_side.md or answers.md, description.md) are copied
to a subfolder before-reanalysis-YYYYMMDD_HHMMSS of each campaign. A campaign measured by another
engine is refused: its measurements cannot be compared, it has to be run again.

When a checker is repaired or made fairer (same instructions), --regrade submits the archived answers
of the named tests to the current checker, without running the models again. Only their mark changes, in
raw.jsonl (old mark kept in the record, old file backed up) and in the history.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import re
import sys
from pathlib import Path

import bench_localllm as engine
from llb_database import DATABASE, BenchDatabase

ROOT = Path(__file__).resolve().parent


def app_version() -> str:
    """Version of the tool, read in llb_app.py without loading GTK."""
    try:
        source = (ROOT / "llb_app.py").read_text(encoding="utf-8")
    except OSError:
        return "CLI"
    match = re.search(r'^APP_VERSION = "([^"]+)"$', source, re.M)
    return match.group(1) if match else "CLI"


def final_scores(folder: Path) -> list[tuple[str, float]]:
    """Final score per model of a summary.csv, from the best to the worst."""
    try:
        with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, csv.Error):
        return []
    if not rows or not rows[0]:
        return []
    models = rows[0][1:]
    for row in rows[1:]:
        if row and row[0] == "composite":
            values = []
            for model, value in zip(models, row[1:]):
                try:
                    values.append((model, float(value)))
                except ValueError:
                    pass
            return sorted(values, key=lambda item: -item[1])
    return []


def fmt_score(value) -> str:
    return "—" if value is None else f"{value:.2f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyses finished campaigns again with the current engine (without running the models again)."
    )
    parser.add_argument("folders", nargs="*",
                        help="campaign folders; by default, every finished campaign of the history")
    parser.add_argument("--weights", type=engine.parse_weights,
                        default=engine.parse_weights(engine.DEFAULT_WEIGHTS),
                        help="weights of the final score: code,quality,reasoning,instructions,speed")
    parser.add_argument("--database", default=str(DATABASE), help="SQLite database of the history")
    parser.add_argument("--dry-run", action="store_true", help="list the campaigns without changing anything")
    parser.add_argument("--regrade", type=lambda text: [item.strip() for item in text.split(",") if item.strip()],
                        default=[], metavar="TEST[,TEST…]",
                        help="first mark the archived answers of these tests again (repaired checker); "
                             "all: every test")
    args = parser.parse_args(argv)
    if args.regrade == ["all"]:
        args.regrade = [task["id"] for task in engine.build_tasks(False)]

    database = BenchDatabase(Path(args.database))
    if args.folders:
        targets = []
        for name in args.folders:
            folder = Path(name).expanduser().resolve()
            targets.append((folder.name, folder))
    else:
        targets = [(run_id, Path(out_dir)) for run_id, out_dir, _engine in database.completed_campaigns() if out_dir]
    if not targets:
        print("No finished campaign in the history.")
        return 0

    version = app_version()
    weights = "/".join(f"{100 * weight:.0f}" for weight in args.weights)
    print(f"Engine {engine.ENGINE_VERSION} · LLB {version} · final score code/quality/reasoning/instructions/speed = {weights}")
    if args.regrade:
        names = ", ".join(args.regrade) if len(args.regrade) <= 10 else f"{len(args.regrade)} tests"
        print(f"Archived answers marked again: {names}")
    failures = 0
    for run_id, folder in targets:
        if args.dry_run:
            print(f"- {run_id}: would be analysed again ({folder})")
            continue
        try:
            # The analysis prints the whole report: only the result is shown here.
            with contextlib.redirect_stdout(io.StringIO()):
                result = engine.reanalyse_campaign(folder, args.weights, app_version=version,
                                                   regrade=args.regrade)
        except (ValueError, OSError) as exc:  # an unreadable campaign does not stop the others
            failures += 1
            print(f"- {run_id}: {exc}")
            continue
        corrections = result.get("corrections") or []
        if args.regrade:
            # Every mark of the folder, not only those that have just changed: a run cut after raw.jsonl
            # was rewritten is thus completed by the next one.
            latest = {record["key"]: record for record in engine.read_records(folder)}
            database.update_test_results(run_id, latest.values())
        updated = database.refresh_summary(folder, run_id)
        where = (f"models updated in the history: {updated}" if updated
                 else "absent from the history: files computed again, database unchanged")
        print(f"- {run_id}: analysed again, {where}; previous files in {result['backup']}")
        if args.regrade:
            print(f"    answers whose mark changed: {len(corrections)}")
        for change in corrections:
            record = change["record"]
            print(f"    {change['model']} · {change['id']}: {fmt_score(change['old_score'])} → "
                  f"{fmt_score(record.get('score'))} ({record.get('detail')})")
        for rank, (model, value) in enumerate(final_scores(folder), 1):
            print(f"    {rank}. {model:<28} final score {100 * value:.1f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
