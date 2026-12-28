#!/usr/bin/env python3
"""SQLite persistence for Local LLM Benchmark, including every raw test result."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
import sqlite3
import statistics
import threading
from pathlib import Path

from llb_scoring import SCORE_KEYS, final_score, score_of_category, speed_score, test_scores

STATE_DIR = Path.home() / ".local/state/llb"
DATABASE = STATE_DIR / "history.sqlite3"

# Phases removed from the engine in LLB 1.10.0 (blind judging, robustness). They are no longer
# imported and are erased from the history (schema 3); raw.jsonl, the raw archive of each campaign,
# is not modified.
RETIRED_PHASES = ("judge", "judge_score", "robust")
# Schema 4 (1.27.0): marks corrected when a test is resumed, carried over once to the history.
SCHEMA_VERSION = 4
# Filter value that keeps every type of test.
ALL = "All"


def _number(value):
    try:
        if value in (None, "", "—", "-"):
            return None
        return float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        return None


def _report_date(report_path: Path, folder: Path) -> str:
    if report_path.exists():
        try:
            text = report_path.read_text(encoding="utf-8", errors="replace")
            match = re.search(r"Generated on (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", text)
            if match:
                return dt.datetime.strptime(
                    match.group(1), "%Y-%m-%d %H:%M"
                ).isoformat(timespec="minutes")
        except OSError:
            pass
    match = re.search(r"(\d{8})[_:](\d{6})", folder.name)
    if match:
        try:
            value = dt.datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S")
            return value.isoformat(timespec="seconds")
        except ValueError:
            pass
    return dt.datetime.fromtimestamp(folder.stat().st_mtime).isoformat(timespec="seconds")


def _record_key(record: dict) -> str:
    """Key of a measurement; an old line without a key takes the fingerprint of its content."""
    if record.get("key"):
        return str(record["key"])
    canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _latest_records(raw_file: Path) -> dict[str, dict]:
    """Latest record of each key of raw.jsonl, as the engine reads them back.

    An answer marked again when a test is resumed is appended with the same key: its new mark is the
    one that counts in the report, and therefore in the history too.
    """
    records = {}
    with raw_file.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except (ValueError, TypeError):
                continue
            # Duels and robustness draws of campaigns older than 1.10.0: not imported.
            if isinstance(record, dict) and record.get("phase") not in RETIRED_PHASES:
                records[_record_key(record)] = record
    return records


class _Connection(sqlite3.Connection):
    """“with” ends the transaction, and also closes the connection: sqlite3 alone leaves it open."""

    def __exit__(self, *error):
        try:
            return super().__exit__(*error)
        finally:
            self.close()


class BenchDatabase:
    def __init__(self, path: Path = DATABASE):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._raw_lock = threading.Lock()  # only one rewrite of raw.jsonl at a time
        self._init()

    def connect(self):
        db = sqlite3.connect(self.path, timeout=15, factory=_Connection)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA busy_timeout=15000")
        return db

    def _init(self):
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    run_date TEXT NOT NULL,
                    llb_version TEXT NOT NULL,
                    engine_version TEXT NOT NULL DEFAULT 'unversioned',
                    status TEXT NOT NULL,
                    models_json TEXT NOT NULL DEFAULT '[]',
                    report_path TEXT,
                    out_dir TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'llb',
                    system_json TEXT NOT NULL DEFAULT '{}',
                    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS benchmark_deleted_runs (
                    run_id TEXT PRIMARY KEY,
                    deleted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    source TEXT NOT NULL DEFAULT ''
                );
                -- Result of a single model deleted from a campaign that is kept (1.7.0):
                -- prevents its return when the folder of the campaign is read again.
                CREATE TABLE IF NOT EXISTS benchmark_deleted_results (
                    run_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    deleted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (run_id, model_name)
                );
                CREATE TABLE IF NOT EXISTS benchmark_results (
                    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL,
                    model_digest TEXT,
                    composite REAL,  -- final score, from 0 to 1 (original name, the one of summary.csv)
                    quality_pct REAL,
                    code_pct REAL,
                    reasoning_pct REAL,
                    following_pct REAL,
                    speed_pct REAL,
                    gen_tps REAL,
                    prompt_tps REAL,
                    ttft_s REAL,
                    cold_load_s REAL,
                    model_mem_mb REAL,
                    rss_mb REAL,
                    report_path TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_results_model ON benchmark_results(model_name);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_run_model_unique ON benchmark_results(run_id, model_name);
                CREATE INDEX IF NOT EXISTS idx_runs_date ON benchmark_runs(run_date DESC);

                CREATE TABLE IF NOT EXISTS benchmark_test_results (
                    test_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
                    record_key TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    model_name TEXT NOT NULL DEFAULT '',
                    test_id TEXT NOT NULL DEFAULT '',
                    test_name TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '',
                    score REAL,
                    speed_tps REAL,
                    gen_tps REAL,
                    prompt_tps REAL,
                    wall_s REAL,
                    ttft_s REAL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    context_tokens INTEGER,
                    context_depth REAL,
                    result_status TEXT NOT NULL DEFAULT 'ok',
                    detail TEXT,
                    response_text TEXT,
                    payload_json TEXT NOT NULL,
                    UNIQUE(run_id, record_key)
                );
                CREATE INDEX IF NOT EXISTS idx_test_run_model
                    ON benchmark_test_results(run_id, model_name);
                CREATE INDEX IF NOT EXISTS idx_test_category
                    ON benchmark_test_results(category, phase);
                CREATE INDEX IF NOT EXISTS idx_test_model_category
                    ON benchmark_test_results(model_name, category);
                CREATE INDEX IF NOT EXISTS idx_test_latest_key
                    ON benchmark_test_results(model_name, record_key, test_result_id DESC);

                CREATE TABLE IF NOT EXISTS benchmark_raw_imports (
                    run_id TEXT PRIMARY KEY REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
                    raw_size INTEGER NOT NULL,
                    raw_mtime_ns INTEGER NOT NULL,
                    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(benchmark_runs)")}
            if "engine_version" not in columns:
                db.execute(
                    "ALTER TABLE benchmark_runs ADD COLUMN engine_version TEXT NOT NULL DEFAULT 'unversioned'"
                )
            result_columns = {row[1] for row in db.execute("PRAGMA table_info(benchmark_results)")}
            for key in SCORE_KEYS:
                if f"{key}_pct" not in result_columns:
                    db.execute(f"ALTER TABLE benchmark_results ADD COLUMN {key}_pct REAL")
            # Campaigns imported before the fallback calculation: Code score shown as "—".
            self._backfill_code_scores(db)
            # Every archived campaign follows the current formula, even when it was recorded by an
            # earlier version of the tool.
            self._update_scores(db)
            # Versioned views: application version and test-engine version are
            # separate, and detailed history presents only the latest completed
            # observation for each model/record key while retaining all archives.
            # In a single transaction: another connection never sees the database without its views.
            db.executescript("""
                BEGIN IMMEDIATE;
                DROP VIEW IF EXISTS latest_test_results;
                DROP VIEW IF EXISTS latest_results;
                DROP VIEW IF EXISTS all_results;
                CREATE VIEW all_results AS
                    SELECT br.*, r.run_date, r.llb_version, r.engine_version, r.status,
                           r.report_path AS run_report_path, r.out_dir, r.source, r.system_json
                    FROM benchmark_results br
                    JOIN benchmark_runs r ON r.run_id=br.run_id;
                CREATE VIEW latest_results AS
                    SELECT br.*, r.run_date, r.llb_version, r.engine_version, r.status,
                           r.report_path AS run_report_path, r.out_dir, r.source, r.system_json
                    FROM benchmark_results br
                    JOIN benchmark_runs r ON r.run_id=br.run_id
                    WHERE r.status='completed' AND NOT EXISTS (
                        SELECT 1 FROM benchmark_results newer
                        JOIN benchmark_runs nr ON nr.run_id=newer.run_id
                        WHERE newer.model_name=br.model_name AND nr.status='completed' AND
                              (nr.run_date > r.run_date OR
                               (nr.run_date = r.run_date AND newer.result_id > br.result_id))
                    );
                CREATE VIEW latest_test_results AS
                    SELECT * FROM (
                        SELECT t.*, r.run_date, r.llb_version, r.engine_version,
                               r.status AS run_status, r.report_path AS run_report_path,
                               r.out_dir, r.source,
                               ROW_NUMBER() OVER (
                                   PARTITION BY t.model_name, t.record_key
                                   ORDER BY (r.status='completed') DESC,
                                            r.run_date DESC, t.test_result_id DESC
                               ) AS latest_rank
                        FROM benchmark_test_results t
                        JOIN benchmark_runs r ON r.run_id=t.run_id
                    ) WHERE latest_rank=1;
                COMMIT;
            """)
            purged = 0
            schema = db.execute("PRAGMA user_version").fetchone()[0]
            if schema < 3:
                purged = self._purge_retired_records(db)
            if schema < 4:
                self._repair_regraded_records(db)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        if purged:
            # Also physically erases the freed pages of the SQLite file.
            db = self.connect()
            try:
                db.execute("VACUUM")
            finally:
                db.close()

    @staticmethod
    def _purge_retired_records(db) -> int:
        """Erases the observations of the phases removed in 1.10.0 (migration to schema 3)."""
        phases = ",".join("?" * len(RETIRED_PHASES))
        cursor = db.execute(f"DELETE FROM benchmark_test_results WHERE phase IN ({phases})", RETIRED_PHASES)
        return cursor.rowcount

    def _repair_regraded_records(self, db):
        """Carries over the marks corrected when a test was resumed, ignored until 1.26.0 (schema 4)."""
        for run_id, out_dir in db.execute("SELECT run_id, out_dir FROM benchmark_runs").fetchall():
            try:
                records = _latest_records(Path(out_dir) / "raw.jsonl")
            except OSError:
                continue  # folder moved or deleted: the history keeps what it has
            if self._update_records(db, run_id, records.items()):
                self._update_scores(db, run_id)

    @staticmethod
    def _update_records(db, run_id, records) -> int:
        """Replaces the mark, detail and content of the archived measurements that changed; adds none."""
        updated = 0
        for key, record in records:
            payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            updated += db.execute(
                "UPDATE benchmark_test_results SET score=?, detail=?, payload_json=? "
                "WHERE run_id=? AND record_key=? AND payload_json<>?",
                (_number(record.get("score")), str(record.get("detail") or record.get("error") or ""),
                 payload, run_id, str(key), payload)).rowcount
        return updated

    @staticmethod
    def _insert_test_record(db, run_id: str, record: dict, record_key: str | None = None,
                            *, phase_override: str | None = None,
                            model_override: str | None = None,
                            score_override=None, speed_override=None,
                            category_override: str | None = None):
        phase = phase_override or str(record.get("phase") or "unknown")
        model = model_override if model_override is not None else str(record.get("model") or "")
        test_id = str(record.get("id") or record.get("name") or phase)
        name = str(record.get("name") or test_id)
        category = category_override or str(record.get("cat") or (
            "long_context" if phase == "ctx" else ""
        ))
        score = score_override if score_override is not None else _number(record.get("score"))
        gen_tps = _number(record.get("gen_tps"))
        prompt_tps = _number(record.get("prompt_tps"))
        if speed_override is not None:
            speed = speed_override
        elif phase == "ctx":
            speed = prompt_tps if prompt_tps is not None else gen_tps
        else:
            speed = gen_tps if gen_tps is not None else prompt_tps
        key = record_key or _record_key(record)
        response = record.get("content")
        if response is None:
            response = record.get("raw")
        status = "error" if record.get("error") else (
            "truncated" if record.get("truncated") else "ok"
        )
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        db.execute("""
            INSERT INTO benchmark_test_results
            (run_id,record_key,phase,model_name,test_id,test_name,category,score,speed_tps,
             gen_tps,prompt_tps,wall_s,ttft_s,prompt_tokens,completion_tokens,
             context_tokens,context_depth,result_status,detail,response_text,payload_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(run_id,record_key) DO UPDATE SET
                score=excluded.score, detail=excluded.detail, result_status=excluded.result_status,
                payload_json=excluded.payload_json
            WHERE payload_json<>excluded.payload_json
        """, (
            run_id, str(key), phase, model, test_id, name, category, score, speed,
            gen_tps, prompt_tps, _number(record.get("wall")), _number(record.get("ttft")),
            record.get("prompt_eval_count"), record.get("eval_count"),
            record.get("size"), _number(record.get("depth")), status,
            str(record.get("detail") or record.get("error") or ""),
            str(response or ""), payload
        ))

    def _import_raw_records(self, db, run_id: str, raw_file: Path) -> int:
        if not raw_file.exists():
            return 0
        stat = raw_file.stat()
        marker = db.execute(
            "SELECT raw_size,raw_mtime_ns FROM benchmark_raw_imports WHERE run_id=?",
            (run_id,)
        ).fetchone()
        if marker and marker["raw_size"] == stat.st_size and marker["raw_mtime_ns"] == stat.st_mtime_ns:
            return 0
        inserted_before = db.total_changes
        for key, record in _latest_records(raw_file).items():
            self._insert_test_record(db, run_id, record, key)
        db.execute("""
            INSERT INTO benchmark_raw_imports(run_id,raw_size,raw_mtime_ns)
            VALUES (?,?,?)
            ON CONFLICT(run_id) DO UPDATE SET
                raw_size=excluded.raw_size,
                raw_mtime_ns=excluded.raw_mtime_ns,
                imported_at=CURRENT_TIMESTAMP
        """, (run_id, stat.st_size, stat.st_mtime_ns))
        return db.total_changes - inserted_before

    def record_folder(self, folder: Path, llb_version: str, status: str = "completed",
                      source: str = "llb", run_id: str | None = None,
                      model_digests: dict[str, str] | None = None,
                      engine_version: str = "unversioned") -> int:
        """Archive a run even before its summary exists; refresh it on resume/completion."""
        folder = Path(folder)
        summary = folder / "summary.csv"
        report = folder / "report.md"
        system_file = folder / "system.txt"
        state_file = folder / "run_state.json"
        state = {}
        if state_file.exists():
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                state = {}
            if not isinstance(state, dict):
                state = {}
        metric_rows = {}
        model_names = []
        if summary.exists():
            try:
                with summary.open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.reader(handle))
                if len(rows) >= 1 and rows[0] and rows[0][0].strip().lower() == "metric":
                    model_names = [x.strip() for x in rows[0][1:] if x.strip()]
                    metric_rows = {row[0].strip(): row[1:] for row in rows[1:] if row}
            except (OSError, csv.Error):
                pass
        if not model_names:
            model_names = [str(x).strip() for x in state.get("models", []) if str(x).strip()]
        if not model_names:
            raw_file = folder / "raw.jsonl"
            if raw_file.exists():
                try:
                    with raw_file.open(encoding="utf-8", errors="replace") as handle:
                        for line in handle:
                            try:
                                record = json.loads(line)
                            except ValueError:
                                continue
                            if not isinstance(record, dict):
                                continue
                            name = record.get("model") or record.get("evaluated_model")
                            if name and str(name) not in model_names:
                                model_names.append(str(name))
                except OSError:
                    pass
        if not model_names:
            return 0
        run_date = _report_date(report, folder)
        run_id = run_id or folder.name
        # A user-deleted archive must stay deleted when legacy folders are
        # rescanned on the next application start.
        with self.connect() as db:
            if db.execute(
                "SELECT 1 FROM benchmark_deleted_runs WHERE run_id=?", (run_id,)
            ).fetchone():
                return 0
        system = {}
        if system_file.exists():
            system = {"text": system_file.read_text(encoding="utf-8", errors="replace")[:20000]}
        inserted = 0
        with self.connect() as db:
            db.execute("""
                INSERT INTO benchmark_runs
                (run_id,run_date,llb_version,engine_version,status,models_json,report_path,out_dir,source,system_json)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id) DO UPDATE SET
                    run_date=excluded.run_date, llb_version=excluded.llb_version,
                    engine_version=excluded.engine_version, status=excluded.status,
                    models_json=excluded.models_json, report_path=excluded.report_path,
                    out_dir=excluded.out_dir, source=excluded.source,
                    system_json=excluded.system_json
            """, (run_id, run_date, llb_version,
                  str(state.get("engine_version") or engine_version), status, json.dumps(model_names),
                  str(report) if report.exists() else None, str(folder), source,
                  json.dumps(system, ensure_ascii=False)))
            for idx, model in enumerate(model_names):
                def cell(key):
                    values = metric_rows.get(key, [])
                    return _number(values[idx]) if idx < len(values) else None
                if not metric_rows:
                    continue
                existed = db.execute(
                    "SELECT 1 FROM benchmark_results WHERE run_id=? AND model_name=?",
                    (run_id, model)
                ).fetchone()
                db.execute("""
                    INSERT INTO benchmark_results
                    (run_id,model_name,model_digest,composite,quality_pct,code_pct,gen_tps,prompt_tps,ttft_s,
                     cold_load_s,model_mem_mb,rss_mb,report_path)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id,model_name) DO UPDATE SET
                        model_digest=excluded.model_digest, composite=excluded.composite,
                        quality_pct=excluded.quality_pct, code_pct=excluded.code_pct,
                        gen_tps=excluded.gen_tps, prompt_tps=excluded.prompt_tps, ttft_s=excluded.ttft_s,
                        cold_load_s=excluded.cold_load_s, model_mem_mb=excluded.model_mem_mb,
                        rss_mb=excluded.rss_mb, report_path=excluded.report_path
                """, (run_id, model, (model_digests or {}).get(model),
                      cell("composite"), cell("quality_pct"), cell("code_pct"), cell("gen_tps"),
                      cell("prompt_tps"), cell("ttft_s"), cell("cold_load_s"), cell("model_mem_mb"),
                      cell("rss_mb"), str(report) if report.exists() else None))
                inserted += int(existed is None)
            self._import_raw_records(db, run_id, folder / "raw.jsonl")
            inserted -= self._purge_deleted_results(db, run_id)
            self._backfill_code_scores(db, run_id)
            self._update_scores(db, run_id)
        return max(0, inserted)

    SUMMARY_METRICS = ("composite", "quality_pct", "code_pct", "gen_tps", "prompt_tps", "ttft_s",
                       "cold_load_s", "model_mem_mb", "rss_mb")

    def update_test_results(self, run_id: str, records) -> int:
        """Carries over the new mark of tests marked again (same key in raw.jsonl).

        The answer, measurements and status stay those of the archive, and a test deleted from the history
        does not come back. Returns the number of changed rows; call refresh_summary afterwards to
        compute the scores again.
        """
        with self.connect() as db:
            return self._update_records(db, run_id, ((_record_key(record), record) for record in records))

    def refresh_summary(self, folder: Path, run_id: str | None = None) -> int:
        """Carries over the summary.csv of a new analysis to a campaign already archived.

        Only the metrics of the existing rows change: date, versions, digests, test details and deleted
        results stay as they are (the measurements are the same, only the analysis was done again).
        Returns the number of updated models.
        """
        folder = Path(folder)
        run_id = run_id or folder.name
        try:
            with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.reader(handle))
        except (OSError, csv.Error):
            return 0
        if not rows or not rows[0] or rows[0][0].strip().lower() != "metric":
            return 0
        model_names = [x.strip() for x in rows[0][1:]]
        metric_rows = {row[0].strip(): row[1:] for row in rows[1:] if row}
        updated = 0
        with self.connect() as db:
            for idx, model in enumerate(model_names):
                if not model:
                    continue
                values = []
                for key in self.SUMMARY_METRICS:
                    cells = metric_rows.get(key, [])
                    values.append(_number(cells[idx]) if idx < len(cells) else None)
                cursor = db.execute(
                    "UPDATE benchmark_results SET "
                    + ", ".join(f"{key}=?" for key in self.SUMMARY_METRICS)
                    + " WHERE run_id=? AND model_name=?",
                    (*values, run_id, model)
                )
                updated += cursor.rowcount
            self._update_scores(db, run_id)
        return updated

    def completed_campaigns(self):
        """Finished campaigns of the history: (run_id, folder, engine version)."""
        with self.connect() as db:
            return [tuple(row) for row in db.execute(
                "SELECT run_id, out_dir, engine_version FROM benchmark_runs "
                "WHERE status='completed' ORDER BY run_date"
            )]

    @staticmethod
    def _purge_deleted_results(db, run_id):
        """Removes from a campaign imported again the models that the user deleted one by one."""
        names = [row[0] for row in db.execute(
            "SELECT model_name FROM benchmark_deleted_results WHERE run_id=?", (run_id,))]
        removed = 0
        for name in names:
            removed += db.execute("DELETE FROM benchmark_results WHERE run_id=? AND model_name=?",
                                  (run_id, name)).rowcount
            db.execute("DELETE FROM benchmark_test_results WHERE run_id=? AND model_name=?", (run_id, name))
        if names:
            row = db.execute("SELECT models_json FROM benchmark_runs WHERE run_id=?", (run_id,)).fetchone()
            try:
                models = json.loads(row[0]) if row else []
            except (TypeError, ValueError):
                models = []
            db.execute("UPDATE benchmark_runs SET models_json=? WHERE run_id=?",
                       (json.dumps([m for m in models if m not in names]), run_id))
        return removed

    @staticmethod
    def _backfill_code_scores(db, run_id=None):
        """Code score missing from the summary (engines < 1.2): average of the archived code tests."""
        db.execute("""
            UPDATE benchmark_results
            SET code_pct=(
                SELECT AVG(t.score) * 100.0
                FROM benchmark_test_results t
                WHERE t.run_id=benchmark_results.run_id
                  AND t.model_name=benchmark_results.model_name
                  AND t.phase='quality' AND t.category='code' AND t.score IS NOT NULL
            )
            WHERE (? IS NULL OR run_id=?) AND code_pct IS NULL
              AND EXISTS (
                SELECT 1 FROM benchmark_test_results t
                WHERE t.run_id=benchmark_results.run_id
                  AND t.model_name=benchmark_results.model_name
                  AND t.phase='quality' AND t.category='code' AND t.score IS NOT NULL
              )
        """, (run_id, run_id))

    @staticmethod
    def _update_scores(db, run_id=None):
        """Computes and records the scores from the archived measurements.

        summary.csv is only trusted for the code score, whose calculation never changed: for the others,
        when an earlier version wrote it, it follows another formula. A score without any archived test
        is unknown, and so is the final score.
        """
        scope, args = ("", ()) if run_id is None else (" AND run_id=?", (run_id,))
        answers, walls = {}, {}
        for run, model, phase, category, score, status, wall in db.execute(
            "SELECT run_id, model_name, phase, category, score, result_status, wall_s "
            f"FROM benchmark_test_results WHERE phase IN ('quality','ctx'){scope}", args
        ):
            answers.setdefault((run, model), []).append((category, score))
            if phase == "quality" and status != "error" and wall:
                walls.setdefault((run, model), []).append(wall)
        columns = [f"{key}_pct" for key in SCORE_KEYS] + ["composite"]
        for row in db.execute(f"SELECT * FROM benchmark_results WHERE 1=1{scope}", args).fetchall():
            key = (row["run_id"], row["model_name"])
            scores = test_scores(answers.get(key, ()))
            scores["code"] = row["code_pct"]
            scores["speed"] = speed_score(row["gen_tps"], row["prompt_tps"], row["ttft_s"],
                                          statistics.median(walls[key]) if key in walls else None)
            final = final_score(scores)
            values = [scores[name] for name in SCORE_KEYS] + [None if final is None else final / 100.0]
            if values != [row[column] for column in columns]:
                db.execute(f"UPDATE benchmark_results SET {', '.join(f'{column}=?' for column in columns)} "
                           "WHERE result_id=?", (*values, row["result_id"]))

    def tested_models(self) -> set[str]:
        """Exact tags with at least one result in a finished test."""
        return set(self.tested_engines())

    def tested_engines(self) -> dict[str, str]:
        """Test-engine version of the latest finished test of each exact tag."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT br.model_name, r.engine_version FROM benchmark_results br "
                "JOIN benchmark_runs r ON r.run_id=br.run_id "
                "WHERE r.status IN ('completed','complete') AND trim(br.model_name)<>'' "
                "ORDER BY r.run_date, br.result_id"
            ).fetchall()
        return {str(row[0]): str(row[1] or "unversioned") for row in rows}

    def tested_scores(self) -> dict[str, float | None]:
        """Final score out of 100 of the latest finished test of each exact tag; None when it is unknown."""
        return {row["model_name"]: row["final_pct"] for row in self.results(latest_only=True)}

    def test_durations(self) -> dict[str, dict]:
        """Latest finished test of each model: duration, size in memory, tokens per answer and folder.

        Used to estimate the duration of the next tests (llb_queue.estimate_duration).
        """
        with self.connect() as db:
            rows = db.execute("""
                SELECT r.model_name, r.out_dir, r.model_mem_mb, SUM(t.wall_s) AS seconds,
                       AVG(CASE WHEN t.phase='quality' THEN t.completion_tokens END) AS tokens
                FROM latest_results r
                JOIN benchmark_test_results t ON t.run_id=r.run_id AND t.model_name=r.model_name
                GROUP BY r.run_id, r.model_name
            """).fetchall()
        return {row["model_name"]: {"seconds": row["seconds"], "size_gb": (row["model_mem_mb"] or 0) / 1000,
                                    "tokens": row["tokens"], "folder": row["out_dir"]} for row in rows}

    def results(self, latest_only: bool = True, query: str = ""):
        """Results per model, with their scores out of 100: final_pct and one column per score (code_pct…)."""
        view = "latest_results" if latest_only else "all_results"
        sql = f"SELECT * FROM {view}"
        args = []
        if query.strip():
            sql += " WHERE lower(model_name) LIKE ?"
            args.append("%" + query.strip().lower() + "%")
        sql += " ORDER BY run_date DESC, model_name COLLATE NOCASE"
        with self.connect() as db:
            rows = [dict(row) for row in db.execute(sql, args).fetchall()]
        for row in rows:
            row["final_pct"] = None if row["composite"] is None else 100.0 * row["composite"]
        return rows

    # Columns of the "Individual results" table → SQL sort expression.
    DETAIL_ORDER = {
        1: "t.run_date", 2: "t.model_name COLLATE NOCASE", 3: "t.test_id COLLATE NOCASE",
        4: "t.category COLLATE NOCASE", 5: "t.score", 6: "t.gen_tps", 7: "t.prompt_tps",
        8: "t.wall_s", 9: "t.phase", 10: "t.llb_version", 11: "t.engine_version",
    }

    def test_results(self, model_query: str = "", category: str = "",
                     phase: str = "", limit: int | None = None,
                     offset: int = 0, model_names: list[str] | None = None,
                     test_query: str = "", order_column: int | None = None,
                     descending: bool = False):
        sql = """
            SELECT * FROM latest_test_results t
            WHERE 1=1
        """
        args = []
        if model_query.strip():
            sql += " AND lower(t.model_name) LIKE ?"
            args.append("%" + model_query.strip().lower() + "%")
        if category and category != ALL:
            sql += " AND t.category=?"
            args.append(category)
        if phase:
            sql += " AND t.phase=?"
            args.append(phase)
        if test_query.strip():
            sql += " AND lower(t.test_id || ' ' || t.test_name) LIKE ?"
            args.append("%" + test_query.strip().lower() + "%")
        if model_names is not None:
            if not model_names:
                return []
            sql += " AND t.model_name IN (" + ",".join("?" for _ in model_names) + ")"
            args.extend(model_names)
        order = self.DETAIL_ORDER.get(order_column)
        if order:
            # Missing values always at the end of the list, whatever the direction.
            sql += f" ORDER BY ({order}) IS NULL, {order} {'DESC' if descending else 'ASC'},"
            sql += " t.run_date DESC, t.model_name COLLATE NOCASE, t.test_id"
        else:
            sql += " ORDER BY t.run_date DESC, t.model_name COLLATE NOCASE, t.test_id"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            args.extend((int(limit), int(offset)))
        with self.connect() as db:
            return [dict(row) for row in db.execute(sql, args).fetchall()]

    def test_result_models(self, category: str = ""):
        sql = "SELECT DISTINCT model_name FROM latest_test_results WHERE model_name<>''"
        args = []
        if category and category != ALL:
            sql += " AND category=?"
            args.append(category)
        sql += " ORDER BY model_name COLLATE NOCASE"
        with self.connect() as db:
            return [row[0] for row in db.execute(sql, args)]

    def count_test_results(self, category: str = "", model_names: list[str] | None = None,
                           phase: str = "", test_query: str = ""):
        sql = "SELECT COUNT(*) FROM latest_test_results WHERE 1=1"
        args = []
        if category and category != ALL:
            sql += " AND category=?"
            args.append(category)
        if phase:
            sql += " AND phase=?"
            args.append(phase)
        if test_query.strip():
            sql += " AND lower(test_id || ' ' || test_name) LIKE ?"
            args.append("%" + test_query.strip().lower() + "%")
        if model_names is not None:
            if not model_names:
                return 0
            sql += " AND model_name IN (" + ",".join("?" for _ in model_names) + ")"
            args.extend(model_names)
        with self.connect() as db:
            return int(db.execute(sql, args).fetchone()[0])

    CHART_MEASURES = ("gen_tps", "prompt_tps", "ttft_s", "wall_s")

    @staticmethod
    def typed_scores(category: str, radar: bool = False) -> set[str]:
        """Scores that the chart replaces with the score obtained on this single type of test.

        The code score is not one of them: it contains a single type, so it already is that score.
        The radar shows the six scores together: quality only changes there for its own types,
        otherwise "Maths score" would appear twice.
        """
        own = score_of_category(category)
        return ({own} if radar else {"quality", own}) - {"code", None}

    def chart_results(self, category: str = "", radar: bool = False):
        """Points of the chart: the latest finished result of each model, as in the Summary.

        The raw measurements (mean_gen_tps, mean_prompt_tps, mean_ttft_s, mean_wall_s) are the
        averages of the speed phase. With a type of test, they are taken from the tests of that
        type, like speed_pct; quality_pct and the score this type belongs to become the score
        obtained on these tests (typed_scores, depending on the chart); the other scores stay global.
        A model without any test of this type is not returned.
        """
        typed = bool(category) and category != ALL
        where, args = ("category=? AND phase IN ('quality','ctx')", (category,)) if typed else ("phase='speed'", ())
        observations = {}
        with self.connect() as db:
            for item in db.execute(
                "SELECT run_id, model_name, score, result_status, gen_tps, prompt_tps, ttft_s, wall_s "
                f"FROM benchmark_test_results WHERE {where}", args
            ):
                seen = observations.setdefault((item["run_id"], item["model_name"]),
                                               {"score": [], **{key: [] for key in self.CHART_MEASURES}})
                if item["score"] is not None:
                    seen["score"].append(item["score"])
                if item["result_status"] != "error":
                    for key in self.CHART_MEASURES:
                        if item[key] is not None:
                            seen[key].append(item[key])
        selected = []
        for row in self.results(latest_only=True):
            seen = observations.get((row["run_id"], row["model_name"]), {})
            if typed:
                if not seen.get("score"):
                    continue
                for key in self.typed_scores(category, radar):
                    row[f"{key}_pct"] = 100.0 * statistics.fmean(seen["score"])
                row["speed_pct"] = speed_score(*(statistics.median(seen[key]) if seen[key] else None
                                                 for key in self.CHART_MEASURES))
            for key in self.CHART_MEASURES:
                row[f"mean_{key}"] = statistics.fmean(seen[key]) if seen.get(key) else None
            selected.append(row)
        return selected

    def test_categories(self):
        with self.connect() as db:
            return [row[0] for row in db.execute("""
                SELECT DISTINCT category FROM latest_test_results
                WHERE category<>'' ORDER BY category COLLATE NOCASE
            """)]

    def delete_test_result(self, test_result_id: int) -> int:
        """Delete this model/test key across all archived campaigns, not just its latest row."""
        with self._raw_lock:
            return self._delete_test_result(test_result_id)

    def _delete_test_result(self, test_result_id: int) -> int:
        with self.connect() as db:
            selected = db.execute("""
                SELECT t.model_name, t.phase, t.category, t.record_key
                FROM latest_test_results t
                WHERE t.test_result_id=?
            """, (int(test_result_id),)).fetchone()
            if selected is None:
                raise ValueError("This test is no longer available in the history.")

            model_name = str(selected["model_name"])
            record_key = str(selected["record_key"])
            related = db.execute("""
                SELECT DISTINCT r.run_id, r.out_dir
                FROM benchmark_test_results t
                JOIN benchmark_runs r ON r.run_id=t.run_id
                WHERE t.model_name=? AND t.record_key=?
            """, (model_name, record_key)).fetchall()

        # A repeat of the same model/test key is a new current observation, but
        # an explicit delete means remove every currently archived copy so an
        # older campaign cannot reappear as the "latest" result.
        source_keys = {record_key}
        staged = []
        run_stats = {}
        for item in related:
            raw_file = Path(item["out_dir"]) / "raw.jsonl"
            if not raw_file.is_file():
                continue
            kept = []
            changed = False
            with raw_file.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except (ValueError, TypeError):
                        kept.append(line)
                        continue
                    if isinstance(record, dict) and _record_key(record) in source_keys:
                        changed = True
                        continue
                    kept.append(line if line.endswith("\n") else line + "\n")
            if changed:
                temporary = raw_file.with_name(raw_file.name + ".delete.tmp")
                temporary.write_text("".join(kept), encoding="utf-8")
                staged.append((temporary, raw_file, item["run_id"]))
                stat = temporary.stat()
                run_stats[item["run_id"]] = (stat.st_size, stat.st_mtime_ns)

        # Commit database deletion first. If a crash occurs before replacing a
        # raw file, its old import marker is unchanged and SQLite remains the
        # authoritative deleted state until this operation is retried.
        with self.connect() as db:
            cursor = db.execute("""
                DELETE FROM benchmark_test_results
                WHERE model_name=? AND record_key=?
            """, (model_name, record_key))
            deleted = cursor.rowcount
            if selected["phase"] == "quality" and selected["category"] == "code":
                # The code score comes from the summary, which still counts the deleted test: average of the others.
                db.executemany("""
                    UPDATE benchmark_results SET code_pct=(
                        SELECT AVG(t.score) * 100.0 FROM benchmark_test_results t
                        WHERE t.run_id=benchmark_results.run_id AND t.model_name=benchmark_results.model_name
                          AND t.phase='quality' AND t.category='code')
                    WHERE run_id=? AND model_name=?
                """, [(item["run_id"], model_name) for item in related])
            for item in related:
                self._update_scores(db, item["run_id"])

        # Replace each affected raw file atomically, then synchronize the import
        # markers so a normal refresh cannot resurrect the explicitly deleted row.
        for temporary, raw_file, _run_id in staged:
            temporary.replace(raw_file)
        if run_stats:
            with self.connect() as db:
                for run_id, (size, mtime_ns) in run_stats.items():
                    db.execute("""
                        UPDATE benchmark_raw_imports
                        SET raw_size=?, raw_mtime_ns=?, imported_at=CURRENT_TIMESTAMP
                        WHERE run_id=?
                    """, (size, mtime_ns, run_id))
        return deleted

    def run_details(self, run_id: str):
        """Return campaign metadata for a confirmation dialog, or None."""
        with self.connect() as db:
            row = db.execute(
                "SELECT run_id,run_date,status,models_json,report_path,out_dir,source "
                "FROM benchmark_runs WHERE run_id=?",
                (str(run_id),),
            ).fetchone()
            return dict(row) if row else None

    def delete_run(self, run_id: str) -> int:
        """Delete a campaign and all derived rows; keep a tombstone to prevent re-import."""
        run_id = str(run_id)
        with self.connect() as db:
            row = db.execute(
                "SELECT source FROM benchmark_runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None:
                return 0
            db.execute(
                """
                INSERT INTO benchmark_deleted_runs(run_id, source)
                VALUES (?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    deleted_at=CURRENT_TIMESTAMP, source=excluded.source
                """,
                (run_id, str(row["source"] or "")),
            )
            cursor = db.execute("DELETE FROM benchmark_runs WHERE run_id=?", (run_id,))
            return cursor.rowcount

    def delete_result(self, run_id: str, model_name: str) -> dict:
        """Deletes the result of a single model in a campaign (summary and detailed tests).

        A tombstone prevents it from being imported again. If the campaign no longer contains any
        model, it is deleted in turn, as by delete_run.
        Returns {"results": n, "run_deleted": bool}.
        """
        run_id, model_name = str(run_id), str(model_name)
        with self.connect() as db:
            if not db.execute("SELECT 1 FROM benchmark_results WHERE run_id=? AND model_name=?",
                              (run_id, model_name)).fetchone():
                return {"results": 0, "run_deleted": False}
            db.execute("""
                INSERT INTO benchmark_deleted_results(run_id, model_name) VALUES (?, ?)
                ON CONFLICT(run_id, model_name) DO UPDATE SET deleted_at=CURRENT_TIMESTAMP
            """, (run_id, model_name))
            removed = self._purge_deleted_results(db, run_id)
            remaining = db.execute("SELECT COUNT(*) FROM benchmark_results WHERE run_id=?",
                                   (run_id,)).fetchone()[0]
        run_deleted = False
        if remaining == 0:
            run_deleted = self.delete_run(run_id) == 1
        return {"results": removed, "run_deleted": run_deleted}

    def previous_result(self, model_name: str, run_id: str):
        """Most recent finished result of the same model in another campaign (or None):
        the one that takes the place of a deleted row in the Summary."""
        with self.connect() as db:
            row = db.execute("""
                SELECT run_id, run_date FROM all_results
                WHERE model_name=? AND run_id<>? AND status='completed'
                ORDER BY run_date DESC, result_id DESC LIMIT 1
            """, (str(model_name), str(run_id))).fetchone()
            return dict(row) if row else None

    def delete_incomplete_run(self, out_dir: str) -> int:
        """Remove the database campaign record; foreign keys cascade to all derived rows."""
        with self.connect() as db:
            cursor = db.execute(
                "DELETE FROM benchmark_runs WHERE out_dir=? AND status NOT IN ('completed','complete')",
                (str(out_dir),),
            )
            return cursor.rowcount

    def counts(self):
        with self.connect() as db:
            runs = db.execute("SELECT COUNT(*) FROM benchmark_runs").fetchone()[0]
            models = db.execute("SELECT COUNT(*) FROM latest_results").fetchone()[0]
            tests = db.execute("SELECT COUNT(*) FROM benchmark_test_results").fetchone()[0]
        return {"runs": runs, "models": models, "tests": tests}
