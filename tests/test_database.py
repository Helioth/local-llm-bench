import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from llb_database import SCHEMA_VERSION, BenchDatabase
from llb_scoring import final_score, speed_score


def write_run(root, folder, when, score, quality):
    out = root / folder
    out.mkdir(parents=True)
    (out / "report.md").write_text(f"# Report\n\n_Generated on  {when}_\n", encoding="utf-8")
    (out / "system.txt").write_text("Python 3.12\nRAM 16 GB\n", encoding="utf-8")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "gemma3:4b", "lfm3:1.7b"])
        writer.writerow(["composite", score, score - 10])
        writer.writerow(["quality_pct", quality, quality - 5])
        writer.writerow(["code_pct", quality - 7, quality - 12])
        writer.writerow(["gen_tps", 9.2, 14.8])
    return out


class DatabaseTests(unittest.TestCase):
    def test_tested_models_only_includes_successfully_completed_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            db = BenchDatabase(Path(temp) / "history.sqlite3")
            with db.connect() as sql:
                for run_id, status in (("done", "completed"), ("interrupted", "interrupted")):
                    sql.execute(
                        "INSERT INTO benchmark_runs(run_id,run_date,llb_version,engine_version,status,models_json,out_dir,source,system_json) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (run_id, "2026-12-18T10:00:00", "1.3.8", "1.2.0", status, "[]", "/tmp/" + run_id, "llb", "{}")
                    )
                    sql.execute(
                        "INSERT INTO benchmark_results(run_id,model_name) VALUES(?,?)",
                        (run_id, "qwen4:4b" if run_id == "done" else "unfinished:3b")
                    )
            self.assertEqual(db.tested_models(), {"qwen4:4b"})

    def test_tested_engine_is_the_one_of_the_latest_completed_test(self):
        with tempfile.TemporaryDirectory() as temp:
            db = BenchDatabase(Path(temp) / "history.sqlite3")
            with db.connect() as sql:
                # Recorded out of order: the date of the test counts, and an interrupted test does not count.
                for run_id, date, engine, status, model in (
                        ("new", "2026-12-20", "1.3.0", "completed", "a:1b"), ("old", "2026-12-10", "1.2.0", "completed", "a:1b"),
                        ("cut", "2026-12-21", "1.4.0", "interrupted", "a:1b"), ("ancient", "2026-12-01", "1.2.0", "completed", "b:2b")):
                    sql.execute(
                        "INSERT INTO benchmark_runs(run_id,run_date,llb_version,engine_version,status,models_json,out_dir,source,system_json) "
                        "VALUES(?,?,?,?,?,?,?,?,?)", (run_id, date + "T10:00", "1.18.0", engine, status, "[]", "/tmp/" + run_id, "llb", "{}"))
                    sql.execute("INSERT INTO benchmark_results(run_id,model_name) VALUES(?,?)", (run_id, model))
            self.assertEqual(db.tested_engines(), {"a:1b": "1.3.0", "b:2b": "1.2.0"})

    def test_tested_score_is_the_one_of_the_latest_completed_test(self):
        with tempfile.TemporaryDirectory() as temp:
            db = BenchDatabase(Path(temp) / "history.sqlite3")
            with db.connect() as sql:
                for run_id, date, status, model, composite in (
                        ("new", "2026-12-20", "completed", "a:1b", 0.625), ("old", "2026-12-10", "completed", "a:1b", 0.9),
                        ("cut", "2026-12-21", "interrupted", "a:1b", 0.1), ("only-cut", "2026-12-21", "interrupted", "c:3b", 0.5),
                        ("unknown", "2026-12-01", "completed", "b:2b", None)):
                    sql.execute(
                        "INSERT INTO benchmark_runs(run_id,run_date,llb_version,engine_version,status,models_json,out_dir,source,system_json) "
                        "VALUES(?,?,?,?,?,?,?,?,?)", (run_id, date + "T10:00", "2.1.0", "2.0.0", status, "[]", "/tmp/" + run_id, "llb", "{}"))
                    sql.execute("INSERT INTO benchmark_results(run_id,model_name,composite) VALUES(?,?,?)", (run_id, model, composite))
            self.assertEqual(db.tested_scores(), {"a:1b": 62.5, "b:2b": None})

    def test_history_scores_follow_the_current_formula(self):
        # The summary.csv of an old version (quality mixed with code, composite with memory) is not trusted.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = write_run(root, "run-old", "2026-12-01 12:00", 84.0, 90.0)
            tests = (("knowledge", 1.0, 10.0, {}), ("language/domain", 0.5, 20.0, {}), ("honesty", 0.0, 30.0, {}),
                     ("code", 0.0, 20.0, {}), ("logic", 0.4, 20.0, {}), ("maths", None, 1.0, {"error": "x"}),
                     ("instructions", 1.0, 20.0, {}))
            context = {"key": "ctx|gemma3:4b|5898|0.85", "phase": "ctx", "model": "gemma3:4b", "size": 5898,
                       "depth": 0.85, "score": 0.0, "wall": 500.0}
            (out / "raw.jsonl").write_text("".join(json.dumps(
                {"key": f"q|gemma3:4b|t{index}", "phase": "quality", "model": "gemma3:4b", "id": f"t{index}",
                 "cat": cat, "score": score, "wall": wall, **extra}) + "\n"
                for index, (cat, score, wall, extra) in enumerate(tests)) + json.dumps(context) + "\n", encoding="utf-8")
            path = root / "history.sqlite3"
            BenchDatabase(path).record_folder(out, "1.0.0")
            # Median answer: the error and the long context (500 s) are ignored. The long context counts in the instructions.
            marks = {"code": 83.0, "quality": 50.0, "reasoning": 40.0, "following": 50.0,
                     "speed": speed_score(gen_tps=9.2, answer_s=20.0)}
            expected = {**{f"{key}_pct": value for key, value in marks.items()}, "final_pct": final_score(marks)}
            self.assertAlmostEqual(expected["final_pct"], 0.5 * 83 + 0.1 * (50 + 40 + 50) + 0.2 * marks["speed"])

            def scores(database):
                return {row["model_name"]: row for row in database.results()}

            for key, value in expected.items():
                self.assertAlmostEqual(scores(BenchDatabase(path))["gemma3:4b"][key], value)
            # Without any archived test, the quality and therefore the final score are unknown.
            other = scores(BenchDatabase(path))["lfm3:1.7b"]
            for key in ("quality_pct", "reasoning_pct", "following_pct", "final_pct"):
                self.assertIsNone(other[key])
            # Database written by an earlier version: corrected when it is first opened, stored values included.
            with BenchDatabase(path).connect() as db:
                db.execute("UPDATE benchmark_results SET quality_pct=90, composite=0.84, speed_pct=NULL, "
                           "reasoning_pct=NULL, following_pct=NULL")
            BenchDatabase(path)
            with BenchDatabase(path).connect() as db:
                stored = dict(db.execute("SELECT * FROM benchmark_results WHERE model_name='gemma3:4b'").fetchone())
            stored["final_pct"] = 100 * stored["composite"]
            for key, value in expected.items():
                self.assertAlmostEqual(stored[key], value)

    def test_chart_type_replaces_quality_and_the_score_it_belongs_to(self):
        for category, expected in (("maths", {"quality", "reasoning"}), ("long_context", {"quality", "following"}),
                                   ("knowledge", {"quality"}), ("code", {"quality"}), ("unknown", {"quality"})):
            self.assertEqual(BenchDatabase.typed_scores(category), expected)
            # On the radar, the quality only changes for its own categories.
            own = expected if category == "knowledge" else expected - {"quality"}
            self.assertEqual(BenchDatabase.typed_scores(category, radar=True), own)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = write_run(root, "run-typed", "2026-12-01 12:00", 84.0, 90.0)
            (out / "raw.jsonl").write_text("".join(json.dumps(
                {"key": f"q|gemma3:4b|{cat}", "phase": "quality", "model": "gemma3:4b", "id": cat, "cat": cat,
                 "score": score, "wall": 1.0}) + "\n"
                for cat, score in (("knowledge", 0.9), ("maths", 0.2), ("logic", 0.6), ("extraction", 0.5))),
                encoding="utf-8")
            db = BenchDatabase(root / "history.sqlite3")
            db.record_folder(out, "1.0.0")
            keys = ("quality_pct", "reasoning_pct", "following_pct")
            for category, expected in (("", (90, 40, 50)), ("maths", (20, 20, 50)), ("logic", (60, 60, 50)),
                                       ("extraction", (50, 40, 50))):
                row = next(row for row in db.chart_results(category) if row["model_name"] == "gemma3:4b")
                for key, value in zip(keys, expected):
                    self.assertAlmostEqual(row[key], value, msg=f"{category} {key}")
            row, = db.chart_results("maths", radar=True)
            for key, value in zip(keys, (90, 20, 50)):
                self.assertAlmostEqual(row[key], value, msg=f"radar maths {key}")

    def test_database_without_score_columns_is_upgraded(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "history.sqlite3"
            with BenchDatabase(path).connect() as db:
                for view in ("latest_test_results", "latest_results", "all_results"):
                    db.execute(f"DROP VIEW {view}")
                for column in ("speed_pct", "reasoning_pct", "following_pct"):
                    db.execute(f"ALTER TABLE benchmark_results DROP COLUMN {column}")
            with BenchDatabase(path).connect() as db:
                self.assertLessEqual({"speed_pct", "reasoning_pct", "following_pct"},
                                     {row[1] for row in db.execute("PRAGMA table_info(benchmark_results)")})

    def test_latest_model_result_wins_and_archives_remain(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            one = write_run(root, "run-one", "2026-12-01 12:00", 84.0, 90.0)
            two = write_run(root, "run-two", "2026-12-16 12:00", 91.0, 96.0)
            db.record_folder(one, "1.0.0")
            db.record_folder(two, "1.0.1", model_digests={
                "gemma3:4b": "sha256:gemma-latest",
                "lfm3:1.7b": "sha256:lfm-latest",
            })
            latest = db.results(latest_only=True)
            archive = db.results(latest_only=False)
            self.assertEqual(len(latest), 2)
            self.assertEqual(len(archive), 4)
            gemma = next(x for x in latest if x["model_name"] == "gemma3:4b")
            self.assertEqual(gemma["llb_version"], "1.0.1")
            self.assertEqual(gemma["model_digest"], "sha256:gemma-latest")
            self.assertEqual(gemma["code_pct"], 89.0)
            self.assertEqual(db.counts(), {"runs": 2, "models": 2, "tests": 0})
            # Re-importing the same folder must never duplicate model rows.
            self.assertEqual(db.record_folder(two, "1.0.1"), 0)
            self.assertEqual(len(db.results(latest_only=False)), 4)

    def test_delete_run_cascades_database_rows_but_preserves_archive_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            out = write_run(root, "run-delete", "2026-12-17 12:00", 88.0, 91.0)
            raw = out / "raw.jsonl"
            raw.write_text(json.dumps({
                "key": "q|gemma3:4b|delete-me", "phase": "quality",
                "model": "gemma3:4b", "id": "delete-me", "cat": "logic",
                "score": 1.0, "wall": 1.2, "content": "archived answer"
            }) + "\n", encoding="utf-8")
            db.record_folder(out, "1.3.7")
            self.assertEqual(db.counts(), {"runs": 1, "models": 2, "tests": 1})
            details = db.run_details("run-delete")
            self.assertEqual(details["status"], "completed")
            self.assertEqual(db.delete_run("run-delete"), 1)
            self.assertEqual(db.delete_run("run-delete"), 0)
            self.assertEqual(db.counts(), {"runs": 0, "models": 0, "tests": 0})
            self.assertIsNone(db.run_details("run-delete"))
            self.assertTrue(raw.exists())
            self.assertTrue((out / "report.md").exists())
            self.assertTrue(out.is_dir())
            # The campaign folders are read again at startup; a deleted archive
            # must not silently reappear while its raw directory is still on disk.
            self.assertEqual(db.record_folder(out, "1.3.7"), 0)
            self.assertEqual(db.counts(), {"runs": 0, "models": 0, "tests": 0})
            # Deleting one archive must not block a distinct future campaign.
            future = write_run(root, "run-delete-future", "2026-12-18 12:00", 89.0, 92.0)
            self.assertEqual(db.record_folder(future, "1.3.7"), 2)
            self.assertEqual(db.counts()["runs"], 1)

    def test_delete_result_removes_exactly_one_model_line_and_survives_reimport(self):
        # Regression: “Delete” in the Overview removed the whole campaign of the row (several
        # rows at once) and, if the model had an older result, that one took its place (no row
        # seemed to be deleted).
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            old = write_run(root, "run-old", "2026-12-01 12:00", 80.0, 85.0)
            new = write_run(root, "run-new", "2026-12-17 12:00", 88.0, 91.0)
            (new / "raw.jsonl").write_text("\n".join(json.dumps(record) for record in (
                {"key": "q|gemma|t1", "phase": "quality", "model": "gemma3:4b", "id": "t1", "cat": "logic",
                 "score": 1.0, "wall": 1.0, "content": "a"},
                {"key": "q|lfm|t1", "phase": "quality", "model": "lfm3:1.7b", "id": "t1", "cat": "logic",
                 "score": 0.0, "wall": 1.0, "content": "b"},
            )) + "\n", encoding="utf-8")
            db.record_folder(old, "1.6.0")
            db.record_folder(new, "1.6.0")
            self.assertEqual(db.previous_result("gemma3:4b", "run-new")["run_id"], "run-old")
            self.assertIsNone(db.previous_result("absent:1b", "run-new"))

            outcome = db.delete_result("run-new", "gemma3:4b")
            self.assertEqual(outcome, {"results": 1, "run_deleted": False})
            archive = {(r["run_id"], r["model_name"]) for r in db.results(latest_only=False)}
            self.assertEqual(archive, {("run-old", "gemma3:4b"), ("run-old", "lfm3:1.7b"), ("run-new", "lfm3:1.7b")})
            with db.connect() as sql:
                tests = sql.execute("SELECT model_name FROM benchmark_test_results WHERE run_id='run-new'").fetchall()
                models_json = json.loads(sql.execute(
                    "SELECT models_json FROM benchmark_runs WHERE run_id='run-new'").fetchone()[0])
            self.assertEqual([row[0] for row in tests], ["lfm3:1.7b"])
            self.assertEqual(models_json, ["lfm3:1.7b"])
            # The Overview now shows the older result of gemma3:4b.
            latest = {r["model_name"]: r["run_id"] for r in db.results(latest_only=True)}
            self.assertEqual(latest, {"gemma3:4b": "run-old", "lfm3:1.7b": "run-new"})

            # The folder is read again at startup (or when resuming): the deleted row does not come back.
            (new / "raw.jsonl").write_text((new / "raw.jsonl").read_text(encoding="utf-8") + "\n", encoding="utf-8")
            self.assertEqual(db.record_folder(new, "1.6.0"), 0)
            archive_after = {(r["run_id"], r["model_name"]) for r in db.results(latest_only=False)}
            self.assertEqual(archive_after, archive)
            with db.connect() as sql:
                self.assertEqual(sql.execute("SELECT COUNT(*) FROM benchmark_test_results "
                                             "WHERE run_id='run-new' AND model_name='gemma3:4b'").fetchone()[0], 0)

            self.assertEqual(db.delete_result("run-new", "gemma3:4b"), {"results": 0, "run_deleted": False})
            # Last model of the campaign: the empty campaign is deleted (campaign tombstone).
            self.assertEqual(db.delete_result("run-new", "lfm3:1.7b"), {"results": 1, "run_deleted": True})
            self.assertIsNone(db.run_details("run-new"))
            self.assertEqual(db.record_folder(new, "1.6.0"), 0)
            self.assertIsNone(db.run_details("run-new"))
            self.assertTrue((new / "raw.jsonl").exists())
            self.assertEqual(db.counts()["runs"], 1)

    def test_raw_task_results_are_persisted_idempotently_without_retired_phases(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = write_run(root, "run-detailed", "2026-12-17 08:00", 88.0, 91.0)
            records = [
                {"key": "q|gemma3:4b|code1", "phase": "quality", "model": "gemma3:4b",
                 "name": "code1", "id": "code1", "cat": "code", "score": 1.0,
                 "gen_tps": 11.5, "prompt_tps": 70.0, "wall": 2.4,
                 "detail": "6/6 tests", "content": "def answer(): return 42"},
                {"key": "q|qwen3:4b|code1", "phase": "quality", "model": "qwen3:4b",
                 "name": "code1", "id": "code1", "cat": "code", "score": 0.0,
                 "gen_tps": 22.5, "prompt_tps": 92.0, "wall": 1.8,
                 "detail": "0/6 tests", "content": "def answer(): pass"},
                {"key": "speed|gemma3:4b|p1|code|1", "phase": "speed", "model": "gemma3:4b",
                 "name": "code", "id": "code", "cat": "", "score": None,
                 "gen_tps": 18.5, "prompt_tps": 105.0, "ttft": 0.32, "wall": 2.1,
                 "content": "speed phase"},
                {"key": "ctx|gemma3:4b|256000|0.85", "phase": "ctx", "model": "gemma3:4b",
                 "name": "ctx256000", "size": 256000, "depth": 0.85, "score": 1.0,
                 "gen_tps": 8.0, "prompt_tps": 105.0, "wall": 11.0,
                 "found": True, "content": "3700-SIGMA"},
                # Retired phases (duels, robustness) are not imported.
                {"key": "j|judge|gemma3:4b|qwen3:4b|jug1|0", "phase": "judge",
                 "model": "judge:3b", "judge": "judge:3b", "pair": ["gemma3:4b", "qwen3:4b"],
                 "id": "jug1", "winner": "qwen3:4b", "valid": True, "raw": "winner B"},
                {"key": "r|gemma3:4b|math1|0", "phase": "robust", "model": "gemma3:4b",
                 "id": "math1", "cat": "maths", "sample": 0, "score": 1.0, "wall": 1.0},
            ]
            with (out / "raw.jsonl").open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            db = BenchDatabase(root / "history.sqlite3")
            self.assertEqual(db.record_folder(out, "1.1.0"), 2)
            details = db.test_results()
            self.assertEqual(len(details), 4)
            self.assertEqual({row["phase"] for row in details}, {"quality", "speed", "ctx"})
            self.assertNotIn("judge:3b", db.test_result_models())
            code = db.test_results(category="code")
            self.assertEqual(len(code), 2)
            page = db.test_results(category="code", limit=1, offset=1)
            self.assertEqual(len(page), 1)
            self.assertEqual(page[0]["model_name"], "qwen3:4b")
            self.assertEqual(db.count_test_results(category="code"), 2)
            self.assertEqual(db.count_test_results(category="code", model_names=["gemma3:4b"]), 1)
            # Chart: finished campaigns only; raw measurements of the speed phase, or of the chosen category.
            overall = next(row for row in db.chart_results() if row["model_name"] == "gemma3:4b")
            self.assertEqual((overall["code_pct"], overall["mean_gen_tps"], overall["mean_ttft_s"]), (84.0, 18.5, 0.32))
            row, = db.chart_results(category="code")
            self.assertEqual((row["model_name"], row["quality_pct"], row["code_pct"]), ("gemma3:4b", 100.0, 84.0))
            self.assertEqual((row["mean_gen_tps"], row["mean_prompt_tps"], row["mean_ttft_s"], row["mean_wall_s"]),
                             (11.5, 70.0, None, 2.4))
            self.assertAlmostEqual(row["speed_pct"], speed_score(11.5, 70.0, None, 2.4))
            self.assertEqual(row["final_pct"], overall["final_pct"])
            context_row, = db.chart_results(category="long_context")
            self.assertAlmostEqual(context_row["speed_pct"], speed_score(8.0, 105.0, None, 11.0))
            self.assertEqual((context_row["following_pct"], context_row["reasoning_pct"]), (100.0, None))
            context = db.test_results(category="long_context")
            self.assertEqual(len(context), 1)
            self.assertEqual(context[0]["speed_tps"], 105.0)
            self.assertIn("def answer", next(row for row in code if row["model_name"] == "gemma3:4b")["response_text"])
            self.assertEqual(db.counts()["tests"], 4)
            self.assertEqual(db.record_folder(out, "1.1.0"), 0)
            self.assertEqual(len(db.test_results()), 4)

    def test_schema_3_erases_retired_phases_from_an_older_history_once(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "history.sqlite3"
            db = BenchDatabase(path)
            with db.connect() as sql:
                sql.execute("INSERT INTO benchmark_runs(run_id,run_date,llb_version,status,out_dir) "
                            "VALUES ('old','2026-12-19T08:39','1.8.0','completed','/nonexistent')")
                for key, phase, category in (("q|a|code1", "quality", "code"), ("speed|a|1", "speed", ""),
                                             ("ctx|a|1", "ctx", "long_context"),
                                             ("j|1", "judge", ""),
                                             ("j|1|score|a", "judge_score", "writing"),
                                             ("r|a|math1|0", "robust", "maths")):
                    sql.execute("INSERT INTO benchmark_test_results(run_id,record_key,phase,model_name,"
                                "category,payload_json) VALUES ('old',?,?,'a',?,'{}')", (key, phase, category))
                sql.execute("PRAGMA user_version=2")
            BenchDatabase(path)                      # opened by a later version: migration
            with sqlite3.connect(path) as sql:
                rows = sorted(sql.execute("SELECT phase, category FROM benchmark_test_results"))
                version = sql.execute("PRAGMA user_version").fetchone()[0]
            self.assertEqual(rows, [("ctx", "long_context"), ("quality", "code"), ("speed", "")])
            self.assertEqual(version, SCHEMA_VERSION)
            # Once at schema 3 or later, the purge does not run again.
            with sqlite3.connect(path) as sql:
                sql.execute("INSERT INTO benchmark_test_results(run_id,record_key,phase,model_name,"
                            "category,payload_json) VALUES ('old','x','judge','a','','{}')")
            BenchDatabase(path)
            with sqlite3.connect(path) as sql:
                self.assertEqual(sql.execute("SELECT COUNT(*) FROM benchmark_test_results").fetchone()[0], 4)

    def test_interrupted_campaign_can_be_resumed_and_promoted_without_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "run-resume"
            out.mkdir()
            state = {"schema": 1, "models": ["gemma3:4b", "lfm3:1.7b"],
                     "status": "interrupted", "attempts": 1}
            (out / "run_state.json").write_text(json.dumps(state), encoding="utf-8")
            records = [
                {"key": "q|gemma3:4b|code1", "phase": "quality", "model": "gemma3:4b",
                 "id": "code1", "cat": "code", "score": 1.0, "gen_tps": 10.0, "content": "ok"},
                {"key": "q|lfm3:1.7b|code1", "phase": "quality", "model": "lfm3:1.7b",
                 "id": "code1", "cat": "code", "score": 0.5, "gen_tps": 15.0, "content": "partial"}
            ]
            (out / "raw.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
            )
            db = BenchDatabase(root / "history.sqlite3")
            self.assertEqual(db.record_folder(out, "1.2.0", status="interrupted"), 0)
            self.assertEqual(len(db.test_results()), 2)
            self.assertEqual(db.results(), [])
            state["status"] = "completed"
            state["attempts"] = 2
            (out / "run_state.json").write_text(json.dumps(state), encoding="utf-8")
            with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["metric", "gemma3:4b", "lfm3:1.7b"])
                writer.writerow(["composite", 85, 80])
                writer.writerow(["quality_pct", 90, 85])
                writer.writerow(["gen_tps", 10, 15])
            (out / "report.md").write_text(
                "# Resumed\n\n_Generated on 2026-12-17 10:00_\n", encoding="utf-8"
            )
            self.assertEqual(db.record_folder(out, "1.2.0", status="completed"), 2)
            self.assertEqual(len(db.test_results()), 2)
            self.assertEqual(len(db.results()), 2)
            self.assertEqual(len(db.results(latest_only=False)), 2)
            with db.connect() as connection:
                run = connection.execute("SELECT status FROM benchmark_runs WHERE run_id='run-resume'").fetchone()
            self.assertEqual(run["status"], "completed")
            self.assertEqual(db.record_folder(out, "1.2.0", status="completed"), 0)
            self.assertEqual(len(db.test_results()), 2)

    def test_engine_and_app_versions_are_separate_and_latest_test_is_replaced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            first = write_run(root, "run-old-tool", "2026-12-16 08:00", 80.0, 85.0)
            first_records = [{
                "key": "quality|gemma3:4b|math1", "phase": "quality",
                "model": "gemma3:4b", "id": "math1", "cat": "maths",
                "score": 0.5, "content": "42"
            }]
            (first / "raw.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in first_records), encoding="utf-8"
            )
            db.record_folder(first, "1.2.1", engine_version="1.0.0")

            # A pure application update does not alter the engine version.
            second = write_run(root, "run-new-tool", "2026-12-17 08:00", 90.0, 95.0)
            second_records = [dict(first_records[0], score=1.0, content="42 — checked")]
            (second / "raw.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in second_records), encoding="utf-8"
            )
            db.record_folder(second, "1.3.0", engine_version="1.0.0")

            latest = db.test_results()
            self.assertEqual(len(latest), 1)
            self.assertEqual(latest[0]["score"], 1.0)
            self.assertEqual(latest[0]["response_text"], "42 — checked")
            summary = next(row for row in db.results() if row["model_name"] == "gemma3:4b")
            self.assertEqual(summary["llb_version"], "1.3.0")
            self.assertEqual(summary["engine_version"], "1.0.0")
            # Archives remain available; only the current detail view is de-duplicated.
            self.assertEqual(len(db.test_results()), 1)
            with db.connect() as connection:
                archived = connection.execute(
                    "SELECT COUNT(*) FROM benchmark_test_results WHERE model_name='gemma3:4b' AND test_id='math1'"
                ).fetchone()[0]
            self.assertEqual(archived, 2)

            # A newer incomplete attempt must not replace the last completed result.
            interrupted = root / "run-interrupted-latest"
            interrupted.mkdir()
            (interrupted / "run_state.json").write_text(json.dumps({
                "models": ["gemma3:4b"], "status": "interrupted", "engine_version": "1.1.0"
            }), encoding="utf-8")
            (interrupted / "raw.jsonl").write_text(
                json.dumps(dict(first_records[0], score=0.0, content="partial")) + "\n",
                encoding="utf-8"
            )
            db.record_folder(interrupted, "1.3.0", status="interrupted", engine_version="1.1.0")
            latest = db.test_results()
            self.assertEqual(len(latest), 1)
            self.assertEqual(latest[0]["score"], 1.0)
            self.assertEqual(latest[0]["engine_version"], "1.0.0")

    def test_delete_test_result_removes_all_archived_copies_and_allows_future_rerun(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            records = [
                {"key": "q|gemma3:4b|math1", "phase": "quality", "model": "gemma3:4b",
                 "id": "math1", "cat": "maths", "score": 1.0, "content": "240"},
                {"key": "q|gemma3:4b|math2", "phase": "quality", "model": "gemma3:4b",
                 "id": "math2", "cat": "maths", "score": 0.5, "content": "250"}
            ]
            runs = []
            for name, date, score in (
                ("run-delete-old", "2026-12-16 08:00", 0.5),
                ("run-delete-new", "2026-12-17 08:00", 1.0),
            ):
                out = write_run(root, name, date, 88.0, 91.0)
                run_records = [dict(row, score=score) for row in records]
                (out / "raw.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in run_records), encoding="utf-8"
                )
                db.record_folder(out, "1.3.0", engine_version="1.0.0")
                runs.append(out)

            before = db.test_results(category="maths")
            self.assertEqual(len(before), 2)  # one visible row per stable model/test key
            selected = next(row for row in before if row["test_id"] == "math1")
            deleted = db.delete_test_result(selected["test_result_id"])
            self.assertEqual(deleted, 2)
            remaining = db.test_results(category="maths")
            self.assertEqual([row["test_id"] for row in remaining], ["math2"])

            for out in runs:
                raw = [json.loads(line) for line in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["id"] for row in raw], ["math2"])
                self.assertEqual(db.record_folder(out, "1.3.0", engine_version="1.0.0"), 0)
            self.assertEqual([row["test_id"] for row in db.test_results(category="maths")], ["math2"])

            # A future completed campaign may create a new row with the same key.
            future = write_run(root, "run-delete-recreated", "2026-12-18 08:00", 89.0, 93.0)
            future_record = dict(records[0], score=1.0, content="270")
            (future / "raw.jsonl").write_text(json.dumps(future_record) + "\n", encoding="utf-8")
            db.record_folder(future, "1.3.0", engine_version="1.0.0")
            latest_math1 = [row for row in db.test_results(category="maths") if row["test_id"] == "math1"]
            self.assertEqual(len(latest_math1), 1)
            self.assertEqual(latest_math1[0]["response_text"], "270")

    def test_incomplete_campaign_database_delete_cascades(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "run-incomplete-delete"
            out.mkdir()
            (out / "run_state.json").write_text(
                json.dumps({"models": ["gemma3:4b", "lfm3:1.7b"], "status": "interrupted"}),
                encoding="utf-8"
            )
            (out / "raw.jsonl").write_text(json.dumps({
                "key": "q|gemma3:4b|math1", "phase": "quality", "model": "gemma3:4b",
                "id": "math1", "cat": "maths", "score": 1.0, "content": "240"
            }) + "\n", encoding="utf-8")
            db = BenchDatabase(root / "history.sqlite3")
            db.record_folder(out, "1.3.0", status="interrupted")
            self.assertEqual(db.counts()["runs"], 1)
            self.assertEqual(len(db.test_results()), 1)
            self.assertEqual(db.delete_incomplete_run(str(out)), 1)
            self.assertEqual(db.counts()["runs"], 0)
            self.assertEqual(db.counts()["tests"], 0)
            self.assertEqual(len(db.test_results()), 0)

    def test_missing_report_is_still_importable_from_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "run-partial"
            out.mkdir()
            with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["metric", "a:1b", "b:1b"])
                writer.writerow(["composite", 55, 66])
            db = BenchDatabase(root / "history.sqlite3")
            self.assertEqual(db.record_folder(out, "1.0.0", status="interrupted"), 2)
            self.assertEqual(len(db.results()), 0)  # incomplete runs are not shown in the summary
            self.assertEqual(len(db.results(latest_only=False)), 2)  # but remain archived


    def test_code_score_is_backfilled_from_historical_individual_code_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = write_run(root, "run-code-backfill", "2026-12-17 10:00", 84.0, 90.0)
            with (out / "summary.csv").open(encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            rows = [row for row in rows if not row or row[0] != "code_pct"]
            with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(rows)
            records = [
                {"key": "q|gemma3:4b|code-a", "phase": "quality", "model": "gemma3:4b",
                 "id": "code-a", "cat": "code", "score": 1.0, "content": "pass"},
                {"key": "q|gemma3:4b|code-b", "phase": "quality", "model": "gemma3:4b",
                 "id": "code-b", "cat": "code", "score": 0.5, "content": "partial"},
            ]
            (out / "raw.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
            db = BenchDatabase(root / "history.sqlite3")
            db.record_folder(out, "1.3.8", engine_version="1.2.0")
            result = next(row for row in db.results() if row["model_name"] == "gemma3:4b")
            self.assertAlmostEqual(result["code_pct"], 75.0)

    def test_chart_category_filter_does_not_leak_speed_only_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = write_run(root, "run-chart-filter", "2026-12-17 10:00", 84.0, 90.0)
            records = [
                {"key": "gemma-code", "phase": "quality", "model": "gemma3:4b",
                 "id": "code1", "cat": "code", "score": 1.0, "content": "code"},
                {"key": "lfm-maths", "phase": "quality", "model": "lfm3:1.7b",
                 "id": "math1", "cat": "maths", "score": 1.0, "content": "maths"},
                {"key": "gemma-speed", "phase": "speed", "model": "gemma3:4b",
                 "id": "speed1", "gen_tps": 20.0, "prompt_tps": 100.0},
                {"key": "lfm-speed", "phase": "speed", "model": "lfm3:1.7b",
                 "id": "speed1", "gen_tps": 25.0, "prompt_tps": 110.0},
            ]
            with (out / "raw.jsonl").open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            db = BenchDatabase(root / "history.sqlite3")
            db.record_folder(out, "1.2.0")
            code_models = {row["model_name"] for row in db.chart_results(category="code")}
            maths_models = {row["model_name"] for row in db.chart_results(category="maths")}
            self.assertEqual(code_models, {"gemma3:4b"})
            self.assertEqual(maths_models, {"lfm3:1.7b"})


class DatabaseAuditFixesTests(unittest.TestCase):
    def _detailed_run(self, root):
        out = root / "run"
        out.mkdir()
        (out / "summary.csv").write_text(
            "metric,gemma3:4b\ncomposite,0.9\nquality_pct,80\n", encoding="utf-8")
        records = [
            {"key": f"q|gemma3:4b|code{i}", "phase": "quality", "model": "gemma3:4b",
             "name": f"code{i}", "id": f"code{i}", "cat": "code", "score": score,
             "gen_tps": tps, "wall": 1.0, "content": "x"}
            for i, (score, tps) in enumerate(((1.0, 9.5), (0.5, 12.0), (0.0, 100.0), (None, None)))
        ]
        with (out / "raw.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        return out

    def test_missing_code_score_is_backfilled_from_archived_code_tests(self):
        # Regression: a campaign of an old engine (summary without code_pct) showed “—” as its
        # Code score although its 13 tests were archived.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            db.record_folder(self._detailed_run(root), "1.3.7")
            with db.connect() as sql:
                sql.execute("UPDATE benchmark_results SET code_pct=NULL")
            reopened = BenchDatabase(root / "history.sqlite3")
            with reopened.connect() as sql:
                value = sql.execute("SELECT code_pct FROM benchmark_results").fetchone()[0]
            self.assertAlmostEqual(value, 50.0)

    def test_detail_results_are_ordered_globally_by_numeric_value(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            db = BenchDatabase(root / "history.sqlite3")
            db.record_folder(self._detailed_run(root), "1.5.1")
            scores = [r["score"] for r in db.test_results(phase="quality", order_column=5, descending=True)]
            self.assertEqual(scores, [1.0, 0.5, 0.0, None])
            speeds = [r["gen_tps"] for r in db.test_results(phase="quality", order_column=6)]
            self.assertEqual(speeds, [9.5, 12.0, 100.0, None])
            first_page = db.test_results(phase="quality", order_column=5, limit=1, offset=0)
            self.assertEqual(first_page[0]["score"], 0.0)
            self.assertEqual(len(db.test_results(phase="quality", order_column="5; DROP TABLE x")), 4)


if __name__ == "__main__":
    unittest.main()
