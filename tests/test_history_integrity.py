"""Consistency between raw.jsonl and the SQLite history, even after a resume, a failure or simultaneous deletions."""
import contextlib
import io
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import bench_localllm as engine
import llb_reanalyse
from llb_database import BenchDatabase

MODEL = "a:1b"


def record(test, score, cat="code", **extra):
    return {"key": f"q|{MODEL}|{test}", "phase": "quality", "model": MODEL, "id": test, "cat": cat, "score": score,
            "detail": f"mark {score}", "content": "answer", "wall": 10.0, **extra}


class HistoryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "history.sqlite3"

    def campaign(self, name, records, code_pct):
        folder = self.root / name
        folder.mkdir()
        (folder / "raw.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
                                          encoding="utf-8")
        (folder / "summary.csv").write_text(f"metric,{MODEL}\ncomposite,0.5\ncode_pct,{code_pct}\ngen_tps,10\n",
                                            encoding="utf-8")
        (folder / "run_state.json").write_text(json.dumps({
            "models": [MODEL], "status": "completed", "engine_version": engine.ENGINE_VERSION, "phases": ["quality"]}),
            encoding="utf-8")
        return folder

    def marks(self, database=None):
        return {row["test_id"]: row["score"] for row in (database or BenchDatabase(self.path)).test_results()}

    def raw_keys(self, folder):
        return [json.loads(line)["id"] for line in (folder / "raw.jsonl").read_text(encoding="utf-8").splitlines()]


class RegradedAnswerTests(HistoryCase):
    """An answer marked again on a resume is added to raw.jsonl under the same key: the last one counts."""

    RECORDS = [record("code1", 0.75), record("code2", 0.0),
               record("code1", 1.0, corrections=[{"score": 0.75, "reason": "reprise"}])]

    def test_the_history_shows_the_same_mark_as_the_report(self):
        folder = self.campaign("20261221_121603_a", self.RECORDS, 50.0)
        database = BenchDatabase(self.path)
        database.record_folder(folder, "1.27.0")
        self.assertEqual(self.marks(database), {"code1": 1.0, "code2": 0.0})
        self.assertEqual(engine.Store(str(folder / "raw.jsonl")).get(f"q|{MODEL}|code1")["score"], 1.0)
        rows = database.test_results()
        self.assertEqual(len(rows), 2)
        self.assertEqual(next(row for row in rows if row["test_id"] == "code1")["detail"], "mark 1.0")
        ids = {row["test_id"]: row["test_result_id"] for row in rows}
        # Reading the same folder again changes nothing, identifiers included.
        (folder / "raw.jsonl").touch()
        database.record_folder(folder, "1.27.0")
        self.assertEqual({row["test_id"]: row["test_result_id"] for row in database.test_results()}, ids)

    def test_an_older_history_is_repaired_once_without_bringing_deleted_tests_back(self):
        folder = self.campaign("20261221_121603_a", self.RECORDS + [record("code3", 1.0)], 66.0)
        database = BenchDatabase(self.path)
        database.record_folder(folder, "1.26.0")
        old = record("code1", 0.75)
        with database.connect() as db:  # history as an old version stored it, with code3 deleted since
            db.execute("UPDATE benchmark_test_results SET score=0.75, detail=?, payload_json=? WHERE test_id='code1'",
                       (old["detail"], json.dumps(old)))
            db.execute("DELETE FROM benchmark_test_results WHERE test_id='code3'")
            db.execute("PRAGMA user_version=3")
        self.assertEqual(self.marks(), {"code1": 1.0, "code2": 0.0})
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE benchmark_test_results SET score=0.1 WHERE test_id='code2'")
        self.assertEqual(self.marks()["code2"], 0.1, "the repair is made again at each opening")

    def test_a_missing_folder_does_not_block_the_repair_of_the_others(self):
        folder = self.campaign("run", self.RECORDS, 50.0)
        gone = self.campaign("gone", [record("code1", 0.5)], 50.0)
        database = BenchDatabase(self.path)
        for item in (folder, gone):
            database.record_folder(item, "1.26.0")
        (gone / "raw.jsonl").unlink()
        with database.connect() as db:
            db.execute("UPDATE benchmark_test_results SET score=0.75, payload_json='{}' WHERE test_id='code1' AND run_id='run'")
            db.execute("PRAGMA user_version=3")
        BenchDatabase(self.path)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(dict(db.execute("SELECT run_id, score FROM benchmark_test_results WHERE test_id='code1'")),
                             {"run": 1.0, "gone": 0.5})


class DeletionTests(HistoryCase):
    def test_deleting_a_code_test_changes_the_code_score(self):
        folder = self.campaign("run", [record("code1", 1.0), record("code2", 0.0),
                                       record("log1", 0.5, cat="logic")], 50.0)
        database = BenchDatabase(self.path)
        database.record_folder(folder, "1.27.0")
        self.assertEqual(database.results()[0]["code_pct"], 50.0)

        def delete(test):
            database.delete_test_result(next(row["test_result_id"] for row in database.test_results()
                                             if row["test_id"] == test))
        delete("log1")
        self.assertEqual(database.results()[0]["code_pct"], 50.0)
        self.assertIsNone(database.results()[0]["reasoning_pct"])
        delete("code2")
        self.assertEqual(database.results()[0]["code_pct"], 100.0)
        self.assertEqual(BenchDatabase(self.path).results()[0]["code_pct"], 100.0, "the old score comes back at startup")
        delete("code1")
        self.assertIsNone(database.results()[0]["code_pct"])
        self.assertEqual(self.raw_keys(folder), [])

    def test_simultaneous_deletions_all_reach_the_raw_file(self):
        tests = [f"code{index}" for index in range(12)]
        folder = self.campaign("run", [record(test, 1.0) for test in tests] + [record("kept", 1.0)], 100.0)
        database = BenchDatabase(self.path)
        database.record_folder(folder, "1.27.0")
        chosen = [row["test_result_id"] for row in database.test_results() if row["test_id"] != "kept"]
        barrier, errors = threading.Barrier(len(chosen)), []

        def delete(result_id):
            barrier.wait()
            try:
                database.delete_test_result(result_id)
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=delete, args=(result_id,)) for result_id in chosen]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.raw_keys(folder), ["kept"], "a deleted test came back in raw.jsonl")
        self.assertEqual(self.marks(database), {"kept": 1.0})
        self.assertEqual([path.name for path in folder.glob("*.tmp")], [])


class DamagedFileTests(HistoryCase):
    def test_unexpected_json_in_a_folder_is_ignored(self):
        folder = self.campaign("run", [record("code1", 1.0)], 100.0)
        (folder / "run_state.json").write_text("[]", encoding="utf-8")
        with (folder / "raw.jsonl").open("a", encoding="utf-8") as handle:
            handle.write('[1, 2]\n"text"\n{cut\n')
        database = BenchDatabase(self.path)
        self.assertEqual(database.record_folder(folder, "1.27.0"), 1)
        self.assertEqual(self.marks(database), {"code1": 1.0})
        database.delete_test_result(database.test_results()[0]["test_result_id"])
        self.assertEqual((folder / "raw.jsonl").read_text(encoding="utf-8"), '[1, 2]\n"text"\n{cut\n')
        # Without a readable summary or state, the names come from the measurements.
        bare = self.root / "bare"
        bare.mkdir()
        (bare / "raw.jsonl").write_text('[1]\n' + json.dumps(record("code1", 1.0)) + "\n", encoding="utf-8")
        self.assertEqual(database.record_folder(bare, "1.27.0", status="interrupted"), 0)

    def test_the_history_stays_readable_while_another_program_opens_it(self):
        database = BenchDatabase(self.path)
        stop, errors, reads = threading.Event(), [], []

        def read():
            while not stop.is_set():
                try:
                    database.results()
                    database.test_categories()
                    reads.append(1)
                except sqlite3.Error as exc:
                    errors.append(str(exc))

        readers = [threading.Thread(target=read) for _ in range(3)]
        for reader in readers:
            reader.start()
        try:
            for _ in range(60):
                BenchDatabase(self.path)
        finally:
            stop.set()
            for reader in readers:
                reader.join()
        self.assertGreater(len(reads), 10)
        self.assertEqual(sorted(set(errors)), [])


class ReanalysisRecoveryTests(HistoryCase):
    def regrade(self, *folders):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = llb_reanalyse.main(["--database", str(self.path), "--regrade", "math3", *map(str, folders)])
        return code, output.getvalue()

    def math(self, name):
        folder = self.campaign(name, [record("math3", 0.0, cat="maths", content="Answer: 13'113", eval_count=5)], 0)
        BenchDatabase(self.path).record_folder(folder, "1.26.0", engine_version=engine.ENGINE_VERSION)
        return folder

    def test_a_correction_cut_before_the_history_update_is_finished_by_the_next_one(self):
        folder = self.math("run")
        with mock.patch.object(BenchDatabase, "update_test_results", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.regrade(folder)
        self.assertEqual(self.marks(), {"math3": 0.0})
        self.assertEqual(self.regrade(folder)[0], 0)
        self.assertEqual(self.marks(), {"math3": 1.0})

    def test_an_unreadable_campaign_does_not_stop_the_others(self):
        first, second = self.math("a-run"), self.math("b-run")
        real = engine.reanalyse_campaign

        def fragile(folder, *args, **kwargs):
            if Path(folder) == first:
                raise PermissionError(13, "Permission denied", str(folder))
            return real(folder, *args, **kwargs)

        with mock.patch.object(engine, "reanalyse_campaign", fragile):
            code, output = self.regrade(first, second)
        self.assertEqual(code, 1)
        self.assertIn("Permission denied", output)
        self.assertEqual(json.loads((second / "raw.jsonl").read_text(encoding="utf-8"))["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
