"""New analysis of a finished campaign with the current engine, without running the models again."""
import contextlib
import hashlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import bench_localllm as engine
import llb_reanalyse
from llb_database import BenchDatabase

MODELS = ["coder:3b", "fast:0.5b"]
OLD_SUMMARY = (
    "metric,coder:3b,fast:0.5b\n"
    "quality_pct,75.0,25.0\ncode_pct,100.0,0.0\n"
    "gen_tps,,\nprompt_tps,,\nttft_s,,\ncold_load_s,,\nmodel_mem_mb,0,0\nrss_mb,0,0\n"
    "composite,0.6,0.9\n"
)
OLD_REPORT = ("# Benchmark coder:3b vs fast:0.5b\n\n_Generated on 2026-12-19 08:15_\n\n"
              "**Test engine version: 2.0.0** · **Tool version: 1.8.0**\n\nOLD REPORT\n")


def make_campaign(root, engine_version=None, status="completed"):
    folder = Path(root) / "20261219_081500"
    folder.mkdir()
    state = {"schema": 2, "models": MODELS, "status": status,
             "engine_version": engine_version or engine.ENGINE_VERSION, "app_version": "1.8.0",
             "phases": ["ctx", "judge", "quality", "robust", "speed"],
             "configuration": {"ctx": 8192, "max_tokens": 2048, "thinking_budget": 4096,
                               "robust_samples": 3, "robust_temp": 0.7, "judge_model": "",
                               "think": "default", "quick": False},
             "thinking_models": []}
    (folder / "run_state.json").write_text(json.dumps(state), encoding="utf-8")
    lines = []
    for model, code, other, wall in (("coder:3b", 1.0, 0.5, 2.0), ("fast:0.5b", 0.0, 0.5, 0.5)):
        for index, (cat, score) in enumerate((("code", code), ("code", code), ("knowledge", other),
                                              ("logic", 1.0 - code), ("instructions", 0.8))):
            lines.append(json.dumps({"key": f"q|{model}|t{index}", "phase": "quality", "model": model,
                                     "id": f"t{index}", "cat": cat, "score": score, "wall": wall,
                                     "eval_count": 10}))
    (folder / "raw.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "summary.csv").write_text(OLD_SUMMARY, encoding="utf-8")
    (folder / "report.md").write_text(OLD_REPORT, encoding="utf-8")
    (folder / "side_by_side.md").write_text("OLD\n", encoding="utf-8")
    (folder / "description.md").write_text("### 4. Robustness\n", encoding="utf-8")
    (folder / "system.txt").write_text("System: test", encoding="utf-8")
    return folder


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


class ReanalyseCampaignTests(unittest.TestCase):
    def test_rewrites_analysis_files_and_keeps_measurements_and_date(self):
        with tempfile.TemporaryDirectory() as root:
            folder = make_campaign(root)
            raw_before = digest(folder / "raw.jsonl")
            result = quiet(engine.reanalyse_campaign, folder,
                           engine.parse_weights(engine.DEFAULT_WEIGHTS), app_version="9.9.9")
            report = (folder / "report.md").read_text(encoding="utf-8")
            summary = (folder / "summary.csv").read_text(encoding="utf-8").splitlines()
            backup = Path(result["backup"])
            state = json.loads((folder / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(digest(folder / "raw.jsonl"), raw_before)
            # Date and tool version of the measurements kept; new analysis announced.
            self.assertIn("_Generated on 2026-12-19 08:15 · analysed again on ", report)
            self.assertIn("with LLB 9.9.9 (final score 50/10/10/10/20 code/quality/reasoning/instructions/speed)", report)
            self.assertIn("**Tool version: 1.8.0**", report)
            self.assertIn("## 5. DECISION", report)
            # coder: 0.5 × 100 + 0.1 × (50 + 0 + 80) + 0.2 × 100; fast: 0.1 × (50 + 100 + 80) + 0.2 × 100.
            self.assertIn("composite,0.83,0.43", summary)
            self.assertIn("reasoning_pct,0.0,100.0", summary)
            self.assertIn("following_pct,80.0,80.0", summary)
            self.assertIn("quality_pct,50.0,50.0", summary)
            self.assertNotIn("Robustness", (folder / "description.md").read_text(encoding="utf-8"))
            # Old files saved unchanged.
            self.assertTrue(backup.name.startswith("before-reanalysis-"))
            self.assertEqual((backup / "summary.csv").read_text(encoding="utf-8"), OLD_SUMMARY)
            self.assertEqual((backup / "report.md").read_text(encoding="utf-8"), OLD_REPORT)
            self.assertEqual(sorted(p.name for p in backup.iterdir()),
                             ["description.md", "report.md", "side_by_side.md", "summary.csv"])
            self.assertFalse(any(p.name.startswith(".reanalyse-") for p in folder.iterdir()))
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["engine_version"], engine.ENGINE_VERSION)
            self.assertEqual(state["reanalyses"][0]["weights"], [0.5, 0.1, 0.1, 0.1, 0.2])
            self.assertEqual(state["reanalyses"][0]["backup"], backup.name)

    def test_refuses_other_engine_or_unfinished_campaign_without_touching_files(self):
        for overrides, message in (({"engine_version": "1.2.0"}, "engine 1.2.0"),
                                   ({"status": "interrupted"}, "unfinished")):
            with self.subTest(**overrides), tempfile.TemporaryDirectory() as root:
                folder = make_campaign(root, **overrides)
                before = {p.name: digest(p) for p in folder.iterdir()}
                with self.assertRaisesRegex(ValueError, message):
                    quiet(engine.reanalyse_campaign, folder, engine.parse_weights(engine.DEFAULT_WEIGHTS))
                self.assertEqual({p.name: digest(p) for p in folder.iterdir()}, before)


class HistoryRefreshTests(unittest.TestCase):
    def test_script_updates_only_the_metrics_of_archived_campaigns(self):
        with tempfile.TemporaryDirectory() as root:
            folder = make_campaign(root)
            database_path = Path(root) / "history.sqlite3"
            database = BenchDatabase(database_path)
            database.record_folder(folder, "1.8.0", model_digests={"coder:3b": "sha-a", "fast:0.5b": "sha-b"},
                                   engine_version=engine.ENGINE_VERSION)
            runs_query = "SELECT run_id, run_date, llb_version, engine_version, status FROM benchmark_runs"
            with sqlite3.connect(database_path) as db:
                runs_before = db.execute(runs_query).fetchall()
                details_before = db.execute("SELECT COUNT(*) FROM benchmark_test_results").fetchone()
            self.assertEqual(database.completed_campaigns(),
                             [(folder.name, str(folder), engine.ENGINE_VERSION)])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = llb_reanalyse.main(["--database", str(database_path)])
            self.assertEqual(status, 0)
            self.assertIn("models updated in the history: 2", output.getvalue())
            self.assertIn("1. coder:3b", output.getvalue())
            with sqlite3.connect(database_path) as db:
                rows = {name: (round(composite, 6), *values) for name, composite, *values
                        in db.execute("SELECT model_name, composite, quality_pct, reasoning_pct, following_pct, "
                                      "model_digest FROM benchmark_results")}
                self.assertEqual(db.execute(runs_query).fetchall(), runs_before)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM benchmark_test_results").fetchone(),
                                 details_before)
            self.assertEqual(rows["coder:3b"], (0.83, 50.0, 0.0, 80.0, "sha-a"))
            self.assertEqual(rows["fast:0.5b"], (0.43, 50.0, 100.0, 80.0, "sha-b"))

    def test_dry_run_changes_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            folder = make_campaign(root)
            database_path = Path(root) / "history.sqlite3"
            BenchDatabase(database_path).record_folder(folder, "1.8.0", engine_version=engine.ENGINE_VERSION)
            before = {p.name: digest(p) for p in folder.iterdir()}
            with contextlib.redirect_stdout(io.StringIO()):
                status = llb_reanalyse.main(["--database", str(database_path), "--dry-run"])
            self.assertEqual(status, 0)
            self.assertEqual({p.name: digest(p) for p in folder.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
