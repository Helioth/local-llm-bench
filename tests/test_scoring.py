"""Absolute scores and final score: 50% code, 10% quality, 10% reasoning, 10% instructions, 20% speed."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_localllm as engine
import llb_scoring as scoring


class SpeedScoreTests(unittest.TestCase):
    def test_each_reference_is_worth_100_and_caps_the_score(self):
        self.assertAlmostEqual(scoring.speed_score(50, 100, 0.5, 5), 100.0)
        self.assertAlmostEqual(scoring.speed_score(500, 1000, 0.05, 0.5), 100.0)
        self.assertAlmostEqual(scoring.speed_score(25, 50, 1.0, 10), 50.0)
        self.assertAlmostEqual(scoring.speed_score(50, 50, 1.0, 20), (100 + 50 + 50 + 25) / 4)

    def test_missing_measures_are_ignored(self):
        self.assertAlmostEqual(scoring.speed_score(gen_tps=25), 50.0)
        self.assertAlmostEqual(scoring.speed_score(gen_tps=25, prompt_tps=0, answer_s=5), 75.0)
        self.assertIsNone(scoring.speed_score())


class FinalScoreTests(unittest.TestCase):
    def test_final_score_is_the_weighted_mean_of_the_five_scores(self):
        self.assertEqual(scoring.SCORE_KEYS, ("code", "quality", "reasoning", "following", "speed"))
        self.assertAlmostEqual(sum(scoring.FINAL_WEIGHTS), 1.0)
        values = dict(zip(scoring.SCORE_KEYS, (60, 70, 80, 90, 40)))
        self.assertAlmostEqual(scoring.final_score(values), 0.5 * 60 + 0.1 * (70 + 80 + 90) + 0.2 * 40)
        self.assertAlmostEqual(scoring.final_score(dict.fromkeys(scoring.SCORE_KEYS, 100)), 100.0)
        self.assertAlmostEqual(scoring.final_score(dict.fromkeys(scoring.SCORE_KEYS, 0)), 0.0)
        for key in scoring.SCORE_KEYS:
            self.assertIsNone(scoring.final_score({**values, key: None}))

    def test_displayed_formulas_match_the_constants(self):
        self.assertEqual(scoring.FINAL_FORMULA,
                         "50% Code + 10% Quality + 10% Reasoning + 10% Instructions + 20% Speed")
        self.assertEqual(set(scoring.SCORE_FORMULAS), set(scoring.SCORE_KEYS))
        for reference, unit in ((scoring.REFERENCE_GEN_TPS, "tok/s"), (scoring.REFERENCE_PROMPT_TPS, "tok/s"),
                                (scoring.REFERENCE_TTFT_S, "s"), (scoring.REFERENCE_ANSWER_S, "s")):
            self.assertIn(f"100 = {reference:g} {unit}", scoring.SCORE_FORMULAS["speed"])

    def test_strong_coder_beats_fast_small_model(self):
        # A strong programming model that answers slowly, and a small fast one.
        strong, small = (
            scoring.final_score({**dict(zip(scoring.SCORE_KEYS, marks)), "speed": scoring.speed_score(*speed)})
            for marks, speed in (((60.38, 68.02, 70.6, 73.9), (8.4, 28.8, 1.23, 8.0)),
                                 ((34.29, 29.01, 35.3, 46.2), (35.5, 72.0, 0.49, 1.6))))
        self.assertGreater(strong, small + 10)


class EngineScoreTests(unittest.TestCase):
    def test_default_weights_and_axes(self):
        self.assertEqual(tuple(key for key, _ in engine.AXES), scoring.SCORE_KEYS)
        self.assertEqual(engine.parse_weights(engine.DEFAULT_WEIGHTS), list(scoring.FINAL_WEIGHTS))
        with self.assertRaises(engine.argparse.ArgumentTypeError):
            engine.parse_weights("50,30,20")

    def test_model_scores_use_only_the_model_own_results(self):
        marks = {"a": ("code", 0.8), "b": ("knowledge", 0.6), "c": ("maths", 0.4), "d": ("long_context", 1.0)}
        scores = engine.model_scores(marks, {"gen": 10.0, "prompt": 50.0, "ttft": 1.0}, 10.0)
        for key, value in {"code": 80, "quality": 60, "reasoning": 40, "following": 100,
                           "speed": 100 * (0.2 + 0.5 + 0.5 + 0.5) / 4}.items():
            self.assertAlmostEqual(scores[key], value)
        self.assertAlmostEqual(engine.composite({"m": scores}, scoring.FINAL_WEIGHTS)["m"], scoring.final_score(scores))
        # A score without any test counts as 0 in the ranking of a partial campaign.
        partial = {**scores, "following": None}
        self.assertAlmostEqual(engine.composite({"m": partial}, scoring.FINAL_WEIGHTS)["m"],
                               scoring.final_score(scores) - 10)

    def test_analysis_report_and_summary_use_the_absolute_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            store = engine.Store(str(Path(folder) / "raw.jsonl"))
            for model, code, other, wall in (("coder:3b", 1.0, 0.5, 20.0), ("fast:0.5b", 0.0, 0.5, 0.5)):
                for index, (cat, score) in enumerate((("code", code), ("code", code), ("knowledge", other),
                                                      ("logic", 1.0 - code), ("instructions", 0.8))):
                    store.put(f"q|{model}|t{index}", {
                        "phase": "quality", "model": model, "id": f"t{index}", "cat": cat,
                        "score": score, "wall": wall, "eval_count": 10})
            run_args = SimpleNamespace(weights=engine.parse_weights(engine.DEFAULT_WEIGHTS), ctx=8192,
                                       max_tokens=2048, thinking_budget=4096, thinking_models=[], quick=False)
            with patch.object(engine, "say"), patch.object(engine, "title"), \
                    patch.object(engine, "table"), patch.object(engine, "ok"):
                engine.analyse(store, run_args, ["coder:3b", "fast:0.5b"], folder, ["test"])
            report = Path(folder, "report.md").read_text(encoding="utf-8")
            summary = Path(folder, "summary.csv").read_text(encoding="utf-8").splitlines()
        headings = [line for line in report.splitlines() if line.startswith("## ")]
        self.assertEqual(headings[-1], "## 5. DECISION")
        self.assertFalse(any("ROBUSTNESS" in line or "WRITING" in line for line in headings))
        for row in ("| Code | 100.0 | 0.0 | 50% |", "| Quality | 50.0 | 50.0 | 10% |",
                    "| Reasoning | 0.0 | 100.0 | 10% |", "| Instructions | 80.0 | 80.0 | 10% |",
                    "| Speed | 25.0 | 100.0 | 20% |", "| FINAL SCORE (weighted average) | 68.0 | 43.0 |  |"):
            self.assertIn(row, report)
        self.assertNotIn("omposite", report)
        self.assertIn("draws around the chosen weights", report)
        self.assertIn("**RECOMMENDED MODEL: `coder:3b`**", report)
        for row in ("code_pct,100.0,0.0", "quality_pct,50.0,50.0", "reasoning_pct,0.0,100.0", "following_pct,80.0,80.0"):
            self.assertIn(row, summary)
        self.assertIn("Code · coder:3b − fast:0.5b: +100.0 points", report)
        self.assertIn("Reasoning · fast:0.5b − coder:3b: +100.0 points", report)
        # coder: 0.5 × 100 + 0.1 × (50 + 0 + 80) + 0.2 × 25 (answer in 20 s, reference 5 s).
        self.assertIn("speed_pct,25.0,100.0", summary)
        self.assertIn("composite,0.68,0.43", summary)


if __name__ == "__main__":
    unittest.main()
