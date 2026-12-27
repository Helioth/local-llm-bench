import unittest
from types import SimpleNamespace

import bench_localllm as engine
import llb_scoring as scoring


class CodeScoringTests(unittest.TestCase):
    SCORES = {
        "py": ("code", 0.8), "asm": ("code", 0.6),
        "mcq1": ("knowledge", 1.0), "mcq2": ("knowledge", 0.0), "lang1": ("language/domain", 0.5),
        "hall1": ("honesty", 0.5),
        "math": ("maths", 0.2), "logic1": ("logic", 0.3), "logic2": ("logic", 0.4),
        "instr": ("instructions", 1.0), "extr": ("extraction", 0.8), "ctx": ("long_context", 0.0),
    }

    def test_each_score_is_the_mean_of_its_own_tests_only(self):
        scores = scoring.test_scores(self.SCORES.values())
        for key, value in {"code": 70, "quality": 50, "reasoning": 30, "following": 60}.items():
            self.assertAlmostEqual(scores[key], value)
        self.assertEqual(scoring.test_scores([("maths", 1.0), ("code", None)]),
                         {"code": None, "quality": None, "reasoning": 100.0, "following": None})

    def test_every_test_counts_in_exactly_one_score(self):
        groups = scoring.SCORE_CATEGORIES
        self.assertEqual(scoring.SCORE_KEYS, (*groups, "speed"))
        for excluded in ("code", "maths", "logic"):
            self.assertNotIn(excluded, groups["quality"])
        depths = 2  # two positions per size in full mode
        context = len(engine.ctx_sizes(SimpleNamespace(ctx=8192))) * depths
        categories = [task["cat"] for task in engine.build_tasks(False)] + ["long_context"] * context
        for category in categories:
            self.assertEqual(sum(category in group for group in groups.values()), 1, category)
        counts = {key: sum(cat in group for cat in categories) for key, group in groups.items()}
        self.assertEqual(counts, {"code": 13, "quality": 27, "reasoning": 17, "following": 19})
        for key, count in counts.items():
            self.assertIn(f"the {count} ", scoring.SCORE_FORMULAS[key])
        for key, category, text in (
                ("quality", "knowledge", "18 questions"), ("quality", "language/domain", "7 on language"),
                ("quality", "honesty", "2 on honesty"), ("reasoning", "maths", "10 in maths"),
                ("reasoning", "logic", "7 in logic"), ("following", "instructions", "11 on instructions"),
                ("following", "extraction", "2 on data extraction"), ("following", "long_context", "6 on searching")):
            self.assertIn(text, scoring.SCORE_FORMULAS[key])
            self.assertEqual(categories.count(category), int(text.split()[0]))

    def test_bootstrap_uses_the_given_weights(self):
        groups = {"code": [0.2, 0.2], "quality": [0.8, 0.8]}
        for weights, expected in (({"code": 0.5, "quality": 0.3}, (0.5 * 0.2 + 0.3 * 0.8) / 0.8),
                                  ({"code": 1.0, "quality": 0.0}, 0.2), (None, 0.5)):
            with self.subTest(weights=weights):
                observed, low, high, probability = engine.bootstrap_diff(groups, B=100, seed=4, category_weights=weights)
                for value in (observed, low, high):
                    self.assertAlmostEqual(value, expected)
                self.assertEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
