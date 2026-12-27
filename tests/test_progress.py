import unittest

from llb_progress import ProgressEstimator, _record_bucket


class ProgressEstimatorTests(unittest.TestCase):
    def test_global_progress_is_duration_weighted_and_counts_resume(self):
        units = [
            {"key": "s1", "phase": "speed", "model": "model-a:4b", "bucket": "speed/short",
             "input_tokens": 100, "output_tokens": 30},
            {"key": "q1", "phase": "quality", "model": "model-a:4b", "bucket": "quality/code",
             "category": "code", "input_tokens": 300, "output_tokens": 100},
            {"key": "q2", "phase": "quality", "model": "model-b:4b", "bucket": "quality/code",
             "category": "code", "input_tokens": 300, "output_tokens": 100},
        ]
        records = [{"key": "s1", "phase": "speed", "model": "model-a:4b", "name": "short",
                    "gen_tps": 20, "prompt_tps": 80, "wall": 2.0}]
        events = []
        progress = ProgressEstimator(units, records, events.append)
        initial = progress.snapshot("ready")
        self.assertEqual(initial["completed_units"], 1)
        self.assertEqual(initial["total_units"], 3)
        self.assertGreater(initial["fraction"], 0.0)
        self.assertLess(initial["fraction"], 1.0)

        before = initial["remaining_seconds"]
        progress.start("q1")
        progress.finish("q1", {"phase": "quality", "model": "model-a:4b",
                               "cat": "code", "wall": 5.0}, duration=5.0)
        after = progress.snapshot()
        self.assertEqual(after["completed_units"], 2)
        self.assertEqual(progress.records[-1]["bucket"], "quality/code")
        self.assertGreater(after["fraction"], initial["fraction"])
        self.assertLess(after["remaining_seconds"], before)
        self.assertTrue(events)

    def test_new_model_estimate_uses_other_model_observed_speed(self):
        units = [{"key": "q", "phase": "quality", "model": "model-b:8b",
                  "bucket": "quality/code", "category": "code",
                  "input_tokens": 100, "output_tokens": 100}]
        records = [
            {"key": "s", "phase": "speed", "model": "model-a:4b", "name": "short",
             "gen_tps": 20, "prompt_tps": 100, "wall": 2.0},
            {"key": "q0", "phase": "quality", "model": "model-a:4b", "cat": "code",
             "wall": 7.0},
        ]
        estimate = ProgressEstimator(units, records).estimate(units[0])
        self.assertGreater(estimate, 7.0)
        self.assertLess(estimate, 30.0)

    def test_context_measurements_match_the_same_size_and_depth_on_other_models(self):
        record = {"phase": "ctx", "model": "model-a:4b", "name": "ctx4096",
                  "size": 4096, "depth": 0.5, "wall": 12.0}
        unit = {"key": "ctx-b", "phase": "ctx", "model": "model-b:4b",
                "bucket": "ctx/4096/0.5", "input_tokens": 4096,
                "output_tokens": 8}
        self.assertEqual(_record_bucket(record), "ctx/4096/0.5")
        estimate = ProgressEstimator([unit], [record]).estimate(unit)
        self.assertGreater(estimate, 0.0)
        self.assertLess(estimate, 60.0)

    def test_progress_is_not_marked_complete_while_a_unit_is_running(self):
        unit = [{"key": "q", "phase": "quality", "model": "model-a:4b",
                 "bucket": "quality/code", "category": "code",
                 "input_tokens": 20, "output_tokens": 10}]
        progress = ProgressEstimator(unit)
        event = progress.start("q")
        self.assertLess(event["fraction"], 1.0)
        done = progress.finish("q", duration=1.0)
        self.assertEqual(done["fraction"], 1.0)
        self.assertEqual(done["eta_seconds"], 0.0)

    def test_thinking_model_estimate_learns_its_own_reasoning_length(self):
        # Regression: a small thinking model wrote about 3,000 tokens per test while each
        # new category was estimated at 700 tokens (13 min announced instead of 40).
        unit = {"key": "q-code", "phase": "quality", "model": "think:1b",
                "bucket": "quality/code", "category": "code", "input_tokens": 100,
                "output_tokens": 700, "thinking": True}
        records = [
            {"key": "s", "phase": "speed", "model": "think:1b", "name": "short",
             "gen_tps": 10, "prompt_tps": 40, "wall": 2.0},
            {"key": "q-math", "phase": "quality", "model": "think:1b", "cat": "maths",
             "eval_count": 3000, "wall": 300.0},
            {"key": "q-other", "phase": "quality", "model": "other:1b", "cat": "code",
             "eval_count": 150, "wall": 10.0},
        ]
        estimate = ProgressEstimator([unit], records).estimate(unit)
        self.assertGreater(estimate, 250.0)
        self.assertLess(estimate, 400.0)
        plain = dict(unit, thinking=False)
        self.assertLess(ProgressEstimator([plain], records).estimate(plain), 100.0)


if __name__ == "__main__":
    unittest.main()
