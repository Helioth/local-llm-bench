import unittest
from types import SimpleNamespace

import bench_localllm


class FakeStore:
    def has(self, key):
        return False


class ReadyStore:
    def has(self, key):
        return True


class ProgressPlanTests(unittest.TestCase):
    def make_args(self):
        return SimpleNamespace(
            speed_passes=1, speed_runs=1, ctx=1024, quick=True, max_tokens=128
        )

    def test_full_plan_has_unique_units_for_each_phase_and_model(self):
        args = self.make_args()
        tasks = bench_localllm.build_tasks(True)
        phases = {"speed", "ctx", "quality"}
        models = ["qwen3:4b", "granite4.2:3b"]
        units = bench_localllm.build_progress_units(models, tasks, args, phases, FakeStore())
        keys = [unit["key"] for unit in units]
        self.assertEqual(len(keys), len(set(keys)))
        by_phase = {phase: sum(unit["phase"] == phase for unit in units)
                    for phase in ("speed", "ctx", "quality")}
        for phase, count in by_phase.items():
            self.assertGreater(count, 0, phase)
        self.assertEqual(by_phase["speed"], 16)
        self.assertTrue(any(unit["key"] == "analysis|final" for unit in units))
        self.assertTrue(any(unit["key"] == "setup|preflight" for unit in units))

    def test_plan_has_no_blind_judgement_or_robustness_units(self):
        # Blind judging and robustness were removed from the engine: none of their units is planned.
        units = bench_localllm.build_progress_units(
            ["model-a:4b", "model-b:4b", "model-c:4b"], bench_localllm.build_tasks(True),
            self.make_args(), {"speed", "ctx", "quality"}, FakeStore()
        )
        self.assertFalse(any(unit["phase"] in ("judge", "robust") for unit in units))
        self.assertFalse(any(unit["key"].startswith(("j|", "unload|judge", "warmup|judge",
                                                     "r|", "unload|robust", "warmup|robust"))
                             for unit in units))

    def test_plan_respects_disabled_phases(self):
        args = self.make_args()
        tasks = bench_localllm.build_tasks(True)
        units = bench_localllm.build_progress_units(
            ["qwen3:4b", "granite4.2:3b"], tasks, args, {"speed"}, FakeStore()
        )
        self.assertTrue(all(unit["phase"] in {"speed", "setup", "analysis", "unload"} for unit in units))
        self.assertFalse(any(unit["phase"] in {"ctx", "quality"} for unit in units))


if __name__ == "__main__":
    unittest.main()
