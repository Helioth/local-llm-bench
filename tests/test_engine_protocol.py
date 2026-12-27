"""Engine protocol: thinking budget, context without thinking, reading of the answers; blind judging
and robustness are gone."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_localllm as engine

ROOT = Path(__file__).resolve().parents[1]


def args(**overrides):
    values = dict(
        host="http://127.0.0.1:11434", ctx=8192, speed_runs=1, speed_passes=1,
        max_tokens=2048, thinking_budget=4096,
        think="default", quick=False, quiet_wait=0,
        models=["gemma3:4b", "qwen3.5:4b"], thinking_models=["qwen3.5:4b"],
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def api_result(content="", done_reason="stop", error=None, tool_calls=None, thinking=""):
    return {
        "content": content, "thinking": thinking, "tool_calls": tool_calls or [],
        "ttft": 0.1, "wall": 1.5, "eval_count": 10, "prompt_eval_count": 20,
        "gen_tps": 10.0, "prompt_tps": 100.0, "load_s": 0.0, "done_reason": done_reason,
        "error": error, "q1_tps": None, "q4_tps": None,
    }


class ThinkingBudgetTests(unittest.TestCase):
    def test_thinking_models_receive_a_separate_reasoning_budget(self):
        a = args()
        self.assertEqual(engine.answer_budget(a, "qwen3.5:4b"), 2048 + 4096)
        self.assertEqual(engine.answer_budget(a, "gemma3:4b"), 2048)
        # A test that imposes think=False (tool1) keeps the limit of an answer.
        self.assertEqual(engine.answer_budget(a, "qwen3.5:4b", False), 2048)
        self.assertEqual(engine.answer_budget(args(think="off"), "qwen3.5:4b"), 2048)

    def test_budget_exhaustion_requires_an_empty_answer_on_the_limit(self):
        self.assertTrue(engine.budget_exhausted({"done_reason": "length"}, ""))
        self.assertFalse(engine.budget_exhausted({"done_reason": "length"}, "Answer: 4"))
        self.assertFalse(engine.budget_exhausted({"done_reason": "stop"}, ""))
        self.assertFalse(engine.budget_exhausted(
            {"done_reason": "length", "tool_calls": [{"function": {"name": "x"}}]}, ""))

    def test_quality_phase_uses_budget_and_flags_exhausted_reasoning(self):
        task = {"id": "math1", "cat": "maths", "prompt": "1+1 ?", "check": engine.num_check(2),
                "tools": None, "tool_check": None, "think": None}
        calls = []

        def fake_call(key, api, model, prompt, opts, a, tools=None, think_override=None):
            calls.append((model, opts["num_predict"], think_override))
            if model == "qwen3.5:4b":
                return api_result("", done_reason="length", thinking="x" * 50)
            return api_result("Answer: 2")

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(engine, "tracked_call", side_effect=fake_call), \
                patch.object(engine, "tracked_unload"), patch.object(engine, "say"):
            store = engine.Store(str(Path(folder) / "raw.jsonl"))
            engine.quality_phase(None, args(), store, ["gemma3:4b", "qwen3.5:4b"], [task])
            gemma = store.get("q|gemma3:4b|math1")
            qwen = store.get("q|qwen3.5:4b|math1")
        self.assertEqual(gemma["score"], 1.0)
        self.assertEqual(gemma["num_predict"], 2048)
        self.assertEqual(qwen["score"], 0.0)
        self.assertTrue(qwen["budget_exhausted"])
        self.assertEqual(qwen["num_predict"], 6144)
        self.assertIn("token budget used up", qwen["detail"])
        self.assertIn(("qwen3.5:4b", 6144, None), calls)


class BlindJudgementRemovedTests(unittest.TestCase):
    """The duels judged by the models themselves counted in no score and took a quarter of the time of a
    campaign: they were removed from the engine."""

    def test_catalogue_contains_only_automatically_scored_tasks(self):
        tasks = engine.build_tasks(False)
        self.assertEqual(len(tasks), 70)
        self.assertFalse(any(task["cat"] == "writing" for task in tasks))
        self.assertFalse(any("judged" in task for task in tasks))
        self.assertTrue(all(task.get("check") or task.get("tool_check") for task in tasks))
        self.assertFalse(any(task["cat"] == "writing" for task in engine.build_tasks(True)))

    def test_engine_has_no_judge_phase_or_option(self):
        self.assertFalse(hasattr(engine, "judge_phase"))
        self.assertFalse(hasattr(engine, "judge_summary"))
        with self.assertRaisesRegex(ValueError, "Unknown phases"):
            engine.validate_benchmark_options(args(), {"quality", "judge"})
        self.assertNotIn("judge_model", engine.run_configuration(args()))
        result = subprocess.run(
            [sys.executable, str(ROOT / "bench_localllm.py"), "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("--judge-model", result.stdout)
        self.assertNotIn("--no-judge", result.stdout)
        self.assertNotIn("judge", result.stdout.split("--phases", 1)[1].split("--", 1)[0])

    def test_progress_plan_has_no_judge_units(self):
        units = engine.build_progress_units(
            ["gemma3:4b", "qwen3.5:4b", "lfm3:2b"], engine.build_tasks(True), args(quick=True),
            {"speed", "ctx", "quality"}, SimpleNamespace(has=lambda key: False)
        )
        self.assertFalse(any(unit["phase"] == "judge" or "judge" in unit["key"] for unit in units))

    def test_campaign_planned_with_judge_phase_resumes_without_it(self):
        a = args()
        legacy_configuration = dict(engine.run_configuration(a), judge_model="")
        state = {"models": list(a.models), "engine_version": engine.ENGINE_VERSION,
                 "configuration": legacy_configuration,
                 "phases": ["ctx", "judge", "quality", "speed"]}
        engine.validate_resume_compatibility(state, a, {"ctx", "quality", "speed"})


class RobustnessRemovedTests(unittest.TestCase):
    """The robustness phase repeated tests already marked, at a temperature of 0.7 and outside every score:
    it was removed from the engine."""

    def test_catalogue_has_no_robustness_flag(self):
        self.assertFalse(any("robust" in task for task in engine.build_tasks(False)))

    def test_engine_has_no_robustness_phase_or_option(self):
        self.assertFalse(hasattr(engine, "robust_phase"))
        self.assertFalse(hasattr(engine, "robust_summary"))
        with self.assertRaisesRegex(ValueError, "Unknown phases"):
            engine.validate_benchmark_options(args(), {"quality", "robust"})
        configuration = engine.run_configuration(args())
        self.assertNotIn("robust_samples", configuration)
        self.assertNotIn("robust_temp", configuration)
        result = subprocess.run(
            [sys.executable, str(ROOT / "bench_localllm.py"), "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("--robust-samples", result.stdout)
        self.assertNotIn("--robust-temp", result.stdout)
        self.assertNotIn("robust", result.stdout.split("--phases", 1)[1].split("--", 1)[0])

    def test_progress_plan_has_no_robustness_units(self):
        units = engine.build_progress_units(
            ["gemma3:4b", "qwen3.5:4b"], engine.build_tasks(True), args(quick=True),
            {"speed", "ctx", "quality"}, SimpleNamespace(has=lambda key: False)
        )
        self.assertFalse(any(unit["phase"] == "robust" or "robust" in unit["key"] for unit in units))

    def test_campaign_planned_with_robustness_resumes_without_it(self):
        # Old interrupted campaign: configuration with the robustness settings, phases with judging
        # and robustness; it is resumed with the present phases.
        a = args()
        legacy_configuration = dict(engine.run_configuration(a), judge_model="",
                                    robust_samples=3, robust_temp=0.7)
        state = {"models": list(a.models), "engine_version": engine.ENGINE_VERSION,
                 "configuration": legacy_configuration,
                 "phases": ["ctx", "judge", "quality", "robust", "speed"]}
        engine.validate_resume_compatibility(state, a, {"ctx", "quality", "speed"})


class NoThinkingPhasesTests(unittest.TestCase):
    def test_long_context_recall_runs_without_reasoning(self):
        overrides = []

        def fake_call(key, api, model, prompt, opts, a, tools=None, think_override=None):
            overrides.append(think_override)
            return api_result("0000-ALPHA")

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(engine, "tracked_call", side_effect=fake_call), \
                patch.object(engine, "tracked_unload"), patch.object(engine, "say"), \
                patch.object(engine, "title"):
            store = engine.Store(str(Path(folder) / "raw.jsonl"))
            engine.ctx_phase(None, args(ctx=2048, quick=True), store, "qwen3.5:4b")
        self.assertTrue(overrides)
        self.assertTrue(all(value is False for value in overrides))


class AnswerParsingTests(unittest.TestCase):
    def test_bold_answer_label_followed_by_latex_box(self):
        answer = "Computation…\n\n**Answer:**\n\n\\[\n\\boxed{6}\n\\]"
        self.assertEqual(engine.final_answer(answer), "6")
        self.assertEqual(engine.extract_number(answer), 6)

    def test_number_stops_at_line_break(self):
        self.assertEqual(engine.extract_number("Answer: 336\n\n2. Check: 240 + 96"), 336)
        self.assertEqual(engine.extract_number("Answer: 13 113 CHF"), 13113)

    def test_counts_accept_short_sentences_but_not_wrong_numbers(self):
        logic3 = engine.final_count_check(9)
        self.assertEqual(logic3("Answer: There are 9 sheep left.")[0], 1.0)
        self.assertEqual(logic3("Answer: nine")[0], 1.0)
        self.assertEqual(logic3("17 - 9 = 8\nAnswer: 8")[0], 0.0)
        logic2 = engine.final_count_check(1)
        self.assertEqual(logic2("Answer: Lucy has one sister.")[0], 1.0)
        self.assertEqual(logic2("Answer: a total of 2 sisters")[0], 0.0)

    def test_email_signature_may_span_two_lines(self):
        body = " ".join(["word"] * 85)
        self.assertEqual(engine.chk_email(body + "\n\nKind regards,\nAlex Morgan")[0], 1.0)
        self.assertEqual(engine.chk_email(body + "\n\nBest wishes,\nAlex Morgan")[0], 0.5)

    def test_python_block_with_any_language_tag_is_extracted(self):
        code = engine.extract_code("```python3\ndef f():\n    return 1\n```")
        self.assertIn("def f()", code)


class ResumeCommandLineTests(unittest.TestCase):
    def run_engine(self, *extra):
        return subprocess.run(
            [sys.executable, str(ROOT / "bench_localllm.py"), "--models", "a:1,b:1", *extra],
            capture_output=True, text=True, timeout=60, cwd=ROOT,
        )

    def test_resume_of_missing_folder_is_a_clean_cli_error(self):
        result = self.run_engine("--resume", "/nonexistent/llb-campaign")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Folder to resume not found", result.stderr)
        self.assertNotIn("NameError", result.stderr)

    def test_resume_refuses_a_campaign_from_another_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "raw.jsonl").write_text("", encoding="utf-8")
            (Path(folder) / "run_state.json").write_text(json.dumps({
                "models": ["a:1", "b:1"], "engine_version": "1.2.0", "status": "interrupted",
            }), encoding="utf-8")
            result = self.run_engine("--resume", folder)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("original engine 1.2.0", result.stderr)


if __name__ == "__main__":
    unittest.main()
