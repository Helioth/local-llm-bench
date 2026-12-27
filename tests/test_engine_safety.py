import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_localllm


class FakeStream:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.lines)


def line(payload):
    return (json.dumps(payload) + "\n").encode()


class EngineSafetyTests(unittest.TestCase):
    def args(self, **overrides):
        values = dict(
            host="http://127.0.0.1:11434", ctx=8192, speed_runs=3, speed_passes=2,
            max_tokens=2048, think="default", quiet_wait=0,
            quick=False, models=["gemma3:4b", "qwen3:4b"]
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_weights_require_five_finite_non_negative_values(self):
        # code, quality, reasoning, instructions, speed
        self.assertEqual(bench_localllm.parse_weights("50,10,10,10,20"), [0.5, 0.1, 0.1, 0.1, 0.2])
        for invalid in ("-1,2,3,1,1", "nan,1,1,1,1", "inf,1,1,1,1", "0,0,0,0,0", "50,30,20", "1,2,3,4", "1,2,3,4,5,6"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(Exception):
                    bench_localllm.parse_weights(invalid)

    def test_cli_guard_rejects_unknown_phases_and_invalid_limits(self):
        args = self.args()
        with self.assertRaisesRegex(ValueError, "Unknown phases"):
            bench_localllm.validate_benchmark_options(args, {"speed", "typo"})
        with self.assertRaisesRegex(ValueError, "ctx"):
            bench_localllm.validate_benchmark_options(self.args(ctx=0), {"speed"})
        with self.assertRaisesRegex(ValueError, "speed-runs"):
            bench_localllm.validate_benchmark_options(self.args(speed_runs=0), {"speed"})
        with self.assertRaisesRegex(ValueError, "At least one benchmark phase"):
            bench_localllm.validate_benchmark_options(args, set())

    def test_current_measurement_protocol_is_versioned(self):
        # Changes only with the tests or their marks. 2.0.0: the tests are in English.
        self.assertEqual(bench_localllm.ENGINE_VERSION, "2.0.0")

    def test_resume_rejects_mixed_models_engine_and_measurement_protocol(self):
        args = self.args()
        state = {
            "models": list(args.models), "engine_version": bench_localllm.ENGINE_VERSION,
            "configuration": bench_localllm.run_configuration(args),
            "phases": ["speed", "quality"]
        }
        bench_localllm.validate_resume_compatibility(state, args, {"speed", "ctx", "quality"})
        with self.assertRaisesRegex(ValueError, "order of the models"):
            bench_localllm.validate_resume_compatibility(
                state, self.args(models=list(reversed(args.models))), {"speed", "quality"}
            )
        with self.assertRaisesRegex(ValueError, "parameter ctx"):
            bench_localllm.validate_resume_compatibility(
                state, self.args(ctx=4096), {"speed", "quality"}
            )
        with self.assertRaisesRegex(ValueError, "original engine"):
            bench_localllm.validate_resume_compatibility(
                {**state, "engine_version": "obsolete"}, args, {"speed", "quality"}
            )
        with self.assertRaisesRegex(ValueError, "phases already planned"):
            bench_localllm.validate_resume_compatibility(state, args, {"speed"})

    def test_legacy_resume_without_saved_configuration_is_allowed(self):
        args = self.args()
        bench_localllm.validate_resume_compatibility(
            {"models": list(args.models), "phases": ["speed"]},
            args, {"speed", "quality"}
        )

    def test_api_rejects_stream_without_done_true(self):
        api = bench_localllm.API("http://localhost")
        api._open = lambda *_args, **_kwargs: FakeStream([
            line({"message": {"content": "partial answer"}})
        ])
        with self.assertRaisesRegex(RuntimeError, "done=true"):
            api.chat("model:test", [{"role": "user", "content": "x"}], {"num_ctx": 1024})

    def test_api_uses_final_eval_tokens_for_sustained_quartile_estimates(self):
        final = {
            "done": True, "eval_count": 80, "eval_duration": 800_000_000,
            "prompt_eval_count": 100, "prompt_eval_duration": 200_000_000,
            "load_duration": 0, "done_reason": "stop"
        }
        chunks = [line({"message": {"content": "abcdefghij"}}) for _ in range(8)]
        api = bench_localllm.API("http://localhost")
        api._open = lambda *_args, **_kwargs: FakeStream(chunks + [line(final)])
        with patch("bench_localllm.time.perf_counter", side_effect=[0.0, 0.01, 0.02, 0.03,
                                                                    0.04, 0.05, 0.06, 0.07,
                                                                    0.08, 0.09, 0.10]):
            result = api.chat("model:test", [{"role": "user", "content": "x"}], {"num_ctx": 1024})
        self.assertEqual(result["eval_count"], 80)
        self.assertGreater(result["q1_tps"], 0)
        self.assertGreater(result["q4_tps"], 0)

    def test_sustained_speed_ignores_the_tokens_of_the_reasoning(self):
        # 300 thinking tokens then 100 of text, at 100 tokens/s: the sustained rate is 100, not 400.
        final = {"done": True, "eval_count": 400, "eval_duration": 4_000_000_000}
        chunks = ([line({"message": {"thinking": "x" * 4}}) for _ in range(300)]
                  + [line({"message": {"content": "y" * 4}}) for _ in range(100)])
        api = bench_localllm.API("http://localhost")
        api._open = lambda *_args, **_kwargs: FakeStream(chunks + [line(final)])
        with patch("bench_localllm.time.perf_counter", side_effect=[0.01 * step for step in range(402)]):
            result = api.chat("model:test", [{"role": "user", "content": "x"}], {"num_ctx": 1024})
        self.assertEqual(result["gen_tps"], 100)
        for key in ("q1_tps", "q4_tps"):
            self.assertAlmostEqual(result[key], 100, delta=5, msg=key)

    def test_a_resume_accepts_another_name_of_the_same_ollama(self):
        args = self.args()
        state = {"models": list(args.models), "phases": ["speed"],
                 "configuration": {**bench_localllm.run_configuration(args), "host": "http://localhost:11434"}}
        args.host = "http://127.0.0.1:11434"
        bench_localllm.validate_resume_compatibility(state, args, {"speed"})
        args.host = "http://127.0.0.1:11500"
        with self.assertRaisesRegex(ValueError, "host has changed"):
            bench_localllm.validate_resume_compatibility(state, args, {"speed"})

    def test_unload_checks_that_ollama_really_releases_models(self):
        api = bench_localllm.API("http://localhost")
        observations = iter([[{"name": "model:a"}], []])
        api.ps = lambda strict=False: next(observations)
        calls = []
        api.get_json = lambda path, payload=None, timeout=30: calls.append((path, payload, timeout)) or {}
        api.unload_all()
        self.assertEqual(calls[0][0], "/api/generate")
        self.assertEqual(calls[0][1]["keep_alive"], 0)

    def test_run_state_is_written_atomically(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "run_state.json")
            state = {"status": "interrupted", "attempts": 1}
            bench_localllm.write_run_state(path, state)
            self.assertEqual(json.loads(Path(path).read_text())["status"], "interrupted")
            self.assertFalse(Path(path + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
