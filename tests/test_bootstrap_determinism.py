"""The confidence intervals of the report do not depend on the hash order of Python."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Analysis of a synthetic campaign: 24 tests in 3 categories, with various gaps between the models.
SCRIPT = r"""
import contextlib, io, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import bench_localllm as engine
with tempfile.TemporaryDirectory() as folder:
    store = engine.Store(str(Path(folder) / "raw.jsonl"))
    for model, shift in (("a:1b", 0), ("b:1b", 1), ("c:1b", 2)):
        for index in range(24):
            cat = ("code", "maths", "logic")[index % 3]
            score = ((index * 7 + shift * 5) % 10) / 9
            store.put(f"q|{model}|t{index:02d}", {"phase": "quality", "model": model, "id": f"t{index:02d}",
                                                  "cat": cat, "score": score, "wall": 1.0, "eval_count": 5})
    args = SimpleNamespace(weights=engine.parse_weights(engine.DEFAULT_WEIGHTS), ctx=8192, max_tokens=2048,
                           thinking_budget=0, thinking_models=[], quick=False)
    with contextlib.redirect_stdout(io.StringIO()):
        engine.analyse(store, args, ["a:1b", "b:1b", "c:1b"], folder, ["test"])
    report = Path(folder, "report.md").read_text(encoding="utf-8")
print("\n".join(line for line in report.splitlines() if "95% CI" in line))
"""


class BootstrapDeterminismTests(unittest.TestCase):
    def test_confidence_intervals_do_not_depend_on_hash_seed(self):
        outputs = set()
        for seed in ("0", "1", "2", "3", "4"):
            result = subprocess.run(
                [sys.executable, "-c", SCRIPT, str(ROOT)], cwd=ROOT, capture_output=True, text=True,
                timeout=120, env=dict(os.environ, PYTHONHASHSEED=seed)
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertIn("95% CI", result.stdout)
            outputs.add(result.stdout)
        self.assertEqual(len(outputs), 1, "\n---\n".join(sorted(outputs)))


if __name__ == "__main__":
    unittest.main()
