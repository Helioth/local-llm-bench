import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CatalogTests(unittest.TestCase):
    def test_catalog_entries_are_complete_and_consistent(self):
        data = json.loads((ROOT / "models_catalog.json").read_text(encoding="utf-8"))
        models = data["models"]
        self.assertGreaterEqual(len(models), 20)
        self.assertEqual(len({m["name"] for m in models}), len(models))
        for model in models:
            for field in ("name", "parameters", "publisher", "release", "url"):
                self.assertTrue(model.get(field), f"{model.get('name')} missing {field}")
            self.assertGreater(float(model["ram_gb"]), float(model["disk_gb"]) * 0.8)
        by_name = {model["name"]: model for model in models}
        for name, family in (
            ("granite4.2:3b", "Granite"),
            ("nemotron-3-nano:4b", "Nemotron"),
            ("aya-expanse:8b", "Aya Expanse"),
            ("qwen2.5-coder:7b", "Qwen Coder"),
            ("deepseek-coder:1.3b", "DeepSeek Coder"),
            ("deepseek-coder:6.7b", "DeepSeek Coder"),
            ("nemotron-mini:4b", "Nemotron"),
            ("qwen2.5:7b", "Qwen"),
            ("qwen3.5:9b", "Qwen"),
        ):
            self.assertIn(name, by_name)
            self.assertEqual(by_name[name]["family"], family)

    def test_requested_families_use_real_ollama_tags(self):
        data = json.loads((ROOT / "models_catalog.json").read_text(encoding="utf-8"))
        models = {item["name"]: item for item in data["models"]}
        for name in ("granite4.2:3b", "nemotron-3-nano:4b", "nemotron-mini:4b", "aya-expanse:8b",
                     "qwen2.5-coder:1.5b", "qwen2.5-coder:3b", "qwen2.5-coder:7b",
                     "deepseek-coder:1.3b", "deepseek-coder:6.7b", "qwen2.5:7b", "qwen3.5:9b"):
            self.assertIn(name, models)
        # The live Ollama registry may publish the distinct "aya" family;
        # it must not be confused with Aya Expanse.
        if "aya:8b" in models:
            self.assertEqual(models["aya:8b"]["family"], "Aya")
        aya = models["aya-expanse:8b"]
        self.assertIn("CC-BY-NC", aya["description"])
        self.assertAlmostEqual(aya["disk_gb"], 5.1, places=1)

    def test_catalog_lists_every_size_without_judging_the_machine(self):
        # The catalogue has no size limit: the RAM slider of the LLM tab filters the display, and the
        # advice for this machine is added by the interface, never stored in the catalogue.
        data = json.loads((ROOT / "models_catalog.json").read_text(encoding="utf-8"))
        heavy = [m for m in data["models"] if float(m["ram_gb"]) > 24.0]
        self.assertTrue(heavy)
        self.assertTrue(any(float(m["ram_gb"]) > 100.0 for m in heavy))
        for model in heavy:
            self.assertNotRegex(model["description"], r"(?i)cannot run|24 ?GB of RAM|this machine", model["name"])
        self.assertTrue(any(12.5 < float(m["ram_gb"]) <= 24.0 for m in data["models"]))
        self.assertEqual(data["discovery"].get("size_limit"), "none")
        self.assertNotIn("max_estimated_ram_gb", data["discovery"])


if __name__ == "__main__":
    unittest.main()
