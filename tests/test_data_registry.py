"""Integrity checks using artificial fixtures in temporary directories only."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tools.data_registry import ROOT, check_record, make_prompts, refresh


class RegistryTests(unittest.TestCase):
    def test_model_mismatch_and_duplicate_rejected(self):
        prompts = {"aug_v1_001": "Fixture prompt"}
        row = dict(id="fixture", model="m1", response_model="m2", provider="fixture",
                   response_id="fixture-response", generated_at="2026-10-15T00:00:00Z",
                   generation_parameters={}, prompt_id="aug_v1_001", prompt="Fixture prompt",
                   text=" ".join(["fixture"] * 45))
        with self.assertRaisesRegex(ValueError, "returned model"):
            check_record(row, ["m1", "m2"], prompts, set(), set())
        row["response_model"] = "m1"
        hashes, pairs = set(), set()
        check_record(row, ["m1", "m2"], prompts, hashes, pairs)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check_record(row, ["m1", "m2"], prompts, hashes, pairs)

    def test_balance_gate_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            train = pd.read_csv(ROOT / "data/train.csv")
            train.to_csv(root / "data/train.csv", index=False)
            pd.read_csv(ROOT / "data/test.csv").to_csv(root / "data/test.csv", index=False)
            prompt = make_prompts().iloc[0]
            records = []
            for i, label in enumerate(sorted(train.model.unique())):
                records.append(dict(id=f"fixture-{i}", model=label, response_model=label,
                                    provider="fixture-only", response_id=f"fixture-response-{i}",
                                    generated_at="2026-10-15T00:00:00Z", generation_parameters={},
                                    prompt_id=prompt.prompt_id, prompt=prompt.prompt,
                                    text=f"fixture-class-{i} " + " ".join(["artificial"] * 45)))
            incoming = root / "incoming.jsonl"
            # An isolated Astra batch cannot enlarge only that class's training set.
            astra = next(r for r in records if r["model"] == "gpt-6-astra")
            incoming.write_text(json.dumps(astra) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                inventory = refresh(root, incoming)
            self.assertEqual(inventory.loc["gpt-6-astra", "accepted_new"], 1)
            self.assertEqual(inventory.selected_new.sum(), 0)
            incoming.write_text("".join(json.dumps(r) + "\n" for r in records if r != astra))
            with contextlib.redirect_stdout(io.StringIO()):
                inventory = refresh(root, incoming)
            self.assertEqual(inventory.training_total.nunique(), 1)
            self.assertEqual(inventory.training_total.iloc[0], 150)
            self.assertEqual(inventory.selected_new.sum(), 1)
            history = (root / "reports/registry/count_history.jsonl").read_text()
            with contextlib.redirect_stdout(io.StringIO()):
                refresh(root)
            self.assertEqual(history, (root / "reports/registry/count_history.jsonl").read_text())
            self.assertEqual(len(pd.read_csv(root / "reports/registry/generation_jobs.csv")), 901)


if __name__ == "__main__":
    unittest.main()


class PromptPlanV2Tests(unittest.TestCase):
    def test_v2_plan_excludes_earth_and_keeps_v1_intact(self):
        from tools.data_registry import all_prompt_lookup
        v1, v2 = make_prompts("v1"), make_prompts("v2")
        self.assertEqual(len(v2), 51)
        self.assertNotIn("earth", set(v2.topic))
        self.assertEqual(set(v2.topic), {"physics", "biology", "mathematics", "computing", "philosophy", "creative"})
        self.assertTrue(v2.prompt_id.str.startswith("aug_v2_").all())
        self.assertTrue(set(v1.prompt_id).isdisjoint(v2.prompt_id))
        self.assertTrue(v2.target_words.between(40, 250).all())
        self.assertEqual(sorted(v1.target_words), sorted(v2.target_words))
        self.assertTrue(v1.equals(pd.read_csv(ROOT / "data/augmentation/prompts.csv")))
        self.assertEqual(len(all_prompt_lookup()), 102)
