"""Protect source labels, held-out texts and per-prompt coverage in the pilot."""
import copy
import unittest
from tools.augmentation_pilot import select_balanced, validate_rows
from tools.data_registry import text_hash


def row(identifier="one", target="gpt-5.6-luna", prompt="aug_v4_001", text="Unique generated text"):
    return {"id": identifier, "model": "gpt-5.6-luna", "training_target": target,
            "prompt_id": prompt, "text": text, "text_sha256": text_hash(text),
            "label_status": "experimental_surrogate" if target == "gpt-5.5" else "experimental_configured_model"}


class PilotIntegrityTests(unittest.TestCase):
    def test_balancing_uses_target_and_preserves_proxy_source_and_bridge(self):
        rows = [row(f"a{i}", target="gpt-5.5", prompt=f"aug_v4_{i:03d}", text=f"proxy {i}") for i in range(1, 57)]
        rows += [row(f"b{i}", prompt=f"aug_v4_{i:03d}", text=f"direct {i}") for i in range(1, 50)]
        before = copy.deepcopy(rows)
        selected = select_balanced(rows, ["gpt-5.5", "gpt-5.6-luna", "kimi-k3"])
        self.assertEqual(len(selected), 50)
        self.assertTrue(all(r["training_target"] == "gpt-5.5" and r["model"] == "gpt-5.6-luna" for r in selected))
        self.assertTrue({f"aug_v4_{i:03d}" for i in range(51, 57)} <= {r["prompt_id"] for r in selected})
        self.assertEqual(rows, before)

    def test_proxy_keeps_source_label_and_cannot_mutate_inputs(self):
        rows = [row(target="gpt-5.5")]
        before = copy.deepcopy(rows)
        validate_rows(rows, set())
        self.assertEqual(rows, before)
        self.assertEqual(rows[0]["model"], "gpt-5.6-luna")

    def test_proxy_requires_declared_mapping_and_status(self):
        for changes in ({"label_status": "competition_label"}, {"model": "gpt-6-astra"},
                        {"training_target": "kimi-k3"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Undeclared"):
                validate_rows([{**row(target="gpt-5.5"), **changes}], set())

    def test_prevents_same_text_with_two_labels(self):
        with self.assertRaisesRegex(ValueError, "Duplicate or held-out"):
            validate_rows([row(), row("two", target="gpt-5.5")], set())

    def test_rejects_normalized_held_out_text_and_tampering(self):
        with self.assertRaisesRegex(ValueError, "Duplicate or held-out"):
            validate_rows([row()], {text_hash("  UNIQUE   generated TEXT  ")})
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            validate_rows([{**row(), "text": "Changed after collection"}], set())

    def test_one_sample_per_target_and_prompt(self):
        with self.assertRaisesRegex(ValueError, "target/prompt"):
            validate_rows([row(), row("two", text="A different completion")], set())
        validate_rows([row(), row("two", prompt="aug_v4_002", text="A different completion")], set())


if __name__ == "__main__":
    unittest.main()
