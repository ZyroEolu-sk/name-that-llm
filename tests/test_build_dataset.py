"""Catalog integrity checks with small, independent temporary datasets."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.build_dataset import SAMPLE_COLUMNS, build_dataset


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(SAMPLE_COLUMNS + [key for row in rows for key in row]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sample(identifier, model="model-a"):
    return {"id": identifier, "prompt_id": "prompt-" + identifier,
            "text": "Sample text for " + identifier, "model": model}


class BuildDatasetTests(unittest.TestCase):
    def test_collects_multiple_batches_preserves_labels_and_excludes_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_csv(root / "data/original/train.csv", [sample("original")])
            write_csv(root / "data/original/test.csv", [sample("held-out")])
            write_csv(root / "data/generated/astra_v001/train.csv", [sample("astra")])
            (root / "data/generated/astra_v001/manifest.json").write_text(
                json.dumps({"label_status": "experimental_configured_model"}))
            # Another export of the same batch must not be ingested a second time.
            write_csv(root / "data/generated/astra_v001/raw.csv", [sample("astra")])
            write_csv(root / "data/generated/other_v001/train.csv", [sample("other", "model-b")])
            output, rows = build_dataset(root)
            self.assertEqual([row["id"] for row in rows], ["original", "astra", "other"])
            self.assertEqual([row["label_status"] for row in rows],
                             ["competition_label", "experimental_configured_model", "unverified"])
            self.assertEqual(rows[-1]["model"], "model-b")
            first = output.read_bytes()
            build_dataset(root)
            self.assertEqual(output.read_bytes(), first)

    def test_legacy_samples_and_repeated_exports_count_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_csv(root / "data/train.csv", [sample("original")])
            legacy = root / "data/augmentation"
            legacy.mkdir()
            row = {**sample("astra"), "label_status": "experimental_configured_model"}
            (legacy / "astra_agent_experimental.jsonl").write_text(json.dumps(row) + "\n")
            (legacy / "accepted.jsonl").write_text("")
            write_csv(legacy / "train_extra_astra_experimental.csv", [sample("astra")])
            write_csv(root / "data/generated/astra_v001/train.csv", [sample("astra")])
            _, rows = build_dataset(root)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1]["label_status"], "experimental_configured_model")

    def test_conflicts_do_not_replace_catalog_or_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "data/original/train.csv"
            write_csv(original, [sample("same-id")])
            output, _ = build_dataset(root)
            before = output.read_bytes()
            original_before = original.read_bytes()
            with self.assertRaisesRegex(ValueError, "overwrite a source"):
                build_dataset(root, output=original)
            write_csv(root / "data/generated/conflict/train.csv", [sample("same-id", "model-b")])
            with self.assertRaisesRegex(ValueError, "Conflicting sample ID"):
                build_dataset(root)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(original.read_bytes(), original_before)


if __name__ == "__main__":
    unittest.main()
