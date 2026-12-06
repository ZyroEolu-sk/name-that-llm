"""Pruebas sin GPU ni descarga del paquete remoto5_2."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().with_name("entrenar_32b.py")
SPEC = importlib.util.spec_from_file_location("remote5_2_training", SCRIPT)
remote = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = remote
SPEC.loader.exec_module(remote)


class RemoteTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.classes = [f"model-{index:02d}" for index in range(18)]
        self.train = [
            {"id": f"00-train-{index}", "prompt_id": f"train-{index // 18}",
             "text": f'Hello, WORLD!\n"Document {index}".', "model": self.classes[index % 18]}
            for index in range(36)
        ]
        self.val = [
            {"id": f"00-val-{index}", "prompt_id": "validation-prompt",
             "text": f"Validation: {index}!", "model": label}
            for index, label in enumerate(self.classes)
        ]
        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        self.save_fixture()

    def save_fixture(self):
        files = {}
        for split, rows in (("train", self.train), ("val", self.val)):
            path = self.data_dir / f"{split}.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["id", "prompt_id", "text", "model"])
                writer.writeheader()
                writer.writerows(rows)
            files[split] = {
                "file": path.name, "sha256": remote.file_hash(path), "rows": len(rows),
                "prompts": len({row["prompt_id"] for row in rows}),
                "class_counts": dict(remote.Counter(row["model"] for row in rows)),
            }
        remote.write_json(self.data_dir / "manifest.json", {
            "schema_version": 1, "classes": self.classes, "files": files,
        })

    def test_csv_preserves_text_punctuation_case_and_ids(self):
        bundle = remote.load_data(self.data_dir)
        self.assertEqual(bundle.train, self.train)
        self.assertEqual(bundle.val, self.val)
        self.assertEqual(bundle.train[0]["id"], "00-train-0")
        self.assertEqual(len(bundle.classes), 18)

    def test_rejects_modified_csv(self):
        with (self.data_dir / "train.csv").open("a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            remote.load_data(self.data_dir)

    def test_rejects_shared_prompts_even_with_updated_manifest(self):
        self.val[0]["prompt_id"] = self.train[0]["prompt_id"]
        self.save_fixture()
        with self.assertRaisesRegex(ValueError, "prompts compartidos"):
            remote.load_data(self.data_dir)

    def test_rejects_shared_ids(self):
        self.val[0]["id"] = self.train[0]["id"]
        self.save_fixture()
        with self.assertRaisesRegex(ValueError, "IDs compartidos"):
            remote.load_data(self.data_dir)

    def test_rejects_duplicate_ids(self):
        self.train[1]["id"] = self.train[0]["id"]
        self.save_fixture()
        with self.assertRaisesRegex(ValueError, "IDs repetidos"):
            remote.load_data(self.data_dir)

    def test_rejects_missing_or_unknown_labels(self):
        for label in ("unknown", self.classes[1]):
            with self.subTest(label=label):
                self.val[0]["model"] = label
                self.save_fixture()
                with self.assertRaisesRegex(ValueError, "18 clases"):
                    remote.load_data(self.data_dir)

    def test_dataset_alignment_and_inference_without_labels(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                self.texts, self.options = texts, kwargs
                return {"input_ids": [[index, 7] for index in range(len(texts))],
                        "attention_mask": [[1, 1] for _ in texts]}

        tokenizer = Tokenizer()
        mapping = {label: 17 - index for index, label in enumerate(self.classes)}
        dataset = remote.AttributionDataset(self.train, tokenizer, 256, mapping)
        self.assertEqual(tokenizer.texts, [row["text"] for row in self.train])
        self.assertEqual(dataset[0]["labels"], 17)
        self.assertEqual(dataset[1]["labels"], 16)
        self.assertEqual(dataset[1]["input_ids"], [1, 7])
        self.assertEqual(tokenizer.options["max_length"], 256)
        inference = remote.AttributionDataset(self.val, tokenizer, 256)
        self.assertNotIn("labels", inference[0])

    def test_smoke_subset_contains_all_classes(self):
        subset = remote.subset_per_class(self.train, 1)
        self.assertEqual(len(subset), 18)
        self.assertEqual({row["model"] for row in subset}, set(self.classes))

    def test_decodes_using_saved_label_order(self):
        classes = self.classes[::-1]
        logits = np.full((2, 18), -5.0)
        logits[0, 3], logits[1, 11] = 9.0, 8.0
        self.assertEqual(remote.decode_predictions(logits, classes), [classes[3], classes[11]])

    def test_rejects_nonfinite_or_wrong_logits(self):
        with self.assertRaises(FloatingPointError):
            remote.decode_predictions(np.full((1, 18), np.nan), self.classes)
        with self.assertRaises(ValueError):
            remote.decode_predictions(np.ones((1, 17)), self.classes)

    def test_bundle_runs_after_copy_and_from_another_directory(self):
        package = self.root / "copied_package"
        package.mkdir()
        shutil.copy2(SCRIPT, package / SCRIPT.name)
        shutil.copytree(self.data_dir, package / "data")
        result = subprocess.run(
            [sys.executable, str(package / SCRIPT.name), "check-data"],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["train_rows"], 36)
        self.assertEqual(summary["validation_rows"], 18)

    def test_rejects_invalid_cli_parameters(self):
        parser = remote.build_parser()
        for arguments in (
            ["train", "--batch-size", "0"],
            ["train", "--learning-rate", "nan"],
            ["train", "--lora-dropout", "1"],
            ["predict", "--adapter", "example", "--text", "x", "--input", "data.csv"],
        ):
            with self.subTest(arguments=arguments), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(arguments)

    def test_success_log_includes_both_streams_and_summary(self):
        args = remote.build_parser().parse_args(["train", "--output-root", str(self.root / "outputs")])

        def successful_job(args, run_dir):
            print("stdout event")
            print("stderr event", file=sys.stderr)
            remote.LOGGER.info("loss: 0.125")
            return {"validation_metrics": {"balanced_accuracy": 0.5}}

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            run_dir = remote.run_logged(args, successful_job)
        log = (run_dir / "training.log").read_text(encoding="utf-8")
        for text in ("stdout event", "stderr event", "loss: 0.125"):
            self.assertIn(text, log)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["validation_metrics"]["balanced_accuracy"], 0.5)
        self.assertIn("elapsed_seconds", summary)

    def test_failure_records_traceback_and_failed_status(self):
        args = remote.build_parser().parse_args(["smoke", "--output-root", str(self.root / "outputs")])

        def failing_job(args, run_dir):
            raise RuntimeError("simulated GPU failure")

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "simulated GPU"):
                remote.run_logged(args, failing_job)
        run_dir = next((self.root / "outputs").iterdir())
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["error_type"], "RuntimeError")
        self.assertIn("Traceback", (run_dir / "training.log").read_text(encoding="utf-8"))

    def test_gpu_diagnostic_failure_does_not_mask_the_original_error(self):
        def failed_stat():
            raise RuntimeError("driver unavailable")

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True, memory_allocated=failed_stat,
        ))
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertIn("driver unavailable", remote.gpu_memory()["error"])

    def test_empty_prediction_fails_before_loading_the_model(self):
        args = remote.build_parser().parse_args(["predict", "--adapter", "missing", "--text", " "])
        with self.assertRaisesRegex(ValueError, "vacío"):
            remote.run_prediction(args, self.root)

    def test_training_defaults_to_fifty_epochs_and_last_model(self):
        args = remote.build_parser().parse_args(["train"])
        self.assertEqual(args.epochs, 50)
        config = remote.training_config(args)
        self.assertFalse(config["early_stopping"])
        self.assertFalse(config["save_checkpoints"])
        self.assertEqual(config["model_selection"], "last_epoch")
        self.assertEqual(remote.build_parser().parse_args(["train", "--epochs", "3"]).epochs, 3)

    def test_train_and_smoke_default_to_qwen3_32b(self):
        parser = remote.build_parser()
        for command in ("train", "smoke"):
            with self.subTest(command=command):
                self.assertEqual(parser.parse_args([command]).model_id, "Qwen/Qwen3-32B")

    def test_rejects_removed_resume_and_early_stopping_options(self):
        for option, value in (("--resume-from-checkpoint", "old-checkpoint"), ("--patience", "2")):
            with self.subTest(option=option), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    remote.build_parser().parse_args(["train", option, value])

    def test_prediction_rejects_single_layer_adapter_before_loading_model(self):
        adapter = self.root / "adapter"
        remote.write_json(adapter / "attribution_config.json", {
            "schema_version": 1, "trained": True, "classes": self.classes,
        })
        args = remote.build_parser().parse_args(["predict", "--adapter", str(adapter), "--text", "Texto"])
        with self.assertRaisesRegex(ValueError, "remoto5_2"):
            remote.run_prediction(args, self.root)

    def test_prediction_rejects_qwen2_adapters_with_same_head_width(self):
        adapter = self.root / "adapter"
        args = remote.build_parser().parse_args(["predict", "--adapter", str(adapter), "--text", "Texto"])
        for architecture, indices in (
            ("Qwen2LastEightForSequenceClassification", list(range(-8, 0))),
            ("Qwen2EveryEighthForSequenceClassification", list(range(8, 65, 8))),
        ):
            with self.subTest(architecture=architecture):
                remote.write_json(adapter / "attribution_config.json", {
                    "schema_version": 2, "trained": True, "classes": self.classes,
                    "base_model_id": "Qwen/Qwen2.5-32B", "classifier_input_size": 40960,
                    "feature_extraction": {
                        "architecture": architecture, "num_layers": 8, "hidden_states_indices": indices,
                        "token_pooling": "last_non_padding_token",
                        "layer_pooling": "concatenate", "layer_order": "oldest_to_newest",
                        "last_layer_normalization": "final_decoder_norm",
                    },
                })
                with self.assertRaisesRegex(ValueError, "remoto5_2"):
                    remote.run_prediction(args, self.root)


if __name__ == "__main__":
    unittest.main()
