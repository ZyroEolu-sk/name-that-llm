"""Historial por época, exportación final y predicción con un modelo local diminuto."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime
import importlib.util
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import entrenar_32b as remote


HAS_DEPS = all(importlib.util.find_spec(name) is not None for name in (
    "torch", "transformers", "peft", "accelerate", "sklearn",
))


@unittest.skipUnless(HAS_DEPS, "Requiere las dependencias de entrenamiento")
class PipelineTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.snapshot = self.root / ("a" * 40)
        config = Qwen3Config(
            vocab_size=8, hidden_size=16, intermediate_size=32,
            num_hidden_layers=16, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=64, pad_token_id=0, eos_token_id=2,
        )
        Qwen3ForCausalLM(config).save_pretrained(self.snapshot)
        backend = Tokenizer(WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "hello": 3, "world": 4},
            unk_token="[UNK]",
        ))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
            eos_token="[EOS]", model_input_names=["input_ids", "attention_mask"],
        )
        tokenizer.save_pretrained(self.snapshot)
        self.classes = [f"model-{index:02d}" for index in range(18)]
        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        files = {}
        for split in ("train", "val"):
            path = self.data_dir / f"{split}.csv"
            rows = [
                {"id": f"{split}-{index}", "prompt_id": f"{split}-prompt",
                 "text": "hello world " * (1 + index % 2), "model": label}
                for index, label in enumerate(self.classes)
            ]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            files[split] = {
                "file": path.name, "sha256": remote.file_hash(path), "rows": 18,
                "prompts": 1, "class_counts": dict.fromkeys(self.classes, 1),
            }
        remote.write_json(self.data_dir / "manifest.json", {
            "schema_version": 1, "classes": self.classes, "files": files,
        })
        self.args = remote.build_parser().parse_args([
            "train", "--model-id", str(self.snapshot), "--offline", "--device", "cpu",
            "--data-dir", str(self.data_dir), "--output-root", str(self.root / "outputs"),
            "--cache-dir", str(self.root / "cache"), "--epochs", "3", "--max-length", "16",
            "--batch-size", "18", "--eval-batch-size", "18", "--gradient-accumulation", "1",
            "--lora-rank", "2", "--lora-alpha", "4", "--lora-dropout", "0",
        ])

    def observed_trainer(self, snapshots, interrupt=False):
        from peft import get_peft_model_state_dict
        from transformers import Trainer, TrainerCallback

        test = self

        class InspectEpoch(TrainerCallback):
            def on_evaluate(self, args, state, control, model=None, **kwargs):
                # El CSV debe estar disponible ya, antes de acabar el entrenamiento.
                run_dir = next((test.root / "outputs").glob("*_train"))
                with (run_dir / "validation_history.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                test.assertEqual(len(rows), int(state.epoch))
                test.assertEqual(float(rows[-1]["epoch"]), state.epoch)
                snapshots.append({
                    name: value.detach().cpu().clone()
                    for name, value in get_peft_model_state_dict(model).items()
                })
                if interrupt:
                    raise RuntimeError("Interrupción de prueba después de evaluar")

        class ObservedTrainer(Trainer):
            def __init__(self, *args, **kwargs):
                kwargs["callbacks"] = [*kwargs.get("callbacks", []), InspectEpoch()]
                super().__init__(*args, **kwargs)

        return ObservedTrainer

    def assert_no_checkpoints(self, run_dir):
        self.assertFalse((run_dir / "checkpoints").exists())
        self.assertEqual(list(run_dir.rglob("checkpoint-*")), [])
        for filename in ("optimizer.pt", "scheduler.pt", "trainer_state.json"):
            self.assertEqual(list(run_dir.rglob(filename)), [])

    def test_classifier_loads_decoder_weights_from_qwen3_causal_checkpoint(self):
        import torch
        from modelo_cada_ocho_capas import Qwen3EveryEighthForSequenceClassification
        from safetensors.torch import load_file

        model, loading = Qwen3EveryEighthForSequenceClassification.from_pretrained(
            self.snapshot, num_labels=18, local_files_only=True, output_loading_info=True,
        )
        self.assertEqual(set(loading["missing_keys"]), {"score.weight"})
        checkpoint = load_file(self.snapshot / "model.safetensors")
        for name, value in model.model.state_dict().items():
            torch.testing.assert_close(value, checkpoint["model." + name], rtol=0, atol=0)

    def test_three_epochs_export_last_weights_despite_decreasing_accuracy(self):
        import torch
        from safetensors.torch import load_file

        snapshots = []
        with patch("huggingface_hub.snapshot_download", return_value=str(self.snapshot)), \
                patch("sklearn.metrics.balanced_accuracy_score", side_effect=[0.9, 0.6, 0.2, 0.2]), \
                patch("transformers.Trainer", self.observed_trainer(snapshots)), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            run_dir = remote.run_logged(self.args, remote.run_training)
        self.assert_no_checkpoints(run_dir)
        with (run_dir / "validation_history.csv").open() as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(set(reader.fieldnames), {"epoch", "step", "balanced_accuracy", "timestamp_utc"})
            history = list(reader)
        self.assertEqual([float(row["epoch"]) for row in history], [1.0, 2.0, 3.0])
        self.assertEqual([int(row["step"]) for row in history], [1, 2, 3])
        self.assertEqual([float(row["balanced_accuracy"]) for row in history], [0.9, 0.6, 0.2])
        for row in history:
            self.assertIsNotNone(datetime.fromisoformat(row["timestamp_utc"]).tzinfo)
        adapter = run_dir / "adapter"
        self.assertEqual(len(snapshots), 3)
        saved = load_file(adapter / "adapter_model.safetensors")
        self.assertEqual(set(saved), set(snapshots[-1]))
        for name, value in saved.items():
            torch.testing.assert_close(value, snapshots[-1][name], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(value, snapshots[0][name]) for name, value in saved.items()))
        metadata = json.loads((adapter / "attribution_config.json").read_text())
        self.assertEqual(metadata["feature_extraction"], remote.feature_extraction_config(16))
        self.assertEqual(metadata["feature_extraction"]["hidden_states_indices"], [8, 16])
        self.assertEqual(metadata["feature_extraction"]["architecture"], "Qwen3EveryEighthForSequenceClassification")
        self.assertEqual(metadata["classifier_input_size"], 32)
        self.assertEqual(metadata["schema_version"], 2)
        self.assertEqual(metadata["classes"], self.classes)
        self.assertEqual(metadata["model_selection"], "last_epoch")
        self.assertEqual(metadata["completed_epochs"], 3)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["model_selection"], "last_epoch")
        self.assertEqual(summary["completed_epochs"], 3)
        self.assertFalse(summary["checkpoints_saved"])
        prediction_args = remote.build_parser().parse_args([
            "predict", "--adapter", str(adapter), "--input", str(self.data_dir / "val.csv"),
            "--batch-size", "18", "--device", "cpu", "--output-root", str(self.root / "outputs"),
        ])
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            prediction_dir = remote.run_logged(prediction_args, remote.run_prediction)
        with (run_dir / "validation_predictions.csv").open() as handle:
            expected = [row["predicted_model"] for row in csv.DictReader(handle)]
        with (prediction_dir / "predictions.csv").open() as handle:
            actual = [row["model"] for row in csv.DictReader(handle)]
        self.assertEqual(actual, expected)

    def test_epoch_history_survives_interruption_before_model_export(self):
        snapshots = []
        with patch("huggingface_hub.snapshot_download", return_value=str(self.snapshot)), \
                patch("transformers.Trainer", self.observed_trainer(snapshots, interrupt=True)), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Interrupción de prueba"):
                remote.run_logged(self.args, remote.run_training)
        run_dir = next((self.root / "outputs").iterdir())
        with (run_dir / "validation_history.csv").open() as handle:
            history = list(csv.DictReader(handle))
        self.assertEqual(len(history), 1)
        self.assertEqual(float(history[0]["epoch"]), 1.0)
        self.assertFalse((run_dir / "adapter").exists())
        self.assert_no_checkpoints(run_dir)
        self.assertEqual(json.loads((run_dir / "summary.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
