"""Entrenamiento, reanudación y predicción con una caché local de Hugging Face."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

import modelo_pca


# Otras variantes del repositorio también tienen un script llamado entrenar_32b.py.
spec = importlib.util.spec_from_file_location("Qwen_with_PCA_training", Path(__file__).with_name("entrenar_32b.py"))
remote = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = remote
spec.loader.exec_module(remote)


class PipelineTest(unittest.TestCase):
    def test_train_resume_predict_with_same_training_pca(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_id = "test/qwen-pca"
            repo = root / "cache" / "models--test--qwen-pca"
            revision = "a" * 40
            snapshot = repo / "snapshots" / revision
            (repo / "refs").mkdir(parents=True)
            (repo / "refs/main").write_text(revision)
            vocab = {word: i for i, word in enumerate(["[PAD]", "[UNK]", "train", "val", *map(str, range(18))])}
            model = Qwen3Model(Qwen3Config(
                vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=17,
                num_attention_heads=2, num_key_value_heads=2, head_dim=8, pad_token_id=0,
            ))
            model.save_pretrained(snapshot)
            backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
                model_input_names=["input_ids", "attention_mask"],
            )
            tokenizer.save_pretrained(snapshot)
            classes = [f"model-{i}" for i in range(18)]
            splits = {
                split: [{"id": f"{split}-{i}", "prompt_id": split, "text": f"{split} {i}", "model": label}
                        for i, label in enumerate(classes)]
                for split in ("train", "val")
            }
            bundle = remote.DataBundle(splits["train"], splits["val"], classes, {}, {})
            common = ["--device", "cpu", "--cache-dir", str(root / "cache"), "--batch-size", "18"]
            training = [
                "train", *common, "--model-id", model_id, "--offline", "--pca-components", "3",
                "--epochs", "2", "--eval-batch-size", "18", "--gradient-accumulation", "1",
                "--lora-rank", "2",
            ]
            parser = remote.build_parser()
            fit = modelo_pca.fit_layer_pca

            def check_fit_data(base, loader, seed):
                for batch in loader:
                    self.assertTrue(batch["input_ids"][:, 0].eq(vocab["train"]).all())
                return fit(base, loader, seed)

            original = root / "original"
            resumed = root / "resumed"
            with patch.object(remote, "load_data", return_value=bundle):
                with patch.object(modelo_pca, "fit_layer_pca", side_effect=check_fit_data) as fit_once:
                    remote.run_training(parser.parse_args(training), original)
                    fit_once.assert_called_once()
                checkpoint = original / "checkpoints/checkpoint-1"
                args = parser.parse_args([*training, "--resume-from-checkpoint", str(checkpoint)])
                with patch.object(modelo_pca, "fit_layer_pca", side_effect=AssertionError("PCA reajustado")):
                    remote.run_training(args, resumed)

            adapter = resumed / "adapter"
            digest = remote.file_hash(original / remote.PCA_FILE)
            self.assertEqual(digest, remote.file_hash(resumed / remote.PCA_FILE))
            self.assertEqual(digest, remote.file_hash(adapter / remote.PCA_FILE))
            metadata = json.loads((adapter / "attribution_config.json").read_text())
            for record in (metadata, json.loads((resumed / "run_config.json").read_text())):
                self.assertEqual(record["hidden_states_indices"], [8, 16, 17])
                self.assertEqual(record["classifier_input_size"], 9)
                self.assertEqual(record["feature_extraction"], remote.FEATURE_EXTRACTION)
                self.assertNotEqual(record["feature_extraction"], "last_token_last_8_layers_independent_pca_concat")

            validation_input = root / "inputs.csv"
            with validation_input.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["id", "text"], extrasaction="ignore")
                writer.writeheader()
                writer.writerows(splits["val"])
            prediction = parser.parse_args(["predict", *common, "--adapter", str(adapter), "--input", str(validation_input)])
            remote.run_prediction(prediction, root)
            with (resumed / "validation_predictions.csv").open() as handle:
                expected = [(row["id"], row["predicted_model"]) for row in csv.DictReader(handle)]
            with (root / "predictions.csv").open() as handle:
                self.assertEqual([(row["id"], row["model"]) for row in csv.DictReader(handle)], expected)

            metadata["hidden_states_indices"] = [15, 16, 17]
            (adapter / "attribution_config.json").write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                remote.load_prediction_model(prediction)
