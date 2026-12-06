"""Pruebas autónomas CPU: datos, aislamiento del paquete y ajuste selectivo.

Desde la carpeta del experimento: conda run -n kaggle python -m unittest discover -s . -p 'test_*.py' -v
Las pruebas de gradientes necesitan torch y transformers, pero nunca descargan pesos.
No sustituyen la prueba smoke de Unsloth en la GPU de destino.
"""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import csv
from datetime import datetime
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


SCRIPT = Path(__file__).resolve().with_name("entrenar_14b.py")
SPEC = importlib.util.spec_from_file_location("remote3_training", SCRIPT)
remote = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = remote
SPEC.loader.exec_module(remote)

TRAINABLE_INDICES = list(range(2, 10))
TRAINABLE_PREFIXES = tuple(f"model.layers.{index}." for index in TRAINABLE_INDICES) + ("score.",)
TRAINABLE_GROUPS = [f"model.layers.{index}" for index in TRAINABLE_INDICES] + ["score"]


class PackageTests(unittest.TestCase):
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

    def test_csv_preserves_original_text_and_ids(self):
        bundle = remote.load_data(self.data_dir)
        self.assertEqual(bundle.train, self.train)
        self.assertEqual(bundle.val, self.val)
        self.assertEqual(bundle.classes, self.classes)

    def test_modified_data_rejected(self):
        with (self.data_dir / "train.csv").open("a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            remote.load_data(self.data_dir)

    def test_overlapping_prompts_rejected_even_with_valid_hash(self):
        self.val[0]["prompt_id"] = self.train[0]["prompt_id"]
        self.save_fixture()
        with self.assertRaisesRegex(ValueError, "prompts compartidos"):
            remote.load_data(self.data_dir)

    def test_duplicate_ids_rejected(self):
        self.train[1]["id"] = self.train[0]["id"]
        self.save_fixture()
        with self.assertRaisesRegex(ValueError, "IDs repetidos"):
            remote.load_data(self.data_dir)

    def test_unknown_labels_rejected(self):
        self.val[0]["model"] = "unknown"
        self.save_fixture()
        with self.assertRaisesRegex(ValueError, "18 clases"):
            remote.load_data(self.data_dir)

    def test_tokenization_preserves_label_order(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                self.texts = texts
                self.options = kwargs
                return {"input_ids": [[index, 7] for index in range(len(texts))],
                        "attention_mask": [[1, 1] for _ in texts]}

        tokenizer = Tokenizer()
        mapping = {label: 17 - index for index, label in enumerate(self.classes)}
        dataset = remote.AttributionDataset(self.train, tokenizer, 256, mapping)
        self.assertEqual(tokenizer.texts, [row["text"] for row in self.train])
        self.assertEqual(dataset[0]["labels"], 17)
        self.assertEqual(dataset[1]["labels"], 16)
        self.assertEqual(tokenizer.options["max_length"], 256)
        self.assertNotIn("labels", remote.AttributionDataset(self.val, tokenizer, 256)[0])

    def test_copied_package_runs_without_parent_or_dependencies(self):
        package = self.root / "copied_package"
        package.mkdir()
        shutil.copy2(SCRIPT, package / SCRIPT.name)
        shutil.copytree(self.data_dir, package / "data")
        result = subprocess.run(
            [sys.executable, "-S", str(package / SCRIPT.name), "check-data"],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["train_rows"], 36)
        self.assertEqual(summary["validation_rows"], 18)

    def test_default_model_and_removed_lora_arguments(self):
        parser = remote.build_parser()
        args = parser.parse_args(["train"])
        self.assertEqual(args.model_id, "Qwen/Qwen2.5-14B")
        self.assertEqual(args.epochs, 50)
        self.assertFalse(hasattr(args, "patience"))
        self.assertEqual(remote.training_config(args)["train_last_decoder_layers"], 8)
        self.assertFalse(any("lora" in name for name in vars(args)))
        for arguments in (
            ["train", "--batch-size", "0"],
            ["train", "--learning-rate", "nan"],
            ["train", "--lora-rank", "16"],
            ["train", "--patience", "2"],
            ["predict", "--model-dir", "example", "--text", "x", "--input", "data.csv"],
        ):
            with self.subTest(arguments=arguments), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(arguments)

    def test_failure_writes_log_and_summary(self):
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

    def test_empty_prediction_rejected_without_model_load(self):
        args = remote.build_parser().parse_args(["predict", "--model-dir", "missing", "--text", " "])
        with self.assertRaisesRegex(ValueError, "vacío"):
            remote.run_prediction(args, self.root)

    def test_resume_cli_argument_is_rejected(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            remote.build_parser().parse_args(["train", "--resume-from-checkpoint", "old/checkpoint-2"])


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "Requiere torch y transformers para Qwen diminuto CPU")
class SelectiveTrainingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import AutoModelForSequenceClassification, Qwen2Config

        self.torch = torch
        torch.manual_seed(42)
        torch.set_num_threads(1)
        config = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=10, num_attention_heads=4, num_key_value_heads=2,
            num_labels=18, pad_token_id=0, use_cache=False, attention_dropout=0.0,
        )
        # Igual que from_pretrained: pesos BF16 y buffers RoPE FP32 nativos.
        self.model = AutoModelForSequenceClassification.from_config(config, dtype=torch.bfloat16)
        self.model.gradient_checkpointing_enable()
        self.model.enable_input_require_grads()
        self.audit = remote.configure_trainable_layers(self.model)
        self.names = self.audit["trainable_names"]
        self.batch = {
            "input_ids": torch.tensor([[3, 9, 7, 5, 0], [4, 2, 8, 9, 6]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
            "labels": torch.tensor([1, 5]),
        }

    def forward(self, model=None, **inputs):
        with self.torch.autocast("cpu", dtype=self.torch.bfloat16):
            return (model or self.model)(**(inputs or self.batch))

    def test_exact_scope_disables_embedding_hook_and_checkpointing(self):
        torch = self.torch
        self.assertEqual(self.audit["decoder_layer_indices"], TRAINABLE_INDICES)
        expected = {name for name, _ in self.model.named_parameters()
                    if name.startswith(TRAINABLE_PREFIXES)}
        self.assertEqual(set(self.names), expected)
        self.assertFalse(self.model.is_gradient_checkpointing)
        self.assertFalse(self.model.get_input_embeddings()(self.batch["input_ids"]).requires_grad)
        self.assertTrue(all(parameter.dtype == torch.float32
                            for _, parameter in self.model.named_parameters() if parameter.requires_grad))
        self.assertLess(self.audit["trainable_parameters"], self.audit["total_parameters"])

    def test_optimizer_changes_only_final_blocks_and_head(self):
        torch = self.torch
        before = {name: parameter.detach().clone() for name, parameter in self.model.named_parameters()}
        prefix_requires_grad = []
        handle = self.model.model.layers[1].register_forward_hook(
            lambda _module, _inputs, output: prefix_requires_grad.append(output[0].requires_grad)
        )
        optimizer = torch.optim.AdamW(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=1e-3, foreach=False,
        )
        loss = self.forward().loss
        loss.backward()
        handle.remove()
        gradients = remote.gradient_audit(self.model, self.names)
        self.assertEqual(set(gradients), set(TRAINABLE_GROUPS))
        self.assertEqual(prefix_requires_grad, [False])
        optimizer.step()
        changed = set()
        for name, parameter in self.model.named_parameters():
            if not torch.equal(before[name], parameter):
                changed.add(name)
            if name not in self.names:
                self.assertIsNone(parameter.grad, name)
                self.assertTrue(torch.equal(before[name], parameter), name)
        for prefix in TRAINABLE_PREFIXES:
            self.assertTrue(any(name.startswith(prefix) for name in changed), prefix)
        self.assertTrue(changed.issubset(set(self.names)))

    def test_model_with_fewer_than_eight_decoder_blocks_is_rejected(self):
        from transformers import Qwen2Config, Qwen2ForSequenceClassification

        config = self.model.config.to_dict()
        config["num_hidden_layers"] = 7
        config["layer_types"] = ["full_attention"] * 7
        model = Qwen2ForSequenceClassification(Qwen2Config.from_dict(config)).to(dtype=self.torch.bfloat16)
        with self.assertRaises(ValueError):
            remote.configure_trainable_layers(model)

    def test_qwen_14b_architecture_scope_and_memory_without_allocating_weights(self):
        from transformers import Qwen2Config, Qwen2ForSequenceClassification

        config = Qwen2Config(
            vocab_size=152064, hidden_size=5120, intermediate_size=13824,
            num_hidden_layers=48, num_attention_heads=40, num_key_value_heads=8,
            num_labels=18, pad_token_id=0, tie_word_embeddings=False, use_cache=False,
        )
        with self.torch.device("meta"):
            model = Qwen2ForSequenceClassification(config).to(dtype=self.torch.bfloat16)
        audit = remote.configure_trainable_layers(model)
        self.assertEqual(audit["decoder_layer_indices"], list(range(40, 48)))
        self.assertEqual(audit["trainable_parameters"], 2_202_241_024)
        self.assertEqual(audit["total_parameters"], 13_991_558_144)
        self.assertAlmostEqual(audit["estimated_static_gib"], 54.7753, places=4)
        self.assertTrue(all(parameter.is_meta for parameter in model.parameters()))

    def test_freezing_assertion_catches_accidental_unfreeze(self):
        self.model.model.layers[0].requires_grad_(True)
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            remote.assert_trainable_scope(self.model, self.names)

    def test_gradient_audit_rejects_missing_nonfinite_and_frozen_grads(self):
        torch = self.torch
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            remote.gradient_audit(self.model, self.names)
        self.forward().loss.backward()
        parameter = next(parameter for parameter in self.model.parameters() if parameter.requires_grad)
        previous = parameter.grad.clone()
        parameter.grad.fill_(float("nan"))
        with self.assertRaises((ValueError, RuntimeError, AssertionError, FloatingPointError)):
            remote.gradient_audit(self.model, self.names)
        parameter.grad.copy_(previous)
        frozen = self.model.model.embed_tokens.weight
        frozen.grad = torch.zeros_like(frozen)
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            remote.gradient_audit(self.model, self.names)

    def test_fp32_conversion_is_limited_to_trainable_parameters(self):
        torch = self.torch
        self.model.to(dtype=torch.bfloat16)
        remote.configure_trainable_layers(self.model)
        for name, parameter in self.model.named_parameters():
            self.assertEqual(parameter.dtype, torch.float32 if name in self.names else torch.bfloat16, name)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = self.model(**self.batch).loss
        loss.backward()
        remote.gradient_audit(self.model, self.names)

    def test_unsloth_fp32_norms_are_returned_to_bf16_when_frozen(self):
        torch = self.torch
        for name, parameter in self.model.named_parameters():
            if "norm" in name:
                parameter.data = parameter.data.float()
        remote.configure_trainable_layers(self.model)
        for name, parameter in self.model.named_parameters():
            self.assertEqual(parameter.dtype, torch.float32 if name in self.names else torch.bfloat16, name)

    def test_global_fp32_upcast_is_rejected(self):
        self.model.float()
        with self.assertRaisesRegex(ValueError, "BF16"):
            remote.configure_trainable_layers(self.model)

    def test_complete_model_save_reload_preserves_predictions(self):
        torch = self.torch
        from transformers import AutoModelForSequenceClassification

        optimizer = torch.optim.AdamW(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad], lr=1e-3,
        )
        self.forward().loss.backward()
        optimizer.step()
        self.model.eval()
        inputs = {key: value for key, value in self.batch.items() if key != "labels"}
        with torch.no_grad():
            expected = self.forward(**inputs).logits
        for shard_size in ("5GB", "10KB"):
            with self.subTest(shard_size=shard_size), TemporaryDirectory() as directory:
                self.model.save_pretrained(directory, safe_serialization=True, max_shard_size=shard_size)
                restored = AutoModelForSequenceClassification.from_pretrained(
                    directory, local_files_only=True, dtype=torch.bfloat16,
                )
                audit = remote.configure_trainable_layers(restored)
                remote.restore_trainable_weights(restored, Path(directory), audit["trainable_names"])
                for name, parameter in restored.named_parameters():
                    torch.testing.assert_close(parameter, self.model.get_parameter(name), rtol=0, atol=0)
                restored.eval()
                with torch.no_grad():
                    actual = self.forward(restored, **inputs).logits
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)


@unittest.skipUnless(
    HAS_TORCH and HAS_TRANSFORMERS and importlib.util.find_spec("accelerate") is not None
    and importlib.util.find_spec("sklearn") is not None,
    "Requiere torch, transformers, accelerate y scikit-learn para integración CPU",
)
class TrainingIntegrationTests(unittest.TestCase):
    """Ejecuta Trainer real; sustituye solo descarga, Unsloth y acceso CUDA.

No certifica los parches/kernels de Unsloth: eso lo comprueba smoke en GPU.
"""

    save_fixture = PackageTests.save_fixture

    def setUp(self):
        PackageTests.setUp(self)
        import torch
        import transformers
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForSequenceClassification

        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.snapshot = self.root / ("a" * 40)
        self.snapshot.mkdir()
        tokenizer_impl = Tokenizer(WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "Hello": 2, "WORLD": 3, "Document": 4, "Validation": 5},
            unk_token="[UNK]",
        ))
        tokenizer_impl.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer_impl, unk_token="[UNK]", pad_token="[PAD]",
            model_input_names=["input_ids", "attention_mask"],
        )
        tokenizer.save_pretrained(self.snapshot)
        config = Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=10, num_attention_heads=4, num_key_value_heads=2,
            num_labels=18, pad_token_id=0, use_cache=False,
        )
        Qwen2ForSequenceClassification(config).to(dtype=torch.bfloat16).save_pretrained(self.snapshot)

        class FakeFastModel:
            @staticmethod
            def from_pretrained(model_name, **kwargs):
                model = Qwen2ForSequenceClassification.from_pretrained(
                    model_name, dtype=kwargs["dtype"], num_labels=kwargs["num_labels"],
                    id2label=kwargs["id2label"], label2id=kwargs["label2id"], local_files_only=True,
                )
                return model, tokenizer

            @staticmethod
            def for_training(model, **kwargs):
                model.train()

        original_training_arguments = transformers.TrainingArguments

        def cpu_training_arguments(**kwargs):
            kwargs.update(use_cpu=True, dataloader_pin_memory=False)
            return original_training_arguments(**kwargs)

        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.dict(sys.modules, {"unsloth": SimpleNamespace(FastModel=FakeFastModel)}))
        actual_version = remote.importlib.metadata.version
        stack.enter_context(patch("importlib.metadata.version", side_effect=lambda name:
            "cpu-test-double" if name in ("unsloth", "unsloth_zoo") else actual_version(name)))
        stack.enter_context(patch("huggingface_hub.snapshot_download", return_value=str(self.snapshot)))
        stack.enter_context(patch.object(remote, "require_cuda", return_value=torch.bfloat16))
        stack.enter_context(patch("torch.cuda.reset_peak_memory_stats"))
        stack.enter_context(patch("torch.cuda.get_device_name", return_value="CPU fixture"))
        stack.enter_context(patch("torch.cuda.get_device_properties", return_value=SimpleNamespace(total_memory=80 * 2**30)))
        stack.enter_context(patch("transformers.TrainingArguments", side_effect=cpu_training_arguments))

    def arguments(self, command, *extra):
        return remote.build_parser().parse_args([
            command, "--data-dir", str(self.data_dir), "--max-length", "16",
            "--batch-size", "18", "--eval-batch-size", "18", "--epochs", "2",
            "--gradient-accumulation", "1", "--warmup-ratio", "0",
            *extra,
        ])

    def execute(self, name, args):
        run_dir = self.root / name
        run_dir.mkdir()
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            result = remote.run_training(args, run_dir)
        audit = json.loads((run_dir / "gradient_audit.json").read_text())
        self.assertEqual(audit["updated_groups"], TRAINABLE_GROUPS)
        config = json.loads((run_dir / "run_config.json").read_text())
        self.assertEqual(config["training"]["train_last_decoder_layers"], 8)
        self.assertEqual(config["training"]["model_selection"], "last_epoch")
        self.assertFalse(config["training"]["early_stopping"])
        self.assertEqual(config["decoder_layer_indices"], TRAINABLE_INDICES)
        self.assertFalse(any(path.is_dir() for path in run_dir.rglob("checkpoint*")))
        for pattern in ("optimizer.pt", "scheduler.pt", "rng_state*.pth", "trainer_state.json"):
            self.assertEqual(list(run_dir.rglob(pattern)), [], pattern)
        return run_dir, result

    def test_smoke_really_updates_weights_without_exporting(self):
        directory, result = self.execute("smoke", self.arguments("smoke"))
        self.assertTrue(result["smoke_only"])
        self.assertFalse((directory / "model").exists())
        self.assertEqual(result["train_metrics"]["train_loss"] >= 0, True)
        self.assertTrue((directory / "validation_predictions.csv").is_file())
        self.assertFalse((directory / "validation_history.json").exists())
        self.assertFalse((directory / "validation_history.csv").exists())

    def test_training_exports_last_epoch_and_persists_each_validation_without_checkpoints(self):
        import torch
        import transformers
        from safetensors.torch import load_file

        original_trainer = transformers.Trainer
        observed_epochs = []
        first_weights, last_weights = {}, {}
        scores = [0.8, 0.7, 0.6, 0.5]
        test = self

        class ObserveEpochCallback(transformers.TrainerCallback):
            def on_evaluate(self, args, state, control, model=None, **kwargs):
                observed_epochs.append(state.epoch)
                if state.epoch in (1, 4):
                    snapshot = first_weights if state.epoch == 1 else last_weights
                    snapshot.update({name: parameter.detach().cpu().clone()
                                     for name, parameter in model.named_parameters() if parameter.requires_grad})
                directory = Path(args.output_dir)
                # Este callback corre después del de producción: los archivos ya
                # deben existir al finalizar cada época, no solo al exportar.
                history = json.loads((directory / "validation_history.json").read_text())
                with (directory / "validation_history.csv").open(newline="", encoding="utf-8") as handle:
                    csv_history = list(csv.DictReader(handle))
                test.assertEqual(len(history), len(observed_epochs))
                test.assertEqual(len(csv_history), len(observed_epochs))
                test.assertEqual([entry["balanced_accuracy"] for entry in history], scores[:len(history)])
                test.assertEqual([float(entry["balanced_accuracy"]) for entry in csv_history], scores[:len(history)])

        def tracked_trainer(*args, **kwargs):
            kwargs["callbacks"] = [*kwargs["callbacks"], ObserveEpochCallback()]
            return original_trainer(*args, **kwargs)

        with patch("transformers.Trainer", side_effect=tracked_trainer), patch(
            "sklearn.metrics.balanced_accuracy_score", side_effect=[*scores, 0.6],
        ) as score_mock:
            directory, result = self.execute("train", self.arguments(
                "train", "--epochs", "4", "--warmup-ratio", "0.25",
            ))
        self.assertEqual(score_mock.call_count, 5)
        self.assertFalse(result["smoke_only"])
        self.assertEqual(observed_epochs, [1, 2, 3, 4])
        self.assertEqual(result["completed_epochs"], 4)
        self.assertEqual(result["model_selection"], "last_epoch")
        self.assertFalse(any(key.startswith("best_") for key in result))
        self.assertEqual(result["validation_metrics"]["validation_balanced_accuracy"], 0.6)
        self.assertTrue((directory / "model/model.safetensors").is_file())
        exported_weights = load_file(directory / "model/model.safetensors")
        self.assertTrue(any(not torch.equal(first_weights[name], last_weights[name]) for name in first_weights))
        for name, expected in last_weights.items():
            torch.testing.assert_close(exported_weights[name], expected, rtol=0, atol=0)
        history = json.loads((directory / "validation_history.json").read_text())
        with (directory / "validation_history.csv").open(newline="", encoding="utf-8") as handle:
            csv_history = list(csv.DictReader(handle))
        self.assertEqual([entry["epoch"] for entry in history], [1, 2, 3, 4])
        self.assertEqual([entry["step"] for entry in history], [2, 4, 6, 8])
        self.assertEqual([entry["balanced_accuracy"] for entry in history], scores)
        self.assertEqual([float(entry["epoch"]) for entry in csv_history], [1, 2, 3, 4])
        self.assertEqual([int(entry["step"]) for entry in csv_history], [2, 4, 6, 8])
        self.assertEqual([float(entry["balanced_accuracy"]) for entry in csv_history], scores)
        self.assertEqual([entry["timestamp_utc"] for entry in history],
                         [entry["timestamp_utc"] for entry in csv_history])
        timestamps = [datetime.fromisoformat(entry["timestamp_utc"]) for entry in history]
        self.assertTrue(all(timestamp.utcoffset().total_seconds() == 0 for timestamp in timestamps))
        self.assertEqual(timestamps, sorted(timestamps))
        metadata = json.loads((directory / "model/attribution_config.json").read_text())
        self.assertEqual(metadata["classes"], self.classes)
        self.assertEqual(metadata["model_selection"], "last_epoch")
        self.assertEqual(metadata["completed_epochs"], 4)
        self.assertFalse(any(key.startswith("best_") for key in metadata))
        self.assertEqual(metadata["method"], "unsloth_direct_last_eight_decoder_layers_and_score")
        self.assertEqual(metadata["training"]["train_last_decoder_layers"], 8)
        self.assertEqual(metadata["decoder_layer_indices"], TRAINABLE_INDICES)
        self.assertTrue(all(name.startswith(TRAINABLE_PREFIXES) for name in metadata["trainable_names"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
