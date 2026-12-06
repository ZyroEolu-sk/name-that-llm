"""Pruebas CPU del pooling, LoRA y Trainer, sin descargar pesos.

Desde remoto5_2/: conda run -n kaggle python -m unittest test_modelo -v
Se omiten las pruebas que necesitan dependencias no instaladas.
"""

import copy
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_MODEL_DEPS = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))
HAS_PEFT = HAS_MODEL_DEPS and importlib.util.find_spec("peft") is not None

if HAS_MODEL_DEPS:
    import torch
    from transformers import Qwen3Config

    from modelo_cada_ocho_capas import (
        Qwen3EveryEighthForSequenceClassification,
        concatenate_last_token,
    )


def tiny_config(**changes):
    options = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 10,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "num_labels": 18,
        "pad_token_id": 0,
        "eos_token_id": 2,
        "attention_dropout": 0.0,
        "use_cache": False,
        "problem_type": "single_label_classification",
    }
    options.update(changes)
    return Qwen3Config(**options)


def sample_batch():
    return {
        "input_ids": torch.tensor([[3, 4, 5, 0], [6, 7, 8, 9]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
        "labels": torch.tensor([3, 11]),
    }


@unittest.skipUnless(HAS_MODEL_DEPS, "Requiere torch y transformers")
class PoolingTests(unittest.TestCase):
    def test_selects_every_eighth_layer_and_last_valid_token_on_both_sides(self):
        selected = (8, 16, 24, 32, 40, 48, 56, 64)
        states = tuple(
            (torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) + 100 * layer).requires_grad_()
            for layer in range(65)
        )
        mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
        result = concatenate_last_token(states, mask)
        expected = torch.tensor([
            [100 * layer + offset for layer in selected for offset in (3, 4, 5)],
            [100 * layer + offset for layer in selected for offset in (21, 22, 23)],
        ], dtype=torch.float32)
        torch.testing.assert_close(result, expected)
        result.sum().backward()
        expected_gradient = torch.zeros(2, 4, 3)
        expected_gradient[0, 1] = 1
        expected_gradient[1, 3] = 1
        for layer, state in enumerate(states):
            if layer in selected:
                torch.testing.assert_close(state.grad, expected_gradient)
            else:
                self.assertIsNone(state.grad)

    def test_rejects_embedding_plus_fewer_than_eight_layers(self):
        states = tuple(torch.ones(1, 2, 3) for _ in range(8))
        with self.assertRaises(ValueError):
            concatenate_last_token(states, torch.ones(1, 2, dtype=torch.long))

    def test_rejects_any_row_without_real_tokens(self):
        states = tuple(torch.ones(2, 2, 3) for _ in range(9))
        with self.assertRaises(ValueError):
            concatenate_last_token(states, torch.tensor([[1, 0], [0, 0]]))


class TinyModelFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(42)
        self.model = Qwen3EveryEighthForSequenceClassification(tiny_config())


@unittest.skipUnless(HAS_MODEL_DEPS, "Requiere torch y transformers")
class ModelTests(TinyModelFixture):
    def test_logits_use_eighth_and_final_layers_for_ten_layer_model(self):
        self.model.eval()
        batch = sample_batch()
        with torch.no_grad():
            reference = self.model.model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                output_hidden_states=True, return_dict=True,
            )
            features = torch.cat([
                torch.stack((reference.hidden_states[layer][0, 2], reference.hidden_states[layer][1, 3]))
                for layer in (8, 10)
            ], dim=-1)
            expected_logits = self.model.score(features)
            actual = self.model(**batch)
        self.assertEqual(self.model.score.in_features, 2 * 16)
        self.assertEqual(actual.logits.shape, (2, 18))
        self.assertEqual(set(actual.keys()), {"loss", "logits"})
        torch.testing.assert_close(actual.logits, expected_logits)
        torch.testing.assert_close(actual.loss, torch.nn.functional.cross_entropy(expected_logits, batch["labels"]))

    def test_padding_does_not_change_predictions_even_when_pad_equals_eos(self):
        self.model.config.pad_token_id = 2
        self.model.eval()
        with torch.no_grad():
            original = self.model(
                input_ids=torch.tensor([[3, 2, 5]]), attention_mask=torch.tensor([[1, 1, 1]])
            ).logits
            right = self.model(
                input_ids=torch.tensor([[3, 2, 5, 2, 2]]), attention_mask=torch.tensor([[1, 1, 1, 0, 0]])
            ).logits
            left = self.model(
                input_ids=torch.tensor([[2, 2, 3, 2, 5]]), attention_mask=torch.tensor([[0, 0, 1, 1, 1]])
            ).logits
        torch.testing.assert_close(original, right, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(original, left, atol=1e-6, rtol=1e-5)

    def test_model_rejects_fewer_than_eight_decoder_layers(self):
        with self.assertRaises(ValueError):
            Qwen3EveryEighthForSequenceClassification(tiny_config(num_hidden_layers=7))

    def test_explicit_hidden_states_preserves_transformers_inspection(self):
        result = self.model(**sample_batch(), output_hidden_states=True)
        self.assertEqual(len(result.hidden_states), 11)


@unittest.skipUnless(HAS_PEFT, "Requiere torch, transformers y peft")
class PeftTests(TinyModelFixture):
    # Estas pruebas usan un modelo pequeño aleatorio; no acceden a Hugging Face.
    def make_lora(self):
        from peft import LoraConfig, TaskType, get_peft_model

        initial_state = copy.deepcopy(self.model.state_dict())
        model = get_peft_model(self.model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=2, lora_alpha=4, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["score"], bias="none",
        ))
        return model, initial_state

    def test_checkpointed_backward_and_adapter_roundtrip(self):
        from peft import PeftModel
        from safetensors.torch import load_file

        model, initial_state = self.make_lora()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()
        batch = sample_batch()
        loss = model(**batch).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
        for name, value in trainable:
            self.assertIsNotNone(value.grad, name)
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            self.assertTrue("lora_" in name or ".score." in name, name)
        for index in range(10):
            gradients = [
                value.grad.abs().sum().item() for name, value in trainable
                if f".layers.{index}." in name and "lora_B" in name
            ]
            self.assertGreater(sum(gradients), 0, f"No recibe gradiente la capa {index}")
        head = model.base_model.model.score.modules_to_save["default"].weight
        previous_head = head.detach().clone()
        optimizer = torch.optim.AdamW((value for _, value in trainable), lr=0.01)
        optimizer.step()
        self.assertFalse(torch.equal(previous_head, head))
        model.eval()
        inputs = {key: value for key, value in batch.items() if key != "labels"}
        with torch.no_grad():
            expected = model(**inputs).logits
        with TemporaryDirectory() as temporary:
            adapter = Path(temporary) / "adapter"
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            saved = load_file(adapter / "adapter_model.safetensors")
            head_shapes = [tuple(value.shape) for name, value in saved.items() if ".score." in name]
            self.assertEqual(head_shapes, [(18, 32)])
            fresh = Qwen3EveryEighthForSequenceClassification(tiny_config())
            fresh.load_state_dict(initial_state)
            restored = PeftModel.from_pretrained(fresh, adapter, is_trainable=False)
            restored.eval()
            with torch.no_grad():
                actual = restored(**inputs).logits
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_trainer_trains_and_predicts_only_class_logits(self):
        import numpy as np
        from transformers import Trainer, TrainingArguments, default_data_collator

        model, _ = self.make_lora()
        model.enable_input_require_grads()
        batch = sample_batch()
        dataset = [
            {key: value[index % 2] for key, value in batch.items()}
            for index in range(4)
        ]
        before = model.base_model.model.score.modules_to_save["default"].weight.detach().clone()
        with TemporaryDirectory() as temporary:
            args = TrainingArguments(
                output_dir=temporary, max_steps=2, learning_rate=0.01,
                per_device_train_batch_size=2, per_device_eval_batch_size=2,
                gradient_accumulation_steps=1, gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                save_strategy="no", eval_strategy="no", logging_strategy="no",
                use_cpu=True, report_to="none", disable_tqdm=True,
                remove_unused_columns=False, label_names=["labels"],
            )
            trainer = Trainer(
                model=model, args=args, train_dataset=dataset,
                data_collator=default_data_collator,
            )
            trainer.model_accepts_loss_kwargs = False
            result = trainer.train()
            predictions = trainer.predict(dataset)
        self.assertEqual(trainer.state.global_step, 2)
        self.assertTrue(np.isfinite(result.training_loss))
        self.assertIsInstance(predictions.predictions, np.ndarray)
        self.assertEqual(predictions.predictions.shape, (4, 18))
        self.assertTrue(np.isfinite(predictions.predictions).all())
        self.assertFalse(torch.equal(before, model.base_model.model.score.modules_to_save["default"].weight))


if __name__ == "__main__":
    unittest.main()
