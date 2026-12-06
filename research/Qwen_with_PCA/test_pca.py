"""Pruebas de PCA, clasificación y recarga con un Qwen aleatorio pequeño en CPU."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import Qwen3Config

from modelo_pca import (
    Qwen3PCAForSequenceClassification,
    fit_layer_pca,
    last_token_per_layer,
    load_layer_pca,
    save_layer_pca,
    selected_layer_indices,
)


class LayerPCATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)
        self.config = Qwen3Config(
            vocab_size=40, hidden_size=8, intermediate_size=16,
            num_hidden_layers=18, num_attention_heads=2, num_key_value_heads=2, head_dim=4,
            num_labels=3, pad_token_id=0, pca_components=2, use_cache=False,
        )
        self.model = Qwen3PCAForSequenceClassification(self.config)
        rows = []
        for index in range(15):
            tokens = [0, 4, index + 5] if index % 2 else [4, index + 5, 0]
            ids = torch.tensor(tokens)
            rows.append({"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": index % 3})
        self.train_loader = DataLoader(rows, batch_size=4)

    def test_selected_layer_indices_include_final_layer_once(self):
        for depth, expected in (
            (64, [8, 16, 24, 32, 40, 48, 56, 64]),
            (61, [8, 16, 24, 32, 40, 48, 56, 61]),
            (8, [8]),
        ):
            with self.subTest(depth=depth):
                self.assertEqual(list(selected_layer_indices(depth)), expected)

    def test_last_token_excludes_embeddings_unselected_layers_and_padding(self):
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        states = tuple(torch.arange(12).reshape(2, 3, 2) + i * 20 for i in range(65))
        expected = torch.stack([
            torch.stack((states[i][0, 1], states[i][1, 2]))
            for i in [8, 16, 24, 32, 40, 48, 56, 64]
        ], dim=1)
        torch.testing.assert_close(last_token_per_layer(states, mask), expected)
        with self.assertRaises(ValueError):
            last_token_per_layer(states, torch.tensor([[1, 1, 0], [0, 0, 0]]))

    def manual_embeddings(self, batch):
        with torch.no_grad():
            outputs = self.model.model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                output_hidden_states=True, return_dict=True,
            )
        positions = [mask.nonzero()[-1].item() for mask in batch["attention_mask"]]
        return torch.stack([
            outputs.hidden_states[i][torch.arange(len(positions)), positions] for i in [8, 16, 18]
        ], dim=1)

    def test_fits_separate_centered_pcas_and_classifies_in_layer_order(self):
        fit_layer_pca(self.model, self.train_loader, seed=42)
        self.model.eval()
        train_embeddings = torch.cat([self.manual_embeddings(batch) for batch in self.train_loader])
        means = train_embeddings.mean(dim=0)
        torch.testing.assert_close(self.model.pca_means, means)

        held_out = {"input_ids": torch.tensor([[0, 2, 23], [6, 33, 0]]),
                    "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 0]])}
        test_embeddings = self.manual_embeddings(held_out)
        features = []
        for layer, basis in enumerate(self.model.pca_bases):
            _, _, directions = torch.linalg.svd(train_embeddings[:, layer] - means[layer], full_matrices=False)
            leading = directions[:self.config.pca_components]
            # El proyector es el mismo aunque el solver invierta el signo de un eje.
            torch.testing.assert_close(basis.T @ basis, leading.T @ leading, rtol=1e-4, atol=1e-4)
            features.append((test_embeddings[:, layer] - means[layer]) @ basis.T)
        with torch.no_grad():
            expected = self.model.score(torch.cat(features, dim=1))
            actual = self.model(**held_out).logits
        self.assertEqual(list(self.model.layer_indices), [8, 16, 18])
        self.assertEqual(self.model.score.in_features, 3 * self.config.pca_components)
        torch.testing.assert_close(actual, expected)

    def test_lora_receives_gradients_and_saved_projection_reproduces_logits(self):
        fit_layer_pca(self.model, self.train_loader, seed=42)
        initial_weights = copy.deepcopy(self.model.state_dict())
        initial_bases = self.model.pca_bases.clone()
        model = get_peft_model(self.model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=2, lora_alpha=4, target_modules=["v_proj"],
            modules_to_save=["score"],
        ))
        model.train()
        batch = next(iter(self.train_loader))
        loss = model(**batch).loss
        loss.backward()
        for name, parameter in model.named_parameters():
            if "lora_B." in name or (".score." in name and parameter.requires_grad):
                self.assertGreater(parameter.grad.norm().item(), 0.0, name)
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.1)
        optimizer.step()
        self.assertFalse(self.model.pca_bases.requires_grad)
        torch.testing.assert_close(self.model.pca_bases, initial_bases, rtol=0, atol=0)

        model.eval()
        with torch.no_grad():
            expected = model(**batch).logits
        with TemporaryDirectory() as temporary:
            adapter = Path(temporary)
            model.save_pretrained(adapter, save_embedding_layers=False)
            pca_path = adapter / "pca.safetensors"
            save_layer_pca(self.model, pca_path)
            fresh = Qwen3PCAForSequenceClassification(self.config)
            fresh.load_state_dict(initial_weights)
            load_layer_pca(fresh, pca_path)
            torch.testing.assert_close(fresh.pca_means, self.model.pca_means, rtol=0, atol=0)
            torch.testing.assert_close(fresh.pca_bases, initial_bases, rtol=0, atol=0)
            restored = PeftModel.from_pretrained(fresh, adapter).eval()
            with torch.no_grad():
                torch.testing.assert_close(restored(**batch).logits, expected)

    def test_rejects_pca_from_different_layers_even_if_shapes_match(self):
        fit_layer_pca(self.model, self.train_loader, seed=42)
        other_config = Qwen3Config(**{**self.config.to_dict(), "num_hidden_layers": 19, "layer_types": None})
        different_layers = Qwen3PCAForSequenceClassification(other_config)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "pca.safetensors"
            save_layer_pca(self.model, path)
            with self.assertRaises(ValueError):
                load_layer_pca(different_layers, path)
            # El formato original de remoto6 sólo identifica los pesos por su forma.
            save_file({"pca_means": self.model.pca_means, "pca_bases": self.model.pca_bases}, str(path))
            with self.assertRaises(ValueError):
                load_layer_pca(self.model, path)


if __name__ == "__main__":
    unittest.main()
