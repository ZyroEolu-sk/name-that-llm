"""Small CPU-only checks; no pretrained weights, network or GPU are required."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


# The classical baseline remains usable without installing transformer packages.
_missing = [name for name in ("torch", "transformers", "numpy", "pandas", "sklearn")
            if importlib.util.find_spec(name) is None]
if _missing:
    raise unittest.SkipTest("Optional transformer dependencies missing: " + ", ".join(_missing))

import numpy as np
import pandas as pd
import torch

from tools import transformer_attribution as attribution


class _Tokenizer:
    """Artificial vocabulary with explicit start/end tokens for truncation tests."""

    def __call__(self, texts, truncation=False, padding=False, max_length=None):
        result = []
        for text in texts:
            words = list(range(1, len(text.split()) + 1))
            if truncation:
                words = words[:max_length - 2]
            result.append([101, *words, 102])
        return {"input_ids": result, "attention_mask": [[1] * len(ids) for ids in result]}

    def pad(self, records, padding=True, pad_to_multiple_of=8, return_tensors="pt"):
        length = max(len(record["input_ids"]) for record in records)
        length = ((length + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        return {key: torch.tensor([record[key] + [0] * (length - len(record[key])) for record in records])
                for key in ("input_ids", "attention_mask")}


class _Model(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        values = (input_ids * attention_mask).sum(dim=1).float()
        return SimpleNamespace(logits=torch.stack([values, -values], dim=1))


class InferenceTests(unittest.TestCase):
    def _checkpoint(self):
        return _Model(), _Tokenizer(), {"classes": ["a", "b"], "max_length": 8}

    def test_single_string_is_one_document_and_matches_list(self):
        with patch.object(attribution, "_load_checkpoint", side_effect=lambda _: self._checkpoint()), \
             patch.object(attribution, "_release_gpu"), \
             patch.object(torch.cuda, "is_available", return_value=False):
            scalar, classes = attribution.predict_checkpoint("unused", "One complete document.", device="cpu")
            batch, batch_classes = attribution.predict_checkpoint("unused", ["One complete document."], device="cpu")
        self.assertEqual(scalar.shape, (1, 2))
        np.testing.assert_array_equal(scalar, batch)
        self.assertEqual(classes, batch_classes)

    def test_invalid_inputs_fail_before_loading_weights(self):
        with patch.object(attribution, "_load_checkpoint") as load:
            for value in (None, 42):
                with self.subTest(value=value), self.assertRaisesRegex(TypeError, "texts must be"):
                    attribution.predict_checkpoint("unused", value)
            for value in ("", "   ", ["valid", None]):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-empty string"):
                    attribution.predict_checkpoint("unused", value)
            load.assert_not_called()

    def test_empty_batch_has_correct_class_dimension(self):
        with patch.object(attribution, "_load_checkpoint", side_effect=lambda _: self._checkpoint()), \
             patch.object(attribution, "_release_gpu"):
            logits, classes = attribution.predict_checkpoint("unused", [], device="cpu")
        self.assertEqual(logits.shape, (0, 2))
        self.assertEqual(classes, ["a", "b"])


class TrainingGuardTests(unittest.TestCase):
    def _frame(self, prefix, prompt):
        return pd.DataFrame([
            {"id": f"{prefix}-{label}", "prompt_id": prompt, "text": f"Text from {label}.", "model": label}
            for label in ("a", "b")
        ])

    def test_prompt_and_id_overlap_rejected_before_loading_or_writing(self):
        train = self._frame("train", "training-prompt")
        cases = [
            (self._frame("validation", "training-prompt"), "prompt_id"),
            (self._frame("train", "different-prompt"), "id"),
        ]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(attribution.AutoTokenizer, "from_pretrained") as load, \
             patch.object(attribution, "_release_gpu"):
            output = Path(tmp) / "never-created"
            config = attribution.TrainConfig("missing-local-model")
            for validation, column in cases:
                with self.subTest(column=column), self.assertRaisesRegex(ValueError, f"overlap in {column}"):
                    attribution.train_model(train, validation, config, output, ["a", "b"])
            load.assert_not_called()
            self.assertFalse(output.exists())

    def test_missing_training_class_rejected(self):
        train = self._frame("train", "p").iloc[:1]
        with patch.object(attribution, "_release_gpu"), self.assertRaisesRegex(ValueError, "Every class"):
            attribution.train_model(train, None, attribution.TrainConfig("unused"), "unused", ["a", "b"])

    def test_long_document_truncation_keeps_end_marker_and_counts_documents(self):
        dataset = attribution._TextDataset(
            _Tokenizer(), ["one two three four five six", "short"], max_length=5, labels=[1, 0],
        )
        self.assertEqual(dataset.truncated, 1)
        self.assertEqual(len(dataset[0]["input_ids"]), 5)
        self.assertEqual(dataset[0]["input_ids"][-1], 102)
        self.assertEqual(dataset[1]["input_ids"], [101, 1, 102])
        self.assertEqual(dataset[0]["labels"], 1)


class PromptBatchSamplerTests(unittest.TestCase):
    def setUp(self):
        # Interleaved groups, including a shorter group: preserve all rows once.
        self.prompt_ids = [f"prompt-{index % 7}" for index in range(20)]

    def test_complete_prompt_batches_cover_every_row_exactly_once(self):
        sampler = attribution._PromptBatchSampler(self.prompt_ids, seed=42)
        batches = list(sampler)
        flattened = [index for batch in batches for index in batch]
        self.assertEqual(len(sampler), len(set(self.prompt_ids)))
        self.assertEqual(sorted(flattened), list(range(len(self.prompt_ids))))
        self.assertEqual(len(flattened), len(set(flattened)))
        for batch in batches:
            prompt = self.prompt_ids[batch[0]]
            self.assertEqual({self.prompt_ids[index] for index in batch}, {prompt})
            self.assertEqual(batch, [index for index, value in enumerate(self.prompt_ids) if value == prompt])

    def test_epoch_order_changes_and_is_reproducible_without_global_rng(self):
        first = attribution._PromptBatchSampler(self.prompt_ids, seed=42)
        second = attribution._PromptBatchSampler(self.prompt_ids, seed=42)
        observed = []
        for epoch in (0, 1, 2):
            first.set_epoch(epoch)
            second.set_epoch(epoch)
            batches = list(first)
            # Consuming the process RNG must not affect a seed/epoch permutation.
            torch.rand(31)
            self.assertEqual(batches, list(second))
            self.assertEqual(batches, list(first))
            observed.append(batches)
        self.assertNotEqual(observed[0], observed[1])
        self.assertNotEqual(observed[1], observed[2])

    def test_loader_ignores_row_batch_size_and_never_emits_prompt_ids(self):
        tokenizer = _Tokenizer()
        dataset = attribution._TextDataset(
            tokenizer, [f"Document {index}" for index in range(20)],
            max_length=16, labels=list(range(20)),
        )
        sampler = attribution._PromptBatchSampler(self.prompt_ids, seed=42)
        with patch.object(torch.cuda, "is_available", return_value=False):
            batches = list(attribution._loader(
                dataset, tokenizer, batch_size=1, shuffle=True, batch_sampler=sampler,
            ))
        self.assertEqual(len(batches), 7)
        for batch in batches:
            self.assertEqual(set(batch), {"input_ids", "attention_mask", "labels"})
            rows = batch["labels"].tolist()
            self.assertIn(len(rows), (2, 3))
            self.assertEqual(len({self.prompt_ids[index] for index in rows}), 1)

    def test_missing_or_empty_prompt_ids_fail_before_loading_or_writing(self):
        frame = pd.DataFrame({
            "text": ["Text a", "Text b"], "model": ["a", "b"], "prompt_id": ["p", "p"],
        })
        cases = [frame.drop(columns="prompt_id"), frame.assign(prompt_id=["p", " "]),
                 frame.assign(prompt_id=["p", None])]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(attribution.AutoTokenizer, "from_pretrained") as load_tokenizer, \
             patch.object(attribution, "_base_model") as load_model, \
             patch.object(attribution, "_release_gpu"):
            output = Path(tmp) / "never-created"
            config = attribution.TrainConfig("unused", prompt_batches=True)
            for index, training in enumerate(cases):
                with self.subTest(case=index), self.assertRaisesRegex(ValueError, "prompt_id"):
                    attribution.train_model(training, None, config, output, ["a", "b"])
            load_tokenizer.assert_not_called()
            load_model.assert_not_called()
            self.assertFalse(output.exists())


class OptimizerGroupTests(unittest.TestCase):
    def _parameters(self):
        return [
            ("deberta.encoder.layer.0.attention.self.query_proj.weight", torch.nn.Parameter(torch.ones(2, 2))),
            ("deberta.encoder.layer.0.output.LayerNorm.weight", torch.nn.Parameter(torch.ones(2))),
            ("classifier.weight", torch.nn.Parameter(torch.ones(2, 2))),
            ("classifier.bias", torch.nn.Parameter(torch.ones(2))),
            ("base_model.model.pooler.modules_to_save.default.dense.weight", torch.nn.Parameter(torch.ones(2, 2))),
            ("base_model.model.pooler.modules_to_save.default.dense.bias", torch.nn.Parameter(torch.ones(2))),
        ]

    def test_optional_head_lr_applies_to_classifier_and_peft_pooler_only(self):
        parameters = self._parameters()
        optimizer = torch.optim.AdamW(attribution._optimizer_groups(parameters, 3e-4), lr=3e-5)
        observed = {}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                self.assertNotIn(id(parameter), observed)
                observed[id(parameter)] = (group["lr"], group["weight_decay"])
        self.assertEqual(len(observed), len(parameters))
        for name, parameter in parameters:
            expected_lr = 3e-4 if "classifier" in name or "pooler" in name else 3e-5
            self.assertEqual(observed[id(parameter)][0], expected_lr)
            self.assertEqual(observed[id(parameter)][1], 0.01 if parameter.ndim >= 2 else 0.0)

    def test_default_preserves_two_original_groups(self):
        parameters = self._parameters()
        groups = attribution._optimizer_groups(parameters)
        self.assertEqual(len(groups), 2)
        self.assertTrue(all("lr" not in group for group in groups))
        self.assertEqual([id(p) for p in groups[0]["params"]],
                         [id(p) for name, p in parameters if p.ndim >= 2 and "bias" not in name])
        self.assertEqual([id(p) for p in groups[1]["params"]],
                         [id(p) for name, p in parameters if p.ndim < 2 or "bias" in name])

    def test_nonpositive_head_lr_is_rejected(self):
        for learning_rate in (0, -1e-4, float("nan"), float("inf")):
            with self.subTest(learning_rate=learning_rate), self.assertRaisesRegex(ValueError, "head_learning_rate"):
                attribution.TrainConfig("unused", head_learning_rate=learning_rate)


if __name__ == "__main__":
    unittest.main()
