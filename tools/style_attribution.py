"""Frozen StyleDistance embeddings and the selected development classifier.

The encoder is loaded from a local sentence-transformers checkpoint. This
module never downloads weights or reads project datasets. Fit the classifier
separately inside each training fold to avoid leaking scaling statistics.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer


def _texts_list(texts):
    if isinstance(texts, str):
        texts = [texts]
    else:
        try:
            texts = list(texts)
        except TypeError as error:
            raise TypeError("texts must be a string or an iterable of strings") from error
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every text must be a non-empty string")
    return texts


def _checkpoint_settings(model_path):
    model_path = Path(model_path).expanduser()
    pooling = json.loads((model_path / "1_Pooling/config.json").read_text(encoding="utf-8"))
    if not pooling.get("pooling_mode_mean_tokens", False):
        raise ValueError("The style checkpoint must enable mean-token pooling")
    if any(value for key, value in pooling.items()
           if key.startswith("pooling_mode_") and key != "pooling_mode_mean_tokens"):
        raise ValueError("This helper supports mean-token pooling without other pooling modes")
    modules = json.loads((model_path / "modules.json").read_text(encoding="utf-8"))
    expected = ["sentence_transformers.models.Transformer", "sentence_transformers.models.Pooling"]
    if [module["type"] for module in modules] != expected:
        raise ValueError("The checkpoint contains additional sentence-transformer modules")
    sentence_config = json.loads((model_path / "sentence_bert_config.json").read_text(encoding="utf-8"))
    max_length = int(sentence_config["max_seq_length"])
    dimension = int(pooling["word_embedding_dimension"])
    if max_length < 2 or dimension < 1:
        raise ValueError("Invalid maximum sequence length or embedding dimension")
    return model_path, max_length, dimension


def _clear_cuda_cache():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_style(texts, model_path, batch_size=16, device=None):
    """Return mean-pooled embeddings in input order, entirely offline.

    StyleDistance produces 768 features and truncates to its configured 512
    tokens. A string is one document; an empty iterable returns shape (0, 768).
    CPU/GPU choice is explicit through device, otherwise CUDA is preferred.
    """
    texts = _texts_list(texts)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    source, max_length, dimension = _checkpoint_settings(model_path)
    if not texts:
        return np.empty((0, dimension), dtype=np.float32)
    _clear_cuda_cache()
    try:
        return _encode_style_impl(texts, source, max_length, dimension, batch_size, device)
    finally:
        # The implementation frame and its final batch tensors have gone away.
        _clear_cuda_cache()


def _encode_style_impl(texts, source, max_length, dimension, batch_size, device):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = None
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(source, local_files_only=True).eval().to(device)
    if model.config.hidden_size != dimension:
        raise ValueError("Encoder dimension and pooling configuration disagree")
    encoded = tokenizer(texts, padding=False, truncation=True, max_length=max_length)
    order = np.argsort([len(ids) for ids in encoded["input_ids"]], kind="stable")
    embeddings = np.empty((len(texts), dimension), dtype=np.float32)
    with torch.inference_mode():
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset + batch_size]
            records = [{key: value[index] for key, value in encoded.items()} for index in indices]
            batch = tokenizer.pad(records, padding=True, return_tensors="pt")
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                hidden = model(**batch).last_hidden_state
            # Float32 accumulation avoids avoidable BF16/FP16 pooling error.
            hidden = hidden.float()
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            embeddings[indices] = pooled.cpu().numpy()
    if not np.isfinite(embeddings).all():
        raise FloatingPointError("Non-finite style embeddings")
    return embeddings


def fit_style_classifier(embeddings, labels):
    """Fit StandardScaler + multinomial logistic regression, C=0.1.

    Matches the development experiment exactly: with_mean/with_std=True,
    solver=lbfgs, max_iter=2000, class_weight=None and no L2 row normalization.
    Returns a fitted sklearn Pipeline with decision_function/predict/classes_.
    """
    embeddings = np.asarray(embeddings)
    labels = np.asarray(list(labels))
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty two-dimensional array")
    if len(labels) != len(embeddings) or len(np.unique(labels)) < 2:
        raise ValueError("Provide one label per embedding and at least two classes")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings must contain only finite values")
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(embeddings, labels)
