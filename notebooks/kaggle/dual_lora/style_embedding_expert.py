"""Frozen style encoder extraction; no fitting, Kaggle API, or submissions.

CLI: python style_embedding_expert.py --job job.json
Job fields: model_id, revision, input_csv, output_dir; optional max_length (384),
batch_size (16), model_save_dir (output_dir/model). The worker requires a GPU.

Both supported SentenceTransformer repositories use masked mean pooling with
no Normalize module. The default preserves that pooling without normalization.
Optional normalize_embeddings=true adds explicit L2 normalization and records it.

Offline inference: encode_texts(model_dir, texts, batch_size=16, device=None).
The helper accepts CPU inference as well as GPU; it never trains a model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import numpy as np
import pandas as pd


SUPPORTED_MODELS = {
    'StyleDistance/styledistance': {
        'revision': 'b7df5f0b0480773c097ba3121d83ca32b71015ca',
        'safetensors': True,
        'license': 'MIT (model card)',
        'training': 'Contrastive SynthSTEL 40 style features plus Reddit authorship data',
    },
    'AnnaWegmann/Style-Embedding': {
        'revision': 'd7d0f5ca829316a8f5695e49dfce80b86db5e76c',
        'safetensors': False,
        'license': 'MIT in linked nlpsoc/Style-Embeddings repository; HF card omits license field',
        'training': 'CISR authorship contrastive training with conversation content control',
    },
}
EMBEDDING_DIM = 768
POOLING = 'attention-mask mean over all non-padding tokens'


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                          encoding='utf-8')


def validate_job(raw):
    job = {'max_length': 384, 'batch_size': 16, 'model_save_dir': None,
           'normalize_embeddings': False, **raw}
    for field in ['model_id', 'revision', 'input_csv', 'output_dir']:
        if not isinstance(job.get(field), str) or not job[field].strip():
            raise ValueError(f'{field} must be a nonempty string')
    if job['model_id'] not in SUPPORTED_MODELS:
        raise ValueError(f'Unreviewed model: {job["model_id"]}')
    if job['revision'] != SUPPORTED_MODELS[job['model_id']]['revision']:
        raise ValueError('Model revision must match the reviewed pinned SHA')
    for field in ['max_length', 'batch_size']:
        if not isinstance(job[field], int) or isinstance(job[field], bool) or job[field] < 1:
            raise ValueError(f'{field} must be a positive integer')
    if job['max_length'] > 512:
        raise ValueError('These style encoders support at most 512 tokens')
    if job['model_save_dir'] is not None and not isinstance(job['model_save_dir'], str):
        raise ValueError('model_save_dir must be a string or null')
    if not isinstance(job['normalize_embeddings'], bool):
        raise ValueError('normalize_embeddings must be a boolean')
    return job


def _device_and_dtype(device):
    import torch
    device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    if device.type not in {'cuda', 'cpu'}:
        raise ValueError('Only CUDA and CPU inference are supported')
    if device.type == 'cuda':
        index = device.index if device.index is not None else torch.cuda.current_device()
        if torch.cuda.get_device_capability(index)[0] >= 8 and torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, torch.float16
    return device, torch.float32


def _validate_texts(texts):
    if isinstance(texts, str):
        texts = [texts]
    else:
        texts = list(texts)
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError('Every input must be nonempty text')
    return texts


def _encode_loaded(model, tokenizer, texts, max_length, batch_size, device, normalize_embeddings=False):
    import torch
    import torch.nn.functional as functional
    texts = _validate_texts(texts)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    model.eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                max_length=max_length, return_tensors='pt')
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**encoded, return_dict=True).last_hidden_state.float()
            mask = encoded['attention_mask'].unsqueeze(-1).to(torch.float32)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            # Both original repositories end at mean pooling, without a Normalize module.
            if normalize_embeddings:
                pooled = functional.normalize(pooled, p=2, dim=1, eps=1e-12)
            if not torch.isfinite(pooled).all() or (pooled.norm(dim=1) < 1e-12).any():
                raise FloatingPointError('Invalid frozen style embeddings')
            vectors.append(pooled.cpu().numpy())
            if (start // batch_size + 1) % 25 == 0:
                print(f'Embedded {min(start + batch_size, len(texts))}/{len(texts)} texts', flush=True)
    result = np.concatenate(vectors).astype(np.float32, copy=False)
    if result.shape != (len(texts), EMBEDDING_DIM):
        raise ValueError(f'Unexpected embedding shape: {result.shape}')
    return result


def encode_texts(model_dir, texts, batch_size=16, device=None):
    """Load a saved encoder locally and return [N,768] vectors using saved pooling."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / 'style_embedding_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('pooling') != POOLING or metadata.get('embedding_dim') != EMBEDDING_DIM:
        raise ValueError('Unsupported style embedding artifact')
    if (metadata.get('model_id') not in SUPPORTED_MODELS
            or metadata.get('revision') != SUPPORTED_MODELS[metadata['model_id']]['revision']):
        raise ValueError('Unreviewed model provenance in saved artifact')
    if not isinstance(metadata.get('max_length'), int) or not 1 <= metadata['max_length'] <= 512:
        raise ValueError('Invalid saved token limit')
    if not isinstance(metadata.get('normalize_embeddings'), bool):
        raise ValueError('Invalid saved normalization setting')
    texts = _validate_texts(texts)
    device, dtype = _device_and_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                               trust_remote_code=False, use_fast=True)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if config.model_type != 'roberta' or config.hidden_size != EMBEDDING_DIM:
        raise ValueError('Saved encoder architecture does not match the reviewed models')
    config.output_hidden_states = False
    config.output_attentions = False
    model = AutoModel.from_pretrained(model_dir, config=config, local_files_only=True,
                                      trust_remote_code=False, use_safetensors=True,
                                      torch_dtype=dtype, attn_implementation='sdpa').to(device)
    try:
        return _encode_loaded(model, tokenizer, texts, metadata['max_length'], batch_size, device,
                               metadata['normalize_embeddings'])
    finally:
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def run(raw):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    job = validate_job(raw)
    if not torch.cuda.is_available():
        raise RuntimeError('The extraction worker requires a Kaggle GPU; no local GPU work is started')
    started = time.monotonic()
    output = Path(job['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'embeddings.npy').exists():
        raise FileExistsError(f'Use a fresh extraction directory: {output}')
    model_dir = Path(job['model_save_dir']) if job['model_save_dir'] else output / 'model'
    if model_dir.exists() and any(model_dir.iterdir()):
        raise FileExistsError(f'Use a fresh saved-model directory: {model_dir}')
    model_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(job['input_csv'], dtype=str, keep_default_na=False, usecols=['id', 'text'])
    if frame.empty or not frame.id.is_unique or frame.id.str.strip().eq('').any():
        raise ValueError('Input requires nonempty rows and distinct nonempty IDs')
    texts = _validate_texts(frame.text.tolist())
    device, dtype = _device_and_dtype('cuda:0')
    details = SUPPORTED_MODELS[job['model_id']]
    config = AutoConfig.from_pretrained(job['model_id'], revision=job['revision'],
                                        trust_remote_code=False)
    if getattr(config, '_commit_hash', None) not in (None, job['revision']):
        raise ValueError('Resolved model revision disagrees with pinned SHA')
    if config.model_type != 'roberta' or config.hidden_size != EMBEDDING_DIM:
        raise ValueError('Unexpected pretrained architecture')
    config.output_hidden_states = False
    config.output_attentions = False
    tokenizer = AutoTokenizer.from_pretrained(job['model_id'], revision=job['revision'],
                                               trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('Expected a fast tokenizer')
    model = AutoModel.from_pretrained(job['model_id'], revision=job['revision'], config=config,
                                      trust_remote_code=False, use_safetensors=details['safetensors'],
                                      torch_dtype=dtype, attn_implementation='sdpa').to(device)
    model.requires_grad_(False)
    metadata = {
        'model_id': job['model_id'], 'revision': job['revision'],
        'resolved_revision': getattr(config, '_commit_hash', None) or job['revision'],
        'pooling': POOLING, 'embedding_dim': EMBEDDING_DIM, 'max_length': job['max_length'],
        'normalize_embeddings': job['normalize_embeddings'],
        'trust_remote_code': False, 'frozen': True, 'saved_dtype': str(dtype), **details,
    }
    print(f'Frozen encoder {job["model_id"]}; {len(texts)} rows; device={device}; dtype={dtype}', flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        embeddings = _encode_loaded(model, tokenizer, texts, job['max_length'], job['batch_size'], device,
                                    job['normalize_embeddings'])
        model.save_pretrained(model_dir, safe_serialization=True)
        tokenizer.save_pretrained(model_dir)
        save_json(model_dir / 'style_embedding_metadata.json', metadata)
        np.save(output / 'embeddings.npy', embeddings, allow_pickle=False)
        frame[['id']].to_csv(output / 'rows.csv', index=False)
        # Persist extraction provenance without using or retaining labels as model inputs.
        save_json(output / 'summary.json', {
            'status': 'completed', 'model_id': job['model_id'], 'revision': job['revision'],
            'rows': len(frame), 'embedding_shape': list(embeddings.shape),
            'input_sha256': hashlib.sha256(Path(job['input_csv']).read_bytes()).hexdigest(),
            'model_dir': str(model_dir.resolve()), 'pooling': POOLING,
            'normalize_embeddings': job['normalize_embeddings'],
            'max_length': job['max_length'], 'batch_size': job['batch_size'],
            'seconds': time.monotonic() - started,
            'peak_cuda_memory_gib': torch.cuda.max_memory_allocated(device) / 1024 ** 3,
            'precision': str(dtype), 'labels_used': False, 'training_performed': False,
            'competition_submission_performed': False,
        })
        save_json(output / 'revision.json', metadata)
        print(f'Completed frozen extraction: {embeddings.shape}, '
              f'{time.monotonic() - started:.1f}s', flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.job.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
