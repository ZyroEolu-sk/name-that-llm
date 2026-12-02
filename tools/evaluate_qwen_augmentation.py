"""Paired prompt-held-out Qwen3-14B LoRA augmentation experiment.

Reproduces the 27-layer readout of the last submission. Starts from the base
model: the released final-fit adapters have already seen the validation rows.
Local mode uses NF4/BF16 and an 8-bit optimizer to fit a laptop GPU. It is a
component experiment, not a validation score for the complete submitted ensemble.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / 'outputs/augmentation_v004/qwen14b_paired'
LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra',
          'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
          'gemini-3.7-flash', 'gemini-3.8-flash', 'claude-opus-4-6',
          'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
          'claude-fable-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']
CFG = dict(keep=27, layers=[2, 4, 6, 9, 13, 17, 22, 27], max_len=447,
           r=16, alpha=32, ldrop=.05, head_drop=.1, lr_adapter=5e-5,
           lr_head=5e-4, wd=.01, warmup=.1, steps=300, accum=6,
           group=3, seed=42, split_seed=20261023, eos_id=151643)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_hash(text):
    return hashlib.sha256(' '.join(str(text).split()).casefold().encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def split_data(original, extra, test):
    assert original.id.is_unique and extra.id.is_unique
    assert set(original.model) == set(LABELS)
    assert extra[['text', 'training_target', 'source_prompt_group']].notna().all().all()
    assert set(extra.training_target) <= set(LABELS)
    assert set(extra.source_prompt_group) <= set(original.prompt_id)
    assert set(extra.id).isdisjoint(set(original.id) | set(test.id))
    assert extra.text.map(text_hash).is_unique
    assert set(extra.text.map(text_hash)).isdisjoint(pd.concat([original.text, test.text]).map(text_hash))
    changed = extra.model != extra.training_target
    assert (extra.loc[changed, 'training_target'] == 'gpt-5.5').all()
    assert (extra.loc[changed, 'label_status'] == 'experimental_surrogate').all()
    assert set(extra.loc[changed, 'model']) <= {'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra'}
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                random_state=CFG['split_seed']).split(original, groups=original.prompt_id))
    fit, valid = original.iloc[a].copy(), original.iloc[b].copy()
    groups = set(valid.prompt_id)
    kept = extra.loc[~extra.source_prompt_group.isin(groups)].copy()
    excluded = extra.loc[extra.source_prompt_group.isin(groups)].copy()
    assert set(kept.source_prompt_group).isdisjoint(groups)
    assert set(fit.prompt_id).isdisjoint(groups)
    for frame in (fit, valid):
        frame['target'] = frame.model
        frame['sampling_group'] = 'official:' + frame.prompt_id
    kept['target'] = kept.training_target
    kept['sampling_group'] = 'augmented:' + kept.prompt_id
    return fit, valid, kept, excluded


def prepare(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / 'data/train.csv', ROOT / 'data/test.csv',
             ROOT / 'data/augmentation/pilot_v004/samples.csv']
    fit, valid, extra, excluded = split_data(pd.read_csv(paths[0]), pd.read_csv(paths[2]), pd.read_csv(paths[1]))
    frames = {'fit_original': fit, 'validation': valid, 'extra_fit': extra,
              'excluded_by_source_group': excluded,
              'fit_augmented': pd.concat([fit, extra], ignore_index=True)}
    for name, frame in frames.items():
        frame.to_csv(out / (name + '.csv'), index=False)
    report = {'schema': 'ntl-qwen-paired-v1', 'config': CFG, 'labels': LABELS,
              'original_fit_rows': len(fit), 'validation_rows': len(valid),
              'validation_prompt_groups': sorted(valid.prompt_id.unique()),
              'extra_rows_total': len(extra) + len(excluded), 'extra_fit_rows': len(extra),
              'excluded_rows': len(excluded), 'excluded_source_groups': sorted(excluded.source_prompt_group.unique()),
              'extra_fit_by_class': extra.target.value_counts().to_dict(),
              'surrogate_fit_rows': int((extra.label_status == 'experimental_surrogate').sum()),
              'sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
              'prepared_sha256': {name: sha(out / (name + '.csv')) for name in frames},
              'scope': 'Fresh Qwen3-14B base, same LoRA/readout architecture as the submitted Qwen3 member; no public-pool stage-one checkpoint is reused, no other ensemble members.',
              'local_precision': 'NF4 double quantization, BF16 compute, FP32 adapters/heads, paged AdamW8bit',
              'comparison': 'Same initialization, held-out official prompts, optimizer steps and hyperparameters. Only the training pool changes.',
              'primary_score': 'Balanced accuracy of the plain head on 540 original held-out rows; no true-prompt centering at inference.',
              'proxy_note': 'GPT-5.5 extra rows are explicitly authorized GPT-5.6 substitutes; target and actual configured generator remain separate.'}
    write_json(out / 'experiment.json', report)
    print(json.dumps({k: report[k] for k in ['original_fit_rows', 'validation_rows', 'extra_fit_rows', 'excluded_rows', 'surrogate_fit_rows']}, indent=2), flush=True)
    return report


def make_plan(frame, steps, cfg=CFG):
    # Fijamos la semilla para reproducir el muestreo del entrenamiento.
    rng = np.random.RandomState(cfg['seed'])
    groups = [np.array(idx, dtype=int) for idx in frame.groupby('sampling_group', sort=True).indices.values()]
    assert all(len(g) >= cfg['group'] for g in groups), 'Need at least three distinct labels per sampling group'
    batches = []
    while len(batches) < steps * cfg['accum']:
        epoch = []
        for rows in groups:
            rows = rng.permutation(rows)
            for start in range(0, len(rows), cfg['group']):
                batch = list(rows[start:start + cfg['group']])
                if len(batch) < cfg['group']:
                    candidates = np.setdiff1d(rows, batch)
                    batch += rng.choice(candidates, cfg['group'] - len(batch), replace=False).tolist()
                epoch.append(batch)
        batches.extend(epoch[i] for i in rng.permutation(len(epoch)))
    return batches[:steps * cfg['accum']]


def train(out, arm, model_dir, steps, smoke=False):
    import os
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('USE_TF', '0')
    os.environ.setdefault('USE_FLAX', '0')
    os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    import importlib.util as iu
    find_spec = iu.find_spec
    iu.find_spec = lambda name, *a, **k: None if name.split('.')[0] == 'torchao' else find_spec(name, *a, **k)
    import torch
    import bitsandbytes as bnb
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import save_file
    import transformers, peft, accelerate

    out = Path(out)
    report = json.loads((out / 'experiment.json').read_text())
    for name in ['fit_original', 'fit_augmented', 'validation']:
        assert sha(out / (name + '.csv')) == report['prepared_sha256'][name], 'Input changed after split'
    dest = out / ('smoke_' + arm if smoke else arm)
    dest.mkdir(exist_ok=True)
    if (dest / 'complete.json').exists():
        print(f'{arm}: already complete, skipping', flush=True)
        return
    started = time.monotonic()
    random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed']); torch.cuda.manual_seed_all(CFG['seed'])
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    dev = torch.device('cuda:0')
    dtype = torch.bfloat16
    print('GPU:', torch.cuda.get_device_name(0), 'model:', model_dir, flush=True)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    assert config.model_type == 'qwen3' and config.hidden_size == 5120 and config.num_hidden_layers in (40, CFG['keep'])
    config.num_hidden_layers, config.use_cache = CFG['keep'], False
    if getattr(config, 'layer_types', None) is not None:
        config.layer_types = config.layer_types[:CFG['keep']]
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    from transformers.utils import logging as hf_logging
    old_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        base, loading = AutoModel.from_pretrained(model_dir, config=config, dtype=dtype, quantization_config=quant,
                    device_map={'': 0}, local_files_only=True, attn_implementation='sdpa', output_loading_info=True)
    finally:
        hf_logging.set_verbosity(old_verbosity)
    write_json(dest / 'loading_info.json', loading)
    assert not loading['missing_keys'] and not loading['unexpected_keys'] and not loading['mismatched_keys'], loading
    assert len(base.layers) == CFG['keep']
    base.norm = nn.Identity()
    # Guardamos la tabla de embeddings en memoria principal para liberar memoria de la GPU.
    # El transformador y los parámetros que ajustamos permanecen en la GPU.
    # Heredamos de la capa de embeddings para conservar su interfaz.
    class FrozenCPUEmbedding(nn.Embedding):
        def forward(self, ids):
            return nn.functional.embedding(ids.cpu(), self.weight, self.padding_idx,
                    self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse).to(dev)
    emb = base.embed_tokens
    base.embed_tokens = FrozenCPUEmbedding(emb.num_embeddings, emb.embedding_dim,
              padding_idx=emb.padding_idx, _weight=emb.weight.detach().cpu(), _freeze=True)
    del emb
    torch.cuda.empty_cache()
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=CFG['r'], lora_alpha=CFG['alpha'], lora_dropout=CFG['ldrop'], bias='none',
                                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    norms = nn.ModuleList([nn.LayerNorm(5120) for _ in CFG['layers']]).to(dev).float()
    plain = nn.Linear(5120 * len(CFG['layers']), len(LABELS)).to(dev).float()
    centered = nn.Linear(5120 * len(CFG['layers']), len(LABELS)).to(dev).float()
    drop = nn.Dropout(CFG['head_drop'])
    # Guardamos una huella para comprobar que ambos ajustes parten de los mismos pesos.
    initial = hashlib.sha256()
    for name, p in list(model.named_parameters()) + list(norms.named_parameters()) + list(plain.named_parameters()) + list(centered.named_parameters()):
        if p.requires_grad:
            initial.update(name.encode()); initial.update(p.detach().cpu().float().numpy().tobytes())
    initial_hash = initial.hexdigest()
    trainable = [p for p in model.parameters() if p.requires_grad]
    heads = list(norms.parameters()) + list(plain.parameters()) + list(centered.parameters())
    opt = bnb.optim.PagedAdamW8bit([{'params': trainable, 'lr': CFG['lr_adapter']},
                                   {'params': heads, 'lr': CFG['lr_head']}], weight_decay=CFG['wd'])
    warm = max(1, int(steps * CFG['warmup']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                        .5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    fit = pd.read_csv(out / ('fit_original.csv' if arm == 'baseline' else 'fit_augmented.csv'))
    valid = pd.read_csv(out / 'validation.csv')
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.convert_tokens_to_ids('<|endoftext|>') == CFG['eos_id']
    def tokenize(frame):
        return [ids + [CFG['eos_id']] for ids in tok(frame.text.tolist(), add_special_tokens=False,
                    truncation=True, max_length=CFG['max_len'])['input_ids']]
    tokens, vtokens = tokenize(fit), tokenize(valid)
    labels = fit.target.map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    plan = make_plan(fit, steps)
    write_json(dest / 'run.json', {'arm': arm, 'steps': steps, 'smoke': smoke, 'config': CFG,
               'initial_trainable_sha256': initial_hash, 'model_snapshot': str(model_dir),
               'precision': report['local_precision'], 'training_rows': len(fit),
               'frozen_embedding_device': 'cpu, lookup output transferred unchanged to CUDA',
               'script_sha256': sha(__file__),
               'base_provenance_sha256': sha(out.parent / 'base_provenance.json'),
               'versions': {m.__name__: m.__version__ for m in [torch, bnb, transformers, peft, accelerate]},
               'gpu': torch.cuda.get_device_name(0), 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    def representation(idx, pool):
        batch = tok.pad({'input_ids': [pool[i] for i in idx]}, return_tensors='pt').to(dev)
        hs = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
        mask = batch['attention_mask'].unsqueeze(-1).float(); mask[:, 0] = 0
        return torch.cat([norm((hs[layer].float() * mask).sum(1) / mask.sum(1).clamp(min=1))
                          for layer, norm in zip(CFG['layers'], norms)], -1)
    start_step = 0
    losses = []
    checkpoint = dest / 'checkpoint.pt'
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert ck['initial_hash'] == initial_hash and ck['steps'] == steps
        set_peft_model_state_dict(model, ck['adapter'])
        norms.load_state_dict(ck['norms']); plain.load_state_dict(ck['plain']); centered.load_state_dict(ck['centered'])
        opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
        start_step = ck['step']; losses = ck['losses']
        random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng']); torch.set_rng_state(ck['torch_rng'])
        torch.cuda.set_rng_state_all(ck['cuda_rng'])
        print('Resuming', arm, 'at', start_step, flush=True)
    def save_checkpoint(step):
        payload = {'step': step, 'steps': steps, 'initial_hash': initial_hash,
                   'adapter': {k: v.cpu() for k, v in get_peft_model_state_dict(model).items()},
                   'norms': norms.state_dict(), 'plain': plain.state_dict(), 'centered': centered.state_dict(),
                   'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(), 'losses': losses,
                   'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                   'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        tmp = checkpoint.with_suffix('.tmp'); torch.save(payload, tmp); tmp.replace(checkpoint)
    model.train(); norms.train(); opt.zero_grad(set_to_none=True)
    print('Loaded; allocated GiB', torch.cuda.memory_allocated() / 2**30, flush=True)
    observed = np.zeros(len(fit), dtype=int)
    for step in range(start_step, steps):
        total_loss = 0.
        for idx in plan[step * CFG['accum']:(step + 1) * CFG['accum']]:
            z = representation(idx, tokens)
            yy = torch.as_tensor(labels[idx], device=dev)
            loss = nn.functional.cross_entropy(plain(drop(z)), yy) + nn.functional.cross_entropy(centered(drop(z - z.mean(0, keepdim=True))), yy)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{arm} nonfinite loss at step {step}')
            (loss / CFG['accum']).backward()
            total_loss += float(loss.detach()) / CFG['accum']
            np.add.at(observed, idx, 1)
        grad_norm = nn.utils.clip_grad_norm_(trainable + heads, 1., error_if_nonfinite=True)
        opt.step(); opt.zero_grad(set_to_none=True); scheduler.step()
        losses.append(total_loss)
        if (step + 1) % 5 == 0 or step == 0:
            print(json.dumps({'arm': arm, 'step': step + 1, 'steps': steps, 'loss': total_loss,
                  'grad_norm': float(grad_norm), 'seconds': round(time.monotonic() - started),
                  'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 3)}), flush=True)
        if (step + 1) % 25 == 0 or step + 1 == steps:
            save_checkpoint(step + 1)
    model.eval(); norms.eval()
    logits = np.zeros((len(valid), len(LABELS)), dtype=np.float32)
    if not smoke:
        order = np.argsort([len(ids) for ids in vtokens], kind='stable')
        with torch.inference_mode():
            for j, i in enumerate(order):
                logits[i] = plain(representation([i], vtokens)).float().cpu().numpy()[0]
                if (j + 1) % 100 == 0:
                    print(f'{arm} validation {j+1}/{len(valid)}', flush=True)
        assert np.isfinite(logits).all()
        pred = np.asarray(LABELS)[logits.argmax(1)]
        pd.DataFrame({'id': valid.id, 'prompt_id': valid.prompt_id, 'target': valid.target, 'prediction': pred}).to_csv(dest / 'predictions.csv', index=False)
        np.savez_compressed(dest / 'validation_logits.npz', logits=logits, labels=np.asarray(LABELS), ids=valid.id.to_numpy(dtype=str))
        model.save_pretrained(dest / 'adapter', safe_serialization=True)
        save_file({**{'norms.' + k: v.detach().cpu().contiguous() for k, v in norms.state_dict().items()},
                   **{'plain.' + k: v.detach().cpu().contiguous() for k, v in plain.state_dict().items()},
                   **{'centered.' + k: v.detach().cpu().contiguous() for k, v in centered.state_dict().items()}}, str(dest / 'heads.safetensors'))
        result = {'balanced_accuracy': balanced_accuracy_score(valid.target, pred),
                  'classification_report': classification_report(valid.target, pred, output_dict=True, zero_division=0)}
    else:
        result = {'smoke_passed': True, 'score_claim': None}
    result.update(arm=arm, steps=steps, seconds=time.monotonic() - started, initial_trainable_sha256=initial_hash,
                  peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30, mean_last_10_loss=float(np.mean(losses[-10:])))
    write_json(dest / 'complete.json', result)
    print(json.dumps(result, indent=2), flush=True)


def compare(out):
    out = Path(out)
    runs = [json.loads((out / arm / 'complete.json').read_text()) for arm in ['baseline', 'augmented']]
    assert runs[0]['initial_trainable_sha256'] == runs[1]['initial_trainable_sha256']
    metadata = [json.loads((out / arm / 'run.json').read_text()) for arm in ['baseline', 'augmented']]
    assert metadata[0]['base_provenance_sha256'] == metadata[1]['base_provenance_sha256']
    assert metadata[0]['steps'] == metadata[1]['steps']
    assert metadata[0]['script_sha256'] == metadata[1]['script_sha256']
    frames = [pd.read_csv(out / arm / 'predictions.csv') for arm in ['baseline', 'augmented']]
    assert frames[0][['id', 'prompt_id', 'target']].equals(frames[1][['id', 'prompt_id', 'target']])
    pred = frames[0].rename(columns={'prediction': 'baseline'}); pred['augmented'] = frames[1].prediction
    before, after = pred.baseline.eq(pred.target).to_numpy(), pred.augmented.eq(pred.target).to_numpy()
    groups, names = pd.factorize(pred.prompt_id, sort=True); classes, labels = pd.factorize(pred.target, sort=True)
    counts = np.zeros((len(names), len(labels))); differences = np.zeros_like(counts)
    np.add.at(counts, (groups, classes), 1)
    np.add.at(differences, (groups, classes), after.astype(float) - before.astype(float))
    draws = np.random.default_rng(42).integers(0, len(names), size=(5000, len(names)))
    deltas = (differences[draws].sum(1) / counts[draws].sum(1)).mean(1)
    result = {'baseline': runs[0]['balanced_accuracy'], 'augmented': runs[1]['balanced_accuracy'],
              'delta': runs[1]['balanced_accuracy'] - runs[0]['balanced_accuracy'],
              'fixed': int((~before & after).sum()), 'broken': int((before & ~after).sum()),
              'paired_prompt_bootstrap_95_interval': np.quantile(deltas, [.025, .975]).tolist(),
              'scope': 'One prompt-group holdout and one seed, freshly trained Qwen3-14B 27-layer QLoRA component, not full ensemble or leaderboard.',
              'uncertainty': 'Bootstrap conditional on the two trained models; does not include training randomness or test shift.'}
    by_class = [{'model': label, 'baseline_recall': runs[0]['classification_report'][label]['recall'],
                 'augmented_recall': runs[1]['classification_report'][label]['recall']} for label in labels]
    pd.DataFrame(by_class).to_csv(out / 'per_class.csv', index=False)
    pred.to_csv(out / 'paired_predictions.csv', index=False)
    write_json(out / 'comparison.json', result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'train', 'compare'])
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--arm', choices=['baseline', 'augmented'])
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--steps', type=int, default=CFG['steps'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare': prepare(args.out)
    elif args.action == 'compare': compare(args.out)
    else:
        assert args.arm and args.model_dir
        train(args.out, args.arm, args.model_dir, args.steps, args.smoke)
