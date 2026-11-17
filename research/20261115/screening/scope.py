KIMI_MULTIPLIER = 1.0
EXPERIMENT = 'comparacion_augmentation'
ARMS = ['control', 'style', 'memory', 'triplet', 'cnn', 'conv_transformer', 'subspace']
COMPARISONS = [['control', a] for a in ARMS[1:]] + [
    ['style', 'memory'],
    ['cnn', 'conv_transformer'],
]
COMMON_CORE_SHA256 = '2475985aa7f739aaf2ed1bbe2a8c9c498c39299737303956f8af19a59ed7fdb0'


import os

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import copy
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import time
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoConfig, AutoModel, AutoTokenizer, DataCollatorWithPadding
from transformers import ModernBertConfig, get_linear_schedule_with_warmup

COMMON = dict(
    protocol='ideas_modernbert_v1',
    model='answerdotai/ModernBERT-base',
    revision='8949b909ec900327062f0ebf497f51aef5e6f0c8',
    seeds=[42, 43, 44],
    outer_seed=20261023,
    inner_seed=20261109,
    max_length=384,
    epochs=5,
    authors_per_batch=4,
    accumulation=4,
    backbone_lr=2e-5,
    head_lr=1e-4,
    weight_decay=0.01,
    dropout=0.15,
    label_smoothing=0.05,
    triplet_weight=0.3,
    triplet_margin=0.2,
    memory_weight=0.05,
    subspace_rank=8,
    subspace_alpha=0.5,
    bootstrap=3000,
    minimum_gain=0.005,
)
# No se ejecutan entrenamientos al abrir o inspeccionar el notebook.
RUN_EXPERIMENT = False
DATA_DIR_OVERRIDE = None
BASE_DIR_OVERRIDE = None
def sha_file(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
def locate_data():
    candidates = [] if DATA_DIR_OVERRIDE is None else [Path(DATA_DIR_OVERRIDE)]
    candidates += [
        Path('/kaggle/input/competitions/name-that-llm'),
        Path('/kaggle/input/name-that-llm'),
    ]
    candidates += [p / 'data' for p in [Path.cwd(), *Path.cwd().parents]]
    return next(p for p in candidates if (p / 'train.csv').is_file())


def split_rows(frame):
    outer_fit, holdout = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=COMMON['outer_seed']
        ).split(frame, groups=frame.prompt_id)
    )
    a, b = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=COMMON['inner_seed']
        ).split(frame.iloc[outer_fit], groups=frame.prompt_id.iloc[outer_fit])
    )
    fit, dev = outer_fit[a], outer_fit[b]
    groups = [set(frame.prompt_id.iloc[ix]) for ix in [fit, dev, holdout]]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    return dict(fit=fit, dev=dev, holdout=holdout)
def style_matrix(texts):
    names = sorted(extract_style('').keys())
    assert len(names) == 129
    features = [extract_style(str(t)) for t in texts]
    result = np.array([[f[name] for name in names] for f in features], dtype=np.float32)
    assert np.isfinite(result).all()
    return result, names


def scaler_fit(values, fit):
    mean = values[fit].mean(0)
    scale = values[fit].std(0)
    scale[scale < 1e-6] = 1
    return mean, scale
MATTR_WINDOW = 50
TOKEN_RE = re.compile("[A-Za-z]+(?:['’][A-Za-z]+)?")
FUNCTION_WORDS = 'a an the and or but if because while although as of to in on at by for from with without into through over under between among this that these those it its they their we our you your he she his her i my is are was were be been being have has had do does did can could may might must shall should will would not no nor than then so yet'.split()
CONNECTORS = (
    'however',
    'therefore',
    'moreover',
    'nevertheless',
    'consequently',
    'perhaps',
    'probably',
    'arguably',
    'clearly',
    'indeed',
    'in fact',
    'for example',
    'for instance',
    'in contrast',
    'on the other hand',
    'in other words',
    'in short',
    'ultimately',
    'rather than',
    'even though',
    'as a result',
    'for this reason',
)
PUNCTUATION = {
    'comma': ',',
    'semicolon': ';',
    'colon': ':',
    'em_dash': '—',
    'en_dash': '–',
    'hyphen': '-',
    'open_parenthesis': '(',
    'question': '?',
    'exclamation': '!',
    'straight_quote': '"',
    'curly_double_quote': '“',
    'ellipsis_character': '…',
}
def mattr(tokens, window=MATTR_WINDOW):
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = Counter(tokens[:window])
    total = len(counts) / window
    for right in range(window, len(tokens)):
        left = tokens[right - window]
        counts[left] -= 1
        if not counts[left]:
            del counts[left]
        counts[tokens[right]] += 1
        total += len(counts) / window
    return total / (len(tokens) - window + 1)


def extract_style(text):
    original = TOKEN_RE.findall(text)
    tokens = [t.casefold().replace('’', "'") for t in original]
    counts = Counter(tokens)
    n = max(len(tokens), 1)
    chars = max(len(text), 1)
    lengths = np.array([len(t) for t in tokens], dtype=float)
    sentences = [TOKEN_RE.findall(s) for s in re.split('[.!?]+(?:\\s+|$)', text)]
    sentence_lengths = np.array([len(s) for s in sentences if s], dtype=float)
    frequencies = np.array(list(counts.values()), dtype=float) / n
    f = {
        'lexical__mattr50': mattr(tokens),
        'lexical__type_token_ratio': len(counts) / n,
        'lexical__hapax_token_ratio': sum((v == 1 for v in counts.values())) / n,
        'lexical__repeated_token_ratio': sum((v for v in counts.values() if v > 1)) / n,
        'lexical__mean_word_length': float(lengths.mean()) if len(lengths) else 0.0,
        'lexical__std_word_length': float(lengths.std()) if len(lengths) else 0.0,
        'lexical__long_word_ratio': (
            float((lengths >= 8).mean()) if len(lengths) else 0.0
        ),
        'lexical__entropy': float(-(frequencies * np.log2(frequencies)).sum()),
        'construction__contraction_ratio': sum(("'" in t for t in tokens)) / n,
        'construction__negation_ratio': sum(
            (counts[w] for w in ('not', 'no', 'never', 'neither'))
        )
        / n,
        'construction__uppercase_word_ratio': sum(
            (t.isupper() and len(t) > 1 for t in original)
        )
        / n,
        'construction__titlecase_word_ratio': sum((t.istitle() for t in original)) / n,
        'rhythm__mean_sentence_words': (
            float(sentence_lengths.mean()) if len(sentence_lengths) else 0.0
        ),
        'rhythm__std_sentence_words': (
            float(sentence_lengths.std()) if len(sentence_lengths) else 0.0
        ),
        'rhythm__sentence_length_cv': (
            float(sentence_lengths.std() / max(sentence_lengths.mean(), 1))
            if len(sentence_lengths)
            else 0.0
        ),
        'rhythm__sentences_per_word': len(sentence_lengths) / n,
        'format__digit_character_ratio': sum((c.isdigit() for c in text)) / chars,
        'format__non_ascii_character_ratio': sum((ord(c) > 127 for c in text)) / chars,
        'format__newlines_per_word': text.count('\n') / n,
        'format__spaces_per_character': text.count(' ') / chars,
    }
    for word in FUNCTION_WORDS:
        f['function__' + word] = counts[word] / n
    normalized = ' ' + ' '.join(tokens) + ' '
    for connector in CONNECTORS:
        pattern = '\\b' + re.escape(connector) + '\\b'
        f['connector__' + connector.replace(' ', '_')] = (
            len(re.findall(pattern, normalized)) / n
        )
    for name, mark in PUNCTUATION.items():
        f['punctuation__' + name] = text.count(mark) / n
    f['construction__not_only_but_also'] = float(
        'not only' in normalized and 'but also' in normalized
    )
    return f
class CommonModel(nn.Module):
    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        super().__init__()
        self.arm = arm
        config.reference_compile = False
        self.backbone = (
            AutoModel.from_pretrained(
                base_path,
                config=config,
                attn_implementation='sdpa',
                local_files_only=True,
            )
            if base_path
            else AutoModel.from_config(config, attn_implementation='sdpa')
        )
        self.project = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(COMMON['dropout']),
        )
        self.classifier = nn.Linear(128, 18)
        # Los módulos compartidos se inicializan antes de los módulos añadidos.
        self.register_buffer(
            'basis',
            (
                torch.zeros(0, config.hidden_size)
                if basis is None
                else torch.as_tensor(basis, dtype=torch.float32)
            ),
        )
        self.register_buffer(
            'center',
            (
                torch.zeros(config.hidden_size)
                if center is None
                else torch.as_tensor(center, dtype=torch.float32)
            ),
        )
        if arm in ['style', 'memory']:
            self.style = nn.Sequential(
                nn.Linear(129, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(COMMON['dropout']),
                nn.Linear(128, 128),
            )
            self.style_head = nn.Linear(128, 18)
            if arm == 'memory':
                self.slots = nn.Parameter(torch.randn(18, 2, 128) * 0.05)
                self.slot_weight = nn.Parameter(torch.tensor(-1.0))
        if arm in ['cnn', 'conv_transformer']:
            self.convs = nn.ModuleList([nn.Conv1d(128, 32, k) for k in [2, 3, 4, 5]])
            self.summary = nn.Parameter(torch.zeros(1, 1, 128))
            self.cnn_norm = nn.LayerNorm(128)
            self.cnn_head = nn.Linear(256, 18)
            position = torch.arange(COMMON['max_length'] + 1).float().unsqueeze(1)
            freq = torch.exp(torch.arange(0, 128, 2).float() * (-math.log(10000) / 128))
            pe = torch.zeros(COMMON['max_length'] + 1, 128)
            pe[:, 0::2] = torch.sin(position * freq)
            pe[:, 1::2] = torch.cos(position * freq)
            self.register_buffer('positions', pe.unsqueeze(0))
            if arm == 'conv_transformer':
                layer = nn.TransformerEncoderLayer(
                    128,
                    4,
                    256,
                    dropout=COMMON['dropout'],
                    activation='gelu',
                    batch_first=True,
                    norm_first=True,
                )
                self.attention = nn.TransformerEncoder(
                    layer, num_layers=2, enable_nested_tensor=False
                )
        for p in self.parameters():
            p.requires_grad_(True)

    def representations(self, input_ids, attention_mask):
        h = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        if self.arm == 'subspace':
            h = (
                h
                - COMMON['subspace_alpha']
                * ((h - self.center) @ self.basis.T)
                @ self.basis
            )
        x = self.project(h)
        mask = attention_mask.bool()
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(
            1
        )
        return x, pooled, mask

    def convolutional_scores(self, x, mask):
        if x.shape[1] < 5:
            padding = 5 - x.shape[1]
            x = F.pad(x, (0, 0, 0, padding))
            mask = F.pad(mask, (0, padding))
        valid = mask.unfold(1, 5, 1).all(-1)
        width = x.shape[1] - 4
        seq = torch.cat(
            [F.gelu(conv(x.transpose(1, 2)))[:, :, :width] for conv in self.convs],
            dim=1,
        ).transpose(1, 2)
        seq = seq.masked_fill(~valid.unsqueeze(-1), 0)
        seq = torch.cat([self.summary.expand(len(seq), -1, -1), seq], 1)
        valid = torch.cat(
            [torch.ones(len(seq), 1, dtype=torch.bool, device=seq.device), valid], 1
        )
        seq = self.cnn_norm(seq + 0.1 * self.positions[:, : seq.shape[1]])
        if self.arm == 'conv_transformer':
            seq = self.attention(seq, src_key_padding_mask=~valid)
        mean = (seq * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        maximum = seq.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        return self.cnn_head(torch.cat([mean, maximum], -1))

    def forward(self, input_ids, attention_mask, numeric):
        x, h, mask = self.representations(input_ids, attention_mask)
        logits = self.classifier(h)
        memory = None
        if self.arm in ['style', 'memory']:
            z = self.style(numeric)
            extra = self.style_head(z)
            if self.arm == 'memory':
                similarity = torch.einsum(
                    'bd,ckd->bck',
                    F.normalize(z, dim=-1),
                    F.normalize(self.slots, dim=-1),
                )
                memory = torch.logsumexp(similarity / 0.2, -1) - math.log(2)
                extra = extra + torch.sigmoid(self.slot_weight) * (
                    memory - memory.mean(-1, keepdim=True)
                )
            logits = logits + 0.25 * extra
        if self.arm in ['cnn', 'conv_transformer']:
            logits = logits + 0.25 * self.convolutional_scores(x, mask)
        return logits, F.normalize(h, dim=-1), memory
def triplet_loss(z, y, groups):
    same = y[:, None] == y[None, :]
    same_group = groups[:, None] == groups[None, :]
    positive = same & ~same_group
    negative = ~same & same_group
    good = positive.any(-1) & negative.any(-1)
    if not good.any():
        return z.sum() * 0
    distance = (z[:, None, :] - z[None, :, :]).square().sum(-1)
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(-1).values
    hardest_negative = distance.masked_fill(~negative, torch.inf).min(-1).values
    return F.relu(
        hardest_positive[good] - hardest_negative[good] + COMMON['triplet_margin']
    ).mean()
def subspace_from_fit(embeddings, groups, rank):
    # Exclusivamente embeddings de las filas de ajuste, sin validación ni test.
    groups = np.asarray(groups)
    means = np.stack([embeddings[groups == g].mean(0) for g in sorted(set(groups))])
    center = means.mean(0)
    _, singular, vh = np.linalg.svd(means - center, full_matrices=False)
    r = min(rank, len(means) - 1, int((singular > 1e-7).sum()))
    if r < 1:
        raise ValueError('No hay variación suficiente para estimar un subespacio')
    return vh[:r].astype(np.float32), center.astype(np.float32)
class TextRows(Dataset):
    def __init__(self, tokens, indices):
        self.tokens = tokens
        self.indices = np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        return dict(
            input_ids=self.tokens['input_ids'][i],
            attention_mask=self.tokens['attention_mask'][i],
            row=i,
        )


def paired_batches(frame, fit, seed, epoch):
    rng = np.random.RandomState(seed + 1000 * epoch)
    local = frame.iloc[fit].reset_index(drop=True)
    group_rows = {
        g: part.index.to_numpy() for g, part in local.groupby('prompt_id', sort=True)
    }
    group_names = list(group_rows)
    rng.shuffle(group_names)
    batches = []
    for start in range(0, len(group_names), 2):
        names = group_names[start : start + 2]
        pool = np.concatenate([group_rows[g] for g in names])
        authors = sorted(set(local.model.iloc[pool]))
        rng.shuffle(authors)
        for j in range(0, len(authors), COMMON['authors_per_batch']):
            selected = set(authors[j : j + COMMON['authors_per_batch']])
            batch = [int(k) for k in pool if local.model.iloc[k] in selected]
            rng.shuffle(batch)
            batches.append(batch)
    rng.shuffle(batches)
    assert sorted(k for b in batches for k in b) == list(range(len(fit)))
    return batches


def loader(tokens, indices, tokenizer, batches=None):
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def collate(rows):
        ix = np.array([r.pop('row') for r in rows])
        return collator(rows), ix

    ds = TextRows(tokens, indices)
    if batches is None:
        return DataLoader(ds, batch_size=8, collate_fn=collate, num_workers=0)
    return DataLoader(ds, batch_sampler=batches, collate_fn=collate, num_workers=0)


def tensors(batch, ix, numeric, mean, scale, device):
    return dict(
        input_ids=batch['input_ids'].to(device),
        attention_mask=batch['attention_mask'].to(device),
        numeric=torch.as_tensor(
            (numeric[ix] - mean) / scale, dtype=torch.float32, device=device
        ),
    )


def precision_context(device):
    bf16 = str(device).startswith('cuda') and torch.cuda.is_bf16_supported()
    return torch.autocast(
        'cuda' if str(device).startswith('cuda') else 'cpu',
        dtype=torch.bfloat16,
        enabled=bf16,
    )
@torch.inference_mode()
def predict(model, tokens, indices, tokenizer, numeric, mean, scale, device):
    model.eval()
    scores = []
    for batch, ix in loader(tokens, indices, tokenizer):
        with precision_context(device):
            logits, _, _ = model(**tensors(batch, ix, numeric, mean, scale, device))
        scores.append(logits.float().softmax(-1).cpu().numpy())
    p = np.concatenate(scores)
    assert np.isfinite(p).all() and np.allclose(p.sum(-1), 1, atol=1e-5)
    return p
@torch.inference_mode()
def initial_prompt_basis(base, config, frame, tokens, tokenizer, fit, device):
    backbone = (
        AutoModel.from_pretrained(
            base, config=config, attn_implementation='sdpa', local_files_only=True
        )
        .to(device)
        .eval()
    )
    means = []
    for batch, ix in loader(tokens, fit, tokenizer):
        values = {k: batch[k].to(device) for k in ['input_ids', 'attention_mask']}
        with precision_context(device):
            h = backbone(**values).last_hidden_state
        mask = values['attention_mask'].unsqueeze(-1)
        means.append(
            ((h.float() * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu().numpy()
        )
    del backbone
    gc.collect()
    torch.cuda.empty_cache()
    return subspace_from_fit(
        np.concatenate(means),
        frame.prompt_id.iloc[fit].to_numpy(),
        COMMON['subspace_rank'],
    )


# Augmentation replaces microbatches; optimizer budget and class exposure stay fixed.
ORIGINAL_PAIRED_BATCHES = paired_batches
ORIGINAL_LOADER = loader
AUGMENTATION_FRACTION = 0.25
SCHEDULE_CACHE = {}
def paired_batches(frame, fit, seed, epoch):
    key = (int(seed), int(epoch))
    if key in SCHEDULE_CACHE:
        return SCHEDULE_CACHE[key]
    original = ORIGINAL_PAIRED_BATCHES(frame, fit, seed, epoch)
    rng = np.random.RandomState(seed + 1000 * epoch + 730000)
    choices = []
    for i, batch in enumerate(original):
        original_global = np.asarray(fit)[batch]
        authors = sorted(set(frame.model.iloc[original_global]))
        common = set.intersection(
            *(AUG_PROMPTS_BY_MODEL.get(m, set()) for m in authors)
        )
        if len(common) >= 2:
            choices.append((i, sorted(common)))
    target = round(AUGMENTATION_FRACTION * len(original))
    assert len(choices) >= target, (
        'Insufficient eligible batches',
        seed,
        epoch,
        len(choices),
        target,
    )
    chosen = rng.permutation(len(choices))[:target]
    result = [list(b) for b in original]
    records = []
    areas = ['philosophy', 'physics', 'mathematics', 'biology', 'computing', 'creative']
    for slot, which in enumerate(chosen):
        batch_index, common = choices[which]
        preferred = [p for p in common if AUG_DOMAIN_BY_PROMPT[p] == areas[slot % 6]]
        candidates = preferred if len(preferred) >= 2 else common
        p1, p2 = rng.choice(candidates, size=2, replace=False)
        source_rows = frame.iloc[np.asarray(fit)[original[batch_index]]]
        original_prompts = sorted(set(source_rows.prompt_id))
        assert len(original_prompts) == 2
        mapping = dict(zip(original_prompts, [p1, p2]))
        replacement = []
        for row in source_rows.itertuples():
            global_index = AUG_ROW_BY_KEY[(row.model, mapping[row.prompt_id])]
            replacement.append(FIT_LOCAL_BY_GLOBAL[global_index])
            records.append(
                dict(
                    seed=seed,
                    epoch=epoch,
                    batch=batch_index,
                    id=frame.id.iloc[global_index],
                    model=row.model,
                    prompt_id=frame.prompt_id.iloc[global_index],
                    domain=AUG_DOMAIN_BY_PROMPT[frame.prompt_id.iloc[global_index]],
                    subtopic=AUG_SUBTOPIC_BY_PROMPT[frame.prompt_id.iloc[global_index]],
                )
            )
        result[batch_index] = replacement
    for before, after in zip(original, result):
        assert len(before) == len(after)
        assert (
            frame.model.iloc[np.asarray(fit)[before]].tolist()
            == frame.model.iloc[FIT_DATASET_INDICES[after]].tolist()
        )
    used = [i for b in result for i in FIT_DATASET_INDICES[b]]
    assert not set(used) & set(SPLITS['dev']) and not set(used) & set(SPLITS['holdout'])
    assert len(result) == len(original) and sum(map(len, result)) == len(fit)
    audit_dir = OUT / 'sampling'
    audit_dir.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(
        audit_dir / f'seed{seed}_epoch{epoch}.csv', index=False
    )
    save_json(
        audit_dir / f'seed{seed}_epoch{epoch}.json',
        dict(
            seed=seed,
            epoch=epoch,
            microbatches=len(result),
            replaced_microbatches=target,
            original_equivalent_rows=len(fit),
            synthetic_exposures=len(records),
            synthetic_unique_rows=len({r['id'] for r in records}),
            optimizer_steps=math.ceil(len(result) / COMMON['accumulation']),
            class_order_and_counts_preserved=True,
            original_evaluation_rows_used_in_training=0,
        ),
    )
    SCHEDULE_CACHE[key] = result
    return result
def loader(tokens, indices, tokenizer, batches=None):
    # fit_arm receives the original fit for class weights and numeric normalization.
    # Only its training loader gains access to accepted augmented indices.
    if batches is not None:
        return ORIGINAL_LOADER(tokens, FIT_DATASET_INDICES, tokenizer, batches)
    return ORIGINAL_LOADER(tokens, indices, tokenizer, batches)
from IPython.display import display, Markdown
import matplotlib.pyplot as plt
CORE_SHA256 = '182cf76cb0f18d703fa2d264673b2738c2aa215122b04b381ed7ce968f37eaf3'
ENGINE_SHA256 = 'cf461dc3761a43109c141fcd898c6e18b04cc02bdeb5dabe183bc07f7aa04757'
HYBRID_EXTENSION_SHA256 = (
    'e928db75b3d1d109017d0ea4b97a992ba7d50cafc316733c4c874f9add8370c1'
)
SCOPE_EXTENSION_SHA256 = (
    '8f7c8be3653cb95612277f4a704d365d3ed21cf2dfa781353f8364a57810b076'
)
import fcntl, subprocess, contextlib, platform, shutil
from huggingface_hub import snapshot_download

CAMPAIGN_ID = 'ideas_convergence_v1'
IS_KAGGLE = Path('/kaggle/working').exists()
ROOT = (
    Path('/kaggle/working')
    if IS_KAGGLE
    else next(
        p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'data/train.csv').exists()
    )
)
CAMPAIGN = ROOT / 'outputs' / CAMPAIGN_ID
POLICY = dict(
    monitor='development_balanced_accuracy',
    min_delta=0.002,
    every_steps=60,
    minimum_steps=600,
    minimum_splice_steps=5179,
    patience_checks=8,
    lr_reduction_factor=0.5,
    lr_reductions_before_stop=3,
    warmup_steps=60,
    max_steps=12000,
    max_splice_steps=20716,
    checkpoint_every_steps=120,
    label_smoothing=0.05,
    selection='maximum development BA, tie minimum development CE, then earliest step',
    stop_label='development_plateau',
    cap_label='max_budget_not_converged',
    target='best observed development BA for this recipe, not a guaranteed global maximum',
)
CONDITIONS = [
    'originals',
    'augmentation_2837',
    'augmentation_5512',
    'augmentation_5512_kimi2',
]
BASE_RUN = Path('outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1')
OLD_RUN = Path(
    'outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1'
)
MORE_RUN = Path(
    'outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1'
)
SPLICE_RUN = Path('outputs/experiments/splice_originals_v001')
def atomic_torch(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def state_rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def set_rng(r):
    random.setstate(r['python'])
    np.random.set_state(r['numpy'])
    torch.set_rng_state(r['torch'])
    if r['cuda']:
        torch.cuda.set_rng_state_all(r['cuda'])
def plateau_update(state, score, step, minimum, policy=POLICY):
    state = dict(state)
    if score > state['anchor'] + policy['min_delta']:
        state.update(anchor=score, bad=0)
    else:
        state['bad'] += 1
    action = 'continue'
    if step >= minimum and state['bad'] >= policy['patience_checks']:
        if state['reductions'] < policy['lr_reductions_before_stop']:
            state['reductions'] += 1
            state['bad'] = 0
            action = 'reduce_lr'
        else:
            action = 'development_plateau'
    return state, action
def setup_context(condition):
    global FRAME, SPLITS, FIT_DATASET_INDICES, FIT_LOCAL_BY_GLOBAL, AUG_ROW_BY_KEY, AUG_PROMPTS_BY_MODEL
    global AUG_DOMAIN_BY_PROMPT, AUG_SUBTOPIC_BY_PROMPT, AUGMENTATION_FRACTION, OUT
    original = pd.read_csv(
        locate_data() / 'train.csv', dtype=str, keep_default_na=False
    )
    assert len(original) == 2699 and original.id.is_unique
    splits = split_rows(original)
    assert [len(splits[k]) for k in ['fit', 'dev', 'holdout']] == [1727, 432, 540]
    parts = {k: original.id.iloc[v].tolist() for k, v in splits.items()}
    if not IS_KAGGLE:
        assert (
            parts
            == json.loads((ROOT / BASE_RUN / 'protocol.json').read_text())['partitions']
        )
    splice = condition in ['all_splices', 'matched_repeated_originals']
    augmentation = condition.startswith('augmentation')
    source_hashes = {'original_train': sha_file(locate_data() / 'train.csv')}
    aug = pd.DataFrame(
        columns=['id', 'prompt_id', 'text', 'model', 'domain', 'subtopic']
    )
    if augmentation:
        assert (
            not IS_KAGGLE
        ), 'Private generated data are not uploaded by these notebooks.'
        p = (
            ROOT
            / (OLD_RUN if condition == 'augmentation_2837' else MORE_RUN)
            / 'accepted_augmentation.csv'
        )
        aug = pd.read_csv(p, dtype=str, keep_default_na=False)
        assert len(aug) == (2837 if condition == 'augmentation_2837' else 5512)
        forbidden = set(
            original.prompt_id.iloc[np.r_[splits['dev'], splits['holdout']]]
        )
        assert not set(aug.source_prompt_group) & forbidden
        assert not set(aug.id) & set(original.id)
        source_hashes['accepted_augmentation'] = sha_file(p)
    frame = (
        pd.concat(
            [original, aug[['id', 'prompt_id', 'text', 'model']]], ignore_index=True
        )
        if augmentation
        else original.copy()
    )
    schedule_arrays = None
    ids_cache = None
    lengths = None
    if splice:
        assert not IS_KAGGLE
        data = ROOT / 'data/experiments/splice_originals_v001'
        manifest = json.loads((data / 'manifest.json').read_text())
        assert manifest['accepted'] == 163970
        for name, h in manifest['files_sha256'].items():
            assert sha_file(data / name) == h
        for k in splits:
            assert (
                pd.read_parquet(data / f'{k}_originals.parquet').id.tolist() == parts[k]
            )
        mixed = pd.read_parquet(data / 'synthetic_splices.parquet')
        ix = {x: i for i, x in enumerate(original.id)}
        a = np.array([ix[x] for x in mixed.source_id_a])
        b = np.array([ix[x] for x in mixed.source_id_b])
        assert set(a) | set(b) == set(splits['fit'])
        frame = pd.concat(
            [
                original,
                mixed[['id', 'text', 'model']].assign(prompt_id='experimental_splice'),
            ],
            ignore_index=True,
        )
        schedule_arrays = {
            'all_splices': np.r_[splits['fit'], np.arange(len(original), len(frame))],
            'matched_repeated_originals': np.r_[splits['fit'], a],
        }
        assert len(schedule_arrays['all_splices']) == 165697
        cache = ROOT / SPLICE_RUN / 'token_cache'
        cm = json.loads((cache / 'manifest.json').read_text())
        assert cm['identity']['data_manifest_sha256'] == sha_file(
            data / 'manifest.json'
        )
        for name, h in cm['files_sha256'].items():
            assert sha_file(cache / name) == h
        ids_cache = np.load(cache / 'input_ids.npy', mmap_mode='r')
        lengths = np.load(cache / 'lengths.npy', mmap_mode='r')
        assert len(ids_cache) == len(frame)
        source_hashes['splice_manifest'] = sha_file(data / 'manifest.json')
    labels = sorted(original.model.unique())
    targets = frame.model.map(dict(zip(labels, range(18)))).to_numpy()
    if splice:
        assert np.array_equal(
            targets[schedule_arrays['all_splices']],
            targets[schedule_arrays['matched_repeated_originals']],
        )
    base = snapshot_download(
        COMMON['model'], revision=COMMON['revision'], local_files_only=not IS_KAGGLE
    )
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    config.reference_compile = False
    tokens = (
        None
        if splice
        else tokenizer(
            frame.text.tolist(), truncation=True, max_length=COMMON['max_length']
        )
    )
    numeric = (
        np.zeros((len(frame), 129), dtype=np.float32)
        if splice
        else style_matrix(frame.text.tolist())[0]
    )
    mean, scale = scaler_fit(numeric, splits['fit'])
    # Identical fit-only basis across all arms; compute once per host, never from evaluation rows.
    basis_path = CAMPAIGN / 'prompt_basis.npz'
    if (ROOT / BASE_RUN / 'prompt_basis.npz').exists():
        basis_path = ROOT / BASE_RUN / 'prompt_basis.npz'
    basis = center = None
    if basis_path.exists():
        arr = np.load(basis_path, allow_pickle=False)
        assert arr['fit_ids'].tolist() == parts['fit']
        basis, center = arr['basis'], arr['center']
    FRAME = frame
    SPLITS = splits
    OUT = CAMPAIGN / condition
    OUT.mkdir(parents=True, exist_ok=True)
    FIT_DATASET_INDICES = (
        np.r_[splits['fit'], np.arange(len(original), len(frame))]
        if augmentation
        else splits['fit']
    )
    FIT_LOCAL_BY_GLOBAL = {int(g): i for i, g in enumerate(FIT_DATASET_INDICES)}
    AUG_ROW_BY_KEY = {
        (r.model, r.prompt_id): len(original) + i
        for i, r in enumerate(aug.itertuples())
    }
    AUG_PROMPTS_BY_MODEL = {m: set(d.prompt_id) for m, d in aug.groupby('model')}
    AUG_DOMAIN_BY_PROMPT = dict(zip(aug.prompt_id, aug.domain))
    AUG_SUBTOPIC_BY_PROMPT = dict(zip(aug.prompt_id, aug.subtopic))
    AUGMENTATION_FRACTION = 0.25 if condition == 'augmentation_2837' else 0.5
    SCHEDULE_CACHE.clear()
    protocol = dict(
        campaign=CAMPAIGN_ID,
        policy=POLICY,
        common=COMMON,
        condition=condition,
        source_hashes=source_hashes,
        partitions=parts,
        labels=labels,
        code_sha256=ENGINE_SHA256,
        core_sha256=CORE_SHA256,
        evaluation='540 historical original texts; no new independent confirmation; no leaderboard score',
        exposure_fraction=AUGMENTATION_FRACTION if augmentation else 0,
        kimi_multiplier=2 if condition.endswith('kimi2') else 1,
        precision='BF16 when supported, otherwise FP32; recorded per run',
    )
    p = OUT / 'protocol.json'
    if p.exists():
        assert (
            json.loads(p.read_text()) == protocol
        ), 'Protocol changed: create a new campaign.'
    else:
        save_json(p, protocol)
    return dict(
        frame=frame,
        original=original,
        targets=targets,
        labels=labels,
        splits=splits,
        base=base,
        config=config,
        tokenizer=tokenizer,
        tokens=tokens,
        numeric=numeric,
        mean=mean,
        scale=scale,
        basis=basis,
        center=center,
        splice=splice,
        augmentation=augmentation,
        ids_cache=ids_cache,
        lengths=lengths,
        schedules=schedule_arrays,
        protocol_sha256=sha_file(p),
        groups=pd.factorize(frame.prompt_id, sort=True)[0],
        condition=condition,
    )
def batches_for(ctx, seed, epoch):
    if ctx['splice']:
        # Each pass uses all entries; same class sequence for both paired conditions.
        order = np.random.RandomState(seed + 1000 * (epoch - 1)).permutation(165697)
        ix = ctx['schedules'][ctx['condition']][order]
        return [ix[i : i + 8] for i in range(0, len(ix), 8)]
    local = (
        paired_batches(FRAME, SPLITS['fit'], seed, epoch)
        if ctx['augmentation']
        else ORIGINAL_PAIRED_BATCHES(FRAME, SPLITS['fit'], seed, epoch)
    )
    indices = FIT_DATASET_INDICES if ctx['augmentation'] else SPLITS['fit']
    return [indices[np.asarray(b)] for b in local]


def inputs_for(ctx, ix, device):
    if ctx['splice']:
        size = min(
            COMMON['max_length'], math.ceil(int(ctx['lengths'][ix].max()) / 8) * 8
        )
        ids = torch.as_tensor(
            np.array(ctx['ids_cache'][ix, :size]), dtype=torch.long, device=device
        )
        lens = torch.as_tensor(np.array(ctx['lengths'][ix]), device=device)
        batch = dict(
            input_ids=ids,
            attention_mask=(
                torch.arange(size, device=device)[None, :] < lens[:, None]
            ).long(),
        )
    else:
        rows = [
            {k: ctx['tokens'][k][int(i)] for k in ['input_ids', 'attention_mask']}
            for i in ix
        ]
        padded = ctx['tokenizer'].pad(
            rows, padding=True, pad_to_multiple_of=8, return_tensors='pt'
        )
        batch = {
            k: v.to(device)
            for k, v in padded.items()
            if k in ['input_ids', 'attention_mask']
        }
    batch['numeric'] = torch.as_tensor(
        (ctx['numeric'][ix] - ctx['mean']) / ctx['scale'],
        dtype=torch.float32,
        device=device,
    )
    return batch
@torch.inference_mode()
def evaluate_rows(model, ctx, indices, device):
    model.eval()
    values = []
    for start in range(0, len(indices), 8):
        with precision_context(device):
            logits, _, _ = model(**inputs_for(ctx, indices[start : start + 8], device))
        values.append(logits.float().softmax(-1).cpu().numpy())
    result = np.concatenate(values)
    assert np.isfinite(result).all() and np.allclose(result.sum(1), 1, atol=1e-5)
    return result
def train_to_plateau(ctx, arm, seed):
    folder = CAMPAIGN / ctx['condition'] / f'{arm}_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / 'complete.json'
    if complete.exists():
        record = json.loads(complete.read_text())
        assert record['protocol_sha256'] == ctx['protocol_sha256']
        for key, name in [
            ('checkpoint_sha256', 'selected.pt'),
            ('heldout_sha256', 'heldout.npz'),
        ]:
            assert record[key] == sha_file(folder / name)
        return record
    device = torch.device('cuda:0')
    seed_all(seed)
    if arm == 'subspace' and ctx['basis'] is None:
        ctx['basis'], ctx['center'] = initial_prompt_basis(
            ctx['base'],
            ctx['config'],
            ctx['frame'],
            ctx['tokens'],
            ctx['tokenizer'],
            ctx['splits']['fit'],
            device,
        )
        np.savez_compressed(
            CAMPAIGN / 'prompt_basis.npz',
            basis=ctx['basis'],
            center=ctx['center'],
            fit_ids=ctx['frame'].id.iloc[ctx['splits']['fit']].to_numpy(dtype=str),
        )
        seed_all(seed)
    model = CommonModel(
        copy.deepcopy(ctx['config']),
        arm,
        ctx['base'],
        ctx['basis'] if arm == 'subspace' else None,
        ctx['center'] if arm == 'subspace' else None,
    ).to(device)
    model.backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant': False}
    )
    assert any(p.requires_grad for p in model.parameters())
    initial = hashlib.sha256()
    for name, p in model.named_parameters():
        if name.startswith(('backbone.', 'project.', 'classifier.')):
            initial.update(p.detach().cpu().numpy().tobytes())
    reference = CAMPAIGN / f'initial_shared_seed{seed}.json'
    if reference.exists():
        assert (
            initial.hexdigest()
            == json.loads(reference.read_text())['initial_shared_sha256']
        )
    else:
        save_json(
            reference,
            dict(initial_shared_sha256=initial.hexdigest(), seed=seed, head=HEAD),
        )
    optimizer_groups = []
    for trunk in [True, False]:
        for decay in [True, False]:
            params = [
                p
                for name, p in model.named_parameters()
                if p.requires_grad
                and name.startswith('backbone.') == trunk
                and (p.ndim > 1) == decay
            ]
            if params:
                optimizer_groups.append(
                    dict(
                        params=params,
                        lr=COMMON['backbone_lr'] if trunk else COMMON['head_lr'],
                        weight_decay=COMMON['weight_decay'] if decay else 0,
                    )
                )
    opt = torch.optim.AdamW(optimizer_groups)
    base_lrs = [g['lr'] for g in opt.param_groups]
    counts = np.bincount(ctx['targets'][ctx['splits']['fit']], minlength=18)
    weights = torch.as_tensor(
        len(ctx['splits']['fit']) / (18 * counts), dtype=torch.float32, device=device
    )
    if ctx['condition'].endswith('kimi2'):
        weights[ctx['labels'].index('kimi-k3')] *= 2
    minimum = (
        POLICY['minimum_splice_steps'] if ctx['splice'] else POLICY['minimum_steps']
    )
    cap = POLICY['max_splice_steps'] if ctx['splice'] else POLICY['max_steps']
    state = dict(
        step=0,
        epoch=1,
        next_microbatch=0,
        rows_seen=0,
        best_ba=-1.0,
        best_ce=1e9,
        best_step=0,
        plateau=dict(anchor=-1.0, bad=0, reductions=0),
        elapsed_seconds=0.0,
        history=[],
        stop_reason=None,
        gradient_audited=False,
        loss_sum=0.0,
        loss_rows=0,
    )
    resume = folder / 'resume.pt'
    if resume.exists():
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        assert (
            ck['protocol_sha256'] == ctx['protocol_sha256']
            and ck['initial_sha256'] == initial.hexdigest()
        )
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        state = ck['progress']
        set_rng(ck['rng'])
        del ck
    else:
        seed_all(seed)
    prior = state['elapsed_seconds']
    started = time.monotonic()

    def save_resume():
        state['elapsed_seconds'] = prior + time.monotonic() - started
        atomic_torch(
            resume,
            dict(
                model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                optimizer=opt.state_dict(),
                progress=state,
                rng=state_rng(),
                protocol_sha256=ctx['protocol_sha256'],
                initial_sha256=initial.hexdigest(),
            ),
        )

    def progress():
        save_json(
            CAMPAIGN / 'state.json',
            dict(
                status='training',
                condition=ctx['condition'],
                arm=arm,
                seed=seed,
                step=state['step'],
                best_development_ba=state['best_ba'],
                plateau=state['plateau'],
                completed=len(list(CAMPAIGN.glob('*/*/complete.json'))),
                total=len(FT_ARMS),
                pid=os.getpid(),
                updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                maximum_steps=cap,
            ),
        )

    environment = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        transformers=importlib.metadata.version('transformers'),
        python=platform.python_version(),
        precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32',
        host='kaggle' if IS_KAGGLE else 'local',
    )
    save_json(folder / 'environment.json', environment)
    while state['step'] < cap and state['stop_reason'] is None:
        batches = batches_for(ctx, seed, state['epoch'])
        start = state['next_microbatch']
        assert start % 4 == 0 or start == len(batches)
        for first in range(start, len(batches), 4):
            if state['step'] >= cap:
                break
            model.train()
            opt.zero_grad(set_to_none=True)
            block = batches[first : first + 4]
            rows = sum(map(len, block))
            factor = (
                min(1.0, (state['step'] + 1) / POLICY['warmup_steps'])
                * POLICY['lr_reduction_factor'] ** state['plateau']['reductions']
            )
            for group, lr in zip(opt.param_groups, base_lrs):
                group['lr'] = lr * factor
            for ix in block:
                yy = torch.as_tensor(ctx['targets'][ix], device=device)
                gg = torch.as_tensor(ctx['groups'][ix], device=device)
                with precision_context(device):
                    logits, z, memory = model(**inputs_for(ctx, ix, device))
                    loss = F.cross_entropy(
                        logits,
                        yy,
                        weight=weights,
                        label_smoothing=COMMON['label_smoothing'],
                    )
                    if arm == 'triplet':
                        loss = loss + COMMON['triplet_weight'] * triplet_loss(z, yy, gg)
                    if arm == 'memory':
                        loss = loss + COMMON['memory_weight'] * F.cross_entropy(
                            memory, yy, weight=weights
                        )
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                (loss * len(ix) / rows).backward()
                state['loss_sum'] += float(loss.detach()) * len(ix)
                state['loss_rows'] += len(ix)
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            watched = None
            if not state['gradient_audited']:
                assert all(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.requires_grad
                )
                assert all(
                    p.grad is None for p in model.parameters() if not p.requires_grad
                )
                matrices = [
                    (n, p)
                    for n, p in model.named_parameters()
                    if p.requires_grad and n.startswith('backbone.') and p.ndim > 1
                ]
                if not matrices:
                    matrices = [
                        (n, p)
                        for n, p in model.named_parameters()
                        if p.requires_grad and p.ndim > 1
                    ]
                watched = [matrices[0], matrices[len(matrices) // 2], matrices[-1]]
                audit_indices = {
                    n: p.grad.detach()
                    .flatten()
                    .abs()
                    .topk(min(4096, p.numel()))
                    .indices
                    for n, p in watched
                }
                assert all(
                    p.grad.detach().flatten()[audit_indices[n]].abs().max() > 0
                    for n, p in watched
                )
                before = {
                    n: p.detach().flatten()[audit_indices[n]].float().cpu().clone()
                    for n, p in watched
                }
            opt.step()
            opt.zero_grad(set_to_none=True)
            if watched:
                changes = {
                    n: float(
                        (
                            p.detach().flatten()[audit_indices[n]].float().cpu()
                            - before[n]
                        )
                        .abs()
                        .max()
                    )
                    for n, p in watched
                }
                assert all(v > 0 for v in changes.values())
                save_json(
                    folder / 'gradient_audit.json',
                    dict(
                        trainable_parameters=sum(
                            p.numel() for p in model.parameters() if p.requires_grad
                        ),
                        frozen_parameters=sum(
                            p.numel() for p in model.parameters() if not p.requires_grad
                        ),
                        initial_shared_sha256=initial.hexdigest(),
                        gradient_norm=float(norm),
                        watched_parameter_changes=changes,
                    ),
                )
                state['gradient_audited'] = True
            state['step'] += 1
            state['rows_seen'] += rows
            state['next_microbatch'] = first + len(block)
            evaluate = (
                state['step'] % POLICY['every_steps'] == 0 or state['step'] == cap
            )
            if evaluate:
                p = evaluate_rows(model, ctx, ctx['splits']['dev'], device)
                y = ctx['targets'][ctx['splits']['dev']]
                ba = float(balanced_accuracy_score(y, p.argmax(1)))
                ce = float(-np.log(p[np.arange(len(y)), y].clip(1e-8)).mean())
                if ba > state['best_ba'] + 1e-12 or (
                    abs(ba - state['best_ba']) <= 1e-12 and ce < state['best_ce']
                ):
                    state.update(best_ba=ba, best_ce=ce, best_step=state['step'])
                    atomic_torch(
                        folder / 'selected.pt',
                        dict(
                            state={
                                k: v.detach().cpu()
                                for k, v in model.state_dict().items()
                            },
                            arm=arm,
                            seed=seed,
                            step=state['step'],
                            labels=ctx['labels'],
                            config=ctx['config'].to_dict(),
                            mean=ctx['mean'],
                            scale=ctx['scale'],
                            basis=model.basis.cpu().numpy(),
                            center=model.center.cpu().numpy(),
                            protocol_sha256=ctx['protocol_sha256'],
                        ),
                    )
                    np.savez_compressed(
                        folder / 'development.npz',
                        probabilities=p,
                        ids=ctx['frame']
                        .id.iloc[ctx['splits']['dev']]
                        .to_numpy(dtype=str),
                        targets=y,
                    )
                state['plateau'], action = plateau_update(
                    state['plateau'], ba, state['step'], minimum
                )
                if action == 'development_plateau':
                    state['stop_reason'] = action
                row = dict(
                    step=state['step'],
                    epoch=state['epoch'],
                    dev_ba=ba,
                    dev_accuracy=float((p.argmax(1) == y).mean()),
                    dev_ce=ce,
                    train_loss=state['loss_sum'] / state['loss_rows'],
                    lr=opt.param_groups[0]['lr'],
                    action=action,
                    elapsed_seconds=prior + time.monotonic() - started,
                )
                state['history'].append(row)
                state['loss_sum'] = 0.0
                state['loss_rows'] = 0
                save_json(folder / 'history.json', state['history'])
                print(
                    json.dumps(
                        dict(condition=ctx['condition'], arm=arm, seed=seed, **row)
                    ),
                    flush=True,
                )
            if state['step'] % 20 == 0 or evaluate:
                progress()
            if evaluate or state['step'] % POLICY['checkpoint_every_steps'] == 0:
                save_resume()
            if state['stop_reason']:
                break
        if state['next_microbatch'] >= len(batches):
            state['epoch'] += 1
            state['next_microbatch'] = 0
    if state['stop_reason'] is None:
        state['stop_reason'] = 'max_budget_not_converged'
    save_resume()
    chosen = torch.load(folder / 'selected.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(chosen['state'])
    held = evaluate_rows(model, ctx, ctx['splits']['holdout'], device)
    y = ctx['targets'][ctx['splits']['holdout']]
    np.savez_compressed(
        folder / 'heldout.npz',
        probabilities=held,
        ids=ctx['frame'].id.iloc[ctx['splits']['holdout']].to_numpy(dtype=str),
        targets=y,
        labels=np.asarray(ctx['labels']),
    )
    record = dict(
        condition=ctx['condition'],
        arm=arm,
        seed=seed,
        accuracy=float((held.argmax(1) == y).mean()),
        balanced_accuracy=float(balanced_accuracy_score(y, held.argmax(1))),
        correct=int((held.argmax(1) == y).sum()),
        rows=len(y),
        best_development_ba=state['best_ba'],
        selected_step=state['best_step'],
        optimizer_steps=state['step'],
        stop_reason=state['stop_reason'],
        rows_seen=state['rows_seen'],
        elapsed_seconds=prior + time.monotonic() - started,
        environment=environment,
        protocol_sha256=ctx['protocol_sha256'],
        checkpoint_sha256=sha_file(folder / 'selected.pt'),
        heldout_sha256=sha_file(folder / 'heldout.npz'),
        scope='Historical original holdout; exploratory; checkpoint selected only on development',
    )
    save_json(complete, record)
    # Keep chosen weights for every fit; full optimizer state is retained for incomplete/capped runs.
    if state['stop_reason'] == 'development_plateau':
        resume.unlink()
    del model, opt, chosen
    gc.collect()
    torch.cuda.empty_cache()
    print('COMPLETE', json.dumps(record), flush=True)
    return record
def notebook_run(jobs):
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    lock = (CAMPAIGN / 'training.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(2)
    active = None
    ctx = None
    for job in jobs:
        if active != job['condition']:
            ctx = setup_context(job['condition'])
            active = job['condition']
        train_to_plateau(ctx, job['arm'], job['seed'])
    save_json(
        CAMPAIGN / 'state.json',
        dict(
            status='assigned_jobs_complete',
            assigned_jobs=jobs,
            updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        ),
    )
def show_convergence_results():
    rows = [
        json.loads(p.read_text()) for p in sorted(CAMPAIGN.glob('*/*/complete.json'))
    ]
    if not rows:
        print(
            'Todavía no hay ajustes completos. Consultar state.json para el progreso real.'
        )
        return
    table = pd.DataFrame(rows)
    display(
        table[
            [
                'condition',
                'arm',
                'seed',
                'accuracy',
                'balanced_accuracy',
                'best_development_ba',
                'selected_step',
                'optimizer_steps',
                'stop_reason',
            ]
        ]
        .style.format(
            {
                'accuracy': '{:.2%}',
                'balanced_accuracy': '{:.2%}',
                'best_development_ba': '{:.2%}',
            }
        )
        .hide(axis='index')
    )
    table.to_csv(CAMPAIGN / 'scores_per_seed.csv', index=False)
    summary = (
        table.groupby(['condition', 'arm'])
        .agg(
            seeds=('seed', 'nunique'),
            accuracy=('accuracy', 'mean'),
            balanced_accuracy=('balanced_accuracy', 'mean'),
            steps=('optimizer_steps', 'mean'),
        )
        .reset_index()
    )
    controls = summary[summary.arm.eq('control')][
        ['condition', 'accuracy', 'balanced_accuracy']
    ].rename(columns={'accuracy': 'base_accuracy', 'balanced_accuracy': 'base_ba'})
    summary = summary.merge(controls, on='condition', how='left')
    summary['delta_accuracy_pp'] = 100 * (summary.accuracy - summary.base_accuracy)
    summary.to_csv(CAMPAIGN / 'summary.csv', index=False)
    display(
        summary.style.format(
            {
                'accuracy': '{:.2%}',
                'balanced_accuracy': '{:.2%}',
                'base_accuracy': '{:.2%}',
                'base_ba': '{:.2%}',
                'delta_accuracy_pp': '{:+.2f}',
            }
        ).hide(axis='index')
    )
    print(
        'Las medias parciales no son resultados finales de tres semillas; los modelos de presupuesto fijo se conservan aparte.'
    )
CAMPAIGN_ID = 'syntax_cnn_v1'
CAMPAIGN = ROOT / 'outputs' / CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True, exist_ok=True)
COMMON['dropout'] = 0.25
BASE_SETUP = setup_context
BASE_INPUTS = inputs_for
ARMS = ['syntax', 'pos_control', 'text_control', 'syntax_only']
ARM_LABELS = {
    'syntax': 'Texto + POS + sintaxis + CNN/atención',
    'pos_control': 'Texto + POS + CNN/atención',
    'text_control': 'Texto + CNN/atención',
    'syntax_only': 'Texto + POS + sintaxis, sin CNN/atención',
}
HEAD = dict(
    widths=[768, 384, 192, 96, 18],
    dropout=0.25,
    cnn=dict(
        input_width=384,
        kernels=[2, 3, 4, 5],
        channels_per_kernel=32,
        attention_layers=2,
        attention_heads=4,
        attention_width=128,
        feedforward_width=256,
        residual_logits_weight=0.25,
        branch_initial_seed=1044,
    ),
)
TEXT_HISTORICAL = ROOT / 'outputs/ideas_convergence_v1/originals/control_seed44'
def setup_hybrid_context():
    ctx = BASE_SETUP('originals')
    features = ROOT / 'outputs/syntax_labels_v1/features'
    manifest = json.loads((features / 'manifest.json').read_text())
    assert manifest['rows'] == len(ctx['frame']) == 2699
    assert manifest['identity']['source_sha256'] == sha_file(ROOT / 'data/train.csv')
    for name, digest in manifest['files_sha256'].items():
        assert sha_file(features / name) == digest
    pos_dir = ROOT / 'outputs/pos_labels_v1/features'
    pos_manifest = json.loads((pos_dir / 'manifest.json').read_text())
    assert sha_file(pos_dir / 'pos_ids.npy') == pos_manifest['pos_ids_sha256']
    assert pos_manifest['original_train_sha256'] == sha_file(ROOT / 'data/train.csv')
    ctx['pos_ids'] = np.load(pos_dir / 'pos_ids.npy', allow_pickle=False)
    ctx['syntax_real'] = np.load(features / 'syntax_ids.npy', allow_pickle=False)
    ctx['syntax_shuffled'] = np.load(features / 'shuffled_ids.npy', allow_pickle=False)
    assert ctx['syntax_real'].shape == ctx['syntax_shuffled'].shape == (2699, 384, 4)
    global POS_VOCAB_SIZE, SYNTAX_VOCAB_SIZE
    POS_VOCAB_SIZE = len(pos_manifest['vocabulary'])
    SYNTAX_VOCAB_SIZE = manifest['vocabulary_size']
    protocol = json.loads((CAMPAIGN / 'originals/protocol.json').read_text())
    old = json.loads((TEXT_HISTORICAL.parent / 'protocol.json').read_text())
    for key in ['policy', 'partitions', 'labels', 'source_hashes']:
        assert protocol[key] == old[key], key
    protocol.update(
        condition='hybrid_head',
        head=HEAD,
        arm_order=ARMS,
        seed=44,
        syntax_manifest_sha256=sha_file(features / 'manifest.json'),
        pos_manifest_sha256=sha_file(pos_dir / 'manifest.json'),
        extension_sha256=HYBRID_EXTENSION_SHA256,
        initial_alpha=0.1,
        levels=4,
        primary_comparison='syntax vs pos_control, both CNN and deep head: additional syntax',
        secondary_comparison='syntax vs text_control, both CNN and deep head: POS plus syntax',
        cnn_comparison='syntax vs syntax_only; CNN and attention contribution with syntax held fixed',
        historical_comparison='Different heads: total recipe difference only, not isolated syntax effect',
        automatic_extra_seeds=False,
        minimum_repeat_gain_accuracy_pp=1.0,
        reason='User requested a separate manual CNN plus syntax notebook; no minute monitor',
    )
    ctx['condition'] = 'hybrid_head'
    ctx['mode'] = 'syntax'
    path = CAMPAIGN / 'hybrid_head/protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Protocol changed'
    else:
        save_json(path, protocol)
    ctx['protocol_sha256'] = sha_file(path)
    return ctx
class DeepModel(nn.Module):
    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        super().__init__()
        self.arm = arm
        assert arm in ARMS
        config.reference_compile = False
        self.backbone = AutoModel.from_pretrained(
            base_path, config=config, attn_implementation='sdpa', local_files_only=True
        )
        self.project = nn.Sequential(
            nn.Linear(config.hidden_size, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(96, 18),
        )
        self.register_buffer('basis', torch.zeros(0, config.hidden_size))
        self.register_buffer('center', torch.zeros(config.hidden_size))
        # Shared trunk and head are initialized first, then POS, then syntax.
        if arm != 'text_control':
            self.pos_embeddings = nn.Embedding(
                POS_VOCAB_SIZE, config.hidden_size, padding_idx=0
            )
            nn.init.normal_(self.pos_embeddings.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.pos_embeddings.weight[0].zero_()
        if arm in ['syntax', 'syntax_shuffled']:
            self.syntax_embeddings = nn.ModuleList(
                [
                    nn.Embedding(SYNTAX_VOCAB_SIZE, config.hidden_size, padding_idx=0)
                    for _ in range(4)
                ]
            )
            for e in self.syntax_embeddings:
                nn.init.normal_(e.weight, mean=0.0, std=0.02)
                with torch.no_grad():
                    e.weight[0].zero_()
            self.syntax_alpha = nn.Parameter(torch.tensor(0.1))

    def syntax_vector(self, ids):
        return sum(e(ids[:, :, k]) for k, e in enumerate(self.syntax_embeddings)) / (
            ids > 0
        ).sum(-1, keepdim=True).clamp_min(1)

    def forward(self, input_ids, attention_mask, numeric, pos_ids, syntax_ids):
        embeddings = self.backbone.get_input_embeddings()(input_ids)
        if self.arm != 'text_control':
            embeddings = embeddings + self.pos_embeddings(pos_ids)
        if self.arm in ['syntax', 'syntax_shuffled']:
            embeddings = embeddings + self.syntax_alpha * self.syntax_vector(syntax_ids)
        h = self.backbone(
            inputs_embeds=embeddings, attention_mask=attention_mask
        ).last_hidden_state
        x = self.project(h)
        mask = attention_mask.bool()
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(
            1
        )
        return self.classifier(pooled), F.normalize(pooled, dim=-1), None
def inputs_for(ctx, ix, device):
    batch = BASE_INPUTS(ctx, ix, device)
    length = batch['input_ids'].shape[1]
    batch['pos_ids'] = torch.as_tensor(
        ctx['pos_ids'][ix, :length], dtype=torch.long, device=device
    )
    source = (
        ctx['syntax_shuffled']
        if ctx['mode'] == 'syntax_shuffled'
        else ctx['syntax_real']
    )
    batch['syntax_ids'] = torch.as_tensor(
        source[ix, :length], dtype=torch.long, device=device
    )
    assert not batch['pos_ids'][batch['attention_mask'] == 0].any()
    assert not batch['syntax_ids'][batch['attention_mask'] == 0].any()
    return batch
def initial_hash(model, include_pos=False):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if name.startswith(('backbone.', 'project.', 'classifier.')) or (
            include_pos and name.startswith('pos_embeddings.')
        ):
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def pair_comparison(ctx, variant_folder, control_folder, label):
    a = json.loads((control_folder / 'complete.json').read_text())
    b = json.loads((variant_folder / 'complete.json').read_text())
    assert a['environment'] == b['environment']
    for f, r in [(control_folder, a), (variant_folder, b)]:
        assert sha_file(f / 'heldout.npz') == r['heldout_sha256']
        assert sha_file(f / 'selected.pt') == r['checkpoint_sha256']
    c = np.load(control_folder / 'heldout.npz', allow_pickle=False)
    v = np.load(variant_folder / 'heldout.npz', allow_pickle=False)
    for key in ['ids', 'targets', 'labels']:
        assert np.array_equal(c[key], v[key])
    groups = ctx['frame'].set_index('id').loc[c['ids'], 'prompt_id'].to_numpy()
    assert all(
        np.array_equal(np.sort(c['targets'][groups == g]), np.arange(18))
        for g in set(groups)
    )
    c0 = c['probabilities'].argmax(1) == c['targets']
    c1 = v['probabilities'].argmax(1) == v['targets']
    deltas = np.asarray(
        [
            (c1[groups == g].astype(float) - c0[groups == g]).mean()
            for g in sorted(set(groups))
        ]
    )
    rng = np.random.RandomState(20261113)
    boot = deltas[rng.randint(len(deltas), size=(5000, len(deltas)))].mean(1) * 100
    interval = np.quantile(boot, [0.025, 0.975]).tolist()
    gain = 100 * (b['accuracy'] - a['accuracy'])
    record = dict(
        comparison=label,
        seed=44,
        control_accuracy=a['accuracy'],
        variant_accuracy=b['accuracy'],
        control_balanced_accuracy=a['balanced_accuracy'],
        variant_balanced_accuracy=b['balanced_accuracy'],
        delta_accuracy_pp=gain,
        delta_balanced_accuracy_pp=100
        * (b['balanced_accuracy'] - a['balanced_accuracy']),
        paired_prompt_95_interval_pp=interval,
        interval_includes_zero=interval[0] <= 0 <= interval[1],
        variant_stop_reason=b['stop_reason'],
        control_stop_reason=a['stop_reason'],
        corrected_errors=int((c1 & ~c0).sum()),
        introduced_errors=int((c0 & ~c1).sum()),
        next_seed_eligible=b['stop_reason'] == a['stop_reason'] == 'development_plateau'
        and gain >= 1.0 - 1e-10,
        control_result=str((control_folder / 'complete.json').relative_to(ROOT)),
        variant_result=str((variant_folder / 'complete.json').relative_to(ROOT)),
        scope='Single seed, historical holdout, exploratory; no ensemble/leaderboard improvement claimed',
    )
    return record
class HybridModel(DeepModel):
    """Deep classifier plus the historical convolution/attention residual branch."""

    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        super().__init__(
            config, 'syntax' if arm == 'syntax_only' else arm, base_path, basis, center
        )
        self.use_cnn = arm != 'syntax_only'
        if self.use_cnn:
            # Identical branch initialization regardless of optional input embeddings.
            # fork_rng restores the CPU state; do not change the CUDA generator here.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1044)
                self.convs = nn.ModuleList(
                    [nn.Conv1d(384, 32, k) for k in [2, 3, 4, 5]]
                )
                self.summary = nn.Parameter(torch.zeros(1, 1, 128))
                self.cnn_norm = nn.LayerNorm(128)
                layer = nn.TransformerEncoderLayer(
                    128,
                    4,
                    256,
                    dropout=0.25,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True,
                )
                self.attention = nn.TransformerEncoder(
                    layer, num_layers=2, enable_nested_tensor=False
                )
                self.cnn_head = nn.Linear(256, 18)
            position = torch.arange(COMMON['max_length'] + 17).float().unsqueeze(1)
            freq = torch.exp(torch.arange(0, 128, 2).float() * (-math.log(10000) / 128))
            pe = torch.zeros(COMMON['max_length'] + 17, 128)
            pe[:, 0::2] = torch.sin(position * freq)
            pe[:, 1::2] = torch.cos(position * freq)
            self.register_buffer('positions', pe.unsqueeze(0))
        self.cnn_weight = 0.25

    def convolutional_scores(self, x, mask):
        if x.shape[1] < 5:
            padding = 5 - x.shape[1]
            x = F.pad(x, (0, 0, 0, padding))
            mask = F.pad(mask, (0, padding))
        valid = mask.unfold(1, 5, 1).all(-1)
        width = x.shape[1] - 4
        seq = torch.cat(
            [F.gelu(conv(x.transpose(1, 2)))[:, :, :width] for conv in self.convs],
            dim=1,
        ).transpose(1, 2)
        seq = seq.masked_fill(~valid.unsqueeze(-1), 0)
        seq = torch.cat([self.summary.expand(len(seq), -1, -1), seq], 1)
        valid = torch.cat(
            [torch.ones(len(seq), 1, dtype=torch.bool, device=seq.device), valid], 1
        )
        seq = self.cnn_norm(seq + 0.1 * self.positions[:, : seq.shape[1]])
        seq = self.attention(seq, src_key_padding_mask=~valid)
        mean = (seq * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        maximum = seq.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        return self.cnn_head(torch.cat([mean, maximum], -1))

    def forward(self, input_ids, attention_mask, numeric, pos_ids, syntax_ids):
        embeddings = self.backbone.get_input_embeddings()(input_ids)
        if self.arm != 'text_control':
            embeddings = embeddings + self.pos_embeddings(pos_ids)
        if self.arm == 'syntax':
            embeddings = embeddings + self.syntax_alpha * self.syntax_vector(syntax_ids)
        h = self.backbone(
            inputs_embeds=embeddings, attention_mask=attention_mask
        ).last_hidden_state
        x = self.project(h)
        mask = attention_mask.bool()
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(
            1
        )
        logits = self.classifier(pooled)
        if self.use_cnn:
            logits = logits + self.cnn_weight * self.convolutional_scores(x, mask)
        return logits, F.normalize(pooled, dim=-1), None
CommonModel = HybridModel
def preflight_hybrid(ctx):
    assert torch.cuda.is_available(), 'Este notebook requiere GPU CUDA.'
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    ix = np.asarray(ctx['splits']['fit'][:2])
    batch = inputs_for(ctx, ix, device)
    hashes, branch_hashes, audits = {}, {}, {}
    null_reference = pos_reference = syntax_reference = None
    for arm in ['text_control', 'pos_control', 'syntax', 'syntax_only']:
        seed_all(44)
        model = (
            HybridModel(copy.deepcopy(ctx['config']), arm, ctx['base'])
            .to(device)
            .eval()
        )
        hashes[arm] = initial_hash(model)
        if model.use_cnn:
            digest = hashlib.sha256()
            for name, parameter in model.named_parameters():
                if name.startswith(
                    ('convs.', 'attention.', 'cnn_norm.', 'cnn_head.', 'summary')
                ):
                    digest.update(parameter.detach().cpu().numpy().tobytes())
            branch_hashes[arm] = digest.hexdigest()
        with torch.no_grad():
            zero = dict(
                batch,
                pos_ids=torch.zeros_like(batch['pos_ids']),
                syntax_ids=torch.zeros_like(batch['syntax_ids']),
            )
            if model.use_cnn:
                result = model(**zero)[0]
                if null_reference is None:
                    null_reference = result.clone()
                else:
                    assert torch.allclose(result, null_reference, atol=2e-5, rtol=2e-4)
            pos = dict(batch, syntax_ids=torch.zeros_like(batch['syntax_ids']))
            if arm == 'pos_control':
                pos_reference = model(**pos)[0].clone()
            if arm == 'syntax':
                assert torch.allclose(
                    model(**pos)[0], pos_reference, atol=2e-5, rtol=2e-4
                )
                model.cnn_weight = 0.0
                syntax_reference = model(**batch)[0].clone()
                model.cnn_weight = 0.25
            if arm == 'syntax_only':
                assert torch.allclose(
                    model(**batch)[0], syntax_reference, atol=2e-5, rtol=2e-4
                )
            actual = model(**batch)[0]
            padded = dict(batch)
            for key in ['input_ids', 'attention_mask', 'pos_ids']:
                padded[key] = F.pad(
                    batch[key],
                    (0, 8),
                    value=ctx['tokenizer'].pad_token_id if key == 'input_ids' else 0,
                )
            padded['syntax_ids'] = F.pad(batch['syntax_ids'], (0, 0, 0, 8))
            assert torch.allclose(actual, model(**padded)[0], atol=2e-5, rtol=2e-4)
        model.train()
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
        with precision_context(device):
            loss = F.cross_entropy(
                model(**batch)[0], torch.as_tensor(ctx['targets'][ix], device=device)
            )
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        if model.arm == 'syntax':
            assert model.syntax_alpha.grad.abs() > 0
            assert all(e.weight.grad.abs().max() > 0 for e in model.syntax_embeddings)
        if model.use_cnn:
            assert all(c.weight.grad.abs().max() > 0 for c in model.convs)
        audits[arm] = dict(
            loss=float(loss.detach()),
            trainable_parameters=sum(p.numel() for p in model.parameters()),
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(set(hashes.values())) == len(set(branch_hashes.values())) == 1
    save_json(
        CAMPAIGN / 'preflight.json',
        dict(
            status='passed',
            shared_hashes=hashes,
            cnn_hashes=branch_hashes,
            gradients=audits,
            padding_invariance=True,
            null_features_match=True,
            disabled_cnn_matches_syntax_only=True,
            gpu=torch.cuda.get_device_name(0),
        ),
    )
    print('PREFLIGHT correcto: controles, padding, inicialización y gradientes.')
def refresh_hybrid_results(ctx):
    folders = {a: CAMPAIGN / 'hybrid_head' / f'{a}_seed44' for a in ARMS}
    summary, comparisons = [], []
    for arm, folder in folders.items():
        if (folder / 'complete.json').exists():
            result = json.loads((folder / 'complete.json').read_text())
            summary.append(
                dict(
                    arm=arm,
                    **{
                        key: result[key]
                        for key in [
                            'accuracy',
                            'balanced_accuracy',
                            'stop_reason',
                            'optimizer_steps',
                            'selected_step',
                        ]
                    },
                )
            )
    for variant, control in [
        ('syntax', 'pos_control'),
        ('syntax', 'text_control'),
        ('syntax', 'syntax_only'),
        ('pos_control', 'text_control'),
    ]:
        if all((folders[a] / 'complete.json').exists() for a in [variant, control]):
            comparisons.append(
                pair_comparison(
                    ctx, folders[variant], folders[control], f'{variant}_vs_{control}'
                )
            )
    report = dict(
        status='complete' if len(summary) == len(ARMS) else 'partial',
        summary=summary,
        matched_comparisons=comparisons,
        seed=44,
        automatic_extra_seeds=False,
        head=HEAD,
        limitation='One seed, historical holdout, exploratory. Does not establish interaction/synergy.',
    )
    save_json(CAMPAIGN / 'results.json', report)
    pd.DataFrame(summary).to_csv(CAMPAIGN / 'summary_all.csv', index=False)
    if comparisons:
        pd.DataFrame(comparisons).to_csv(
            CAMPAIGN / 'matched_comparisons.csv', index=False
        )
    return report
def run_hybrid(ctx):
    for arm in ARMS:
        print('\nENTRENANDO:', ARM_LABELS[arm], flush=True)
        ctx['mode'] = arm
        train_to_plateau(ctx, arm, 44)
        refresh_hybrid_results(ctx)
    save_json(
        CAMPAIGN / 'state.json',
        dict(
            status='complete', updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()
        ),
    )
CAMPAIGN_ID = 'syntax_cnn_finetune_v1'
CAMPAIGN = ROOT / 'outputs' / CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True, exist_ok=True)
FT_ARMS = ['last4', 'head_only', 'full']
FT_LABELS = {
    'last4': 'Últimos 4 bloques + cabeza + POS/sintaxis',
    'head_only': 'ModernBERT congelado; cabeza + POS/sintaxis',
    'full': 'Ajuste completo',
}
HYBRID_SETUP = setup_hybrid_context
def setup_scope_context():
    ctx = HYBRID_SETUP()
    protocol = json.loads((CAMPAIGN / 'hybrid_head/protocol.json').read_text())
    protocol.update(
        condition='finetune_scope',
        arm_order=FT_ARMS,
        scope_extension_sha256=SCOPE_EXTENSION_SHA256,
        primary_comparison='last4 vs full; identical CNN + syntax architecture',
        secondary_comparison='head_only vs full; identical CNN + syntax architecture',
        cnn_comparison=None,
        historical_comparison=None,
        reason='User requested comparing which encoder layers are trainable',
        frozen_module_mode='eval',
        input_pos_syntax_always_trainable=True,
        last4_policy='layers 18..21 and final_norm trainable; embeddings and layers 0..17 frozen',
        head_only_policy='entire ModernBERT frozen, including final_norm; new modules trainable',
    )
    path = CAMPAIGN / 'finetune_scope/protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Protocol changed'
    else:
        save_json(path, protocol)
    ctx.update(condition='finetune_scope', protocol_sha256=sha_file(path))
    return ctx
class ScopeModel(HybridModel):
    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        assert arm in FT_ARMS
        super().__init__(config, 'syntax', base_path, basis, center)
        self.scope = arm
        assert len(self.backbone.layers) == 22
        if arm != 'full':
            self.backbone.requires_grad_(False)
            if arm == 'last4':
                for layer in self.backbone.layers[-4:]:
                    layer.requires_grad_(True)
                self.backbone.final_norm.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, 'scope', 'full') != 'full':
            self.backbone.eval()
            if self.scope == 'last4':
                for layer in self.backbone.layers[-4:]:
                    layer.train()
                self.backbone.final_norm.train()
        return self
CommonModel = ScopeModel
def parameter_counts(model):
    return dict(
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
        trainable_encoder=sum(
            p.numel() for p in model.backbone.parameters() if p.requires_grad
        ),
    )


def preflight_scope(ctx):
    assert torch.cuda.is_available(), 'GPU CUDA requerida'
    device = torch.device('cuda:0')
    ix = np.asarray(ctx['splits']['fit'][:2])
    batch = inputs_for(ctx, ix, device)
    hashes, audits = {}, {}
    reference = None
    for arm in FT_ARMS:
        seed_all(44)
        model = (
            ScopeModel(copy.deepcopy(ctx['config']), arm, ctx['base']).to(device).eval()
        )
        digest = hashlib.sha256()
        for p in model.parameters():
            digest.update(p.detach().cpu().numpy().tobytes())
        hashes[arm] = digest.hexdigest()
        with torch.no_grad():
            out = model(**batch)[0]
            if reference is None:
                reference = out.clone()
            else:
                assert torch.allclose(out, reference, atol=2e-5, rtol=2e-4)
        model.train()
        model.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
        with precision_context(device):
            loss = F.cross_entropy(
                model(**batch)[0], torch.as_tensor(ctx['targets'][ix], device=device)
            )
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.requires_grad
        )
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert model.pos_embeddings.weight.grad.abs().max() > 0
        assert model.syntax_alpha.grad.abs() > 0
        assert all(e.weight.grad.abs().max() > 0 for e in model.syntax_embeddings)
        for i, layer in enumerate(model.backbone.layers):
            expected = arm == 'full' or (arm == 'last4' and i >= 18)
            assert all(p.requires_grad == expected for p in layer.parameters())
            assert layer.training == expected
        if arm == 'head_only':
            assert parameter_counts(model)['trainable_encoder'] == 0
        audits[arm] = dict(**parameter_counts(model), loss=float(loss.detach()))
        print(FT_LABELS[arm], parameter_counts(model))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(set(hashes.values())) == 1
    save_json(
        CAMPAIGN / 'preflight.json',
        dict(
            status='passed',
            initial_all_parameters_sha256=hashes,
            modes=audits,
            frozen_gradients_absent=True,
            input_embedding_gradients_present=True,
        ),
    )
def refresh_scope_results(ctx):
    folders = {a: CAMPAIGN / 'finetune_scope' / f'{a}_seed44' for a in FT_ARMS}
    summary, comparisons = [], []
    for arm, folder in folders.items():
        if (folder / 'complete.json').exists():
            result = json.loads((folder / 'complete.json').read_text())
            audit = json.loads((folder / 'gradient_audit.json').read_text())
            summary.append(
                dict(
                    arm=arm,
                    trainable_parameters=audit['trainable_parameters'],
                    frozen_parameters=audit['frozen_parameters'],
                    **{
                        k: result[k]
                        for k in [
                            'accuracy',
                            'balanced_accuracy',
                            'stop_reason',
                            'optimizer_steps',
                            'selected_step',
                        ]
                    },
                )
            )
    for variant, control in [
        ('last4', 'full'),
        ('head_only', 'full'),
        ('last4', 'head_only'),
    ]:
        if all((folders[a] / 'complete.json').exists() for a in [variant, control]):
            comparisons.append(
                pair_comparison(
                    ctx, folders[variant], folders[control], f'{variant}_vs_{control}'
                )
            )
    report = dict(
        status='complete' if len(summary) == 3 else 'partial',
        summary=summary,
        matched_comparisons=comparisons,
        seed=44,
        automatic_extra_seeds=False,
    )
    save_json(CAMPAIGN / 'results.json', report)
    pd.DataFrame(summary).to_csv(CAMPAIGN / 'summary_all.csv', index=False)
    if comparisons:
        pd.DataFrame(comparisons).to_csv(
            CAMPAIGN / 'matched_comparisons.csv', index=False
        )
    return report
def run_scope(ctx):
    for arm in FT_ARMS:
        print('\nENTRENANDO:', FT_LABELS[arm], flush=True)
        ctx['mode'] = 'syntax'
        train_to_plateau(ctx, arm, 44)
        refresh_scope_results(ctx)
    save_json(
        CAMPAIGN / 'state.json',
        dict(
            status='complete', updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()
        ),
    )
