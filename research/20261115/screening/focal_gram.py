CORE_SHA256='5ec249abaa18b6be05a3ca67a47f45c45c0ba82245424a86b0982ce07488559d'
ENGINE_SHA256='574f137b8719ebe1330144c62e8ffdc908abc29e9106443345a307799ab7ccbf'
SUITE_EXTENSION_SHA256='a1f95e6fdd0732ef7e392f482dbfc7de6f2a193271347e02d76114bf4dd6d9ea'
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

# Embedded in each convergence notebook. Never imports another project module.
import fcntl, subprocess, contextlib, platform, shutil
from huggingface_hub import snapshot_download
CAMPAIGN_ID='ideas_convergence_v1'
IS_KAGGLE=Path('/kaggle/working').exists()
ROOT=Path('/kaggle/working') if IS_KAGGLE else next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
POLICY=dict(monitor='development_balanced_accuracy',min_delta=.002,every_steps=60,
            minimum_steps=600,minimum_splice_steps=5179,patience_checks=8,
            lr_reduction_factor=.5,lr_reductions_before_stop=3,warmup_steps=60,
            max_steps=12000,max_splice_steps=20716,checkpoint_every_steps=120,
            label_smoothing=.05,selection='maximum development BA, tie minimum development CE, then earliest step',
            stop_label='development_plateau',cap_label='max_budget_not_converged',
            target='best observed development BA for this recipe, not a guaranteed global maximum')
CONDITIONS=['originals','augmentation_2837','augmentation_5512','augmentation_5512_kimi2']
BASE_RUN=Path('outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1')
OLD_RUN=Path('outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1')
MORE_RUN=Path('outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1')
SPLICE_RUN=Path('outputs/experiments/splice_originals_v001')

def atomic_torch(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)

def state_rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def set_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])

def plateau_update(state,score,step,minimum,policy=POLICY):
    state=dict(state)
    if score>state['anchor']+policy['min_delta']:
        state.update(anchor=score,bad=0)
    else:state['bad']+=1
    action='continue'
    if step>=minimum and state['bad']>=policy['patience_checks']:
        if state['reductions']<policy['lr_reductions_before_stop']:
            state['reductions']+=1;state['bad']=0;action='reduce_lr'
        else:action='development_plateau'
    return state,action

def setup_context(condition):
    global FRAME,SPLITS,FIT_DATASET_INDICES,FIT_LOCAL_BY_GLOBAL,AUG_ROW_BY_KEY,AUG_PROMPTS_BY_MODEL
    global AUG_DOMAIN_BY_PROMPT,AUG_SUBTOPIC_BY_PROMPT,AUGMENTATION_FRACTION,OUT
    original=pd.read_csv(locate_data()/'train.csv',dtype=str,keep_default_na=False)
    assert len(original)==2699 and original.id.is_unique
    splits=split_rows(original);assert [len(splits[k]) for k in ['fit','dev','holdout']]==[1727,432,540]
    parts={k:original.id.iloc[v].tolist() for k,v in splits.items()}
    if not IS_KAGGLE:assert parts==json.loads((ROOT/BASE_RUN/'protocol.json').read_text())['partitions']
    splice=condition in ['all_splices','matched_repeated_originals']
    augmentation=condition.startswith('augmentation')
    source_hashes={'original_train':sha_file(locate_data()/'train.csv')}
    aug=pd.DataFrame(columns=['id','prompt_id','text','model','domain','subtopic'])
    if augmentation:
        assert not IS_KAGGLE,'Private generated data are not uploaded by these notebooks.'
        p=ROOT/(OLD_RUN if condition=='augmentation_2837' else MORE_RUN)/'accepted_augmentation.csv'
        aug=pd.read_csv(p,dtype=str,keep_default_na=False)
        assert len(aug)==(2837 if condition=='augmentation_2837' else 5512)
        forbidden=set(original.prompt_id.iloc[np.r_[splits['dev'],splits['holdout']]])
        assert not set(aug.source_prompt_group)&forbidden
        assert not set(aug.id)&set(original.id)
        source_hashes['accepted_augmentation']=sha_file(p)
    frame=pd.concat([original,aug[['id','prompt_id','text','model']]],ignore_index=True) if augmentation else original.copy()
    schedule_arrays=None;ids_cache=None;lengths=None
    if splice:
        assert not IS_KAGGLE
        data=ROOT/'data/experiments/splice_originals_v001'
        manifest=json.loads((data/'manifest.json').read_text());assert manifest['accepted']==163970
        for name,h in manifest['files_sha256'].items():assert sha_file(data/name)==h
        for k in splits:assert pd.read_parquet(data/f'{k}_originals.parquet').id.tolist()==parts[k]
        mixed=pd.read_parquet(data/'synthetic_splices.parquet');ix={x:i for i,x in enumerate(original.id)}
        a=np.array([ix[x] for x in mixed.source_id_a]);b=np.array([ix[x] for x in mixed.source_id_b])
        assert set(a)|set(b)==set(splits['fit'])
        frame=pd.concat([original,mixed[['id','text','model']].assign(prompt_id='experimental_splice')],ignore_index=True)
        schedule_arrays={'all_splices':np.r_[splits['fit'],np.arange(len(original),len(frame))],
                         'matched_repeated_originals':np.r_[splits['fit'],a]}
        assert len(schedule_arrays['all_splices'])==165697
        cache=ROOT/SPLICE_RUN/'token_cache';cm=json.loads((cache/'manifest.json').read_text())
        assert cm['identity']['data_manifest_sha256']==sha_file(data/'manifest.json')
        for name,h in cm['files_sha256'].items():assert sha_file(cache/name)==h
        ids_cache=np.load(cache/'input_ids.npy',mmap_mode='r');lengths=np.load(cache/'lengths.npy',mmap_mode='r')
        assert len(ids_cache)==len(frame)
        source_hashes['splice_manifest']=sha_file(data/'manifest.json')
    labels=sorted(original.model.unique());targets=frame.model.map(dict(zip(labels,range(18)))).to_numpy()
    if splice:assert np.array_equal(targets[schedule_arrays['all_splices']],targets[schedule_arrays['matched_repeated_originals']])
    base=snapshot_download(COMMON['model'],revision=COMMON['revision'],local_files_only=not IS_KAGGLE)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    config=AutoConfig.from_pretrained(base,local_files_only=True);config.reference_compile=False
    tokens=None if splice else tokenizer(frame.text.tolist(),truncation=True,max_length=COMMON['max_length'])
    numeric=np.zeros((len(frame),129),dtype=np.float32) if splice else style_matrix(frame.text.tolist())[0]
    mean,scale=scaler_fit(numeric,splits['fit'])
    # Identical fit-only basis across all arms; compute once per host, never from evaluation rows.
    basis_path=CAMPAIGN/'prompt_basis.npz'
    if (ROOT/BASE_RUN/'prompt_basis.npz').exists():basis_path=ROOT/BASE_RUN/'prompt_basis.npz'
    basis=center=None
    if basis_path.exists():
        arr=np.load(basis_path,allow_pickle=False);assert arr['fit_ids'].tolist()==parts['fit'];basis,center=arr['basis'],arr['center']
    FRAME=frame;SPLITS=splits;OUT=CAMPAIGN/condition;OUT.mkdir(parents=True,exist_ok=True)
    FIT_DATASET_INDICES=np.r_[splits['fit'],np.arange(len(original),len(frame))] if augmentation else splits['fit']
    FIT_LOCAL_BY_GLOBAL={int(g):i for i,g in enumerate(FIT_DATASET_INDICES)}
    AUG_ROW_BY_KEY={(r.model,r.prompt_id):len(original)+i for i,r in enumerate(aug.itertuples())}
    AUG_PROMPTS_BY_MODEL={m:set(d.prompt_id) for m,d in aug.groupby('model')}
    AUG_DOMAIN_BY_PROMPT=dict(zip(aug.prompt_id,aug.domain));AUG_SUBTOPIC_BY_PROMPT=dict(zip(aug.prompt_id,aug.subtopic))
    AUGMENTATION_FRACTION=.25 if condition=='augmentation_2837' else .5
    SCHEDULE_CACHE.clear()
    protocol=dict(campaign=CAMPAIGN_ID,policy=POLICY,common=COMMON,condition=condition,
                  source_hashes=source_hashes,partitions=parts,labels=labels,
                  code_sha256=ENGINE_SHA256,core_sha256=CORE_SHA256,
                  evaluation='540 historical original texts; no new independent confirmation; no leaderboard score',
                  exposure_fraction=AUGMENTATION_FRACTION if augmentation else 0,
                  kimi_multiplier=2 if condition.endswith('kimi2') else 1,
                  precision='BF16 when supported, otherwise FP32; recorded per run')
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Protocol changed: create a new campaign.'
    else:save_json(p,protocol)
    return dict(frame=frame,original=original,targets=targets,labels=labels,splits=splits,base=base,config=config,
                tokenizer=tokenizer,tokens=tokens,numeric=numeric,mean=mean,scale=scale,basis=basis,center=center,
                splice=splice,augmentation=augmentation,ids_cache=ids_cache,lengths=lengths,schedules=schedule_arrays,
                protocol_sha256=sha_file(p),groups=pd.factorize(frame.prompt_id,sort=True)[0],condition=condition)

def batches_for(ctx,seed,epoch):
    if ctx['splice']:
        # Each pass uses all entries; same class sequence for both paired conditions.
        order=np.random.RandomState(seed+1000*(epoch-1)).permutation(165697)
        ix=ctx['schedules'][ctx['condition']][order]
        return [ix[i:i+8] for i in range(0,len(ix),8)]
    local=paired_batches(FRAME,SPLITS['fit'],seed,epoch) if ctx['augmentation'] else ORIGINAL_PAIRED_BATCHES(FRAME,SPLITS['fit'],seed,epoch)
    indices=FIT_DATASET_INDICES if ctx['augmentation'] else SPLITS['fit']
    return [indices[np.asarray(b)] for b in local]

def inputs_for(ctx,ix,device):
    if ctx['splice']:
        size=min(COMMON['max_length'],math.ceil(int(ctx['lengths'][ix].max())/8)*8)
        ids=torch.as_tensor(np.array(ctx['ids_cache'][ix,:size]),dtype=torch.long,device=device)
        lens=torch.as_tensor(np.array(ctx['lengths'][ix]),device=device)
        batch=dict(input_ids=ids,attention_mask=(torch.arange(size,device=device)[None,:]<lens[:,None]).long())
    else:
        rows=[{k:ctx['tokens'][k][int(i)] for k in ['input_ids','attention_mask']} for i in ix]
        padded=ctx['tokenizer'].pad(rows,padding=True,pad_to_multiple_of=8,return_tensors='pt')
        batch={k:v.to(device) for k,v in padded.items() if k in ['input_ids','attention_mask']}
    batch['numeric']=torch.as_tensor((ctx['numeric'][ix]-ctx['mean'])/ctx['scale'],dtype=torch.float32,device=device)
    return batch

@torch.inference_mode()
def evaluate_rows(model,ctx,indices,device):
    model.eval();values=[]
    for start in range(0,len(indices),8):
        with precision_context(device):logits,_,_=model(**inputs_for(ctx,indices[start:start+8],device))
        values.append(logits.float().softmax(-1).cpu().numpy())
    result=np.concatenate(values);assert np.isfinite(result).all() and np.allclose(result.sum(1),1,atol=1e-5)
    return result

def train_to_plateau(ctx,arm,seed):
    folder=CAMPAIGN/ctx['condition']/f'{arm}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'selection.json'
    if complete.exists():
        record=json.loads(complete.read_text());assert record['protocol_sha256']==ctx['protocol_sha256']
        for key,name in [('checkpoint_sha256','selected.pt')]:assert record[key]==sha_file(folder/name)
        return record
    device=torch.device('cuda:0');seed_all(seed)
    if arm=='subspace' and ctx['basis'] is None:
        ctx['basis'],ctx['center']=initial_prompt_basis(ctx['base'],ctx['config'],ctx['frame'],ctx['tokens'],ctx['tokenizer'],ctx['splits']['fit'],device)
        np.savez_compressed(CAMPAIGN/'prompt_basis.npz',basis=ctx['basis'],center=ctx['center'],fit_ids=ctx['frame'].id.iloc[ctx['splits']['fit']].to_numpy(dtype=str))
        seed_all(seed)
    model=CommonModel(copy.deepcopy(ctx['config']),arm,ctx['base'],ctx['basis'] if arm=='subspace' else None,ctx['center'] if arm=='subspace' else None).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    assert all(p.requires_grad for p in model.parameters())
    initial=hashlib.sha256()
    for name,p in model.named_parameters():
        if name.startswith(('backbone.','project.','classifier.')):initial.update(p.detach().cpu().numpy().tobytes())
    reference=CAMPAIGN/f'initial_shared_seed{seed}.json'
    if reference.exists():
        assert initial.hexdigest()==json.loads(reference.read_text())['initial_shared_sha256']
    else:
        save_json(reference,dict(initial_shared_sha256=initial.hexdigest(),seed=seed,head=HEAD))
    optimizer_groups=[]
    for trunk in [True,False]:
        for decay in [True,False]:
            params=[p for name,p in model.named_parameters() if name.startswith('backbone.')==trunk and (p.ndim>1)==decay]
            if params:optimizer_groups.append(dict(params=params,lr=COMMON['backbone_lr'] if trunk else COMMON['head_lr'],weight_decay=COMMON['weight_decay'] if decay else 0))
    opt=torch.optim.AdamW(optimizer_groups);base_lrs=[g['lr'] for g in opt.param_groups]
    counts=np.bincount(ctx['targets'][ctx['splits']['fit']],minlength=18)
    weights=torch.as_tensor(len(ctx['splits']['fit'])/(18*counts),dtype=torch.float32,device=device)
    if ctx['condition'].endswith('kimi2'):weights[ctx['labels'].index('kimi-k3')]*=2
    minimum=POLICY['minimum_splice_steps'] if ctx['splice'] else POLICY['minimum_steps']
    cap=POLICY['max_splice_steps'] if ctx['splice'] else POLICY['max_steps']
    state=dict(step=0,epoch=1,next_microbatch=0,rows_seen=0,best_ba=-1.,best_ce=1e9,best_step=0,
               plateau=dict(anchor=-1.,bad=0,reductions=0),elapsed_seconds=0.,history=[],stop_reason=None,
               gradient_audited=False,loss_sum=0.,loss_rows=0)
    resume=folder/'resume.pt'
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==ctx['protocol_sha256'] and ck['initial_sha256']==initial.hexdigest()
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['progress'];set_rng(ck['rng']);del ck
    else:seed_all(seed)
    prior=state['elapsed_seconds'];started=time.monotonic()
    def save_resume():
        state['elapsed_seconds']=prior+time.monotonic()-started
        atomic_torch(resume,dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),
            progress=state,rng=state_rng(),protocol_sha256=ctx['protocol_sha256'],initial_sha256=initial.hexdigest()))
    def progress():
        save_json(CAMPAIGN/'state.json',dict(status='training',condition=ctx['condition'],arm=arm,seed=seed,
            step=state['step'],best_development_ba=state['best_ba'],plateau=state['plateau'],
            completed=len(list(CAMPAIGN.glob('*/*/complete.json'))),total=len(ARMS),pid=os.getpid(),
            updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),maximum_steps=cap))
    environment=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,transformers=importlib.metadata.version('transformers'),
        python=platform.python_version(),precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32',host='kaggle' if IS_KAGGLE else 'local')
    save_json(folder/'environment.json',environment)
    while state['step']<cap and state['stop_reason'] is None:
        batches=batches_for(ctx,seed,state['epoch'])
        start=state['next_microbatch'];assert start%4==0 or start==len(batches)
        for first in range(start,len(batches),4):
            if state['step']>=cap:break
            model.train();opt.zero_grad(set_to_none=True)
            block=batches[first:first+4];rows=sum(map(len,block));factor=min(1.,(state['step']+1)/POLICY['warmup_steps'])*POLICY['lr_reduction_factor']**state['plateau']['reductions']
            for group,lr in zip(opt.param_groups,base_lrs):group['lr']=lr*factor
            for ix in block:
                yy=torch.as_tensor(ctx['targets'][ix],device=device);gg=torch.as_tensor(ctx['groups'][ix],device=device)
                with precision_context(device):
                    logits,z,memory=model(**inputs_for(ctx,ix,device))
                    loss=suite_loss(model,logits,yy,weights)
                    if arm=='triplet':loss=loss+COMMON['triplet_weight']*triplet_loss(z,yy,gg)
                    if arm=='memory':loss=loss+COMMON['memory_weight']*F.cross_entropy(memory,yy,weight=weights)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                (loss*len(ix)/rows).backward();state['loss_sum']+=float(loss.detach())*len(ix);state['loss_rows']+=len(ix)
            norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            watched=None
            if not state['gradient_audited']:
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                matrices=[(n,p) for n,p in model.named_parameters() if n.startswith('backbone.') and p.ndim>1]
                watched=[matrices[0],matrices[len(matrices)//2],matrices[-1]]
                audit_indices={n:p.grad.detach().flatten().abs().topk(min(4096,p.numel())).indices for n,p in watched}
                assert all(p.grad.detach().flatten()[audit_indices[n]].abs().max()>0 for n,p in watched)
                before={n:p.detach().flatten()[audit_indices[n]].float().cpu().clone() for n,p in watched}
            opt.step();opt.zero_grad(set_to_none=True)
            if watched:
                changes={n:float((p.detach().flatten()[audit_indices[n]].float().cpu()-before[n]).abs().max()) for n,p in watched}
                assert all(v>0 for v in changes.values())
                save_json(folder/'gradient_audit.json',dict(trainable_parameters=sum(p.numel() for p in model.parameters()),frozen_parameters=0,
                    initial_shared_sha256=initial.hexdigest(),gradient_norm=float(norm),watched_parameter_changes=changes));state['gradient_audited']=True
            state['step']+=1;state['rows_seen']+=rows;state['next_microbatch']=first+len(block)
            evaluate=state['step']%POLICY['every_steps']==0 or state['step']==cap
            if evaluate:
                p=evaluate_rows(model,ctx,ctx['splits']['dev'],device);y=ctx['targets'][ctx['splits']['dev']]
                ba=float(balanced_accuracy_score(y,p.argmax(1)));ce=float(-np.log(p[np.arange(len(y)),y].clip(1e-8)).mean())
                if ba>state['best_ba']+1e-12 or (abs(ba-state['best_ba'])<=1e-12 and ce<state['best_ce']):
                    state.update(best_ba=ba,best_ce=ce,best_step=state['step'])
                    atomic_torch(folder/'selected.pt',dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,
                        step=state['step'],labels=ctx['labels'],config=ctx['config'].to_dict(),mean=ctx['mean'],scale=ctx['scale'],
                        basis=model.basis.cpu().numpy(),center=model.center.cpu().numpy(),protocol_sha256=ctx['protocol_sha256']))
                    np.savez_compressed(folder/'development.npz',probabilities=p,ids=ctx['frame'].id.iloc[ctx['splits']['dev']].to_numpy(dtype=str),targets=y)
                state['plateau'],action=plateau_update(state['plateau'],ba,state['step'],minimum)
                if action=='development_plateau':state['stop_reason']=action
                row=dict(step=state['step'],epoch=state['epoch'],dev_ba=ba,dev_accuracy=float((p.argmax(1)==y).mean()),dev_ce=ce,
                    train_loss=state['loss_sum']/state['loss_rows'],lr=opt.param_groups[0]['lr'],action=action,
                    elapsed_seconds=prior+time.monotonic()-started)
                state['history'].append(row);state['loss_sum']=0.;state['loss_rows']=0
                save_json(folder/'history.json',state['history']);print(json.dumps(dict(condition=ctx['condition'],arm=arm,seed=seed,**row)),flush=True)
            if state['step']%20==0 or evaluate:progress()
            if evaluate or state['step']%POLICY['checkpoint_every_steps']==0:save_resume()
            if state['stop_reason']:break
        if state['next_microbatch']>=len(batches):state['epoch']+=1;state['next_microbatch']=0
    if state['stop_reason'] is None:state['stop_reason']='max_budget_not_converged'
    save_resume()
    record=dict(arm=arm,seed=seed,selected_step=state['best_step'],best_development_ba=state['best_ba'],
        optimizer_steps=state['step'],stop_reason=state['stop_reason'],protocol_sha256=ctx['protocol_sha256'],
        checkpoint_sha256=sha_file(folder/'selected.pt'),holdout_evaluated=False)
    save_json(folder/'selection.json',record)
    del model,opt;gc.collect();torch.cuda.empty_cache()
    return record

def notebook_run(jobs):
    CAMPAIGN.mkdir(parents=True,exist_ok=True)
    lock=(CAMPAIGN/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2)
    active=None;ctx=None
    for job in jobs:
        if active!=job['condition']:
            ctx=setup_context(job['condition']);active=job['condition']
        train_to_plateau(ctx,job['arm'],job['seed'])
    save_json(CAMPAIGN/'state.json',dict(status='assigned_jobs_complete',assigned_jobs=jobs,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))

def show_convergence_results():
    rows=[json.loads(p.read_text()) for p in sorted(CAMPAIGN.glob('*/*/complete.json'))]
    if not rows:
        print('Todavía no hay ajustes completos. Consultar state.json para el progreso real.');return
    table=pd.DataFrame(rows)
    display(table[['condition','arm','seed','accuracy','balanced_accuracy','best_development_ba','selected_step','optimizer_steps','stop_reason']].style.format({'accuracy':'{:.2%}','balanced_accuracy':'{:.2%}','best_development_ba':'{:.2%}'}).hide(axis='index'))
    table.to_csv(CAMPAIGN/'scores_per_seed.csv',index=False)
    summary=table.groupby(['condition','arm']).agg(seeds=('seed','nunique'),accuracy=('accuracy','mean'),balanced_accuracy=('balanced_accuracy','mean'),steps=('optimizer_steps','mean')).reset_index()
    controls=summary[summary.arm.eq('control')][['condition','accuracy','balanced_accuracy']].rename(columns={'accuracy':'base_accuracy','balanced_accuracy':'base_ba'})
    summary=summary.merge(controls,on='condition',how='left');summary['delta_accuracy_pp']=100*(summary.accuracy-summary.base_accuracy)
    summary.to_csv(CAMPAIGN/'summary.csv',index=False)
    display(summary.style.format({'accuracy':'{:.2%}','balanced_accuracy':'{:.2%}','base_accuracy':'{:.2%}','base_ba':'{:.2%}','delta_accuracy_pp':'{:+.2f}'}).hide(axis='index'))
    print('Las medias parciales no son resultados finales de tres semillas; los modelos de presupuesto fijo se conservan aparte.')

"""Matched ModernBERT loss and learned channel-moment ablations."""
CAMPAIGN_ID='remaining_focal_gram_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
ARMS=['ce_smooth','ce','focal1','focal2','capacity32','diagonal32','gram32','covariance32',
      'capacity64','diagonal64','gram64','covariance64']
SUITE_SPEC=dict(seed=44,arms=ARMS,projection_widths=[32,64],branch_scale=.25,
    mean_control='Historical per-token projection then masked mean and linear head',
    mask='attention mask including tokenizer specials, same for every arm',
    capacity_control='Outer product of the projected token MEAN; exact same parameters as full Gram, no token covariance',
    diagonal_control='Only diagonal token second moments; zero off-diagonals, same branch width and parameters',
    focal='hard-label categorical focal; alpha uses same fit-only class weights as CE; gamma 1 or 2',
    gram_loss='CE smoothing .05, matching ce_smooth',
    holdout='Evaluate all arms only after checkpoint selections sealed; exploratory reused historical reserve')
HEAD=dict(common=[768,128,18],moment_hidden=128,branch_scale=.25)
ORIGINAL_COMMON_MODEL=CommonModel


def focal_loss(logits,y,weights,gamma):
    ce=F.cross_entropy(logits.float(),y,reduction='none')
    w=weights[y] if weights is not None else torch.ones_like(ce)
    return (w*(1-torch.exp(-ce)).pow(gamma)*ce).sum()/w.sum()


def suite_loss(model,logits,y,weights):
    if model.variant.startswith('focal'):
        return focal_loss(logits,y,weights,int(model.variant[-1]))
    return F.cross_entropy(logits,y,weight=weights,label_smoothing=0. if model.variant=='ce' else .05)


def moment_features(z,mask,kind):
    z=z.float();m=mask.to(z.dtype).unsqueeze(-1);n=m.sum(1).clamp_min(1)
    mean=(z*m).sum(1)/n
    if kind=='capacity':g=mean[:,:,None]*mean[:,None,:]
    else:
        centered=z-mean[:,None,:] if kind=='covariance' else z
        g=torch.bmm((centered*m).transpose(1,2),centered)/n.unsqueeze(-1)
        if kind=='diagonal':g=torch.diag_embed(g.diagonal(dim1=-2,dim2=-1))
    indices=torch.triu_indices(z.shape[-1],z.shape[-1],device=z.device)
    return g[:,indices[0],indices[1]]


class MomentModel(ORIGINAL_COMMON_MODEL):
    def __init__(self,config,arm,base_path=None,basis=None,center=None):
        super().__init__(config,'control',base_path,basis,center)
        self.variant=arm;self.arm=arm
        self.width=32 if arm.endswith('32') else 64 if arm.endswith('64') else 0
        if self.width:
            self.moment_project=nn.Linear(config.hidden_size,self.width,bias=False)
            size=self.width*(self.width+1)//2
            self.moment_head=nn.Sequential(nn.LayerNorm(size),nn.Linear(size+128,128),nn.GELU(),nn.Dropout(COMMON['dropout']),nn.Linear(128,18))

    def forward(self,input_ids,attention_mask,numeric):
        h=self.backbone(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        x=self.project(h);mask=attention_mask.bool()
        pooled=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        logits=self.classifier(pooled)
        if self.width:
            z=self.moment_project(h)
            kind=self.variant[:-2]
            moments=moment_features(z,mask,kind)
            # Normalize moments separately, then concatenate the common mean representation.
            combined=torch.cat([pooled,self.moment_head[0](moments)],-1)
            extra=combined
            for module in list(self.moment_head)[1:]:extra=module(extra)
            logits=logits+.25*extra
        return logits,F.normalize(pooled,dim=-1),None


CommonModel=MomentModel
BASE_SETUP_CONTEXT=setup_context


def setup_suite():
    ctx=BASE_SETUP_CONTEXT('originals')
    base=json.loads((CAMPAIGN/'originals/protocol.json').read_text())
    base.update(condition='focal_gram',suite=SUITE_SPEC,extension_sha256=SUITE_EXTENSION_SHA256)
    out=CAMPAIGN/'focal_gram';out.mkdir(exist_ok=True)
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==base
    else:save_json(p,base)
    ctx.update(condition='focal_gram',protocol_sha256=sha_file(p))
    return ctx


def preflight_suite(ctx):
    assert torch.cuda.is_available()
    torch.set_num_threads(2);device=torch.device('cuda:0')
    lengths=np.array([len(v) for v in ctx['tokens']['input_ids']])
    ix=ctx['splits']['fit'][np.argsort(lengths[ctx['splits']['fit']])[-2:]]
    batch=inputs_for(ctx,ix,device);y=torch.as_tensor(ctx['targets'][ix],device=device)
    audits={};common_hash=None
    for arm in ARMS:
        seed_all(44);model=CommonModel(copy.deepcopy(ctx['config']),arm,ctx['base']).to(device)
        initial=hashlib.sha256()
        for name,p in model.named_parameters():
            if name.startswith(('backbone.','project.','classifier.')):initial.update(p.detach().cpu().numpy().tobytes())
        if common_hash is None:common_hash=initial.hexdigest()
        assert common_hash==initial.hexdigest()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        model.train();torch.cuda.reset_peak_memory_stats()
        before=None if not model.width else model.moment_project.weight.detach().clone()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with precision_context(device):logits,_,_=model(**batch);loss=suite_loss(model,logits,y,None)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            opt.step()
        if before is not None:assert not torch.equal(before,model.moment_project.weight)
        audits[arm]=dict(loss=float(loss),parameters=sum(p.numel() for p in model.parameters()),peak_allocated=torch.cuda.max_memory_allocated(),shared_initial_sha256=common_hash)
        del model,opt,logits,loss,before;gc.collect();torch.cuda.empty_cache()
    save_json(CAMPAIGN/'preflight.json',dict(passed=True,arms=audits,updates_discarded=True,fit_ids=ctx['frame'].id.iloc[ix].tolist()))


def run_suite(ctx):
    selections={}
    for arm in ARMS:
        train_to_plateau(ctx,arm,44)
        selections[arm]=json.loads((CAMPAIGN/'focal_gram'/f'{arm}_seed44'/'selection.json').read_text())
    save_json(CAMPAIGN/'selections.json',selections)
    sealed=sha_file(CAMPAIGN/'selections.json')
    device=torch.device('cuda:0');summary=[];probabilities={}
    for arm in ARMS:
        folder=CAMPAIGN/'focal_gram'/f'{arm}_seed44'
        ck=torch.load(folder/'selected.pt',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==ctx['protocol_sha256']
        seed_all(44);model=CommonModel(copy.deepcopy(ctx['config']),arm,ctx['base']).to(device);model.load_state_dict(ck['state'])
        p=evaluate_rows(model,ctx,ctx['splits']['holdout'],device);y=ctx['targets'][ctx['splits']['holdout']]
        np.savez_compressed(folder/'heldout.npz',probabilities=p,ids=ctx['frame'].id.iloc[ctx['splits']['holdout']].to_numpy(dtype=str),targets=y,labels=np.array(ctx['labels']))
        r=dict(arm=arm,balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),accuracy=float((y==p.argmax(1)).mean()),correct=int((y==p.argmax(1)).sum()),selected_step=ck['step'],selection_sha256=sealed,heldout_sha256=sha_file(folder/'heldout.npz'),checkpoint_sha256=sha_file(folder/'selected.pt'),protocol_sha256=ctx['protocol_sha256'])
        save_json(folder/'complete.json',r);summary.append(r);probabilities[arm]=p
        del model,ck;gc.collect();torch.cuda.empty_cache()
    assert sha_file(CAMPAIGN/'selections.json')==sealed
    # Independently resample complete prompts, pairing each candidate with its proper loss control.
    prompts=ctx['frame'].prompt_id.iloc[ctx['splits']['holdout']].to_numpy();unique=np.unique(prompts)
    rng=np.random.default_rng(20261115);draws=rng.integers(len(unique),size=(3000,len(unique)))
    comparisons=[]
    for arm in ARMS:
        control='ce' if arm.startswith('focal') else 'ce_smooth'
        delta=(probabilities[arm].argmax(1)==y).astype(float)-(probabilities[control].argmax(1)==y)
        grouped=np.array([delta[prompts==g].mean() for g in unique]);assert all(sum(prompts==g)==18 for g in unique)
        ci=100*np.quantile(grouped[draws].mean(1),[.025,.975])
        comparisons.append(dict(arm=arm,control=control,delta_ba_pp=100*delta.mean(),ci95_pp=ci.tolist()))
    save_json(CAMPAIGN/'results.json',dict(status='complete',summary=summary,comparisons=comparisons,selection_sha256=sealed))
    pd.DataFrame(summary).to_csv(CAMPAIGN/'summary.csv',index=False)

# New fixed screening policy; all arms start fresh under the same budget.
CAMPAIGN_ID='screening_focal_gram_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
ARMS=['ce_smooth','ce','focal2','capacity32','gram32']
POLICY.update(max_steps=1200,minimum_steps=300,patience_checks=4,lr_reductions_before_stop=1)
SUITE_SPEC=dict(SUITE_SPEC,arms=ARMS,projection_widths=[32],screening=True,
    limitation='Short-budget screen; absence of improvement does not rule out the idea at convergence')
ENGINE_SHA256=sha_file(ROOT/'research/20261115/screening/focal_gram.py')
SUITE_EXTENSION_SHA256=ENGINE_SHA256
