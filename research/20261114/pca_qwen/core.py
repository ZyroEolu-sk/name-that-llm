"""PCA geometry campaign. Definitions are embedded verbatim in the notebook."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import copy
import fcntl
import gc
import hashlib
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoModel, AutoTokenizer

ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data/train.csv").exists()
)
OUT = ROOT / "outputs/pca_qwen_lora_v1"
SOURCE = ROOT / "outputs/ideas_convergence_v1/originals"
CHECKPOINT = OUT / "encoder/selected.pt"
SPEC = dict(
    seed=44,
    layers=[24, 25, 26, 27],
    modes=["last", "last4"],
    max_length=384,
    ranks=[1, 4, 8],
    global_dimensions=[32, 128],
    neighbors=[1, 5, 15],
    reference_dimensions=16,
    head_widths=[128, 64, 18],
    dropout=0.25,
    lr=0.001,
    batch_size=128,
    weight_decay=0.01,
    max_epochs=200,
    minimum_epochs=30,
    patience=20,
    bootstrap=3000,
    selection="development balanced accuracy, then cross entropy; never holdout",
    checkpoint_choice="fresh Qwen3-14B 27-layer QLoRA, fit-only, development-selected",
    precision="Qwen NF4/BF16, LoRA FP32; PCA FP32 local and FP64 shared; fit-only transforms",
    local_pca="exact eigendecomposition of centered token Gram; no whitening",
    angular_affinity="mean squared cosine of principal angles",
    fit_references="exclude every reference sharing the query prompt, for all fit rows",
    extra_seeds=False,
    repeat_threshold_pp=1.0,
    qwen_weights=[0.8, 0.2],
)
torch.set_num_threads(2)


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def save_torch(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def status(phase, **kw):
    save_json(
        OUT / "state.json",
        dict(
            phase=phase,
            pid=os.getpid(),
            utc=pd.Timestamp.now(tz="UTC").isoformat(),
            **kw,
        ),
    )
    print(phase, json.dumps(kw), flush=True)


@contextmanager
def campaign_lock():
    OUT.mkdir(parents=True, exist_ok=True)
    locks = []
    try:
        for path in [
            OUT / "execution.lock",
            OUT / "training.lock",
            ROOT / "outputs/ideas_convergence_v1/training.lock",
        ]:
            handle = path.open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                handle.close()
                raise
            locks.append(handle)
        yield
    finally:
        for handle in reversed(locks):
            handle.close()


def setup():
    old = json.loads((SOURCE / "protocol.json").read_text())
    provenance = json.loads((BASE_PATH.parent / "base_provenance.json").read_text())
    assert (
        provenance["repo"] == "unsloth/Qwen3-14B-Base-bnb-4bit"
        and provenance["kept_layers"] == 27
    )
    for record in provenance["files"]:
        assert digest(BASE_PATH / record["local_shard"]) == record["sha256"]
    assert digest(ROOT / "data/train.csv") == old["source_hashes"]["original_train"]
    frame = pd.read_csv(ROOT / "data/train.csv", dtype=str, keep_default_na=False)
    assert frame.id.is_unique and len(frame) == 2699
    lookup = {v: i for i, v in enumerate(frame.id)}
    splits = {
        k: np.array([lookup[v] for v in ids]) for k, ids in old["partitions"].items()
    }
    assert [len(splits[k]) for k in ["fit", "dev", "holdout"]] == [1727, 432, 540]
    groups = {k: set(frame.prompt_id.iloc[ix]) for k, ix in splits.items()}
    assert not (
        groups["fit"] & groups["dev"]
        or groups["fit"] & groups["holdout"]
        or groups["dev"] & groups["holdout"]
    )
    assert set(np.concatenate(list(splits.values()))) == set(range(len(frame)))
    labels = old["labels"]
    y = frame.model.map({v: i for i, v in enumerate(labels)}).to_numpy(dtype=np.int64)
    code = ROOT / "research/20261114/pca_qwen/core.py"
    book = json.loads(
        (ROOT / "notebooks/convergencia/qwen_pca_angulos_fc.ipynb").read_text()
    )
    embedded = "".join(
        "".join(c["source"])
        for c in book["cells"]
        if c["metadata"].get("pca_definition")
    )
    assert embedded == code.read_text(), "Notebook and audited definitions differ."
    protocol = dict(
        spec=SPEC,
        encoder_base=str(BASE_PATH.relative_to(ROOT)),
        encoder_provenance=provenance,
        lora_spec=LORA_SPEC,
        selected_checkpoint=str(CHECKPOINT.relative_to(ROOT)),
        historical_adapters_used=False,
        base_files_sha256={
            p.name: digest(p)
            for p in BASE_PATH.iterdir()
            if p.is_file() and p.suffix in [".json", ".txt"]
        },
        environment={
            name: __import__("importlib.metadata", fromlist=["version"]).version(name)
            for name in ["torch", "transformers", "peft", "bitsandbytes", "accelerate"]
        },
        source_protocol_sha256=digest(SOURCE / "protocol.json"),
        data_sha256=digest(ROOT / "data/train.csv"),
        code_sha256=digest(code),
        partitions=old["partitions"],
        labels=labels,
        limitations=[
            "Qwen base trunk has 27 of 40 layers, causal attention and 5120 dimensions; not the full 40-layer model. Fresh LoRA fits only fit IDs and reuses development for later head selection.",
            "Historical holdout, one seed, many exploratory comparisons.",
            "FC input dimensions change parameter counts; not capacity-matched.",
            "Neighbor probabilities are uncalibrated fixed-temperature scores.",
            "Last4 concatenates FC features and averages neighbor affinities; more information/dimensions.",
        ],
    )
    target = OUT / "protocol.json"
    if target.exists():
        assert (
            json.loads(target.read_text()) == protocol
        ), "Changed protocol: use a new campaign."
    else:
        save_json(target, protocol)
    return dict(
        frame=frame,
        splits=splits,
        y=y,
        labels=labels,
        protocol_sha256=digest(target),
        source=old,
    )


def load_encoder(ctx, device):
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    assert (
        ck["protocol_sha256"] == ctx["protocol_sha256"]
        and ck["labels"] == ctx["labels"]
    )
    model, head, tokenizer = new_lora(training=False)
    set_peft_model_state_dict(model, ck["adapter"])
    model.requires_grad_(False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    del ck, head
    return model, tokenizer


def local_pca(h, max_rank=8):
    """Rows are valid tokens; return unit axes, eigenvalues and spectral statistics."""
    h = h.float()
    centered = h - h.mean(0)
    gram = centered @ centered.T / max(1, len(h) - 1)
    values, left = torch.linalg.eigh(gram)
    values = values.flip(0).clamp_min(0)
    left = left.flip(1)
    tolerance = values[0].clamp_min(1.0) * 1e-6
    rank = int((values > tolerance).sum())
    r = min(max_rank, rank)
    axes = torch.zeros(max_rank, h.shape[1], device=h.device)
    if r:
        axes[:r] = (centered.T @ left[:, :r]).T / ((len(h) - 1) * values[:r]).sqrt()[
            :, None
        ]
        # QR restores orthogonality after FP32 division. Eigenvectors remain in descending order.
        axes[:r] = torch.linalg.qr(axes[:r].T, mode="reduced")[0].T
    total = values.sum().clamp_min(1e-12)
    fractions = values / total
    eig = torch.zeros(max_rank, device=h.device)
    eig[:r] = values[:r]
    ratio = eig / total
    entropy = -(fractions * fractions.clamp_min(1e-12).log()).sum()
    # All statistics are independent of the arbitrary signs of eigenvectors.
    stats = torch.cat(
        [
            ratio,
            (1 - ratio.sum()).reshape(1),
            entropy.reshape(1),
            entropy.exp().reshape(1),
            (total / values[0].clamp_min(1e-12)).reshape(1),
            total.log().reshape(1),
        ]
    )
    return axes, eig, stats, rank


def subspace_affinity(a, b, rank):
    cross = a[..., :rank, :] @ b[..., :rank, :].transpose(-1, -2)
    return cross.square().sum(dim=(-2, -1)) / rank


def cpu_checks():
    from scipy.linalg import subspace_angles

    gen = torch.Generator().manual_seed(44)
    a = torch.randn(50, 12, generator=gen)
    u, eig, spec, rank = local_pca(a)
    _, singular, vh = torch.linalg.svd(a - a.mean(0), full_matrices=False)
    assert torch.allclose(eig, singular[:8].square() / 49, atol=1e-5, rtol=2e-5)
    assert torch.allclose(u @ u.T, torch.eye(8), atol=2e-5)
    assert torch.allclose(u.T @ u, vh[:8].T @ vh[:8], atol=2e-4)
    v, _, _, _ = local_pca(torch.randn(60, 12, generator=gen))
    for r in [1, 4, 8]:
        score = subspace_affinity(u, v, r)
        expected = np.cos(subspace_angles(u[:r].T.numpy(), v[:r].T.numpy())) ** 2
        assert abs(score.item() - expected.mean()) < 1e-5
        assert torch.allclose(score, subspace_affinity(-u, v, r), atol=1e-6)
    rotation = torch.linalg.qr(torch.randn(8, 8, generator=gen))[0]
    assert torch.allclose(
        subspace_affinity(u, v, 8), subspace_affinity(rotation @ u, v, 8), atol=1e-5
    )
    constant = torch.ones(3, 12)
    z, e, s, r = local_pca(constant)
    assert r == 0 and torch.isfinite(s).all() and not z.any()
    result = dict(
        passed=True,
        exact_svd=True,
        scipy_angles=True,
        sign_invariance=True,
        subspace_rotation_invariance=True,
        zero_rank=True,
    )
    save_json(OUT / "cpu_checks.json", result)
    return result


def extract(ctx, preflight_only=False):
    device = "cuda"
    assert torch.cuda.is_available(), "GPU required for the encoder."
    free, _ = torch.cuda.mem_get_info()
    assert free >= 6 * 1024**3, "Wait for at least 6 GiB free GPU memory."
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_encoder(ctx, device)
    texts = ctx["frame"].text.tolist()
    cache = OUT / "features"
    cache.mkdir(exist_ok=True)
    token_identity = dict(
        protocol_sha256=ctx["protocol_sha256"],
        tokenizer_class=type(tokenizer).__name__,
        special_ids=tokenizer.all_special_ids,
        encoder_sha256=digest(CHECKPOINT),
    )
    identity_path = cache / "identity.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == token_identity
    else:
        save_json(identity_path, token_identity)
    ids = range(min(4, len(texts))) if preflight_only else range(len(texts))
    start = time.monotonic()
    for i in ids:
        path = cache / f"{i:04d}.npz"
        if path.exists() and not preflight_only:
            with np.load(path, allow_pickle=False) as prior:
                assert str(prior["id"]) == ctx["frame"].id.iloc[i]
                assert str(prior["protocol_sha256"]) == ctx["protocol_sha256"]
                assert str(prior["encoder_sha256"]) == token_identity["encoder_sha256"]
            continue
        batch = tokenizer(
            texts[i],
            return_tensors="pt",
            truncation=True,
            max_length=SPEC["max_length"],
            return_special_tokens_mask=True,
            add_special_tokens=False,
        )
        special = batch.pop("special_tokens_mask").bool().to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        valid = batch["attention_mask"].bool() & ~special
        for special_id in tokenizer.all_special_ids:
            valid &= batch["input_ids"] != special_id
        assert valid.sum() >= 2
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            base = model.get_base_model()
            captured = {}
            hooks = [
                base.layers[k - 1].register_forward_hook(
                    lambda module, args, value, k=k: captured.__setitem__(k, value)
                )
                for k in SPEC["layers"]
            ]
            try:
                output = model(**batch, use_cache=False, output_hidden_states=False)
            finally:
                for hook in hooks:
                    hook.remove()
            states = [base.norm(captured[k]) for k in SPEC["layers"]]
            assert torch.equal(states[-1], output.last_hidden_state)
            del captured, hooks, base
        means, axes, eigen, spectra, ranks = [], [], [], [], []
        for h in states:
            tokens = h[0, valid[0]].float()
            u, e, s, rank = local_pca(tokens)
            means.append(tokens.mean(0).cpu().numpy())
            axes.append(u.cpu().numpy())
            eigen.append(e.cpu().numpy())
            spectra.append(s.cpu().numpy())
            ranks.append(rank)
        arrays = dict(
            mean=np.array(means),
            axes=np.array(axes),
            eigen=np.array(eigen),
            spectra=np.array(spectra),
            ranks=np.array(ranks),
            valid_tokens=int(valid.sum()),
            id=ctx["frame"].id.iloc[i],
            protocol_sha256=ctx["protocol_sha256"],
            encoder_sha256=token_identity["encoder_sha256"],
        )
        if preflight_only:
            assert min(ranks) >= 8
            assert np.isfinite(arrays["axes"]).all()
            # Verify GPU eigensolver against CPU full SVD for one real layer.
            if i == 0:
                h = states[-1][0, valid[0]].float().cpu()
                _, singular, vh = torch.linalg.svd(h - h.mean(0), full_matrices=False)
                np.testing.assert_allclose(
                    eigen[-1],
                    singular[:8].numpy() ** 2 / (len(h) - 1),
                    rtol=2e-3,
                    atol=2e-4,
                )
                cross = axes[-1] @ vh[:8].numpy().T
                assert (
                    max(0.0, 16.0 - 2.0 * np.sum(cross.astype(float) ** 2)) ** 0.5
                    < 0.05
                )
        else:
            save_npz(path, **arrays)
        if i % 25 == 0:
            status(
                "extracting",
                completed=i + 1,
                total=len(texts),
                elapsed_seconds=time.monotonic() - start,
            )
    if preflight_only:
        result = dict(
            passed=True,
            real_gpu=True,
            texts=4,
            frozen_encoder=True,
            encoder_sha256=token_identity["encoder_sha256"],
            layers=SPEC["layers"],
            hidden_size=5120,
            final_layer_verified=True,
            exact_cpu_svd_verified=True,
            allocated_peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        save_json(OUT / "gpu_preflight.json", result)
    del model, output, states
    gc.collect()
    torch.cuda.empty_cache()


def load_features(ctx):
    encoder_sha = digest(CHECKPOINT)
    fields = ["mean", "axes", "eigen", "spectra", "ranks"]
    data = {k: [] for k in fields}
    hashes = {}
    for i, identity in enumerate(ctx["frame"].id):
        path = OUT / "features" / f"{i:04d}.npz"
        hashes[path.name] = digest(path)
        with np.load(path, allow_pickle=False) as a:
            assert str(a["id"]) == identity
            assert str(a["protocol_sha256"]) == ctx["protocol_sha256"]
            assert str(a["encoder_sha256"]) == encoder_sha
            for k in fields:
                data[k].append(a[k])
    data = {k: np.stack(v) for k, v in data.items()}
    assert (
        np.min(data["ranks"]) >= 8
    ), "Insufficient rank: revise protocol rather than invent axes."
    assert all(np.isfinite(v).all() for v in data.values())
    save_json(
        OUT / "features/manifest.json",
        dict(
            protocol_sha256=ctx["protocol_sha256"],
            rows=len(ctx["frame"]),
            files_sha256=hashes,
        ),
    )
    return data


def prepare_geometry(ctx, data):
    """Fit-only ambient frame; sign-invariant per-text features and layer angles."""
    fit = ctx["splits"]["fit"]
    blocks = []
    references = {}
    for layer in range(data["axes"].shape[1]):
        pca = PCA(n_components=SPEC["reference_dimensions"], svd_solver="full")
        pca.fit(data["mean"][fit, layer])
        ref = pca.components_.astype(np.float32)
        references[f"basis_{layer}"] = ref
        references[f"center_{layer}"] = pca.mean_
        projected = np.einsum("nkd,rd->nkr", data["axes"][:, layer], ref)
        # U^T U is invariant to signs and arbitrary rotations within the retained subspace.
        projector = np.einsum("nkr,nks->nrs", projected, projected) / 8
        # Eigenvalue-weighted covariance contains dispersion as well as orientation.
        weights = data["spectra"][:, layer, :8]
        covariance = np.einsum("nkr,nk,nks->nrs", projected, weights, projected)
        tri = np.triu_indices(len(ref))
        features = np.concatenate(
            [
                projector[:, tri[0], tri[1]],
                covariance[:, tri[0], tri[1]],
                data["spectra"][:, layer],
            ],
            axis=1,
        )
        blocks.append(features)
    references["fit_ids"] = ctx["frame"].id.iloc[fit].to_numpy(dtype=str)
    save_npz(OUT / "geometry_reference.npz", **references)
    trajectory = []
    selected = [SPEC["layers"].index(k) for k in SPEC["layer_groups"]["last4"]]
    for left, right in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        a, b = selected[left], selected[right]
        for rank in SPEC["ranks"]:
            cross = data["axes"][:, a, :rank] @ data["axes"][:, b, :rank].transpose(
                0, 2, 1
            )
            cosines = np.linalg.svd(cross, compute_uv=False).clip(0, 1)
            trajectory.append(np.arccos(cosines))
    return np.stack(blocks, axis=1), np.concatenate(trajectory, axis=1).astype(
        np.float32
    )


def local_affinities(ctx, data):
    path = OUT / "local_affinities.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            assert str(a["protocol_sha256"]) == ctx["protocol_sha256"]
            assert np.array_equal(
                a["fit_ids"],
                ctx["frame"].id.iloc[ctx["splits"]["fit"]].to_numpy(dtype=str),
            )
            return a["affinity"]
    fit = ctx["splits"]["fit"]
    n = len(data["axes"])
    result = np.empty((n, data["axes"].shape[1], 3, len(fit)), dtype=np.float32)
    # Chunked products need under 100 MiB, not a full (N*8) squared GPU matrix.
    for layer in range(data["axes"].shape[1]):
        refs = torch.tensor(data["axes"][fit, layer], device="cuda")
        flat = refs.reshape(-1, refs.shape[-1])
        for start in range(0, n, 32):
            query = torch.tensor(data["axes"][start : start + 32, layer], device="cuda")
            cross = (query.reshape(-1, query.shape[-1]) @ flat.T).reshape(
                len(query), 8, len(fit), 8
            )
            for r_index, rank in enumerate(SPEC["ranks"]):
                score = cross[:, :rank, :, :rank].square().sum(dim=(1, 3)) / rank
                result[start : start + len(query), layer, r_index] = (
                    score.clamp(0, 1).cpu().numpy()
                )
        status("angular_comparisons", layer=SPEC["layers"][layer])
    del refs, flat, query, cross
    torch.cuda.empty_cache()
    save_npz(
        path,
        affinity=result,
        fit_ids=ctx["frame"].id.iloc[fit].to_numpy(dtype=str),
        protocol_sha256=ctx["protocol_sha256"],
    )
    return result


def class_scores(ctx, affinity, neighbors):
    """Class-balanced top-k, with all same-prompt references excluded for fit queries."""
    fit = ctx["splits"]["fit"]
    prompts = ctx["frame"].prompt_id.to_numpy()
    permitted = prompts[:, None] != prompts[fit][None, :]
    scores = []
    for label in range(len(ctx["labels"])):
        members = ctx["y"][fit] == label
        values = np.where(permitted[:, members], affinity[:, members], -np.inf)
        assert np.min(np.isfinite(values).sum(1)) >= neighbors
        scores.append(np.partition(values, -neighbors, axis=1)[:, -neighbors:].mean(1))
    return np.stack(scores, axis=1).astype(np.float32)


def as_probabilities(scores):
    # Fixed temperature, common for all neighbor classifiers; no holdout calibration.
    z = scores.astype(np.float64) / 0.1
    z -= z.max(axis=1, keepdims=True)
    z = np.exp(z)
    return (z / z.sum(axis=1, keepdims=True)).astype(np.float32)


def cosine_affinity(values, fit):
    normalized = values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), 1e-12
    )
    return (normalized @ normalized[fit].T).clip(-1, 1)


def metrics(y, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = probabilities / probabilities.sum(1, keepdims=True)
    return dict(
        accuracy=float((probabilities.argmax(1) == y).mean()),
        balanced_accuracy=float(balanced_accuracy_score(y, probabilities.argmax(1))),
        cross_entropy=float(
            log_loss(y, probabilities, labels=np.arange(probabilities.shape[1]))
        ),
    )


class Head(nn.Module):
    def __init__(self, size):
        super().__init__()
        # Common tail initialized before the variable-size input layer.
        self.tail = nn.Sequential(
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 18),
        )
        self.input = nn.Linear(size, 128)

    def forward(self, x):
        return self.tail(self.input(x))


def train_fc(ctx, name, values, scaling):
    folder = OUT / "trials" / name
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        record = json.loads(done.read_text())
        assert record["protocol_sha256"] == ctx["protocol_sha256"]
        assert digest(folder / "predictions.npz") == record["predictions_sha256"]
        return record
    fit, dev = ctx["splits"]["fit"], ctx["splits"]["dev"]
    values = values.astype(np.float32)
    center = values[fit].mean(0)
    if scaling == "scalar":
        scale = np.full(
            values.shape[1],
            max(float(np.sqrt(np.mean((values[fit] - center) ** 2))), 1e-6),
            np.float32,
        )
    elif scaling == "none":
        center = np.zeros(values.shape[1], dtype=np.float32)
        scale = np.ones(values.shape[1], dtype=np.float32)
    else:
        scale = values[fit].std(0)
        scale[scale < 1e-6] = 1.0
    standardized = (values - center) / scale
    assert np.isfinite(standardized).all()
    x = torch.tensor(standardized)
    y = torch.tensor(ctx["y"])
    torch.manual_seed(SPEC["seed"])
    model = nn.Linear(x.shape[1], 18) if "_linear_" in name else Head(x.shape[1])
    opt = torch.optim.AdamW(
        model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["weight_decay"]
    )
    counts = np.bincount(ctx["y"][fit], minlength=18)
    weights = torch.tensor(len(fit) / (18 * counts), dtype=torch.float32)
    history, best_key, best_epoch, stale, first_epoch = (
        [],
        (-math.inf, -math.inf),
        0,
        0,
        1,
    )
    last = folder / "resume.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        assert ck["protocol_sha256"] == ctx["protocol_sha256"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        history, best_key, best_epoch, stale = (
            ck["history"],
            tuple(ck["best_key"]),
            ck["best_epoch"],
            ck["stale"],
        )
        first_epoch = ck["epoch"] + 1
    stop_reason = "max_budget_not_converged"
    for epoch in range(first_epoch, SPEC["max_epochs"] + 1):
        model.train()
        order = torch.tensor(fit)[torch.randperm(len(fit))]
        losses = []
        for indices in order.split(SPEC["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                model(x[indices]), y[indices], weight=weights
            )
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.inference_mode():
            p = model(x[dev]).softmax(1).numpy()
        score = metrics(ctx["y"][dev], p)
        key = (score["balanced_accuracy"], -score["cross_entropy"])
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            save_torch(
                folder / "selected.pt",
                dict(
                    state=copy.deepcopy(model.state_dict()),
                    center=center,
                    scale=scale,
                    features=values.shape[1],
                    scaling=scaling,
                    epoch=epoch,
                    protocol_sha256=ctx["protocol_sha256"],
                ),
            )
        else:
            stale += 1
        row = dict(epoch=epoch, loss=float(np.mean(losses)), **score)
        history.append(row)
        save_torch(
            last,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                history=history,
                best_key=best_key,
                best_epoch=best_epoch,
                stale=stale,
                epoch=epoch,
                protocol_sha256=ctx["protocol_sha256"],
            ),
        )
        if epoch % 20 == 0:
            status("fc_training", trial=name, **row)
        if epoch >= SPEC["minimum_epochs"] and stale >= SPEC["patience"]:
            stop_reason = "development_plateau"
            break
    selected = torch.load(
        folder / "selected.pt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(selected["state"])
    model.eval()
    with torch.inference_mode():
        probabilities = torch.cat(
            [model(part).softmax(1) for part in x.split(256)]
        ).numpy()
    save_npz(
        folder / "predictions.npz",
        probabilities=probabilities,
        ids=ctx["frame"].id.to_numpy(dtype=str),
        labels=np.array(ctx["labels"]),
    )
    record = dict(
        name=name,
        kind="fc",
        dev=metrics(ctx["y"][dev], probabilities[dev]),
        parameters=sum(p.numel() for p in model.parameters()),
        features=values.shape[1],
        selected_epoch=best_epoch,
        epochs=len(history),
        stop_reason=stop_reason,
        protocol_sha256=ctx["protocol_sha256"],
        predictions_sha256=digest(folder / "predictions.npz"),
    )
    save_json(folder / "history.json", history)
    save_json(done, record)
    print("FC_COMPLETE", name, record["dev"], flush=True)
    return record


def neighbor_trial(ctx, name, affinity, neighbors):
    folder = OUT / "trials" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "complete.json"
    if path.exists():
        record = json.loads(path.read_text())
        assert record["protocol_sha256"] == ctx["protocol_sha256"]
        assert digest(folder / "predictions.npz") == record["predictions_sha256"]
        return record
    p = as_probabilities(class_scores(ctx, affinity, neighbors))
    save_npz(
        folder / "predictions.npz",
        probabilities=p,
        ids=ctx["frame"].id.to_numpy(dtype=str),
        labels=np.array(ctx["labels"]),
    )
    dev = ctx["splits"]["dev"]
    record = dict(
        name=name,
        kind="neighbors",
        neighbors=neighbors,
        dev=metrics(ctx["y"][dev], p[dev]),
        stop_reason="closed_form",
        protocol_sha256=ctx["protocol_sha256"],
        predictions_sha256=digest(folder / "predictions.npz"),
    )
    save_json(path, record)
    return record


def fit_all(ctx, data, geometry, trajectory, affinities):
    fit = ctx["splits"]["fit"]
    families = {}
    selections = OUT / "selections.json"

    def add(family, trial):
        families.setdefault(family, []).append(trial)

    for mode in SPEC["modes"]:
        layers = [SPEC["layers"].index(k) for k in SPEC["layer_groups"][mode]]
        mean = data["mean"][:, layers].reshape(len(data["mean"]), -1)
        spectrum = data["spectra"][:, layers].reshape(len(mean), -1)
        shape = geometry[:, layers].reshape(len(mean), -1)
        angular = np.concatenate(
            [
                class_scores(ctx, affinities[:, layer, rank_index], 5)
                for layer in layers
                for rank_index in range(3)
            ],
            axis=1,
        )
        mean_center = mean[fit].mean(0)
        mean_scale = max(float(np.sqrt(np.mean((mean[fit] - mean_center) ** 2))), 1e-6)
        shape_center = shape[fit].mean(0)
        shape_scale = shape[fit].std(0)
        shape_scale[shape_scale < 1e-6] = 1.0
        fused = np.concatenate(
            [(mean - mean_center) / mean_scale, (shape - shape_center) / shape_scale],
            axis=1,
        )
        definitions = [
            ("mean_fc", mean, "scalar"),
            ("spectrum_fc", spectrum, "feature"),
            ("geometry_fc", shape, "feature"),
            ("fused_fc", fused, "none"),
            ("angular_fc", angular, "feature"),
        ]
        for method, values, scaling in definitions:
            family = f"{mode}_{method}"
            add(family, train_fc(ctx, family, values, scaling))
        centered = mean - mean[fit].mean(0)
        for method, values in [
            ("mean_neighbors", mean),
            ("centered_neighbors", centered),
        ]:
            affinity = cosine_affinity(values, fit)
            for k in SPEC["neighbors"]:
                family = f"{mode}_{method}"
                add(family, neighbor_trial(ctx, family + f"_k{k}", affinity, k))
        for rank_index, rank in enumerate(SPEC["ranks"]):
            affinity = affinities[:, layers, rank_index].mean(1)
            for k in SPEC["neighbors"]:
                family = f"{mode}_local_neighbors"
                add(family, neighbor_trial(ctx, family + f"_r{rank}_k{k}", affinity, k))
        # Requested readout: per-layer mean -> non-affine LayerNorm -> concatenate -> linear 18.
        pooled = data["mean"][:, layers]
        normalized = (pooled - pooled.mean(-1, keepdims=True)) / np.sqrt(
            pooled.var(-1, keepdims=True) + 1e-5
        )
        normalized = normalized.reshape(len(pooled), -1).astype(np.float32)
        family = f"{mode}_linear_normalized_mean"
        add(family, train_fc(ctx, family, normalized, "none"))
        normalized_pca = PCA(
            n_components=max(SPEC["global_dimensions"]), svd_solver="full"
        ).fit(normalized[fit])
        normalized_scores = normalized_pca.transform(normalized).astype(np.float32)
        save_npz(
            OUT / f"{mode}_normalized_pca.npz",
            components=normalized_pca.components_,
            center=normalized_pca.mean_,
            explained_variance=normalized_pca.explained_variance_,
            fit_ids=ctx["frame"].id.iloc[fit].to_numpy(dtype=str),
        )
        for width in SPEC["global_dimensions"]:
            family = f"{mode}_linear_normalized_pca"
            add(
                family,
                train_fc(
                    ctx, family + f"_d{width}", normalized_scores[:, :width], "scalar"
                ),
            )

        # A single shared frame per mode, fit exclusively on training document means.
        pca = PCA(n_components=max(SPEC["global_dimensions"]), svd_solver="full")
        pca.fit(mean[fit])
        projected = pca.transform(mean).astype(np.float32)
        save_npz(
            OUT / f"{mode}_global_pca.npz",
            components=pca.components_,
            center=pca.mean_,
            explained_variance=pca.explained_variance_,
            fit_ids=ctx["frame"].id.iloc[fit].to_numpy(dtype=str),
        )
        for width in SPEC["global_dimensions"]:
            z = projected[:, :width]
            residual = centered - z @ pca.components_[:width]
            for method, values in [("pca_fc", z), ("residual_fc", residual)]:
                family = f"{mode}_{method}"
                add(family, train_fc(ctx, family + f"_d{width}", values, "scalar"))
            affinity = cosine_affinity(z, fit)
            for k in SPEC["neighbors"]:
                family = f"{mode}_pca_neighbors"
                add(
                    family, neighbor_trial(ctx, family + f"_d{width}_k{k}", affinity, k)
                )
        if mode == "last4":
            add(
                "last4_trajectory_fc",
                train_fc(ctx, "last4_trajectory_fc", trajectory, "feature"),
            )
            trajectory_center = trajectory[fit].mean(0)
            trajectory_scale = trajectory[fit].std(0)
            trajectory_scale[trajectory_scale < 1e-6] = 1.0
            values = np.concatenate(
                [fused, (trajectory - trajectory_center) / trajectory_scale], axis=1
            )
            add(
                "last4_fused_trajectory_fc",
                train_fc(ctx, "last4_fused_trajectory_fc", values, "none"),
            )
    chosen = {
        family: max(
            trials,
            key=lambda t: (t["dev"]["balanced_accuracy"], -t["dev"]["cross_entropy"]),
        )
        for family, trials in families.items()
    }
    # Persist the complete selection BEFORE calculating any holdout metric.
    save_json(
        selections,
        dict(
            protocol_sha256=ctx["protocol_sha256"],
            chosen=chosen,
            all_trials=families,
            selection="development only; locked before holdout evaluation",
        ),
    )
    return chosen


def paired_comparison(ctx, control, candidate):
    held = ctx["splits"]["holdout"]
    y = ctx["y"][held]
    prompts = ctx["frame"].prompt_id.iloc[held].to_numpy()
    a, b = control.argmax(1) == y, candidate.argmax(1) == y
    groups = sorted(set(prompts))
    assert all(np.array_equal(np.sort(y[prompts == g]), np.arange(18)) for g in groups)
    deltas = np.array(
        [(b[prompts == g].astype(float) - a[prompts == g]).mean() for g in groups]
    )
    rng = np.random.default_rng(20261114)
    boots = (
        deltas[rng.integers(len(groups), size=(SPEC["bootstrap"], len(groups)))].mean(1)
        * 100
    )
    interval = np.quantile(boots, [0.025, 0.975]).tolist()
    gain = 100 * (b.mean() - a.mean())
    return dict(
        delta_accuracy_pp=float(gain),
        delta_ba_pp=float(gain),
        paired_prompt_ci95_pp=interval,
        interval_includes_zero=interval[0] <= 0 <= interval[1],
        corrected=int((b & ~a).sum()),
        introduced=int((a & ~b).sum()),
        next_seed_eligible=bool(gain >= 1.0 - 1e-10),
    )


def evaluate_all(ctx, chosen):
    held = ctx["splits"]["holdout"]
    predictions = {}
    for family, record in chosen.items():
        path = OUT / "trials" / record["name"] / "predictions.npz"
        assert digest(path) == record["predictions_sha256"]
        with np.load(path, allow_pickle=False) as a:
            assert np.array_equal(a["ids"], ctx["frame"].id.to_numpy(dtype=str))
            assert a["labels"].tolist() == ctx["labels"]
            predictions[family] = a["probabilities"][held]
    qpath = ROOT / "outputs/ideas_qwen_complement_v1/qwen_reference.npz"
    qwen = None
    if qpath.exists():
        with np.load(qpath, allow_pickle=False) as q:
            assert q["labels"].tolist() == ctx["labels"]
            assert set(q["ids"]) == set(ctx["frame"].id.iloc[held])
            lookup = {v: i for i, v in enumerate(q["ids"])}
            order = [lookup[v] for v in ctx["frame"].id.iloc[held]]
            assert np.array_equal(q["targets"][order], ctx["y"][held])
            qwen = q["probabilities"][order]
        save_json(
            OUT / "qwen_reference.json",
            dict(
                path=str(qpath.relative_to(ROOT)),
                sha256=digest(qpath),
                weights=[0.8, 0.2],
                tuning=False,
                note="Existing two-member reference; not the final ensemble.",
            ),
        )
    rows, details = [], {}
    for family, p in predictions.items():
        mode = family.split("_", 1)[0]
        if "_linear_" in family:
            control_name = mode + "_linear_normalized_mean"
        elif family.endswith("pca_neighbors"):
            control_name = mode + "_centered_neighbors"
        elif family.endswith("neighbors"):
            control_name = mode + "_mean_neighbors"
        elif family == "last4_fused_trajectory_fc":
            control_name = "last4_fused_fc"
        else:
            control_name = mode + "_mean_fc"
        control = predictions[control_name]
        record = dict(
            family=family,
            selected_trial=chosen[family]["name"],
            control=control_name,
            dev=chosen[family]["dev"],
            holdout=metrics(ctx["y"][held], p),
            comparison=paired_comparison(ctx, control, p),
            stop_reason=chosen[family]["stop_reason"],
        )
        if qwen is not None:
            mixed = 0.8 * qwen + 0.2 * p
            control_mixed = 0.8 * qwen + 0.2 * control
            record.update(
                ensemble=metrics(ctx["y"][held], mixed),
                ensemble_vs_control=paired_comparison(ctx, control_mixed, mixed),
                ensemble_vs_qwen=paired_comparison(ctx, qwen, mixed),
            )
        details[family] = record
        row = dict(
            family=family,
            control=control_name,
            accuracy=record["holdout"]["accuracy"],
            BA=record["holdout"]["balanced_accuracy"],
            dev_BA=record["dev"]["balanced_accuracy"],
            delta_pp=record["comparison"]["delta_accuracy_pp"],
            ci_low=record["comparison"]["paired_prompt_ci95_pp"][0],
            ci_high=record["comparison"]["paired_prompt_ci95_pp"][1],
            stop_reason=record["stop_reason"],
            selected_trial=record["selected_trial"],
        )
        if qwen is not None:
            row.update(
                ensemble_accuracy=record["ensemble"]["accuracy"],
                ensemble_delta_pp=record["ensemble_vs_control"]["delta_accuracy_pp"],
            )
        rows.append(row)
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    encoder_head = Head(5120)
    encoder_head.load_state_dict(ck["head"])
    encoder_head.eval()
    raw_means = np.stack(
        [
            np.load(OUT / "features" / f"{int(i):04d}.npz", allow_pickle=False)["mean"][
                -1
            ]
            for i in held
        ]
    )
    with torch.inference_mode():
        reference_probabilities = (
            encoder_head(torch.tensor(raw_means)).softmax(1).numpy()
        )
    reference = dict(
        metrics=metrics(ctx["y"][held], reference_probabilities),
        selected_step=ck["step"],
        scope="Original clean LoRA head; not the PCA/FC controls",
    )
    save_json(OUT / "clean_qwen_head.json", reference)
    save_npz(
        OUT / "clean_qwen_head_predictions.npz",
        probabilities=reference_probabilities,
        ids=ctx["frame"].id.iloc[held].to_numpy(dtype=str),
        labels=np.array(ctx["labels"]),
        targets=ctx["y"][held],
    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary_all.csv", index=False)
    table[table.delta_pp >= -1e-10].to_csv(OUT / "summary_nonnegative.csv", index=False)
    # Full audit remains intact, including every negative trial and family.
    layer_comparisons = {}
    for family, p in predictions.items():
        if not family.startswith("many8_"):
            continue
        method = family[len("many8_") :]
        for baseline in ["last", "last4"]:
            other = baseline + "_" + method
            if other in predictions:
                layer_comparisons[family + " vs " + other] = paired_comparison(
                    ctx, predictions[other], p
                )
    save_json(
        OUT / "layer_comparisons.json",
        dict(
            comparisons=layer_comparisons,
            groups=SPEC["layer_groups"],
            scope="Many8 ends at block 24; last/last4 include block 27. Layer selection and count both differ.",
        ),
    )

    save_json(
        OUT / "results.json",
        dict(
            status="complete",
            protocol_sha256=ctx["protocol_sha256"],
            qwen_accuracy=(
                None if qwen is None else metrics(ctx["y"][held], qwen)["accuracy"]
            ),
            families=details,
            scope="Exploratory, same historical holdout; no independent confirmation.",
        ),
    )
    save_npz(
        OUT / "heldout_predictions.npz",
        **predictions,
        ids=ctx["frame"].id.iloc[held].to_numpy(dtype=str),
        labels=np.array(ctx["labels"]),
        targets=ctx["y"][held],
    )
    return table


def run_campaign(preflight_only=False):
    with campaign_lock():
        try:
            ctx = setup()
            status("preflight")
            cpu_checks()
            if not (OUT / "lora_preflight.json").exists():
                lora_preflight(ctx)
            if preflight_only:
                status("preflight_passed")
                return
            record = train_encoder(ctx)
            ctx["encoder_sha256"] = record["checkpoint_sha256"]
            if not (OUT / "gpu_preflight.json").exists():
                extract(ctx, preflight_only=True)
            if not (OUT / "features/manifest.json").exists():
                extract(ctx)
            data = load_features(ctx)
            geometry, trajectory = prepare_geometry(ctx, data)
            affinity = local_affinities(ctx, data)
            status("fitting", feature_rows=len(data["mean"]))
            chosen = fit_all(ctx, data, geometry, trajectory, affinity)
            table = evaluate_all(ctx, chosen)
            status(
                "complete",
                families=len(table),
                total_trials=sum(
                    len(v)
                    for v in json.loads((OUT / "selections.json").read_text())[
                        "all_trials"
                    ].values()
                ),
            )
            return table
        except BaseException as error:
            status(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                error=repr(error),
            )
            raise


# These definitions are embedded into the self-contained Qwen PCA notebook.
import random
import bitsandbytes as bnb
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoConfig, BitsAndBytesConfig
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

LORA_SPEC = dict(
    seed=44,
    rank=16,
    alpha=32,
    dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    microbatch=2,
    accumulation=8,
    effective_batch=16,
    adapter_lr=5e-5,
    head_lr=5e-4,
    weight_decay=0.01,
    warmup_steps=20,
    max_steps=600,
    minimum_steps=180,
    evaluation_steps=60,
    patience_evaluations=4,
    minimum_delta=0.002,
    checkpoint_steps=15,
    max_length=384,
    readout="masked mean of final-normalized block 27 -> FC 128/64/18",
    loss="frequency-weighted categorical cross entropy",
    selection="development BA then CE; plateau monitored with 0.2 pp minimum gain",
    optimizer="PagedAdamW8bit",
    training_ids="only 1727 fit IDs",
    prior_task_adapters=False,
)
BASE_PATH = ROOT / "outputs/augmentation_v004/base_qwen3_14b_nf4_27layers"
ENCODER_PATH = OUT / "encoder"


class ExactDualPCA:
    """Exact PCA via the smaller sample Gram, for 5,120/20,480-dimensional means."""

    def __init__(self, n_components, svd_solver="full"):
        assert svd_solver == "full"
        self.n_components = n_components

    def fit(self, x):
        with threadpool_limits(limits=2):
            x = np.asarray(x, dtype=np.float64)
            self.mean_ = x.mean(0)
            centered = x - self.mean_
            n, d = centered.shape
            assert self.n_components < min(n, d)
            gram = centered @ centered.T / (n - 1)
            eigen, u = eigh(
                gram, subset_by_index=(n - self.n_components, n - 1), driver="evr"
            )
            eigen, u = eigen[::-1], u[:, ::-1]
            assert eigen[-1] > eigen[0] * 1e-12
            components = (centered.T @ u / np.sqrt((n - 1) * eigen)).T
            signs = np.sign(
                components[
                    np.arange(len(components)), np.argmax(np.abs(components), axis=1)
                ]
            )
            self.components_ = components * signs[:, None]
            self.explained_variance_ = eigen
            np.testing.assert_allclose(
                self.components_ @ self.components_.T,
                np.eye(self.n_components),
                atol=1e-6,
            )
        return self

    def transform(self, x):
        with threadpool_limits(limits=2):
            return (np.asarray(x, dtype=np.float64) - self.mean_) @ self.components_.T


# Identical mathematical PCA, avoiding a huge full SVD on Qwen's concatenated layers.
PCA = ExactDualPCA


class FrozenCPUEmbedding(nn.Embedding):
    def forward(self, ids):
        return nn.functional.embedding(ids.cpu(), self.weight, self.padding_idx).to(
            ids.device
        )


def qwen_base():
    config = AutoConfig.from_pretrained(BASE_PATH, local_files_only=True)
    assert (
        config.model_type == "qwen3"
        and config.num_hidden_layers == 27
        and config.hidden_size == 5120
    )
    config.use_cache = False
    model, loading = AutoModel.from_pretrained(
        BASE_PATH,
        config=config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert all(
        not loading.get(k)
        for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    ), loading
    assert len(model.layers) == 27
    emb = model.embed_tokens
    model.embed_tokens = FrozenCPUEmbedding(
        emb.num_embeddings,
        emb.embedding_dim,
        padding_idx=emb.padding_idx,
        _weight=emb.weight.detach().cpu(),
        _freeze=True,
    )
    del emb
    torch.cuda.empty_cache()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(BASE_PATH, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def seed_qwen():
    torch.use_deterministic_algorithms(True)
    random.seed(LORA_SPEC["seed"])
    np.random.seed(LORA_SPEC["seed"])
    torch.manual_seed(LORA_SPEC["seed"])
    torch.cuda.manual_seed_all(LORA_SPEC["seed"])


def new_lora(training):
    seed_qwen()
    base, tokenizer = qwen_base()
    if training:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base.enable_input_require_grads()
    model = get_peft_model(
        base,
        LoraConfig(
            r=LORA_SPEC["rank"],
            lora_alpha=LORA_SPEC["alpha"],
            lora_dropout=LORA_SPEC["dropout"],
            bias="none",
            target_modules=LORA_SPEC["target_modules"],
        ),
    )
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert "lora_" in name, name
            parameter.data = parameter.data.float()
    if not training:
        model.requires_grad_(False).eval()
    head = Head(5120).to("cuda")
    return model, head, tokenizer


def tokenize_qwen(ctx, tokenizer):
    tokens = tokenizer(
        ctx["frame"].text.tolist(),
        add_special_tokens=False,
        truncation=True,
        max_length=SPEC["max_length"],
    )["input_ids"]
    assert all(len(x) >= 8 for x in tokens)
    return tokens


def qwen_batch(tokens, indices, tokenizer):
    batch = tokenizer.pad(
        {"input_ids": [tokens[int(i)] for i in indices]},
        return_tensors="pt",
        padding=True,
    ).to("cuda")
    valid = batch["attention_mask"].bool()
    for special in tokenizer.all_special_ids:
        valid &= batch["input_ids"] != special
    assert valid.sum(1).min() >= 8
    return batch, valid


def qwen_readout(model, head, tokens, indices, tokenizer):
    batch, valid = qwen_batch(tokens, indices, tokenizer)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model(
            **batch, use_cache=False, output_hidden_states=False
        ).last_hidden_state
    mean = (hidden.float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
    return head(mean)


def adapter_state(model):
    return {
        k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
    }


def optimizer_qwen(model, head):
    return bnb.optim.PagedAdamW8bit(
        [
            dict(
                params=[p for p in model.parameters() if p.requires_grad],
                lr=LORA_SPEC["adapter_lr"],
            ),
            dict(params=head.parameters(), lr=LORA_SPEC["head_lr"]),
        ],
        weight_decay=LORA_SPEC["weight_decay"],
    )


def lora_preflight(ctx):
    assert torch.cuda.is_available()
    free, _ = torch.cuda.mem_get_info()
    assert free >= 6 * 1024**3, "Qwen preflight requires at least 6 GiB free."
    model, head, tokenizer = new_lora(training=True)
    tokens = tokenize_qwen(ctx, tokenizer)
    fit = ctx["splits"]["fit"]
    longest = sorted(fit, key=lambda i: len(tokens[i]), reverse=True)[:2]
    model.train()
    head.train()
    before = adapter_state(model)
    opt = optimizer_qwen(model, head)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    logits = qwen_readout(model, head, tokens, longest, tokenizer)
    loss = nn.functional.cross_entropy(
        logits, torch.tensor(ctx["y"][longest], device="cuda")
    )
    loss.backward()
    gradients = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad] + list(head.parameters()),
        1.0,
        error_if_nonfinite=True,
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    after = adapter_state(model)
    assert any(not torch.equal(before[k], after[k]) for k in before)
    # Verify an actual CUDA LoRA/8-bit-optimizer restart, including dropout RNG.
    resume_test = OUT / "preflight_resume.pt"
    save_torch(
        resume_test,
        dict(
            adapter=after,
            head={k: v.detach().cpu() for k, v in head.state_dict().items()},
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
        ),
    )

    def state_digest(value):
        h = hashlib.sha256()

        def walk(item):
            if isinstance(item, torch.Tensor):
                h.update(str(item.dtype).encode())
                h.update(item.detach().cpu().contiguous().numpy().tobytes())
            elif isinstance(item, dict):
                for k in sorted(item, key=str):
                    h.update(str(k).encode())
                    walk(item[k])
            elif isinstance(item, (tuple, list)):
                for v in item:
                    walk(v)
            else:
                h.update(repr(item).encode())

        walk(value)
        return h.hexdigest()

    optimizer_before = state_digest(opt.state_dict())
    head_before = state_digest(head.state_dict())

    def next_update():
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)
        predicted = qwen_readout(model, head, tokens, longest, tokenizer)
        objective = nn.functional.cross_entropy(
            predicted, torch.tensor(ctx["y"][longest], device="cuda")
        )
        objective.backward()
        probe = torch.cat(
            [
                p.grad.detach().flatten()[:64].cpu()
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
        )
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad]
            + list(head.parameters()),
            1.0,
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        return objective.item(), probe

    expected_loss, expected_probe = next_update()
    expected_adapter = adapter_state(model)
    saved = torch.load(resume_test, map_location="cpu", weights_only=False)
    set_peft_model_state_dict(model, saved["adapter"])
    head.load_state_dict(saved["head"])
    opt.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    restored_optimizer = state_digest(opt.state_dict())
    restored_head = state_digest(head.state_dict())
    assert (
        optimizer_before == restored_optimizer
    ), "Optimizer state values changed on load"
    assert head_before == restored_head, "Head changed on load"
    resumed_loss, resumed_probe = next_update()
    actual_adapter = adapter_state(model)
    assert abs(expected_loss - resumed_loss) < 1e-5
    max_resume_difference = max(
        float((expected_adapter[k] - actual_adapter[k]).abs().max())
        for k in expected_adapter
    )
    discrepancies = sorted(
        [
            (
                k,
                float((expected_adapter[k] - actual_adapter[k]).abs().max()),
                float((expected_adapter[k] - actual_adapter[k]).abs().mean()),
            )
            for k in expected_adapter
        ],
        key=lambda x: -x[1],
    )[:8]
    save_json(
        OUT / "resume_diagnostic.json",
        dict(
            expected_loss=expected_loss,
            resumed_loss=resumed_loss,
            gradient_probe_max_difference=float(
                (expected_probe - resumed_probe).abs().max()
            ),
            optimizer_restored_exactly=optimizer_before == restored_optimizer,
            head_restored_exactly=head_before == restored_head,
            maximum_parameter_difference=max_resume_difference,
            largest=discrepancies,
        ),
    )
    assert max_resume_difference < 1e-5, max_resume_difference
    del saved, expected_adapter, actual_adapter
    resume_test.unlink()

    assert not model.get_base_model().embed_tokens.weight.requires_grad
    model.eval()
    head.eval()
    with torch.inference_mode():
        together = qwen_readout(model, head, tokens, longest, tokenizer)
        alone = torch.cat(
            [qwen_readout(model, head, tokens, [i], tokenizer) for i in longest]
        )
    assert torch.allclose(
        together, alone, atol=0.08, rtol=0.03
    ), "Unexpected padding/batch dependence."
    report = dict(
        passed=True,
        gpu=torch.cuda.get_device_name(0),
        backward=True,
        lora_optimizer_rng_resume=True,
        maximum_resume_weight_difference=max_resume_difference,
        optimizer_update_discarded=True,
        frozen_embedding=True,
        sample_ids=ctx["frame"].id.iloc[longest].tolist(),
        microbatch=2,
        max_tokens=max(len(tokens[i]) for i in longest),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        seconds=time.monotonic() - started,
        trainable_adapter_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        protocol_sha256=ctx["protocol_sha256"],
    )
    save_json(OUT / "lora_preflight.json", report)
    del model, head, opt, before, after, logits, loss, gradients
    gc.collect()
    torch.cuda.empty_cache()
    return report


def sampler_indices(ctx, step):
    fit = ctx["splits"]["fit"]
    start = step * LORA_SPEC["effective_batch"]
    result = []
    for position in range(start, start + LORA_SPEC["effective_batch"]):
        epoch, offset = divmod(position, len(fit))
        order = np.random.default_rng(LORA_SPEC["seed"] + epoch).permutation(fit)
        result.append(int(order[offset]))
    return np.array(result)


def evaluate_encoder_dev(ctx, model, head, tokenizer, tokens):
    indices = ctx["splits"]["dev"]
    model.eval()
    head.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(indices), 2):
            output.append(
                qwen_readout(model, head, tokens, indices[start : start + 2], tokenizer)
                .softmax(1)
                .cpu()
                .numpy()
            )
    return np.concatenate(output)


def train_encoder(ctx):
    ENCODER_PATH.mkdir(exist_ok=True)
    completed = ENCODER_PATH / "complete.json"
    if completed.exists():
        record = json.loads(completed.read_text())
        assert record["protocol_sha256"] == ctx["protocol_sha256"]
        assert digest(ENCODER_PATH / "selected.pt") == record["checkpoint_sha256"]
        return record
    model, head, tokenizer = new_lora(training=True)
    tokens = tokenize_qwen(ctx, tokenizer)
    optimizer = optimizer_qwen(model, head)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(
        head.parameters()
    )
    counts = np.bincount(ctx["y"][ctx["splits"]["fit"]], minlength=18)
    weights = torch.tensor(
        len(ctx["splits"]["fit"]) / (18 * counts), device="cuda", dtype=torch.float32
    )
    observed = np.zeros(len(ctx["frame"]), dtype=np.int64)
    first = 0
    history = []
    best_key = (-math.inf, -math.inf)
    best_step = 0
    anchor = -math.inf
    stale = 0
    resume = ENCODER_PATH / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["protocol_sha256"] == ctx["protocol_sha256"]
        set_peft_model_state_dict(model, saved["adapter"])
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["step"]
        history = saved["history"]
        best_key = tuple(saved["best_key"])
        best_step = saved["best_step"]
        anchor = saved["anchor"]
        stale = saved["stale"]
        observed = saved["observed"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved

    def checkpoint(step):
        save_torch(
            resume,
            dict(
                adapter=adapter_state(model),
                head={k: v.detach().cpu() for k, v in head.state_dict().items()},
                optimizer=optimizer.state_dict(),
                step=step,
                history=history,
                best_key=best_key,
                best_step=best_step,
                anchor=anchor,
                stale=stale,
                observed=observed,
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                protocol_sha256=ctx["protocol_sha256"],
            ),
        )

    started = time.monotonic()
    stop_reason = "max_budget_not_converged"
    current = first
    for step in range(first, LORA_SPEC["max_steps"]):
        if (
            step >= LORA_SPEC["minimum_steps"]
            and stale >= LORA_SPEC["patience_evaluations"]
        ):
            stop_reason = "development_plateau"
            break
        model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        factor = min((step + 1) / LORA_SPEC["warmup_steps"], 1.0)
        for group, lr in zip(
            optimizer.param_groups, [LORA_SPEC["adapter_lr"], LORA_SPEC["head_lr"]]
        ):
            group["lr"] = lr * factor
        indices = sampler_indices(ctx, step)
        loss_value = 0.0
        assert set(indices) <= set(ctx["splits"]["fit"])
        for j in range(0, len(indices), LORA_SPEC["microbatch"]):
            ix = indices[j : j + LORA_SPEC["microbatch"]]
            logits = qwen_readout(model, head, tokens, ix, tokenizer)
            loss = nn.functional.cross_entropy(
                logits, torch.tensor(ctx["y"][ix], device="cuda"), weight=weights
            )
            assert torch.isfinite(loss)
            (loss / LORA_SPEC["accumulation"]).backward()
            loss_value += loss.item() / LORA_SPEC["accumulation"]
            np.add.at(observed, ix, 1)
        nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        current = step + 1
        if current % 5 == 0 or current == 1:
            status(
                "lora_training",
                step=current,
                max_steps=LORA_SPEC["max_steps"],
                loss=loss_value,
                session_seconds=time.monotonic() - started,
                peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
            )
        if (
            current % LORA_SPEC["evaluation_steps"] == 0
            or current == LORA_SPEC["max_steps"]
        ):
            status("lora_development", step=current, rows=len(ctx["splits"]["dev"]))
            probabilities = evaluate_encoder_dev(ctx, model, head, tokenizer, tokens)
            score = metrics(ctx["y"][ctx["splits"]["dev"]], probabilities)
            key = (score["balanced_accuracy"], -score["cross_entropy"])
            if key > best_key:
                best_key = key
                best_step = current
                save_torch(
                    ENCODER_PATH / "selected.pt",
                    dict(
                        adapter=adapter_state(model),
                        head={
                            k: v.detach().cpu() for k, v in head.state_dict().items()
                        },
                        step=current,
                        protocol_sha256=ctx["protocol_sha256"],
                        labels=ctx["labels"],
                    ),
                )
                save_npz(
                    ENCODER_PATH / "development.npz",
                    probabilities=probabilities,
                    ids=ctx["frame"].id.iloc[ctx["splits"]["dev"]].to_numpy(dtype=str),
                    targets=ctx["y"][ctx["splits"]["dev"]],
                )
            if score["balanced_accuracy"] > anchor + LORA_SPEC["minimum_delta"]:
                anchor = score["balanced_accuracy"]
                stale = 0
            else:
                stale += 1
            history.append(dict(step=current, loss=loss_value, **score, stale=stale))
            save_json(ENCODER_PATH / "history.json", history)
            status("lora_evaluation", **history[-1])
        if (
            current % LORA_SPEC["checkpoint_steps"] == 0
            or current == LORA_SPEC["max_steps"]
        ):
            checkpoint(current)
    else:
        current = LORA_SPEC["max_steps"]
    if (
        stale >= LORA_SPEC["patience_evaluations"]
        and current >= LORA_SPEC["minimum_steps"]
    ):
        stop_reason = "development_plateau"
    assert (
        not observed[ctx["splits"]["dev"]].any()
        and not observed[ctx["splits"]["holdout"]].any()
    )
    save_npz(
        ENCODER_PATH / "training_exposure.npz",
        counts=observed,
        ids=ctx["frame"].id.to_numpy(dtype=str),
    )
    record = dict(
        status="complete",
        protocol_sha256=ctx["protocol_sha256"],
        selected_step=best_step,
        optimizer_steps=current,
        stop_reason=stop_reason,
        best_development_ba=best_key[0],
        training_rows=len(ctx["splits"]["fit"]),
        training_examples_seen=int(observed.sum()),
        dev_training_exposures=0,
        holdout_training_exposures=0,
        checkpoint_sha256=digest(ENCODER_PATH / "selected.pt"),
        historical_adapters_used=False,
    )
    save_json(completed, record)
    del model, head, optimizer, trainable, logits, loss
    gc.collect()
    torch.cuda.empty_cache()
    return record


SPEC.update(
    layers=[2, 4, 6, 8, 12, 16, 20, 24, 25, 26, 27],
    modes=["last", "last4", "many8"],
    layer_groups=dict(
        last=[27], last4=[24, 25, 26, 27], many8=[2, 4, 6, 8, 12, 16, 20, 24]
    ),
    additional_linear_heads="Per-layer token mean -> non-affine LayerNorm eps1e-5 -> concatenate -> Linear(18); with/without shared PCA32/128",
    total_families=41,
    total_trials=101,
    head_fits=38,
    neighbor_configurations=63,
)
