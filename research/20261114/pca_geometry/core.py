"""PCA geometry campaign. Definitions are embedded verbatim in the notebook."""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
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
from transformers import AutoModel, AutoTokenizer, ModernBertConfig

ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data/train.csv").exists()
)
OUT = ROOT / "outputs/pca_geometry_v1"
SOURCE = ROOT / "outputs/ideas_convergence_v1/originals"
CHECKPOINT = SOURCE / "control_seed44/selected.pt"
SPEC = dict(
    seed=44,
    layers=[19, 20, 21, 22],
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
    checkpoint_choice="fixed text-only control seed44; not best holdout model",
    precision="encoder BF16; PCA and geometry FP32; shared PCA/scalers fit only",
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
    done = json.loads((SOURCE / "control_seed44/complete.json").read_text())
    assert digest(CHECKPOINT) == done["checkpoint_sha256"]
    assert digest(SOURCE / "protocol.json") == done["protocol_sha256"]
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
    code = ROOT / "research/20261114/pca_geometry/core.py"
    book = json.loads(
        (ROOT / "notebooks/convergencia/pca_angulos_fc.ipynb").read_text()
    )
    embedded = "".join(
        "".join(c["source"])
        for c in book["cells"]
        if c["metadata"].get("pca_definition")
    )
    assert embedded == code.read_text(), "Notebook and audited definitions differ."
    protocol = dict(
        spec=SPEC,
        source_checkpoint=str(CHECKPOINT.relative_to(ROOT)),
        checkpoint_sha256=digest(CHECKPOINT),
        source_protocol_sha256=digest(SOURCE / "protocol.json"),
        data_sha256=digest(ROOT / "data/train.csv"),
        code_sha256=digest(code),
        partitions=old["partitions"],
        labels=labels,
        limitations=[
            "Frozen supervised encoder previously selected on the same development partition.",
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
    assert ck["labels"] == ctx["labels"]
    assert ck["protocol_sha256"] == digest(SOURCE / "protocol.json")
    config = ModernBertConfig.from_dict(ck["config"])
    config.reference_compile = False
    model = AutoModel.from_config(config, attn_implementation="sdpa")
    state = {
        k[len("backbone.") :]: v
        for k, v in ck["state"].items()
        if k.startswith("backbone.")
    }
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        ck["config"]["_name_or_path"], local_files_only=True
    )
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
    assert free >= 4 * 1024**3, "Wait for at least 4 GiB free GPU memory."
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_encoder(ctx, device)
    texts = ctx["frame"].text.tolist()
    cache = OUT / "features"
    cache.mkdir(exist_ok=True)
    token_identity = dict(
        protocol_sha256=ctx["protocol_sha256"],
        tokenizer_class=type(tokenizer).__name__,
        special_ids=tokenizer.all_special_ids,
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
            continue
        batch = tokenizer(
            texts[i],
            return_tensors="pt",
            truncation=True,
            max_length=SPEC["max_length"],
            return_special_tokens_mask=True,
        )
        special = batch.pop("special_tokens_mask").bool().to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        valid = batch["attention_mask"].bool() & ~special
        assert valid.sum() >= 2
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**batch, output_hidden_states=True)
            states = [model.final_norm(output.hidden_states[k]) for k in SPEC["layers"]]
            assert torch.allclose(
                states[-1], output.last_hidden_state, atol=1e-5, rtol=1e-5
            )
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
                assert (
                    np.linalg.norm(
                        axes[-1].T @ axes[-1] - vh[:8].numpy().T @ vh[:8].numpy()
                    )
                    < 0.05
                )
        else:
            save_npz(path, **arrays)
        if i % 100 == 0:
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
            final_layer_verified=True,
            exact_cpu_svd_verified=True,
            allocated_peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        save_json(OUT / "gpu_preflight.json", result)
    del model, output, states
    gc.collect()
    torch.cuda.empty_cache()


def load_features(ctx):
    fields = ["mean", "axes", "eigen", "spectra", "ranks"]
    data = {k: [] for k in fields}
    hashes = {}
    for i, identity in enumerate(ctx["frame"].id):
        path = OUT / "features" / f"{i:04d}.npz"
        hashes[path.name] = digest(path)
        with np.load(path, allow_pickle=False) as a:
            assert str(a["id"]) == identity
            assert str(a["protocol_sha256"]) == ctx["protocol_sha256"]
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
    for layer in range(4):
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
    for a, b in [(0, 1), (1, 2), (2, 3), (0, 3)]:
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
    result = np.empty((n, 4, 3, len(fit)), dtype=np.float32)
    # Chunked products need under 100 MiB, not a full (N*8) squared GPU matrix.
    for layer in range(4):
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
    model = Head(x.shape[1])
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
        layers = [3] if mode == "last" else [0, 1, 2, 3]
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
        mode = "last4" if family.startswith("last4_") else "last"
        if family.endswith("pca_neighbors"):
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
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "summary_all.csv", index=False)
    table[table.delta_pp >= -1e-10].to_csv(OUT / "summary_nonnegative.csv", index=False)
    # Full audit remains intact, including every negative trial and family.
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
            if not (OUT / "gpu_preflight.json").exists():
                extract(ctx, preflight_only=True)
            if preflight_only:
                status("preflight_passed")
                return
            manifest = OUT / "features/manifest.json"
            if not manifest.exists():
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
