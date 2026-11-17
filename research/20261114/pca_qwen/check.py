"""Meaningful CPU tests: exact geometry, reference leakage and deterministic resume."""

import importlib.util
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

path = Path(__file__).with_name("core.py")
spec = importlib.util.spec_from_file_location("pca_campaign", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
real_out = m.OUT
with tempfile.TemporaryDirectory(prefix="ntl-pca-check-") as temp:
    m.OUT = Path(temp)
    m.cpu_checks()
    rng = np.random.default_rng(44)
    prompts = np.repeat(np.arange(12), 18).astype(str)
    y = np.tile(np.arange(18), 12)
    frame = pd.DataFrame(dict(id=[f"row{i}" for i in range(len(y))], prompt_id=prompts))
    ctx = dict(
        frame=frame,
        y=y,
        labels=[str(i) for i in range(18)],
        splits=dict(
            fit=np.arange(108), dev=np.arange(108, 162), holdout=np.arange(162, 216)
        ),
        protocol_sha256="synthetic-test",
    )
    affinity = rng.random((216, 108), dtype=np.float32)
    original = m.class_scores(ctx, affinity, 3)
    forbidden = prompts[:, None] == prompts[:108][None, :]
    changed = affinity.copy()
    changed[forbidden] = 1e9
    np.testing.assert_array_equal(original, m.class_scores(ctx, changed, 3))
    # Exercise a real FC backward/update and exact continuation with dropout and AdamW.
    values = rng.normal(size=(216, 24)).astype(np.float32)
    m.SPEC.update(max_epochs=4, minimum_epochs=4, patience=20)
    complete = m.train_fc(ctx, "uninterrupted", values, "scalar")
    save = m.save_torch

    def interrupt_after_second_epoch(path, obj):
        save(path, obj)
        if Path(path).name == "resume.pt" and obj["epoch"] == 2:
            raise KeyboardInterrupt("simulated safe interruption")

    m.save_torch = interrupt_after_second_epoch
    try:
        m.train_fc(ctx, "resumed", values, "scalar")
    except KeyboardInterrupt:
        pass
    finally:
        m.save_torch = save
    resumed = m.train_fc(ctx, "resumed", values, "scalar")
    a = np.load(m.OUT / "trials/uninterrupted/predictions.npz")["probabilities"]
    b = np.load(m.OUT / "trials/resumed/predictions.npz")["probabilities"]
    np.testing.assert_array_equal(a, b)
    ck = torch.load(m.OUT / "trials/resumed/selected.pt", weights_only=False)
    np.testing.assert_allclose(ck["center"], values[:108].mean(0))
    # A heldout shift must not alter the fit-only common frame.
    m.SPEC["reference_dimensions"] = 4
    axes = (
        np.stack([np.linalg.qr(rng.normal(size=(16, 8)))[0].T for _ in range(216 * 11)])
        .reshape(216, 11, 8, 16)
        .astype(np.float32)
    )
    data = dict(
        mean=rng.normal(size=(216, 11, 16)).astype(np.float32),
        axes=axes,
        spectra=np.abs(rng.normal(size=(216, 11, 13))).astype(np.float32),
    )
    data["spectra"][:, :, :8] /= 20
    geometry, trajectory = m.prepare_geometry(ctx, data)
    with np.load(m.OUT / "geometry_reference.npz") as f:
        before = {k: f[k].copy() for k in f.files}
    shifted = {k: v.copy() for k, v in data.items()}
    shifted["mean"][108:] += 10000
    m.prepare_geometry(ctx, shifted)
    with np.load(m.OUT / "geometry_reference.npz") as f:
        for k in before:
            np.testing.assert_array_equal(before[k], f[k])
    flipped = {k: v.copy() for k, v in data.items()}
    flipped["axes"] *= rng.choice([-1.0, 1.0], size=(216, 11, 8, 1)).astype(np.float32)
    flipped_geometry, flipped_trajectory = m.prepare_geometry(ctx, flipped)
    np.testing.assert_allclose(geometry, flipped_geometry, atol=2e-5)
    np.testing.assert_allclose(trajectory, flipped_trajectory, atol=2e-5)
real_out.mkdir(parents=True, exist_ok=True)
m.save_json(
    real_out / "implementation_checks.json",
    dict(
        passed=True,
        exact_geometry=True,
        same_prompt_excluded=True,
        deterministic_checkpoint_resume=True,
        fc_backward_update=True,
        fit_only_preprocessing=True,
        feature_sign_invariance=True,
    ),
)
print("ALL_IMPLEMENTATION_CHECKS_PASSED")
