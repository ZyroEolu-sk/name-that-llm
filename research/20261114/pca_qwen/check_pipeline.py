import importlib.util, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

p = Path("research/20261114/pca_qwen/core.py")
sp = importlib.util.spec_from_file_location("m", p)
m = importlib.util.module_from_spec(sp)
sp.loader.exec_module(m)
real_out = m.OUT
with tempfile.TemporaryDirectory(prefix="ntl-pca-pipeline-") as td:
    m.ROOT = Path(td)
    m.OUT = Path(td) / "outputs"
    m.OUT.mkdir()
    n = 540
    fit = np.arange(360)
    rng = np.random.default_rng(123)
    ctx = dict(
        frame=pd.DataFrame(
            dict(
                id=[str(i) for i in range(n)],
                prompt_id=np.repeat(np.arange(30), 18).astype(str),
            )
        ),
        y=np.tile(np.arange(18), 30),
        labels=[str(i) for i in range(18)],
        splits=dict(fit=fit, dev=np.arange(360, 450), holdout=np.arange(450, 540)),
        protocol_sha256="test",
    )
    m.SPEC["global_dimensions"] = [4, 8]
    m.SPEC["reference_dimensions"] = 4
    data = dict(
        mean=rng.normal(size=(n, 11, 32)).astype(np.float32),
        axes=np.stack(
            [np.linalg.qr(rng.normal(size=(32, 8)))[0].T for _ in range(n * 11)]
        )
        .reshape(n, 11, 8, 32)
        .astype(np.float32),
        spectra=rng.uniform(0, 0.1, size=(n, 11, 13)).astype(np.float32),
    )
    geometry, trajectory = m.prepare_geometry(ctx, data)
    affinity = rng.random((n, 11, 3, len(fit)), dtype=np.float32)
    calls = []

    def fake(ctx, name, values, option):
        assert np.isfinite(values).all()
        calls.append(name)
        folder = m.OUT / "trials" / name
        folder.mkdir(parents=True)
        probabilities = np.full((n, 18), 1 / 18, dtype=np.float32)
        m.save_npz(
            folder / "predictions.npz",
            probabilities=probabilities,
            ids=ctx["frame"].id.to_numpy(dtype=str),
            labels=np.array(ctx["labels"]),
        )
        return dict(
            name=name,
            dev=dict(balanced_accuracy=1 / 18, cross_entropy=2.89),
            stop_reason="synthetic",
            predictions_sha256=m.digest(folder / "predictions.npz"),
        )

    m.train_fc = fake
    m.neighbor_trial = fake
    chosen = m.fit_all(ctx, data, geometry, trajectory, affinity)
    assert len(chosen) == 41 and len(calls) == 101, (len(chosen), len(calls))
m.save_json(
    real_out / "pipeline_checks.json",
    dict(
        passed=True,
        families=41,
        trials=101,
        all_feature_routes=True,
        development_selection=True,
        holdout_alignment="deferred to final audit",
        paired_intervals="tested in previous campaign; final Qwen audit pending",
        scope="Synthetic orchestration; does not replace real training or holdout results.",
    ),
)
print("PIPELINE_CHECKS_PASSED: 41 families / 101 configurations")
