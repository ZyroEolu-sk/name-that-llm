import importlib.util, json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA

p = Path(__file__).with_name("core.py")
sp = importlib.util.spec_from_file_location("qwen_pca", p)
m = importlib.util.module_from_spec(sp)
sp.loader.exec_module(m)
rng = np.random.default_rng(44)
for shape in [(50, 128), (100, 32)]:
    x = rng.normal(size=shape)
    actual = m.ExactDualPCA(12).fit(x)
    expected = PCA(n_components=12, svd_solver="full").fit(x)
    np.testing.assert_allclose(
        actual.explained_variance_, expected.explained_variance_, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        actual.components_, expected.components_, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(
        actual.transform(x), expected.transform(x), rtol=1e-8, atol=1e-8
    )
protocol = json.loads((m.SOURCE / "protocol.json").read_text())
frame = m.pd.read_csv(m.ROOT / "data/train.csv", dtype=str)
lookup = {v: i for i, v in enumerate(frame.id)}
ctx = dict(
    splits={
        k: np.array([lookup[v] for v in ids])
        for k, ids in protocol["partitions"].items()
    }
)
seen = []
for step in range(m.LORA_SPEC["max_steps"]):
    indices = m.sampler_indices(ctx, step)
    assert set(indices) <= set(ctx["splits"]["fit"])
    np.testing.assert_array_equal(indices, m.sampler_indices(ctx, step))
    seen.extend(indices)
assert set(seen) == set(ctx["splits"]["fit"])
assert not set(seen) & set(ctx["splits"]["dev"]) and not set(seen) & set(
    ctx["splits"]["holdout"]
)
m.OUT.mkdir(exist_ok=True)
m.save_json(
    m.OUT / "qwen_cpu_checks.json",
    dict(
        passed=True,
        exact_dual_pca_vs_svd=True,
        full_600_step_sampler_checked=True,
        development_training_exposure=0,
        holdout_training_exposure=0,
    ),
)
print("QWEN_CPU_CHECKS_PASSED")
