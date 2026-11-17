"""Apply the newly requested eight-layer/linear-head extension before training starts."""

import ast
from pathlib import Path

HERE = Path(__file__).parent
p = HERE / "core.py"
s = p.read_text()
assert "linear_normalized_mean" not in s
s = s.replace("free >= 7 * 1024**3", "free >= 6 * 1024**3").replace(
    "at least 7 GiB free", "at least 6 GiB free"
)
s = s.replace(
    "    for layer in range(4):", '    for layer in range(data["axes"].shape[1]):'
)
s = s.replace(
    "    for a, b in [(0, 1), (1, 2), (2, 3), (0, 3)]:",
    """    selected=[SPEC['layers'].index(k) for k in SPEC['layer_groups']['last4']]
    for left, right in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        a,b=selected[left],selected[right]""",
)
s = s.replace(
    "result = np.empty((n, 4, 3, len(fit)), dtype=np.float32)",
    'result = np.empty((n, data["axes"].shape[1], 3, len(fit)), dtype=np.float32)',
)
s = s.replace(
    '        layers = [3] if mode == "last" else [0, 1, 2, 3]',
    '        layers = [SPEC["layers"].index(k) for k in SPEC["layer_groups"][mode]]',
)
s = s.replace(
    "    model = Head(x.shape[1])",
    '    model = nn.Linear(x.shape[1],18) if "_linear_" in name else Head(x.shape[1])',
)
needle = """        # A single shared frame per mode, fit exclusively on training document means."""
assert needle in s
extension = """        # Requested readout: per-layer mean -> non-affine LayerNorm -> concatenate -> linear 18.
        pooled=data['mean'][:,layers]
        normalized=(pooled-pooled.mean(-1,keepdims=True))/np.sqrt(pooled.var(-1,keepdims=True)+1e-5)
        normalized=normalized.reshape(len(pooled),-1).astype(np.float32)
        family=f'{mode}_linear_normalized_mean'
        add(family,train_fc(ctx,family,normalized,'none'))
        normalized_pca=PCA(n_components=max(SPEC['global_dimensions']),svd_solver='full').fit(normalized[fit])
        normalized_scores=normalized_pca.transform(normalized).astype(np.float32)
        save_npz(OUT/f'{mode}_normalized_pca.npz',components=normalized_pca.components_,
            center=normalized_pca.mean_,explained_variance=normalized_pca.explained_variance_,
            fit_ids=ctx['frame'].id.iloc[fit].to_numpy(dtype=str))
        for width in SPEC['global_dimensions']:
            family=f'{mode}_linear_normalized_pca'
            add(family,train_fc(ctx,family+f'_d{width}',normalized_scores[:,:width],'scalar'))
"""
s = s.replace(needle, extension + "\n" + needle)
s = s.replace(
    'mode = "last4" if family.startswith("last4_") else "last"',
    'mode = family.split("_",1)[0]',
)
s = s.replace(
    '        if family.endswith("pca_neighbors"):',
    """        if '_linear_' in family:
            control_name=mode+'_linear_normalized_mean'
        elif family.endswith("pca_neighbors"):""",
)
needle = """    save_json(
        OUT / "results.json","""
assert needle in s
extension = """    layer_comparisons={}
    for family,p in predictions.items():
        if not family.startswith('many8_'):continue
        method=family[len('many8_'):]
        for baseline in ['last','last4']:
            other=baseline+'_'+method
            if other in predictions:
                layer_comparisons[family+' vs '+other]=paired_comparison(ctx,predictions[other],p)
    save_json(OUT/'layer_comparisons.json',dict(comparisons=layer_comparisons,
        groups=SPEC['layer_groups'],scope='Many8 ends at block 24; last/last4 include block 27. Layer selection and count both differ.'))
"""
s = s.replace(needle, extension + "\n" + needle)
s = s.replace(
    "import os\n", 'import os\nos.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"\n', 1
)
s += """\n\nSPEC.update(
    layers=[2,4,6,8,12,16,20,24,25,26,27],
    modes=['last','last4','many8'],
    layer_groups=dict(last=[27],last4=[24,25,26,27],many8=[2,4,6,8,12,16,20,24]),
    additional_linear_heads='Per-layer token mean -> non-affine LayerNorm eps1e-5 -> concatenate -> Linear(18); with/without shared PCA32/128',
    total_families=41,total_trials=101,head_fits=38,neighbor_configurations=63)
"""
ast.parse(s)
p.write_text(s)
print(
    "Extended: 41 families, 101 configurations, 11 cached layers, 8-layer requested readout."
)
