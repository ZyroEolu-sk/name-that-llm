"""Paired comparison against the already completed original-only seed-44 control."""
def compare_priority(condition):
    baseline = ROOT/'outputs/ideas_convergence_v1/originals/control_seed44'
    variant = CAMPAIGN/condition/'control_seed44'
    control = json.loads((baseline/'complete.json').read_text())
    result = json.loads((variant/'complete.json').read_text())
    p0 = json.loads((baseline.parent/'protocol.json').read_text())
    p1 = json.loads((variant.parent/'protocol.json').read_text())
    for key in ['common','policy','partitions','labels']:
        assert p0[key] == p1[key], key
    assert control['environment'] == result['environment']
    a0 = json.loads((baseline/'gradient_audit.json').read_text())
    a1 = json.loads((variant/'gradient_audit.json').read_text())
    assert a0['initial_shared_sha256'] == a1['initial_shared_sha256']
    for folder, record in [(baseline, control), (variant, result)]:
        assert sha_file(folder/'heldout.npz') == record['heldout_sha256']
    b = np.load(baseline/'heldout.npz', allow_pickle=False)
    v = np.load(variant/'heldout.npz', allow_pickle=False)
    for key in ['ids','targets','labels']:
        assert np.array_equal(b[key], v[key]), key
    correct0 = b['probabilities'].argmax(1) == b['targets']
    correct1 = v['probabilities'].argmax(1) == v['targets']
    data = pd.read_csv(ROOT/'data/train.csv', dtype=str)
    groups = data.set_index('id').loc[b['ids'],'prompt_id'].to_numpy()
    deltas = np.asarray([(correct1[groups==g].astype(float)-correct0[groups==g]).mean() for g in sorted(set(groups))])
    assert all((groups==g).sum()==18 for g in set(groups))
    rng = np.random.RandomState(20261110)
    boot = deltas[rng.randint(0, len(deltas), size=(5000,len(deltas)))].mean(axis=1)
    interval = np.quantile(boot, [.025,.975])*100
    summary = dict(condition=condition, seed=44, control_accuracy=control['accuracy'],
        variant_accuracy=result['accuracy'], control_balanced_accuracy=control['balanced_accuracy'],
        variant_balanced_accuracy=result['balanced_accuracy'],
        delta_accuracy_pp=100*(result['accuracy']-control['accuracy']),
        paired_prompt_95_interval_pp=interval.tolist(), stop_reason=result['stop_reason'],
        control_steps=control['optimizer_steps'], variant_steps=result['optimizer_steps'],
        control_selected_step=control['selected_step'], variant_selected_step=result['selected_step'],
        next_seed_eligible=(result['stop_reason']=='development_plateau' and result['accuracy']-control['accuracy']>=.01-1e-12),
        scope='One seed; 540 untouched historical originals; exploratory, no leaderboard score; same recipe with own development stopping',
        control_result=str((baseline/'complete.json').relative_to(ROOT)),
        variant_result=str((variant/'complete.json').relative_to(ROOT)))
    save_json(CAMPAIGN/condition/'comparison.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
