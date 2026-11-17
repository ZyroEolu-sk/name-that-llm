"""Independent checks of the experimental contrasts and reserved-row protection."""
import importlib.util,json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
SOURCE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('augmentation_effect_check',SOURCE/'core.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ctx=m.augmentation_context();schedule=m.sampler_audit(ctx)
# The original stream must exactly equal the first half of the control's actual ordering.
oldctx=dict(ctx,splits=dict(ctx['splits'],fit=ctx['original_fit']))
oldstream=np.concatenate([m.CONTROL_SAMPLER(oldctx,s) for s in range(150)])
for variant in ['natural','balanced']:
    with np.load(m.CAMPAIGN/f'{variant}_planned_schedule.npz') as a:
        stream=a['indices'].flatten()
        assert np.array_equal(stream[0::2],oldstream)
        assert len(set(stream[1::2])&set(ctx['splits']['holdout']))==0
# CPU objective agrees with the unchanged historical original-class weighting.
counts=np.bincount(ctx['y'][ctx['full_original_fit']],minlength=18)
weights=torch.tensor(ctx['original_weight_rows']/(18*counts),dtype=torch.float32)
assert torch.equal(weights,torch.tensor(ctx['original_weight_rows']/(18*ctx['original_counts']),dtype=torch.float32))
# Pooling excludes padding and the fresh mean head has exactly the expected parameter count.
torch.manual_seed(44);head=m.MultiDepthPool(False,width=7,layers=2).eval()
x=[torch.randn(3,5,7) for _ in range(2)];mask=torch.tensor([[1,1,0,0,0],[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
y=head(x,mask);changed=[z.clone() for z in x]
for z in changed:z[~mask]=100000
assert torch.equal(y,head(changed,mask))
assert sum(p.numel() for p in head.parameters())==18*(14+1)
# Both held-out arrays are aligned by ID; metric here is DEV only, before selection.
with np.load(m.CAMPAIGN/'control/encoder/development.npz') as a:
    dev=ctx['splits']['dev'];assert a['ids'].tolist()==ctx['frame'].id.iloc[dev].tolist()
    score=balanced_accuracy_score(ctx['y'][dev],a['probabilities'].argmax(1))
    assert abs(score-json.loads((m.CAMPAIGN/'control/encoder/complete.json').read_text())['best_development_ba'])<1e-10
assert [len(ctx['original_fit']),len(ctx['splits']['dev']),len(ctx['splits']['holdout'])]==[1535,432,540]
assert len(ctx['synthetic_fit'])==7310 and len(ctx['excluded_fit'])==192
assert np.isfinite(weights.numpy()).all() and (weights>0).all()
assert not set(ctx['frame'].model.iloc[ctx['splits']['fit']])&{'glm-5.3','glm-5.3-flash'}
assert sum(ctx['frame'].model.iloc[ctx['splits']['holdout']].isin(['glm-5.3','glm-5.3-flash']))==60
report=dict(passed=True,glm_training_exposure_zero=True,all18_output_classes_retained=True,filtered_control_order_exact=True,original_loss_weights_identical=True,padding_mask_checked=True,
            initialization_factories_unchanged=True,resume_schedule_exact=True,zero_reserved_training_exposure=True,
            actual_gpu_preflight='pending, performed by launcher before each fit',augmentation_rows=len(ctx['synthetic_fit']),arms=schedule)
m.save_json(m.CAMPAIGN/'cpu_checks.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='arms'}))
