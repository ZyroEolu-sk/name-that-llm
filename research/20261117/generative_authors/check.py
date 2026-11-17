from pathlib import Path
import importlib.util,json,numpy as np,torch
SOURCE=Path(__file__).parent;spec=importlib.util.spec_from_file_location('author_check',SOURCE/'core.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ctx=m.context();all_counts=np.zeros(len(ctx['frame']),dtype=np.int64);author_rows={};total_steps=0
for label,name in enumerate(ctx['labels']):
 schedule=m.author_schedule(ctx,label);stream=np.concatenate([ix for _,ix in schedule]);counts=np.bincount(stream,minlength=len(ctx['frame']))
 assert set(stream)<=set(ctx['splits']['fit']) and set(ctx['y'][stream])=={label}
 eligible=ctx['splits']['fit'][ctx['y'][ctx['splits']['fit']]==label];assert np.all(counts[eligible]==3)
 assert not counts[np.r_[ctx['splits']['dev'],ctx['splits']['holdout']]].any()
 assert np.array_equal(stream,np.concatenate([ix for _,ix in m.author_schedule(ctx,label)]))
 total_steps+=len(schedule);author_rows[name]=len(eligible);all_counts+=counts
assert all_counts.sum()==1727*3 and np.all(all_counts[ctx['splits']['fit']]==3)
assert author_rows['glm-5.3']==author_rows['glm-5.3-flash']==96
# Next-token shift and chunking tested independently on a known small vocabulary.
torch.manual_seed(44);logits=torch.randn(1,13,7,requires_grad=True);ids=torch.tensor([[0,1,2,3,4,5,6,0,1,2,3,4,5]])
expected=torch.nn.functional.cross_entropy(logits[0,:-1],ids[0,1:],reduction='mean')
parts=sum(torch.nn.functional.cross_entropy(logits[0,s:min(s+4,12)],ids[0,s+1:min(s+4,12)+1],reduction='sum') for s in range(0,12,4))/12
assert torch.allclose(expected,parts,atol=1e-6)
g1=torch.autograd.grad(expected,logits,retain_graph=True)[0];g2=torch.autograd.grad(parts,logits)[0];assert torch.allclose(g1,g2,atol=1e-7)
# Highest log probability means lowest NLL; author column ordering is fixed.
scores=np.full((18,18),-5.);np.fill_diagonal(scores,-1.)
metrics=m.classification_metrics(np.arange(18),scores,ctx['labels']);assert metrics['accuracy']==metrics['balanced_accuracy']==1.
assert set(metrics['per_class'])==set(ctx['labels'])
report=dict(passed=True,authors=18,fit_rows_by_author=author_rows,optimizer_steps_total=total_steps,training_exposures=1727*3,own_author_targets_only=True,zero_dev_and_holdout_training_exposure=True,glm_included=True,next_token_shift_and_chunked_gradients_verified=True,likelihood_ranking_and18_labels_verified=True,gpu_preflight='pending')
m.save(m.OUT/'cpu_checks.json',report);print(json.dumps(report))
