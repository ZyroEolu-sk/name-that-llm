from pathlib import Path
import hashlib,json,ast,datetime,tempfile,copy
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
ns={'__name__':'convergence_checks'}
core=(HERE/'embedded_core.py').read_text();engine=(HERE/'engine.py').read_text()
ns.update(CORE_SHA256=hashlib.sha256(core.encode()).hexdigest(),ENGINE_SHA256=hashlib.sha256(engine.encode()).hexdigest())
exec(compile(core,'embedded_core','exec'),ns);exec(compile(engine,'engine','exec'),ns)
torch=ns['torch'];np=ns['np'];torch.set_num_threads(2)
# All architectures: gradients, padding and common initial parameters, tested in CPU.
tree=ast.parse((ROOT/'research/20261109/augmentation_kimi/core.py').read_text())
check=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_technical_checks')
exec(compile(ast.Module(body=[check],type_ignores=[]),'technical','exec'),ns)
ns['run_technical_checks']()
policy=ns['POLICY'];state=dict(anchor=-1.,bad=0,reductions=0);events=[]
for step in range(60,3001,60):
 state,action=ns['plateau_update'](state,.3,step,600)
 if action!='continue':events.append((step,action))
 if action=='development_plateau':break
assert events==[(600,'reduce_lr'),(1080,'reduce_lr'),(1560,'reduce_lr'),(2040,'development_plateau')],events
state,action=ns['plateau_update'](dict(anchor=.3,bad=7,reductions=0),.303,600,600)
assert state['bad']==0 and action=='continue'
state,action=ns['plateau_update'](dict(anchor=.3,bad=99,reductions=3),.3,5160,5179)
assert action=='continue'
# Real dropout + AdamW resume must reproduce the next update exactly on CPU.
ns['seed_all'](42);m=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.Dropout(.2),torch.nn.Linear(8,3));opt=torch.optim.AdamW(m.parameters(),lr=.01)
x=torch.randn(5,4);y=torch.tensor([0,1,2,1,0])
def update(m,opt):
 opt.zero_grad();loss=torch.nn.functional.cross_entropy(m(x),y);loss.backward();opt.step()
update(m,opt)
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'resume.pt';torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),rng=ns['state_rng']()),p)
 update(m,opt);expected=copy.deepcopy(m.state_dict())
 other=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.Dropout(.2),torch.nn.Linear(8,3));otheropt=torch.optim.AdamW(other.parameters(),lr=.01)
 ck=torch.load(p,weights_only=False);other.load_state_dict(ck['model']);otheropt.load_state_dict(ck['opt']);ns['set_rng'](ck['rng']);update(other,otheropt)
 assert all(torch.equal(v,other.state_dict()[k]) for k,v in expected.items())
# Audit the actual frozen inputs and deterministic batch schedules, no fitting.
conditions=ns['CONDITIONS']+['matched_repeated_originals','all_splices'];coverage=[];splice_targets={}
for cond in conditions:
 ctx=ns['setup_context'](cond)
 for seed in [42,43,44]:
  batches=ns['batches_for'](ctx,seed,1);used=np.concatenate(batches)
  forbidden=set(ctx['splits']['dev'])|set(ctx['splits']['holdout']);assert not set(used)&forbidden
  assert set(ctx['targets'][used])==set(range(18))
  if ctx['splice']:splice_targets[(cond,seed)]=ctx['targets'][used]
  else:
   original=ns['ORIGINAL_PAIRED_BATCHES'](ctx['frame'],ctx['splits']['fit'],seed,1)
   reference=np.concatenate([ctx['splits']['fit'][np.array(b)] for b in original])
   assert np.array_equal(ctx['targets'][used],ctx['targets'][reference])
 coverage.append(dict(condition=cond,rows=len(ctx['frame']),fit=len(ctx['splits']['fit']),dev=len(ctx['splits']['dev']),holdout=len(ctx['splits']['holdout']),scheduled_rows=len(used)))
for seed in [42,43,44]:assert np.array_equal(splice_targets[('all_splices',seed)],splice_targets[('matched_repeated_originals',seed)])
report=dict(status='passed',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),core_sha256=ns['CORE_SHA256'],engine_sha256=ns['ENGINE_SHA256'],
 checks=['All seven architectures: finite gradients, all parameters trainable, real update, padding invariance, common initialization','Plateau minimum, improvements, three LR reductions and stop','Bitwise CPU AdamW/dropout serialized continuation','All six conditions: frozen snapshot identity, original partitions, no heldout ancestors, deterministic class schedules','Both splice conditions: identical class order for each seed'],coverage=coverage,plateau_flat_score_events=events,quality_evaluation=False)
(ROOT/'reports/convergence_preflight_20261110.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
