"""Restore remote CNN checkpoints and queue unfinished original-only fits locally."""
import copy
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'outputs/ideas_convergence_v1'
report = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              reason='Cancelled Kaggle outputs downloadable but invalid as kernel_sources; continuation probe stopped before training.',
              scope='Only six unfinished original-data fits; completed remote results retained.',
              limitation='Continuation moves Tesla T4 / torch 2.11 to RTX 5070 / torch 2.10. Same recorded BF16 recipe and checkpoints; cross-device results are exploratory, not exact single-host repetitions.',
              restored={})
for seed in [42,43]:
    source = OUT/f'remote_recovery/seed{seed}/outputs/ideas_convergence_v1/originals/cnn_seed{seed}'
    ck = torch.load(source/'resume.pt',map_location='cpu',weights_only=False)
    selected = torch.load(source/'selected.pt',map_location='cpu',weights_only=False)
    protocol = OUT/'originals/protocol.json'
    assert ck['protocol_sha256'] == hashlib.sha256(protocol.read_bytes()).hexdigest()
    expected = json.loads((ROOT/f'outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1/cnn_seed{seed}/gradient_audit.json').read_text())
    assert ck['initial_sha256'] == expected['initial_shared_sha256']
    assert ck['progress']['step'] > 0 and ck['progress']['gradient_audited']
    assert ck['optimizer']['state'] and ck['rng']['cuda']
    assert selected['step'] == ck['progress']['best_step']
    assert selected['seed'] == seed and selected['arm'] == 'cnn'
    assert set(ck['model']) == set(selected['state'])
    target = OUT/f'originals/cnn_seed{seed}'
    assert not (target/'complete.json').exists()
    target.mkdir(parents=True,exist_ok=True)
    for p in source.iterdir():
        if p.is_file():
            shutil.copy2(p,target/p.name)
    entry=dict(step=ck['progress']['step'],selected_step=selected['step'],
               cuda_rng_states=len(ck['rng']['cuda']),source=str(source.relative_to(ROOT)),
               previous_environment=json.loads((source/'environment.json').read_text()),
               resume_sha256=hashlib.file_digest((target/'resume.pt').open('rb'),'sha256').hexdigest(),
               selected_sha256=hashlib.file_digest((target/'selected.pt').open('rb'),'sha256').hexdigest())
    report['restored'][str(seed)] = entry
    (target/'execution_transition.json').write_text(json.dumps(entry,indent=2)+'\n')
    del ck,selected

# The same embedded definitions; only the device-specific RNG restoration is adapted.
path = ROOT/'notebooks/convergencia/originales_recuperados.ipynb'
book = json.loads((ROOT/'notebooks/convergencia/cnn_embeddings.ipynb').read_text())
for cell in book['cells']:
    if cell['cell_type']=='code':
        cell['outputs']=[];cell['execution_count']=None
index = next(i for i,c in enumerate(book['cells']) if c['cell_type']=='code' and 'JOBS = ' in ''.join(c['source']))
patch = '''# The original training used cuda:0. Restore its RNG on the local cuda:0;
# unused secondary T4 states are preserved in the source checkpoint.
def set_rng(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']); torch.set_rng_state(r['torch'])
    if r['cuda']:
        torch.cuda.set_rng_state(r['cuda'][0],device=0)
'''
book['cells'].insert(index,dict(cell_type='code',id='restore-primary-cuda-rng',metadata={},
    execution_count=None,outputs=[],source=patch.splitlines(True)))
book['cells'].insert(0,dict(cell_type='markdown',id='remote-local-transition',metadata={},source=[
    '# Continuación local de originales recuperados de Kaggle\n\n'+report['limitation']+'\n\nLos checkpoints conservan optimizador, posición de muestreo y RNG. Se conserva el estado de cuda:0, único dispositivo usado para entrenar. Los ocho ajustes completos se reutilizan; no se ejecutan aquí.\n']))
jobcell=next(c for c in book['cells'] if c['cell_type']=='code' and 'JOBS = ' in ''.join(c['source']))
jobcell['source'] = ['assert os.environ.get("NTL_JOB_JSON"), "Ejecutar desde la cola autorizada"\n',
                     'JOBS=json.loads(os.environ["NTL_JOB_JSON"])\n',
                     'assert all(j["condition"]=="originals" and j["seed"] in [42,43] and j["arm"] in ["cnn","conv_transformer","subspace"] for j in JOBS)\n',
                     'notebook_run(JOBS)\n']
book['metadata']['name_that_llm']['runtime_patch'] = dict(id='remote_local_rng_20261111',sha256=hashlib.sha256(patch.encode()).hexdigest())
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
with (OUT/'seed_policy.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    planpath=ROOT/'reports/convergence_execution_20261110.json'
    plan=json.loads(planpath.read_text())
    moved=[]
    for j in plan['jobs']:
        if j['host']=='kaggle' and not (OUT/j['condition']/f"{j['arm']}_seed{j['seed']}"/'complete.json').exists():
            j.update(host='local',previous_host='kaggle',
                     notebook=str(path.relative_to(ROOT)),status='recovered_pending_local')
            moved.append(copy.deepcopy(j))
    plan['local_fits']=sum(j['host']=='local' for j in plan['jobs'])
    plan['remote_fits']=sum(j['host']=='kaggle' for j in plan['jobs'])
    plan['recovery_20261111']=dict(report='reports/convergence_local_recovery_20261111.json',jobs=moved,limitation=report['limitation'])
    for run in plan['remote_runs'].values():
        run.update(local_continuation=True,status='CANCEL_ACKNOWLEDGED')
    tmp=planpath.with_suffix('.recovery.tmp');tmp.write_text(json.dumps(plan,indent=2)+'\n');tmp.replace(planpath)
report['moved_jobs']=moved
(ROOT/'reports/convergence_local_recovery_20261111.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
