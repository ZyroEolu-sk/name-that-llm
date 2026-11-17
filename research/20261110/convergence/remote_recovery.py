"""Import independently complete fits from terminal Kaggle sessions, including cancellations."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/ideas_convergence_v1'
KAGGLE = '/home/sheng/venvs/ml/bin/kaggle'
ARMS = ['control', 'style', 'memory', 'triplet', 'cnn', 'conv_transformer', 'subspace']

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def import_partial(destination, seed):
    plan = json.loads((ROOT/'reports/convergence_execution_20261110.json').read_text())
    found = list(Path(destination).rglob('originals/protocol.json'))
    if not found:
        return []
    assert len(found) == 1
    protocol_path = found[0]
    protocol = json.loads(protocol_path.read_text())
    assert protocol['code_sha256'] == plan['engine_sha256']
    assert protocol['core_sha256'] == plan['core_sha256']
    assert protocol == json.loads((OUT/'originals/protocol.json').read_text())
    imported = []
    for arm in ARMS:
        folder = protocol_path.parent / f'{arm}_seed{seed}'
        if not (folder/'complete.json').exists():
            continue
        result = json.loads((folder/'complete.json').read_text())
        assert (result['condition'],result['arm'],result['seed']) == ('originals',arm,seed)
        assert result['heldout_sha256'] == sha(folder/'heldout.npz')
        assert result['protocol_sha256'] == sha(protocol_path)
        with np.load(folder/'heldout.npz', allow_pickle=False) as data:
            probs = data['probabilities']
            assert probs.shape == (540,18) and np.isfinite(probs).all()
            assert np.allclose(probs.sum(1),1,atol=1e-5)
            assert data['ids'].tolist() == protocol['partitions']['holdout']
            assert data['labels'].tolist() == protocol['labels']
            assert abs(float((probs.argmax(1)==data['targets']).mean())-result['accuracy']) < 1e-12
        target = OUT/'originals'/folder.name
        if (target/'complete.json').exists():
            assert (target/'complete.json').read_bytes() == (folder/'complete.json').read_bytes()
            assert sha(target/'heldout.npz') == result['heldout_sha256']
        else:
            target.mkdir(parents=True, exist_ok=True)
            for p in folder.iterdir():
                if p.is_file() and p.name != 'complete.json':
                    shutil.copy2(p,target/p.name)
            # The completion marker is last, so readers never see a partial import.
            shutil.copy2(folder/'complete.json',target/'complete.json')
        imported.append(arm)
    return imported

def watch(save, refresh_report):
    states = {}
    last_count = -1
    while True:
        plan = json.loads((ROOT/'reports/convergence_execution_20261110.json').read_text())
        count = len(list(OUT.glob('*/*/complete.json')))
        if count != last_count:
            try:
                refresh_report()
                last_count = count
            except Exception as e:
                save(OUT/'comparison_refresh_error.json',dict(error=repr(e)))
        for seed in [42,43]:
            key = str(seed)
            run = plan['remote_runs'][key]
            kernel = run['kernel']
            if run.get('local_continuation'):
                states[key] = dict(kernel=kernel,monitor_finished=True,
                                   status='remaining_fits_transferred_to_local_queue',
                                   source_status='CANCEL_ACKNOWLEDGED')
                continue
            complete = [a for a in ARMS if (OUT/'originals'/f'{a}_seed{seed}'/'complete.json').exists()]
            if len(complete) == len(ARMS):
                states[key] = dict(kernel=kernel, imported=True, quality_records=len(complete))
                continue
            try:
                response = subprocess.run([KAGGLE,'kernels','status',kernel],capture_output=True,text=True,timeout=60)
                message = (response.stdout+response.stderr)[-2500:]
                states[key] = dict(kernel=kernel,status=message.strip(),returncode=response.returncode,
                                   quality_records=len(complete), imported=False)
                terminal = any('KernelWorkerStatus.'+s in message for s in ['COMPLETE','CANCEL_ACKNOWLEDGED','ERROR','FAILED'])
                if terminal and response.returncode == 0:
                    dest = OUT/'remote_downloads'/f"{kernel.split('/')[-1]}_v{run.get('version',1)}"
                    r = subprocess.run([KAGGLE,'kernels','output',kernel,'-p',str(dest),
                         '--file-pattern',r'.*\.(json|npz|csv|log)$','--page-size','200'],
                         capture_output=True,text=True,timeout=1800)
                    if r.returncode:
                        raise RuntimeError((r.stdout+r.stderr)[-1500:])
                    import_partial(dest,seed)
                    complete = [a for a in ARMS if (OUT/'originals'/f'{a}_seed{seed}'/'complete.json').exists()]
                    states[key].update(imported=len(complete)==len(ARMS),quality_records=len(complete),
                                       remaining_arms=[a for a in ARMS if a not in complete],
                                       needs_continuation=len(complete)<len(ARMS))
            except Exception as e:
                states[key] = dict(kernel=kernel,error=repr(e))
        save(OUT/'remote_state.json',states)
        if all(states.get(str(s),{}).get('imported') or states.get(str(s),{}).get('monitor_finished') for s in [42,43]):
            refresh_report()
            return
        time.sleep(120)
