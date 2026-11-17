"""Replace the dispatcher only between completed notebooks, preserving GPU work."""
import json
import os
import signal
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/ideas_convergence_v1'
plan_path = ROOT / 'reports/convergence_execution_20261110.json'
old_pid = json.loads((OUT / 'queue_state.json').read_text())['pid']
while True:
    q = json.loads((OUT / 'queue_state.json').read_text())
    if q.get('pid') != old_pid:
        raise RuntimeError('Dispatcher changed; recheck before restarting')
    marker = f"FINISHED {q['number']}"
    lines = (OUT / 'queue.log').read_text().splitlines()
    if lines and lines[-1] == marker:
        os.kill(old_pid, signal.SIGSTOP)
        check = json.loads((OUT / 'queue_state.json').read_text())
        if check == q and (OUT / 'queue.log').read_text().splitlines()[-1] == marker:
            os.kill(old_pid, signal.SIGTERM)
            os.kill(old_pid, signal.SIGCONT)
            break
        os.kill(old_pid, signal.SIGCONT)
    time.sleep(.25)

for _ in range(100):
    status = Path(f'/proc/{old_pid}/stat')
    if not status.exists() or status.read_text().split()[2] == 'Z':
        break
    time.sleep(.1)
else:
    raise RuntimeError('Old dispatcher did not exit')

notebooks = [p for p in (ROOT / 'notebooks/convergencia').glob('*.ipynb')
             if 'name_that_llm' in json.loads(p.read_text()).get('metadata', {})]
backup = ROOT / 'outputs/notebook_backups/convergence_before_seed_pruning_20261110.zip'
with zipfile.ZipFile(backup, 'x', zipfile.ZIP_DEFLATED) as z:
    for path in notebooks:
        z.write(path, str(path.relative_to(ROOT)))

for path in notebooks:
    n = json.loads(path.read_text())
    for cell in n['cells']:
        s = ''.join(cell['source'])
        if '_campaign_save_json = save_json' in s:
            s = s.replace('total=48', "total=json.loads((ROOT/'reports/convergence_execution_20261110.json').read_text())['total']")
        if 'notebook_run(JOBS)' in s:
            s = s.replace('notebook_run(JOBS)', '''_active_plan = json.loads((ROOT/'reports/convergence_execution_20261110.json').read_text())
_active_keys = {(j['condition'], j['arm'], j['seed']) for j in _active_plan['jobs']}
JOBS = [j for j in JOBS if (j['condition'], j['arm'], j['seed']) in _active_keys]
if JOBS:
    notebook_run(JOBS)
else:
    print('Sin ajustes pendientes autorizados para esta petición.')''')
        cell['source'] = s.splitlines(True)
    n['cells'].insert(1, dict(cell_type='markdown', id='seed-pruning-policy', metadata={}, source=[
        '## Regla posterior para ahorrar semillas\n',
        'El usuario fijó un umbral de 1 punto porcentual de mejora media de accuracy frente al base de la misma condición y semilla. La cola consulta `politica_repeticiones.ipynb` entre ajustes y retira repeticiones locales sin iniciar si los pares completados por meseta quedan por debajo. Al activarla quedan 45 ajustes; el plan JSON determina el alcance actual. Se conservan resultados, controles necesarios y trabajos iniciados. Las cifras 48 y 34 más abajo describen el plan anterior. Esta selección usa la reserva histórica: es exploratoria y las medias pueden tener distinto número de semillas.\n']))
    n['metadata']['name_that_llm']['seed_repeat_policy'] = 'mean paired accuracy gain >= 1 pp'
    tmp = path.with_suffix('.policy.ipynb')
    tmp.write_text(json.dumps(n, indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)

with (OUT / 'queue.log').open('a') as stream:
    p = subprocess.Popen(['/home/sheng/venvs/ml/bin/python', '-u',
        str(ROOT / 'research/20261110/convergence/execute_queue.py')], cwd=ROOT,
        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
plan = json.loads(plan_path.read_text())
plan['local_queue_pid'] = p.pid
temp = plan_path.with_suffix('.activation.tmp')
temp.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + '\n')
temp.replace(plan_path)
(OUT / 'seed_policy_activation.json').write_text(json.dumps(dict(
    previous_pid=old_pid, new_pid=p.pid, finished_job=q['job'],
    activation='between_notebooks_no_active_training_interrupted', notebooks_updated=len(notebooks)), indent=2))
print('Seed policy activated; dispatcher PID', p.pid, flush=True)
