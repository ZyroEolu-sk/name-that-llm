"""Run the two self-contained notebooks while the general local queue is paused."""
import ast
import base64
import fcntl
import json
import os
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'outputs/priority_word_perturbations_v1'
OUT.mkdir(parents=True, exist_ok=True)
lock = (OUT/'execution.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
plan_path = ROOT/'reports/convergence_execution_20261110.json'
initial_plan = json.loads(plan_path.read_text())
assert initial_plan.get('local_paused_by_user') or any(not (ROOT/p).exists() for p in initial_plan.get('priority_comparisons_required',[]))
os.environ['JUPYTER_PATH'] = '/tmp/ntl-common-kernels' + os.pathsep + os.environ.get('JUPYTER_PATH','')

# Reuse only the verified desktop-notification function, not the observer loop.
notice_book = json.loads((ROOT/'notebooks/convergencia/avisos_finalizacion.ipynb').read_text())
notice_source = '\n'.join(''.join(c['source']) for c in notice_book['cells'] if c['cell_type']=='code')
node = next(n for n in ast.parse(notice_source).body if isinstance(n,ast.FunctionDef) and n.name=='toast')
exec(compile(ast.Module(body=[node],type_ignores=[]),'<desktop-notice>','exec'))

def status(value):
    name = os.environ.get('NTL_PRIORITY_STATE','execution_state')
    temp = OUT/(name+'.tmp')
    temp.write_text(json.dumps(dict(value,pid=os.getpid()),indent=2,ensure_ascii=False)+'\n')
    temp.replace(OUT/(name+'.json'))

try:
    jobs = json.loads(os.environ.get('NTL_PRIORITY_JOBS', '[["word_permutation","permutacion_palabras"],["word_omission","omision_palabras"]]'))
    for condition, name in jobs:
        path = ROOT/f'notebooks/convergencia/{name}.ipynb'
        book = nbformat.read(path,as_version=4)
        status(dict(status='executing',condition=condition,notebook=str(path.relative_to(ROOT))))
        def persist(**kwargs):
            temp = path.with_suffix('.execution.ipynb')
            nbformat.write(book,temp)
            temp.replace(path)
        print('START',condition,flush=True)
        try:
            NotebookClient(book,timeout=None,kernel_name='ntl-modernbert-common',
                resources={'metadata':{'path':str(ROOT)}},on_cell_executed=persist).execute()
        finally:
            persist()
        result = json.loads((OUT/condition/'comparison.json').read_text())
        print('FINISHED',json.dumps(result,ensure_ascii=False),flush=True)
        try:
            toast('Name That LLM: prueba prioritaria terminada',
                f"{name}: accuracy {result['variant_accuracy']:.2%}; base {result['control_accuracy']:.2%}; diferencia {result['delta_accuracy_pp']:+.2f} puntos. {result['stop_reason']}.")
        except Exception as exc:
            print('NOTIFICATION_ERROR',repr(exc),flush=True)
    results = [json.loads((OUT/c/'comparison.json').read_text()) for c in ['word_permutation','word_omission','sentence_permutation'] if (OUT/c/'comparison.json').exists()]
    (OUT/'comparisons.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    status(dict(status='complete',results=results,local_queue_resumed=True))
    with (ROOT/'outputs/ideas_convergence_v1/seed_policy.lock').open('a') as plan_lock:
        fcntl.flock(plan_lock,fcntl.LOCK_EX)
        plan = json.loads(plan_path.read_text())
        plan['local_paused_by_user'] = False
        plan['local_pause_reason'] = 'Priority permutation and omission experiments completed; resume preserved checkpoint.'
        temp = plan_path.with_suffix('.priority.tmp')
        temp.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n')
        temp.replace(plan_path)
except Exception as exc:
    status(dict(status='error',error=repr(exc),local_queue_remains_paused=True))
    raise
