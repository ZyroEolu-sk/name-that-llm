"""Wait for POS, then execute parsing and training notebooks on the same GPU."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/syntax_labels_v1';OUT.mkdir(parents=True,exist_ok=True)
lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
path=ROOT/'notebooks/convergencia/sintaxis_jerarquica.ipynb'

def state(status,**kwargs):
    value=dict(status=status,pid=os.getpid(),device='GPU',updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kwargs)
    p=OUT/'execution_state.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
    print(json.dumps(value),flush=True)
    report=ROOT/'reports/syntax_labels_execution_20261113.json'
    if not report.exists() or status.startswith('waiting'):
        report.write_text(json.dumps(dict(value,seed=44,new_fits=2,results=[]),indent=2)+'\n')

def execute_phase(phase,python):
    specroot=OUT/'jupyter';spec=specroot/'kernels/ntl-syntax';spec.mkdir(parents=True,exist_ok=True)
    (spec/'kernel.json').write_text(json.dumps(dict(argv=[str(python),'-m','ipykernel_launcher','-f','{connection_file}'],display_name='NTL Syntax',language='python',env=dict(USE_TF='0',USE_FLAX='0',NTL_SYNTAX_PHASE=phase))))
    os.environ['JUPYTER_PATH']=str(specroot)+os.pathsep+os.environ.get('JUPYTER_PATH','')
    os.environ['NTL_SYNTAX_PHASE']=phase
    book=nbformat.read(path,as_version=4);nbformat.validate(book)
    # Preserve the executed feature phase when training runs skip it.
    def persist(**kwargs):
        tmp=path.with_suffix('.execution.ipynb');nbformat.write(book,tmp);tmp.replace(path)
    state('extracting_syntax' if phase=='features' else 'training')
    try:
        NotebookClient(book,timeout=None,kernel_name='ntl-syntax',resources={'metadata':{'path':str(ROOT)}},on_cell_executed=persist).execute()
    finally:persist()

try:
    last=0
    while True:
        pos=ROOT/'outputs/pos_labels_v1'
        current=json.loads((pos/'execution_state.json').read_text())
        if current['status']=='error':raise RuntimeError('POS pipeline failed; resolve it before syntax training')
        if current['status']=='complete' and all((pos/'pos_labels'/f'{arm}_seed44/complete.json').exists() for arm in ['text_pos','pos_only']):break
        if time.monotonic()-last>=300:
            state('waiting_for_pos',pos_state=json.loads((pos/'state.json').read_text()));last=time.monotonic()
        time.sleep(10)
    if not (OUT/'features/manifest.json').exists():
        execute_phase('features',ROOT/'.venv-syntax-parser/bin/python')
    execute_phase('train',ROOT/'.venv-qwen-augmentation/bin/python')
    state('complete')
    html=ROOT/'ideas-name-that-llm.html';content=html.read_text()
    content=content.replace('Autorizado el 13 de noviembre de 2026; pendiente de resultado.','Autorizado el 13 de noviembre de 2026; prueba finalizada, consultar resultados.')
    html.write_text(content)
    r=subprocess.run(['/home/sheng/venvs/ml/bin/python',str(ROOT/'research/20261110/comparison_all/refresh.py')],cwd=ROOT,capture_output=True,text=True,timeout=900)
    (OUT/'comparison_refresh.log').write_text(r.stdout+'\n'+r.stderr)
except Exception as exc:
    state('error',error=repr(exc));traceback.print_exc();sys.exit(1)
