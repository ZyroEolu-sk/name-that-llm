"""Execute the standalone POS notebook, persist outputs, and prevent duplicates."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/pos_labels_v1'
OUT.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
path=ROOT/'notebooks/convergencia/texto_y_etiquetas_pos.ipynb'
book=nbformat.read(path,as_version=4);nbformat.validate(book)
specroot=OUT/'jupyter';spec=specroot/'kernels/ntl-pos-labels';spec.mkdir(parents=True,exist_ok=True)
(spec/'kernel.json').write_text(json.dumps(dict(argv=[str(ROOT/'.venv-qwen-augmentation/bin/python'),'-m','ipykernel_launcher','-f','{connection_file}'],display_name='NTL POS',language='python',env=dict(USE_TF='0',USE_FLAX='0'))))
os.environ['JUPYTER_PATH']=str(specroot)+os.pathsep+os.environ.get('JUPYTER_PATH','')
os.environ['NTL_POS_RUN']='0' if args.preflight_only else '1'

def state(status,**extra):
    record=dict(status=status,pid=os.getpid(),preflight_only=args.preflight_only,
        updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra)
    target=OUT/('preflight_execution.json' if args.preflight_only else 'execution_state.json')
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(target)
    print(json.dumps(record),flush=True)

def persist(**kwargs):
    tmp=path.with_suffix('.execution.ipynb');nbformat.write(book,tmp);tmp.replace(path)

state('preflight' if args.preflight_only else 'executing')
if not args.preflight_only:
    report=ROOT/'reports/pos_labels_execution_20261113.json'
    if not report.exists():
        report.write_text(json.dumps(dict(status='executing',seed=44,new_fits=2,
            control='outputs/ideas_convergence_v1/originals/control_seed44',
            notebook=str(path.relative_to(ROOT)),results=[],no_additional_seeds_started=True),indent=2)+'\n')
    html=ROOT/'ideas-name-that-llm.html'
    content=html.read_text().replace('prueba preparada, resultado pendiente.','prueba en ejecución local, resultado pendiente.')
    html.write_text(content)
try:
    NotebookClient(book,timeout=None,kernel_name='ntl-pos-labels',
        resources={'metadata':{'path':str(ROOT)}},on_cell_executed=persist).execute()
    state('preflight_passed' if args.preflight_only else 'complete')
    if not args.preflight_only:
        results=json.loads((OUT/'comparisons.json').read_text())
        baseline=json.loads((ROOT/'outputs/ideas_convergence_v1/originals/control_seed44/complete.json').read_text())
        import pandas as pd
        visible=[dict(arm='control',seed=44,variant_accuracy=baseline['accuracy'],variant_balanced_accuracy=baseline['balanced_accuracy'],delta_accuracy_pp=0.,stop_reason=baseline['stop_reason'])]+[r for r in results if r['delta_accuracy_pp']>=0]
        pd.DataFrame(visible).to_csv(OUT/'sin_empeoramientos.csv',index=False)
        html=ROOT/'ideas-name-that-llm.html'
        content=html.read_text().replace('prueba en ejecución local, resultado pendiente.','prueba finalizada; resultados disponibles en el notebook y el informe.')
        content=content.replace('receta. Resultado pendiente.</td>','receta. Prueba finalizada; consultar resultados.</td>')
        html.write_text(content)
        refresh=subprocess.run(['/home/sheng/venvs/ml/bin/python',str(ROOT/'research/20261110/comparison_all/refresh.py')],cwd=ROOT,capture_output=True,text=True,timeout=900)
        (OUT/'comparison_refresh.log').write_text(refresh.stdout+'\n'+refresh.stderr)
        if refresh.returncode:
            print('Comparison refresh failed; training results are complete. See comparison_refresh.log.',flush=True)
except Exception as exc:
    state('error',error=repr(exc));traceback.print_exc();sys.exit(1)
finally:
    persist()
