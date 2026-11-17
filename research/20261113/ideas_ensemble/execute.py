"""Execute notebook cells; the notebook contains all training definitions."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import traceback

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/ideas_qwen_complement_v1'
OUT.mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument('--preflight-only',action='store_true')
args=parser.parse_args()
os.chdir(ROOT)
with (OUT/'execution.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def state(status,**kw):
        target=OUT/'execution_state.json';temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(status=status,pid=os.getpid(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw),indent=2)+'\n');temp.replace(target)
    state('preflight' if args.preflight_only else 'running')
    ns={}
    try:
        book=json.loads((ROOT/'notebooks/convergencia/seis_ideas_ensemble_qwen.ipynb').read_text())
        for cell in book['cells']:
            if cell['cell_type']!='code':continue
            if args.preflight_only and cell['id'] in ['train','results']:continue
            print('CELL',cell['id'],flush=True)
            exec(compile(''.join(cell['source']),'seis_ideas_ensemble_qwen.ipynb:'+cell['id'],'exec'),ns)
        state('preflight_passed' if args.preflight_only else 'complete')
    except BaseException as error:
        state('interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=repr(error))
        traceback.print_exc()
        raise
    finally:
        for resource in ns.get('LOCKS',[]):resource.close()
