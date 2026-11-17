"""Observe the queued GPU campaign and publish audited results; never train or restart."""
import fcntl,hashlib,json,os,time,traceback
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/qwen_followup_gpu_v1';CPU=ROOT/'outputs/qwen_followup_v1/cpu';REPORT=ROOT/'reports/qwen_followup_execution_20261114.json'
def save(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with (OUT/'finalizer.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while True:
  state=json.loads((OUT/'gpu_state.json').read_text()) if (OUT/'gpu_state.json').exists() else {}
  report=dict(status=state.get('phase','waiting'),updated_utc=datetime.now(timezone.utc).isoformat(),
    cpu_status='complete',cpu_trials=27,cpu_results=str(CPU/'results.json'),gpu_state=state,
    gpu_outputs=str(OUT),notebooks=['notebooks/convergencia/qwen_capas_contrastes_interpretacion.ipynb','notebooks/convergencia/qwen_lora_interpretacion.ipynb'])
  save(REPORT,report)
  if state.get('phase')=='failed':break
  if (OUT/'gpu_final_audit.json').exists():
   try:
    import numpy as np
    import pandas as pd
    audit=json.loads((OUT/'gpu_final_audit.json').read_text());assert audit['passed']
    assert json.loads((OUT/'interpretation/final_audit.json').read_text())['passed']
    protocol=json.loads((OUT/'protocol.json').read_text());assert sha(ROOT/'research/20261114/qwen_followup_gpu/core.py')==protocol['source_sha256']
    frame=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False).set_index('id')
    targets=frame.loc[protocol['partitions']['holdout'],'model'].map({v:i for i,v in enumerate(protocol['labels'])}).to_numpy()
    results=json.loads((OUT/'lora_results.json').read_text())['arms'];rows=[]
    for arm,r in results.items():
     a=json.loads((OUT/arm/'final_audit.json').read_text());assert a['passed']
     p=OUT/arm/'holdout_predictions.npz';assert sha(p)==a['predictions_sha256']
     with np.load(p) as x:
      assert x['ids'].tolist()==protocol['partitions']['holdout'] and x['labels'].tolist()==protocol['labels']
      accuracy=float((x['probabilities'].argmax(1)==targets).mean())
      assert abs(accuracy-r['holdout']['accuracy'])<1e-12
     rows.append(dict(arm=arm,accuracy=accuracy,delta_pp=r['comparison']['delta_accuracy_pp'],stop_reason=r['encoder']['stop_reason']))
    table=pd.DataFrame(rows);table.to_csv(OUT/'summary_all.csv',index=False);table[table.delta_pp>=-1e-10].to_csv(OUT/'summary_nonnegative.csv',index=False)
    report.update(status='complete',audit_passed=True,lora_results=results,interpretation=str(OUT/'interpretation/attributions.html'))
    save(REPORT,report)
    save(OUT/'independent_audit.json',dict(passed=True,arms=list(results),metrics_recomputed=True,source_sha256=protocol['source_sha256']))
    bookpath=ROOT/'notebooks/convergencia/qwen_lora_interpretacion.ipynb';book=json.loads(bookpath.read_text())
    if not any(c.get('id')=='observed-results' for c in book['cells']):
     text='## Resultados observados\n\nControl LoRA limpio: 35,19 % en reserva.\n\n| Variante | Accuracy | Diferencia |\n|---|---:|---:|\n'
     for r in rows:
      if r['delta_pp']>=-1e-10:text+=f"| {r['arm']} | {100*r['accuracy']:.2f} % | {r['delta_pp']:+.2f} pp |\n"
     text+='\nLos negativos se conservan en summary_all.csv; una semilla, reserva histórica.\n'
     text+='\n[Mapas por token y capa](../../outputs/qwen_followup_gpu_v1/interpretation/attributions.html).\n'
     book['cells'].append(dict(cell_type='markdown',id='observed-results',metadata={},source=text.splitlines(True)))
     save(bookpath,book)
   except BaseException:
    save(OUT/'finalizer_error.json',dict(error=traceback.format_exc()));raise
   break
  # Detect a launcher that disappeared without recording an exception.
  launch=json.loads((OUT/'gpu_launch.json').read_text())
  if not Path(f'/proc/{launch["pid"]}').exists():
   report.update(status='launcher_stopped_without_completion');save(REPORT,report);break
  time.sleep(30)
