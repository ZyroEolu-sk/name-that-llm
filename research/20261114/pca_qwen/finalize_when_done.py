"""Wait without polling, then audit and present the completed Qwen campaign."""
import fcntl,hashlib,json,os,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/pca_qwen_lora_v1'
REPORT=ROOT/'reports/pca_qwen_execution_20261114.json'
def sha(path):
 with open(path,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def write(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def finish():
 state=json.loads((OUT/'state.json').read_text());report=json.loads(REPORT.read_text())
 if state.get('phase')!='complete':
  report.update(status='execution_stopped_before_completion',last_state=state)
  write(REPORT,report)
  raise RuntimeError('Campaign released execution lock before completing; inspect state/log/checkpoint.')
 protocol=json.loads((OUT/'protocol.json').read_text());spec=protocol['spec']
 assert sha(ROOT/'research/20261114/pca_qwen/core.py')==protocol['code_sha256']
 encoder=json.loads((OUT/'encoder/complete.json').read_text())
 assert encoder['training_rows']==1727 and encoder['dev_training_exposures']==encoder['holdout_training_exposures']==0
 assert sha(OUT/'encoder/selected.pt')==encoder['checkpoint_sha256']
 frame=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False)
 with np.load(OUT/'encoder/training_exposure.npz',allow_pickle=False) as a:
  assert a['ids'].tolist()==frame.id.tolist()
  lookup={v:i for i,v in enumerate(a['ids'])}
  assert not a['counts'][[lookup[v] for v in protocol['partitions']['dev']]].any()
  assert not a['counts'][[lookup[v] for v in protocol['partitions']['holdout']]].any()
  assert int(a['counts'].sum())==encoder['training_examples_seen']
 selections=json.loads((OUT/'selections.json').read_text())
 trials=[t for group in selections['all_trials'].values() for t in group]
 assert len(selections['chosen'])==spec['total_families']==41
 assert len(trials)==spec['total_trials']==101
 max_error=0.
 for trial in trials:
  path=OUT/'trials'/trial['name']/'predictions.npz'
  assert sha(path)==trial['predictions_sha256']
  with np.load(path,allow_pickle=False) as a:
   assert a['ids'].tolist()==frame.id.tolist() and a['labels'].tolist()==protocol['labels']
   p=a['probabilities'];assert p.shape==(2699,18) and np.isfinite(p).all() and (p>=0).all()
   max_error=max(max_error,float(abs(p.astype(float).sum(1)-1).max()))
 assert max_error<1e-6
 result=json.loads((OUT/'results.json').read_text())
 with np.load(OUT/'heldout_predictions.npz',allow_pickle=False) as a:
  assert a['ids'].tolist()==protocol['partitions']['holdout'] and a['labels'].tolist()==protocol['labels']
  for name,item in result['families'].items():
   predictions=a[name].argmax(1);y=a['targets']
   assert abs(float(np.mean(predictions==y))-item['holdout']['accuracy'])<1e-12
   assert abs(balanced_accuracy_score(y,predictions)-item['holdout']['balanced_accuracy'])<1e-12
   assert item['selected_trial']==selections['chosen'][name]['name']
 manifest=json.loads((OUT/'features/manifest.json').read_text())
 assert len(manifest['files_sha256'])==2699
 for name,digest in manifest['files_sha256'].items():assert sha(OUT/'features'/name)==digest
 audit=dict(passed=True,families=41,trials=101,head_fits=sum(t['kind']=='fc' for t in trials),
  neighbor_configurations=sum(t['kind']=='neighbors' for t in trials),selected_encoder=encoder,
  zero_development_training_exposure=True,zero_holdout_training_exposure=True,
  predictions_aligned=True,holdout_metrics_recomputed=True,all_feature_hashes_verified=True,
  max_probability_sum_error=max_error,code_unchanged=True)
 write(OUT/'final_audit.json',audit)
 layer_data=json.loads((OUT/'layer_comparisons.json').read_text())
 report.update(status='complete',completed_state=state,final_audit=audit,
  results='outputs/pca_qwen_lora_v1/results.json',layer_comparisons=layer_data,
  clean_qwen_head=json.loads((OUT/'clean_qwen_head.json').read_text()),
  automatic_extra_seeds=False)
 write(REPORT,report)
 # Add a sourced snapshot after completion; definition cells and their hashes stay unchanged.
 bookpath=ROOT/'notebooks/convergencia/qwen_pca_angulos_fc.ipynb';book=json.loads(bookpath.read_text())
 text='## Resultados observados de las capas y cabezas lineales\n\n'
 text+='Campaña completa: 41 familias / 101 configuraciones. Reserva histórica, una semilla; selección solo por desarrollo.\n\n'
 text+='| Capas | Lineal sin PCA | Lineal con PCA seleccionado |\n|---|---:|---:|\n'
 for mode,title in [('last','27'),('last4','24–27'),('many8','2,4,6,8,12,16,20,24')]:
  raw=result['families'][mode+'_linear_normalized_mean']['holdout']['accuracy']
  reduced=result['families'][mode+'_linear_normalized_pca']['holdout']['accuracy']
  text+=f'| {title} | {raw:.2%} | {reduced:.2%} |\n'
 text+='\nLa comparación solicitada se muestra completa para poder juzgar si añadir capas funciona. '
 text+='Los demás resultados sin empeoramientos están en summary_nonnegative.csv; toda la auditoría en summary_all.csv. '
 text+='Los intervalos pareados están en layer_comparisons.json. El grupo de ocho termina en24, no27: cambian cantidad y selección. '
 text+='No se añaden semillas automáticamente.\n'
 cell=dict(cell_type='markdown',id='observed-qwen-results',metadata=dict(results_sha256=sha(OUT/'results.json')),source=text.splitlines(True))
 book['cells']=[c for c in book['cells'] if c.get('id')!='observed-qwen-results']+[cell]
 embedded=''.join(''.join(c['source']) for c in book['cells'] if c['metadata'].get('pca_definition'))
 assert hashlib.sha256(embedded.encode()).hexdigest()==protocol['code_sha256']
 tmp=bookpath.with_suffix('.tmp');tmp.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n');tmp.replace(bookpath)
 print(json.dumps(audit,indent=2),flush=True)
if __name__=='__main__':
 with (OUT/'finalizer.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with (OUT/'execution.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_SH)
   try:finish()
   except BaseException as error:
    write(OUT/'finalizer_error.json',dict(error=repr(error),pid=os.getpid()))
    traceback.print_exc();raise
