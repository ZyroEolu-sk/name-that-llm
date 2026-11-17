"""Independent read-only recomputation of completed CPU scores and provenance."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/qwen_followup_v1';CPU=OUT/'cpu'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
protocol=json.loads((OUT/'protocol.json').read_text());selection=json.loads((CPU/'selections.json').read_text());results=json.loads((CPU/'results.json').read_text())['trials']
frame=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False);lookup={v:i for i,v in enumerate(frame.id)}
held=np.array([lookup[v] for v in protocol['partitions']['holdout']]);labels=protocol['labels'];y=frame.model.map({v:i for i,v in enumerate(labels)}).to_numpy()
assert len(results)==len(selection['trials'])==27
assert sha(ROOT/'research/20261114/qwen_followup/core.py')==protocol['source_sha256']
assert sha(ROOT/'data/train.csv')==protocol['data_sha256']
for name,trial in selection['trials'].items():
 p=CPU/'trials'/name/'predictions.npz';assert sha(p)==trial['predictions_sha256']
 with np.load(p) as a:
  assert a['ids'].tolist()==frame.id.tolist() and a['labels'].tolist()==labels
  probabilities=a['probabilities'];assert np.isfinite(probabilities).all()
  np.testing.assert_allclose(probabilities.sum(1),1,atol=1e-6)
  accuracy=float((probabilities[held].argmax(1)==y[held]).mean())
  assert abs(accuracy-results[name]['holdout']['accuracy'])<1e-12
for p in list(CPU.glob('*pca.npz'))+[CPU/'contrast_directions.npz']:
 with np.load(p) as a:assert set(a['fit_ids'])==set(protocol['partitions']['fit'])
with np.load(CPU/'trials/control_eight_linear/predictions.npz') as a,np.load(ROOT/'outputs/pca_qwen_lora_v1/trials/many8_linear_normalized_mean/predictions.npz') as b:
 np.testing.assert_allclose(a['probabilities'],b['probabilities'],atol=1e-6,rtol=1e-6)
report=dict(passed=True,trials=27,metrics_recomputed=True,ids_labels_checked=True,fit_transform_ids_checked=True,control_reproduced=True,source_sha256=protocol['source_sha256'],results_sha256=sha(CPU/'results.json'))
(CPU/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
