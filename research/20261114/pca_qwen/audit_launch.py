"""Read-only verification of the live checkpoint and immutable source before handoff."""
import ast,hashlib,json
from pathlib import Path
import numpy as np
import nbformat
import torch
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/pca_qwen_lora_v1'
protocol=json.loads((OUT/'protocol.json').read_text())
book=nbformat.read(ROOT/'notebooks/convergencia/qwen_pca_angulos_fc.ipynb',4);nbformat.validate(book)
for cell in book.cells:
 if cell.cell_type=='code':ast.parse(cell.source)
embedded=''.join(c.source for c in book.cells if c.metadata.get('pca_definition'))
assert embedded==(ROOT/'research/20261114/pca_qwen/core.py').read_text()
assert hashlib.sha256(embedded.encode()).hexdigest()==protocol['code_sha256']
ck=torch.load(OUT/'encoder/resume.pt',map_location='cpu',weights_only=False)
assert ck['protocol_sha256']==hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()
frame=__import__('pandas').read_csv(ROOT/'data/train.csv',dtype=str);lookup={v:i for i,v in enumerate(frame.id)}
for split in ['dev','holdout']:
 assert not ck['observed'][[lookup[v] for v in protocol['partitions'][split]]].any()
assert int(ck['observed'].sum())==ck['step']*protocol['lora_spec']['effective_batch']
assert ck['optimizer']['state'] and ck['torch_rng'] is not None and ck['cuda_rng']
for p in ['notebooks/indice.ipynb','notebooks/comparacion_todos_los_experimentos.ipynb']:
 nbformat.validate(nbformat.read(ROOT/p,4))
result=dict(passed=True,live_checkpoint_step=ck['step'],observed_training_examples=int(ck['observed'].sum()),
 no_development_training=True,no_holdout_training=True,optimizer_rng_present=True,notebook_source_identical=True,
 families=protocol['spec']['total_families'],trials=protocol['spec']['total_trials'],
 scope='Launch/checkpoint audit, not final evaluation')
(OUT/'launch_audit.json').write_text(json.dumps(result,indent=2)+'\n')
report=json.loads((ROOT/'reports/pca_qwen_execution_20261114.json').read_text())
report.update(status='running',launch_audit=result,current_state_at_audit=json.loads((OUT/'state.json').read_text()),
 completion_auditor=json.loads((OUT/'finalizer_launch.json').read_text()))
(ROOT/'reports/pca_qwen_execution_20261114.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,indent=2))
