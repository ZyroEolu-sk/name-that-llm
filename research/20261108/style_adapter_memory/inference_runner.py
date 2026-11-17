"""Offline competition inference for the trained Qwen and linguistic memory."""
import os
os.environ.update(TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',
 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys

inputs=Path('/kaggle/input')
metas=list(inputs.glob('**/style_memory_bundle/model_meta.json'))
assert len(metas)==1,metas
root=metas[0].parent;meta=json.loads(metas[0].read_text())
subprocess.run([sys.executable,'-m','pip','install','-q','--no-index','--find-links',str(root/'wheels'),
 'transformers==4.57.6','peft==0.18.0','accelerate==1.12.0','bitsandbytes==0.49.2',
 'huggingface-hub==0.36.2','tokenizers==0.22.2','nltk==3.9.2'],check=True)
spec=importlib.util.spec_from_file_location('style_implementation',root/'implementation.py')
impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(impl)
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(2)
assert impl.sha(root/'implementation.py')==meta['implementation_sha256']
assert impl.sha(root/'qwen_adapter/adapter_model.safetensors')==meta['qwen_adapter_sha256']
assert impl.sha(root/'qwen_heads.safetensors')==meta['qwen_heads_sha256']
assert meta['labels']==impl.LABELS and meta['config']==impl.CFG
test_paths=[p for p in inputs.glob('**/test.csv') if 'name-that-llm' in str(p) and 'ntl_augmentation_project' not in str(p)]
assert len(test_paths)==1,test_paths
test=pd.read_csv(test_paths[0]);assert test.id.is_unique and test.text.notna().all()
base=[]
for p in inputs.glob('**/config.json'):
 try:d=json.loads(p.read_text())
 except Exception:continue
 if d.get('model_type')=='qwen3' and d.get('hidden_size')==5120 and d.get('num_hidden_layers')==40:base.append(p.parent)
assert len(base)==1,base
numeric,seq,names=impl.linguistic_features(test.text.tolist(),root/'nltk_data')
assert names==meta['numeric_names']
h,baseline=impl.extract_qwen(base[0],root/'qwen_adapter',root/'qwen_heads.safetensors',test.text.tolist(),batch_size=4)
predictions=[];device=torch.device('cuda:0');ix=np.arange(len(test))
for file in meta['final_models']:
 model,ck=impl.load_final(root/file,device)
 predictions.append(impl.predict(model,h,baseline,numeric,seq,ck['mean'],ck['scale'],ix,device))
 del model
prob=np.mean(predictions,0);assert prob.shape==(len(test),18) and np.isfinite(prob).all()
submission=pd.DataFrame({'id':test.id,'model':np.asarray(impl.LABELS)[prob.argmax(1)]})
assert submission.id.tolist()==test.id.tolist() and set(submission.model)<=set(impl.LABELS)
submission.to_parquet('/kaggle/working/submission.parquet',index=False)
np.savez_compressed('/kaggle/working/test_probabilities.npz',probabilities=prob,ids=test.id.to_numpy(dtype=str),labels=np.array(impl.LABELS))
impl.write_json('/kaggle/working/inference_report.json',dict(rows=len(test),selected=meta['selected'],
 implementation_sha256=meta['implementation_sha256'],offline=True,memory_updates=False,
 score_claim='No hidden labels are available; this output is not a measured leaderboard score.'))
print('SUBMISSION_READY',len(submission),meta['selected'],flush=True)
