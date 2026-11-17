"""Kaggle orchestration; implementation.py is embedded by build.py."""
import os
os.environ.update(TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',
 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_DISABLE_TELEMETRY='1')
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time

ROOT=Path('/kaggle/working/style_memory_bundle')
ROOT.mkdir(parents=True,exist_ok=True)
VERSIONS=['transformers==4.57.6','peft==0.18.0','accelerate==1.12.0',
 'bitsandbytes==0.49.2','huggingface-hub==0.36.2','tokenizers==0.22.2','nltk==3.9.2']
subprocess.run([sys.executable,'-m','pip','install','-q',*VERSIONS],check=True)
wheels=ROOT/'wheels';wheels.mkdir(exist_ok=True)
subprocess.run([sys.executable,'-m','pip','download','-q','--no-deps','--dest',str(wheels),*VERSIONS],check=True)
(ROOT/'implementation.py').write_text(IMPLEMENTATION_SOURCE)
spec=importlib.util.spec_from_file_location('style_implementation',ROOT/'implementation.py')
impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(impl)
import numpy as np
import pandas as pd
import torch
import nltk
torch.set_num_threads(2)
assert torch.cuda.is_available(),'Free GPU required; no paid fallback'
assert nltk.download('averaged_perceptron_tagger_eng',download_dir=str(ROOT/'nltk_data'),quiet=True)

inputs=Path('/kaggle/input')
trains=list(inputs.glob('**/train.csv'))
trains=[p for p in trains if 'name-that-llm' in str(p) and 'ntl_augmentation_project' not in str(p)]
assert len(trains)==1,trains
frame=pd.read_csv(trains[0]);assert len(frame)==2699 and frame.id.is_unique
assert set(frame.model)==set(impl.LABELS) and frame.prompt_id.nunique()==150
base=[]
for p in inputs.glob('**/config.json'):
 try:d=json.loads(p.read_text())
 except Exception:continue
 if d.get('model_type')=='qwen3' and d.get('hidden_size')==5120 and d.get('num_hidden_layers')==40:base.append(p.parent)
assert len(base)==1,base
adapters=[p for p in inputs.glob('**/adapter/adapter_config.json') if p.parent.parent.name=='baseline']
assert len(adapters)==1,adapters
old=adapters[0].parent.parent
run=json.loads((old/'run.json').read_text())
assert run['training_rows']==2159 and run['config']['split_seed']==20261023
experiment=json.loads((old.parent/'experiment.json').read_text())
assert experiment['sha256']['data/train.csv']==impl.sha(trains[0]),'Official train changed'
fit_frame=pd.read_csv(old.parent/'fit_original.csv');val_frame=pd.read_csv(old.parent/'validation.csv')
mapping={x:i for i,x in enumerate(frame.id)}
outer_fit=np.array([mapping[x] for x in fit_frame.id]);outer_valid=np.array([mapping[x] for x in val_frame.id])
assert len(outer_fit)==2159 and len(outer_valid)==540
assert set(outer_fit).isdisjoint(outer_valid) and len(set(outer_fit)|set(outer_valid))==2699
assert set(fit_frame.prompt_id).isdisjoint(val_frame.prompt_id)
numeric,seq,names=impl.linguistic_features(frame.text.tolist(),ROOT/'nltk_data')
np.savez_compressed(ROOT/'linguistic_inputs.npz',numeric=numeric,seq=seq,ids=frame.id.to_numpy(dtype=str),names=np.array(names))
frame.to_csv(ROOT/'original_train.csv',index=False)
shutil.copytree(old/'adapter',ROOT/'qwen_adapter',dirs_exist_ok=True)
shutil.copyfile(old/'heads.safetensors',ROOT/'qwen_heads.safetensors')
impl.write_json(ROOT/'provenance.json',dict(source_kernel='shengkaizhu/ntl-qwen14b-augmentation-v005-low-reasoning',
 source_arm='baseline',qwen_training_rows=2159,train_sha256=impl.sha(trains[0]),
 adapter_sha256=impl.sha(ROOT/'qwen_adapter/adapter_model.safetensors'),
 heads_sha256=impl.sha(ROOT/'qwen_heads.safetensors'),implementation_sha256=impl.sha(ROOT/'implementation.py'),
 scope='Originals only. Frozen Qwen-LoRA; joint trainable linguistic encoder, slots and head. No augmentation.',
 external_tool='NLTK averaged_perceptron_tagger_eng, downloaded from the public NLTK data distribution.'))

# Independent inference workers use one free GPU each, with a single fixed model.
worker=ROOT/'extract_worker.py'
worker.write_text('''import os,sys,importlib.util\nfrom pathlib import Path\nimport numpy as np,pandas as pd,torch\nroot=Path(sys.argv[1]); part=int(sys.argv[2]); parts=int(sys.argv[3]); base=sys.argv[4]\nspec=importlib.util.spec_from_file_location('impl',root/'implementation.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)\ntorch.set_num_threads(2)\nf=pd.read_csv(root/'original_train.csv');ix=np.arange(len(f))[part::parts]\nh,p=m.extract_qwen(base,root/'qwen_adapter',root/'qwen_heads.safetensors',f.iloc[ix].text.tolist(),batch_size=4)\nnp.savez_compressed(root/f'context_part{part}.npz',h=h,logits=p,indices=ix)\n''')
parts=min(torch.cuda.device_count(),2);workers=[]
for i in range(parts):
 stream=(ROOT/f'extract_gpu{i}.log').open('w')
 process=subprocess.Popen([sys.executable,'-u',str(worker),str(ROOT),str(i),str(parts),str(base[0])],
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i)),stdout=stream,stderr=subprocess.STDOUT)
 workers.append((process,stream))
while any(p.poll() is None for p,_ in workers):
 for i,(p,_) in enumerate(workers):
  log=(ROOT/f'extract_gpu{i}.log').read_text(errors='replace').splitlines()
  print('EXTRACT',i,p.poll(),' | '.join(log[-2:]),flush=True)
 time.sleep(25)
for i,(p,stream) in enumerate(workers):
 stream.close()
 if p.returncode:
  print((ROOT/f'extract_gpu{i}.log').read_text(errors='replace')[-14000:],flush=True)
  raise RuntimeError('Qwen extraction failed')
h=np.zeros((len(frame),40960),np.float16);baseline=np.zeros((len(frame),18),np.float32)
seen=[]
for i in range(parts):
 z=np.load(ROOT/f'context_part{i}.npz',allow_pickle=False);ix=z['indices'];h[ix]=z['h'];baseline[ix]=z['logits'];seen.extend(ix.tolist())
assert sorted(seen)==list(range(len(frame)))
np.savez_compressed(ROOT/'qwen_context.npz',h=h,logits=baseline,ids=frame.id.to_numpy(dtype=str))
reference=np.load(old/'validation_logits.npz',allow_pickle=False)
assert reference['labels'].tolist()==impl.LABELS
ix=np.array([mapping[x] for x in reference['ids']])
agreement=float(np.mean(baseline[ix].argmax(1)==reference['logits'].argmax(1)))
impl.write_json(ROOT/'qwen_reproduction.json',dict(argmax_agreement=agreement,
 max_abs_logit_difference=float(np.abs(baseline[ix]-reference['logits']).max()),rows=len(ix)))
assert agreement>=.99,('Frozen Qwen reproduction failed',agreement)

result,final=impl.evaluate_and_refit(frame,h,baseline,numeric,seq,outer_fit,outer_valid,ROOT/'heads',torch.device('cuda:0'))
impl.write_json(ROOT/'model_meta.json',dict(labels=impl.LABELS,config=impl.CFG,selected=result['selected'],
 final_models=[str(x.relative_to(ROOT)) for x in final],numeric_names=names,
 base_model='qwen-lm/qwen-3/Transformers/14b-base/1',implementation_sha256=impl.sha(ROOT/'implementation.py'),
 qwen_adapter_sha256=impl.sha(ROOT/'qwen_adapter/adapter_model.safetensors'),
 qwen_heads_sha256=impl.sha(ROOT/'qwen_heads.safetensors'),
 inference='No internet, no labels, no memory updates; average probabilities of three head seeds.',
 scope='Experimental Qwen component plus linguistic branch; not the historical full ensemble.'))
shutil.copyfile(ROOT/'heads/comparison.json','/kaggle/working/comparison.json')
print('TRAINING_COMPLETE',json.dumps(result['arms']),flush=True)
