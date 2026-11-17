"""Fixed local reference surprisal; no API or competition-author impersonation."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('USE_FLAX','0')
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import datetime as dt
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
OUT=ROOT/'outputs/screening_local_reference_v1'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,value):
    p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def summarize_nll(values,chars):
    v=np.asarray(values,dtype=float);assert len(v)>=4 and np.isfinite(v).all()
    quarters=[a.mean() for a in np.array_split(v,4)]
    return np.array([np.log1p(len(v)),v.mean(),v.std(),*np.quantile(v,[.1,.25,.5,.75,.9]),v.min(),v.max(),*quarters,quarters[-1]-quarters[0],v.sum()/max(chars,1)],dtype=np.float32)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    own=(OUT/'execution.lock').open('a');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'results.json').exists():return
    def state(phase,**kw):
        save(OUT/'state.json',dict(phase=phase,pid=os.getpid(),utc=dt.datetime.now(dt.timezone.utc).isoformat(),**kw));print(phase,kw,flush=True)
    spec=json.loads((ROOT/'outputs/llm_boosting_v1/protocol.json').read_text())
    spec['models']={'qwen3_8b':spec['models']['qwen3_8b']}
    parent=json.loads((ROOT/'outputs/pca_qwen_lora_v1/protocol.json').read_text())
    frame=pd.read_csv(ROOT/'data/train.csv',dtype=str)
    assert sha(ROOT/'data/train.csv')==parent['data_sha256']
    protocol=dict(source_sha256=sha(ROOT/'research/20261115/screening/local_reference.py'),data_sha256=parent['data_sha256'],models=spec['models'],partitions=parent['partitions'],labels=parent['labels'],max_tokens=384,seed=44,
        reference='Unadapted full Qwen3-8B Base NF4; raw text teacher forcing, no chat template',
        features='16 summaries per reference of next-token surprise; no continuations generated; clipped token span only',
        classifier='Logistic C .1/1/10, fit-only scaling; dev BA then log loss; compare QwenPCA128 with/without surprise',
        scope='Tests the no-generation local-reference idea only; not DNA-GPT, not access to any of the 18 true generators; second reference deferred; historical holdout exploratory')
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:save(OUT/'protocol.json',protocol)
    gpu=(ROOT/'outputs/ideas_convergence_v1/training.lock').open('a')
    while True:
        solar=Path('/home/sheng/proyectos/filament-segmentation-2026/runs')
        ready=not (solar/'GPU_LOCK').exists()
        for name in ['mitb2-20261114','augmentation43','gpu_priority46']:
            p=solar/name/'status.json'
            if p.exists():ready &= json.loads(p.read_text()).get('phase')==('comparison_complete' if name=='mitb2-20261114' else 'complete')
        if ready:
            try:fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:pass
        state('waiting_gpu');time.sleep(30)
    try:
        assert torch.cuda.mem_get_info()[0]>=6*1024**3
        torch.set_num_threads(2)
        for name,identity in spec['models'].items():
            directory=ROOT/identity['local_path']
            for file,digest in identity['files_sha256'].items():assert sha(directory/file)==digest
            folder=OUT/name;folder.mkdir(exist_ok=True)
            if len(list(folder.glob('row_*.json')))==len(frame):continue
            state('loading_reference',model=name)
            model=AutoModelForCausalLM.from_pretrained(directory,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
            model.requires_grad_(False)
            assert model.config.num_hidden_layers==identity['num_hidden_layers']
            tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
            for i,row in enumerate(frame.itertuples(index=False)):
                p=folder/f'row_{i:04d}.json'
                if p.exists():
                    old=json.loads(p.read_text());assert old['id']==row.id and old['text_sha256']==hashlib.sha256(row.text.encode()).hexdigest();continue
                ids=tokenizer(row.text,add_special_tokens=False,truncation=True,max_length=384,return_tensors='pt')['input_ids'].to('cuda')
                assert ids.shape[1]>=5
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(input_ids=ids,use_cache=False).logits[0,:-1].float()
                    nll=torch.logsumexp(logits,-1)-logits.gather(1,ids[0,1:,None]).squeeze(1)
                values=nll.cpu().numpy();visible=tokenizer.decode(ids[0],skip_special_tokens=False)
                features=summarize_nll(values,len(visible));assert features.shape==(16,)
                save(p,dict(id=row.id,text_sha256=hashlib.sha256(row.text.encode()).hexdigest(),features=features.tolist(),tokens=int(ids.shape[1]),nll=values.tolist(),reference=name))
                del logits,nll,ids
                if i%50==0:state('extracting',model=name,rows=i+1,total=len(frame))
            del model,tokenizer;gc.collect();torch.cuda.empty_cache()
    finally:gpu.close()
    state('classifying')
    sys.path.insert(0,str(ROOT/'research/20261115/metric_diagnostics'))
    from evaluate import metrics,bootstrap
    features=[]
    for name in spec['models']:
        rows=[json.loads((OUT/name/f'row_{i:04d}.json').read_text()) for i in range(len(frame))]
        assert [r['id'] for r in rows]==frame.id.tolist()
        features.append(np.array([r['features'] for r in rows]))
    surprise=np.concatenate(features,axis=1);assert np.isfinite(surprise).all()
    labels=parent['labels'];y=frame.model.map(dict(zip(labels,range(18)))).to_numpy();ix={v:i for i,v in enumerate(frame.id)}
    splits={k:np.array([ix[v] for v in rows]) for k,rows in parent['partitions'].items()};fit,dev,held=[splits[k] for k in ['fit','dev','holdout']]
    meanspath=ROOT/'outputs/qwen_followup_v1/means.npy';manifest=json.loads(meanspath.with_name('means_manifest.json').read_text())
    assert sha(meanspath)==manifest['sha256']
    means=np.load(meanspath,mmap_mode='r')[:,:8].copy();means=(means-means.mean(-1,keepdims=True))/np.sqrt(means.var(-1,keepdims=True)+1e-5)
    pca=np.load(ROOT/'outputs/pca_qwen_lora_v1/many8_normalized_pca.npz');assert pca['fit_ids'].tolist()==parent['partitions']['fit']
    x=(means.reshape(len(means),-1)-pca['center'])@pca['components'].T;del means
    inputs=dict(qwen_pca=x,surprise=surprise,qwen_pca_surprise=np.concatenate([x,surprise],axis=1));selected={};fitted={}
    count=np.bincount(y[fit],minlength=18);weights=len(fit)/(18*count[y[fit]])
    for name,values in inputs.items():
        scaler=StandardScaler().fit(values[fit]);scaled=scaler.transform(values);candidates=[]
        for c in [.1,1.,10.]:
            model=LogisticRegression(C=c,max_iter=1500,random_state=44).fit(scaled[fit],y[fit],sample_weight=weights)
            score=metrics(y[dev],model.predict_proba(scaled[dev]),labels)[0];candidates.append((score,c,model))
        score,c,model=max(candidates,key=lambda z:(z[0]['balanced_accuracy'],-z[0]['log_loss'],-z[1]))
        joblib.dump(dict(scaler=scaler,model=model),OUT/(name+'.joblib'));fitted[name]=(model,scaled)
        selected[name]=dict(C=c,development=score,model_sha256=sha(OUT/(name+'.joblib')))
    if (OUT/'selections.json').exists():assert json.loads((OUT/'selections.json').read_text())==selected
    else:save(OUT/'selections.json',selected)
    sealed=sha(OUT/'selections.json');predictions={k:m.predict_proba(values[held]) for k,(m,values) in fitted.items()};scores={k:metrics(y[held],p,labels)[0] for k,p in predictions.items()}
    groups=frame.prompt_id.iloc[held].to_numpy();baseboot=bootstrap(y[held],predictions['qwen_pca'],groups,labels);summary=[]
    for name,p in predictions.items():
        boot=bootstrap(y[held],p,groups,labels);ci=100*np.quantile(boot['balanced_accuracy']-baseboot['balanced_accuracy'],[.025,.975])
        summary.append(dict(model=name,**scores[name],correct=int((p.argmax(1)==y[held]).sum()),delta_ba_pp=100*(scores[name]['balanced_accuracy']-scores['qwen_pca']['balanced_accuracy']),ci95_pp=ci.tolist()))
    np.savez_compressed(OUT/'holdout_predictions.npz',ids=frame.id.iloc[held].to_numpy(dtype=str),labels=np.array(labels),targets=y[held],**predictions)
    assert sha(OUT/'selections.json')==sealed
    save(OUT/'results.json',dict(status='complete',summary=summary,selection_sha256=sealed,predictions_sha256=sha(OUT/'holdout_predictions.npz')))
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False);state('complete')



