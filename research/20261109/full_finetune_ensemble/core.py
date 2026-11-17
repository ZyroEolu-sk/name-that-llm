"""Fully trainable ModernBERT and linguistic-memory ensemble; no augmentation.

All representation weights, including embeddings and every attention block, are
optimized. The architecture differs from the previous frozen Qwen experiment:
this experiment cannot isolate the causal effect of unfreezing Qwen.
"""
import os
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from transformers import AutoConfig, AutoModel, AutoTokenizer, DataCollatorWithPadding
from transformers import get_linear_schedule_with_warmup

import linguistic_library as ling

CFG = dict(model='answerdotai/ModernBERT-base',
           revision='8949b909ec900327062f0ebf497f51aef5e6f0c8',
           seed=42, outer_seed=20261023, inner_seed=20261109,
           max_length=384, batch_size=8, accumulation=4, max_epochs=5,
           backbone_lr=2e-5, head_lr=1e-4, weight_decay=.01,
           label_smoothing=.05, dropout=.15, memory_loss=.05)
MEMBERS=['plain','linguistic_memory','tfidf']


def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def split_indices(frame):
    fit,valid=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=CFG['outer_seed']).split(frame,groups=frame.prompt_id))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=CFG['inner_seed']).split(frame.iloc[fit],groups=frame.prompt_id.iloc[fit]))
    inner,dev=fit[a],fit[b]
    sets=[set(frame.prompt_id.iloc[x]) for x in [inner,dev,valid]]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    return dict(outer_fit=fit,outer_valid=valid,inner_fit=inner,inner_dev=dev)


def scale_fit(numeric,indices):
    mean=numeric[indices].mean(0);scale=numeric[indices].std(0)
    scale[scale<1e-6]=1
    return mean,scale


class FullClassifier(nn.Module):
    def __init__(self,config,arm,base=None):
        super().__init__();self.arm=arm
        config.reference_compile=False
        self.backbone=(AutoModel.from_pretrained(base,config=config,attn_implementation='sdpa',local_files_only=True)
                       if base else AutoModel.from_config(config,attn_implementation='sdpa'))
        hidden=config.hidden_size
        self.context=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,128),nn.GELU(),nn.Dropout(CFG['dropout']))
        if arm=='linguistic_memory':
            self.style=ling.LinguisticEncoder(129)
            self.slots=nn.Parameter(torch.randn(18,2,128)*.05)
            self.memory_weight=nn.Parameter(torch.tensor(-1.))
        self.classifier=nn.Linear(256 if arm=='linguistic_memory' else 128,18)
        for p in self.parameters():p.requires_grad_(True)
        assert all(p.requires_grad for p in self.parameters())

    def forward(self,input_ids,attention_mask,numeric,seq):
        hidden=self.backbone(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        mask=attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        h=self.context(pooled)
        if self.arm=='plain':return self.classifier(h),None
        z=self.style(numeric,seq)
        memory=ling.memory_scores(z,self.slots)
        logits=self.classifier(torch.cat([h,z],-1))
        logits=logits+torch.sigmoid(self.memory_weight)*(memory-memory.mean(-1,keepdim=True))
        return logits,memory


class Rows(Dataset):
    def __init__(self,tokens,indices):self.tokens=tokens;self.indices=np.asarray(indices)
    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        i=int(self.indices[k]);return dict(input_ids=self.tokens['input_ids'][i],attention_mask=self.tokens['attention_mask'][i],row=i)


def make_loader(tokens,indices,tokenizer,shuffle=False,seed=42):
    collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
    def collate(rows):
        ix=np.array([r.pop('row') for r in rows]);return collator(rows),ix
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(Rows(tokens,indices),batch_size=CFG['batch_size'] if shuffle else 16,
                      shuffle=shuffle,collate_fn=collate,num_workers=0,generator=generator)


def inputs(batch,ix,numeric,seq,mean,scale,device):
    return dict(input_ids=batch['input_ids'].to(device),attention_mask=batch['attention_mask'].to(device),
                numeric=torch.as_tensor((numeric[ix]-mean)/scale,device=device,dtype=torch.float32),
                seq=torch.as_tensor(seq[ix],device=device,dtype=torch.long))


@torch.inference_mode()
def predict(model,tokens,indices,tokenizer,numeric,seq,mean,scale,device):
    model.eval();values=[]
    for batch,ix in make_loader(tokens,indices,tokenizer):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            logits,_=model(**inputs(batch,ix,numeric,seq,mean,scale,device))
        values.append(logits.float().cpu().numpy())
    result=np.concatenate(values);assert np.isfinite(result).all()
    return result


def fit(base,arm,frame,tokens,tokenizer,numeric,seq,fit_ix,dev_ix,out,stage,epochs,select):
    seed_all(CFG['seed']);device=torch.device('cuda:0')
    labels=sorted(frame.model.unique());y=frame.model.map(dict(zip(labels,range(18)))).to_numpy()
    config=AutoConfig.from_pretrained(base,local_files_only=True)
    model=FullClassifier(config,arm,base).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    total=sum(p.numel() for p in model.parameters());trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total==trainable
    mean,scale=scale_fit(numeric,fit_ix)
    groups=[]
    for backbone in [True,False]:
        for decay in [True,False]:
            params=[p for n,p in model.named_parameters() if n.startswith('backbone.')==backbone and (p.ndim>1)==decay]
            if params:groups.append(dict(params=params,lr=CFG['backbone_lr'] if backbone else CFG['head_lr'],weight_decay=CFG['weight_decay'] if decay else 0))
    opt=torch.optim.AdamW(groups)
    steps=math.ceil(math.ceil(len(fit_ix)/CFG['batch_size'])/CFG['accumulation'])*epochs
    scheduler=get_linear_schedule_with_warmup(opt,round(.1*steps),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    history=[];best=-1;best_epoch=epochs;best_logits=None;audits=[]
    class_weights=len(fit_ix)/(18*np.bincount(y[fit_ix],minlength=18))
    class_weights=torch.as_tensor(class_weights,dtype=torch.float32,device=device)
    watch=[(n,p) for n,p in model.named_parameters() if n.startswith('backbone.') and p.ndim>1]
    watch=[watch[0],watch[len(watch)//2],watch[-1]]
    before={n:p.detach().flatten()[:4096].float().cpu().clone() for n,p in watch}
    started=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train();opt.zero_grad(set_to_none=True);loss_sum=0.;seen=0
        loader=make_loader(tokens,fit_ix,tokenizer,True,CFG['seed']+epoch)
        for step,(batch,ix) in enumerate(loader):
            window=step//CFG['accumulation']*CFG['accumulation']
            window_rows=min(CFG['accumulation']*CFG['batch_size'],len(fit_ix)-window*CFG['batch_size'])
            yy=torch.as_tensor(y[ix],device=device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                logits,memory=model(**inputs(batch,ix,numeric,seq,mean,scale,device))
                loss=F.cross_entropy(logits,yy,weight=class_weights,label_smoothing=CFG['label_smoothing'])
                if memory is not None:loss=loss+CFG['memory_loss']*F.cross_entropy(memory,yy,weight=class_weights)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss*len(ix)/window_rows).backward()
            seen+=len(ix);loss_sum+=float(loss.detach())*len(ix)
            if (step+1)%CFG['accumulation']==0 or step+1==len(loader):
                scaler.unscale_(opt)
                norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if not audits:
                    missing=[n for n,p in model.named_parameters() if p.grad is None]
                    if missing:raise AssertionError(f'Trainable parameters without gradients: {missing}')
                    audits=[dict(total_parameters=total,trainable_parameters=trainable,frozen_parameters=0,
                                 parameters_without_gradient=missing,first_gradient_norm=float(norm),
                                 watched_gradient_norms={n:float(p.grad.norm()) for n,p in watch})]
                old=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=old:scheduler.step()
                opt.zero_grad(set_to_none=True)
        row=dict(stage=stage,arm=arm,epoch=epoch,loss=loss_sum/seen,elapsed_seconds=time.monotonic()-started)
        if len(dev_ix):
            logits=predict(model,tokens,dev_ix,tokenizer,numeric,seq,mean,scale,device)
            score=float(balanced_accuracy_score(y[dev_ix],logits.argmax(-1)));row['balanced_accuracy']=score
            if not select or score>best+1e-12:best=score;best_logits=logits.copy();best_epoch=epoch
        history.append(row);print(json.dumps(row),flush=True)
        save_json(out/f'{stage}_history.json',history)
    deltas={n:float((p.detach().flatten()[:4096].float().cpu()-before[n]).abs().max()) for n,p in watch}
    assert all(v>0 for v in deltas.values()),deltas
    audits[0]['watched_parameter_max_changes']=deltas
    save_json(out/f'{stage}_gradient_audit.json',audits[0])
    if stage=='final':
        model.backbone.gradient_checkpointing_disable()
        config.save_pretrained(out/'model_config')
        torch.save({k:v.cpu() for k,v in model.state_dict().items()},out/'weights.pt')
        np.savez(out/'scaler.npz',mean=mean,scale=scale)
    if best_logits is not None:np.save(out/f'{stage}_logits.npy',best_logits)
    del model,opt,scaler,scheduler;gc.collect();torch.cuda.empty_cache()
    return best_epoch,history


def worker(args):
    torch.set_num_threads(2)
    root=Path(args.root);out=root/'members'/args.arm;out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(root/'train.csv',dtype=str);splits={k:np.array(v) for k,v in json.loads((root/'splits.json').read_text()).items()}
    features=np.load(root/'features.npz');numeric,seq=features['numeric'],features['seq']
    tokenizer=AutoTokenizer.from_pretrained(root/'tokenizer',local_files_only=True)
    tokens=tokenizer(frame.text.tolist(),truncation=True,max_length=CFG['max_length'])
    epoch,h1=fit(args.base,args.arm,frame,tokens,tokenizer,numeric,seq,splits['inner_fit'],splits['inner_dev'],out,'selection',CFG['max_epochs'],True)
    save_json(out/'selection.json',dict(epoch=epoch,arm=args.arm))
    _,h2=fit(args.base,args.arm,frame,tokens,tokenizer,numeric,seq,splits['outer_fit'],splits['outer_valid'],out,'confirmation',epoch,False)
    _,h3=fit(args.base,args.arm,frame,tokens,tokenizer,numeric,seq,np.arange(len(frame)),np.array([],dtype=int),out,'final',epoch,False)
    save_json(out/'complete.json',dict(epoch=epoch,arm=args.arm,status='complete',seed=CFG['seed']))


def make_tfidf():
    return Pipeline([('features',FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=80000,dtype=np.float32)),
        ('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=180000,lowercase=False,dtype=np.float32))])),
        ('classifier',LinearSVC(C=.5,class_weight='balanced',random_state=42,max_iter=5000))])


def normalize(scores):
    scores=np.asarray(scores,dtype=np.float64)
    if not np.isfinite(scores).all():raise ValueError('Nonfinite ensemble scores')
    return (scores-scores.mean(-1,keepdims=True))/np.maximum(scores.std(-1,keepdims=True),1e-8)


def weighted_scores(scores,weights):
    weights=np.asarray(weights);assert len(weights)==3 and np.all(weights>=0) and np.isclose(weights.sum(),1)
    return sum(float(w)*normalize(s) for s,w in zip(scores,weights))


def choose_weights(scores,y):
    # Small predetermined simplex grid; at least two participating members.
    rows=[]
    for a in range(5):
        for b in range(5-a):
            c=4-a-b;w=np.array([a,b,c])/4
            if (w>0).sum()<2:continue
            ba=float(balanced_accuracy_score(y,weighted_scores(scores,w).argmax(-1)))
            rows.append(dict(weights=w.tolist(),balanced_accuracy=ba))
    best=max(rows,key=lambda r:(r['balanced_accuracy'],-sum((np.array(r['weights'])-1/3)**2),r['weights'][0]))
    return best['weights'],rows


def paired_interval(y,a,b,groups,iterations=3000):
    # Equal class representation except one missing original: recompute BA.
    rng=np.random.RandomState(20261109);unique=np.unique(groups);rows=[np.flatnonzero(groups==g) for g in unique]
    differences=[]
    for _ in range(iterations):
        ix=np.concatenate([rows[g] for g in rng.randint(len(rows),size=len(rows))])
        differences.append(balanced_accuracy_score(y[ix],b[ix])-balanced_accuracy_score(y[ix],a[ix]))
    return np.quantile(differences,[.025,.975]).tolist()


def infer(bundle,test,out):
    bundle=Path(bundle);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((bundle/'ensemble.json').read_text());labels=meta['labels'];weights=meta['weights']
    assert sha(Path(__file__))==meta['core_sha256']
    assert sha(Path(ling.__file__))==meta['linguistic_library_sha256']
    tokenizer=AutoTokenizer.from_pretrained(bundle/'tokenizer',local_files_only=True)
    tokens=tokenizer(test.text.tolist(),truncation=True,max_length=CFG['max_length'])
    numeric,seq,_=ling.linguistic_features(test.text.tolist(),bundle/'nltk_data')
    scores=[]
    for arm in MEMBERS[:2]:
        folder=bundle/'members'/arm
        config=AutoConfig.from_pretrained(folder/'model_config',local_files_only=True)
        model=FullClassifier(config,arm)
        model.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True),strict=True)
        model.to('cuda:0');sc=np.load(folder/'scaler.npz')
        scores.append(predict(model,tokens,np.arange(len(test)),tokenizer,numeric,seq,sc['mean'],sc['scale'],'cuda:0'))
        del model;gc.collect();torch.cuda.empty_cache()
    svc=joblib.load(bundle/'tfidf.joblib');assert svc.classes_.tolist()==list(range(18))
    scores.append(svc.decision_function(test.text))
    mixed=weighted_scores(scores,weights);pred=np.asarray(labels)[mixed.argmax(-1)]
    pd.DataFrame({'id':test.id,'model':pred}).to_parquet(out/'submission.parquet',index=False)
    np.savez_compressed(out/'test_scores.npz',ids=test.id.to_numpy(dtype=str),labels=np.array(labels),weights=weights,mixed=mixed,**dict(zip(MEMBERS,scores)))
    save_json(out/'inference_report.json',dict(rows=len(test),weights=weights,offline=True,core_sha256=sha(Path(__file__)),trainable_during_training='all backbone and branch weights',ensemble_type='weighted row-standardized scores; not calibrated probabilities'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root');p.add_argument('--base');p.add_argument('--arm',choices=MEMBERS[:2]);args=p.parse_args();worker(args)
