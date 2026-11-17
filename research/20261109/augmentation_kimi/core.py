# Snapshot of the previously evaluated notebook functions; no execution on import.
# Only training change: explicit Kimi class-loss multiplier.
KIMI_MULTIPLIER = 1.0
EXPERIMENT = 'comparacion_augmentation'
ARMS = ['control','style','memory','triplet','cnn','conv_transformer','subspace']
COMPARISONS = [['control',a] for a in ARMS[1:]] + [['style','memory'],['cnn','conv_transformer']]
COMMON_CORE_SHA256 = '2475985aa7f739aaf2ed1bbe2a8c9c498c39299737303956f8af19a59ed7fdb0'


import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('USE_FLAX','0')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import copy
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import time
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoConfig, AutoModel, AutoTokenizer, DataCollatorWithPadding
from transformers import ModernBertConfig, get_linear_schedule_with_warmup

COMMON = dict(protocol='ideas_modernbert_v1',model='answerdotai/ModernBERT-base',
    revision='8949b909ec900327062f0ebf497f51aef5e6f0c8',seeds=[42,43,44],
    outer_seed=20261023,inner_seed=20261109,max_length=384,epochs=5,
    authors_per_batch=4,accumulation=4,backbone_lr=2e-5,head_lr=1e-4,
    weight_decay=.01,dropout=.15,label_smoothing=.05,triplet_weight=.3,
    triplet_margin=.2,memory_weight=.05,subspace_rank=8,subspace_alpha=.5,
    bootstrap=3000,minimum_gain=.005)
# No se ejecutan entrenamientos al abrir o inspeccionar el notebook.
RUN_EXPERIMENT = False
DATA_DIR_OVERRIDE = None
BASE_DIR_OVERRIDE = None


def sha_file(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False


def locate_data():
    candidates=[] if DATA_DIR_OVERRIDE is None else [Path(DATA_DIR_OVERRIDE)]
    candidates += [Path('/kaggle/input/competitions/name-that-llm'),Path('/kaggle/input/name-that-llm')]
    candidates += [p/'data' for p in [Path.cwd(),*Path.cwd().parents]]
    return next(p for p in candidates if (p/'train.csv').is_file())


def split_rows(frame):
    outer_fit,holdout=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=COMMON['outer_seed']).split(frame,groups=frame.prompt_id))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=COMMON['inner_seed']).split(frame.iloc[outer_fit],groups=frame.prompt_id.iloc[outer_fit]))
    fit,dev=outer_fit[a],outer_fit[b]
    groups=[set(frame.prompt_id.iloc[ix]) for ix in [fit,dev,holdout]]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    return dict(fit=fit,dev=dev,holdout=holdout)


def style_matrix(texts):
    names=sorted(extract_style('').keys());assert len(names)==129
    features=[extract_style(str(t)) for t in texts]
    result=np.array([[f[name] for name in names] for f in features],dtype=np.float32)
    assert np.isfinite(result).all();return result,names


def scaler_fit(values,fit):
    mean=values[fit].mean(0);scale=values[fit].std(0);scale[scale<1e-6]=1
    return mean,scale




MATTR_WINDOW = 50
TOKEN_RE = re.compile("[A-Za-z]+(?:['’][A-Za-z]+)?")
FUNCTION_WORDS = 'a an the and or but if because while although as of to in on at by for from with without into through over under between among this that these those it its they their we our you your he she his her i my is are was were be been being have has had do does did can could may might must shall should will would not no nor than then so yet'.split()
CONNECTORS = ('however', 'therefore', 'moreover', 'nevertheless', 'consequently', 'perhaps', 'probably', 'arguably', 'clearly', 'indeed', 'in fact', 'for example', 'for instance', 'in contrast', 'on the other hand', 'in other words', 'in short', 'ultimately', 'rather than', 'even though', 'as a result', 'for this reason')
PUNCTUATION = {'comma': ',', 'semicolon': ';', 'colon': ':', 'em_dash': '—', 'en_dash': '–', 'hyphen': '-', 'open_parenthesis': '(', 'question': '?', 'exclamation': '!', 'straight_quote': '"', 'curly_double_quote': '“', 'ellipsis_character': '…'}

def mattr(tokens, window=MATTR_WINDOW):
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = Counter(tokens[:window])
    total = len(counts) / window
    for right in range(window, len(tokens)):
        left = tokens[right - window]
        counts[left] -= 1
        if not counts[left]:
            del counts[left]
        counts[tokens[right]] += 1
        total += len(counts) / window
    return total / (len(tokens) - window + 1)

def extract_style(text):
    original = TOKEN_RE.findall(text)
    tokens = [t.casefold().replace('’', "'") for t in original]
    counts = Counter(tokens)
    n = max(len(tokens), 1)
    chars = max(len(text), 1)
    lengths = np.array([len(t) for t in tokens], dtype=float)
    sentences = [TOKEN_RE.findall(s) for s in re.split('[.!?]+(?:\\s+|$)', text)]
    sentence_lengths = np.array([len(s) for s in sentences if s], dtype=float)
    frequencies = np.array(list(counts.values()), dtype=float) / n
    f = {'lexical__mattr50': mattr(tokens), 'lexical__type_token_ratio': len(counts) / n, 'lexical__hapax_token_ratio': sum((v == 1 for v in counts.values())) / n, 'lexical__repeated_token_ratio': sum((v for v in counts.values() if v > 1)) / n, 'lexical__mean_word_length': float(lengths.mean()) if len(lengths) else 0.0, 'lexical__std_word_length': float(lengths.std()) if len(lengths) else 0.0, 'lexical__long_word_ratio': float((lengths >= 8).mean()) if len(lengths) else 0.0, 'lexical__entropy': float(-(frequencies * np.log2(frequencies)).sum()), 'construction__contraction_ratio': sum(("'" in t for t in tokens)) / n, 'construction__negation_ratio': sum((counts[w] for w in ('not', 'no', 'never', 'neither'))) / n, 'construction__uppercase_word_ratio': sum((t.isupper() and len(t) > 1 for t in original)) / n, 'construction__titlecase_word_ratio': sum((t.istitle() for t in original)) / n, 'rhythm__mean_sentence_words': float(sentence_lengths.mean()) if len(sentence_lengths) else 0.0, 'rhythm__std_sentence_words': float(sentence_lengths.std()) if len(sentence_lengths) else 0.0, 'rhythm__sentence_length_cv': float(sentence_lengths.std() / max(sentence_lengths.mean(), 1)) if len(sentence_lengths) else 0.0, 'rhythm__sentences_per_word': len(sentence_lengths) / n, 'format__digit_character_ratio': sum((c.isdigit() for c in text)) / chars, 'format__non_ascii_character_ratio': sum((ord(c) > 127 for c in text)) / chars, 'format__newlines_per_word': text.count('\n') / n, 'format__spaces_per_character': text.count(' ') / chars}
    for word in FUNCTION_WORDS:
        f['function__' + word] = counts[word] / n
    normalized = ' ' + ' '.join(tokens) + ' '
    for connector in CONNECTORS:
        pattern = '\\b' + re.escape(connector) + '\\b'
        f['connector__' + connector.replace(' ', '_')] = len(re.findall(pattern, normalized)) / n
    for name, mark in PUNCTUATION.items():
        f['punctuation__' + name] = text.count(mark) / n
    f['construction__not_only_but_also'] = float('not only' in normalized and 'but also' in normalized)
    return f

class CommonModel(nn.Module):
    def __init__(self,config,arm,base_path=None,basis=None,center=None):
        super().__init__();self.arm=arm;config.reference_compile=False
        self.backbone=(AutoModel.from_pretrained(base_path,config=config,attn_implementation='sdpa',local_files_only=True)
                       if base_path else AutoModel.from_config(config,attn_implementation='sdpa'))
        self.project=nn.Sequential(nn.Linear(config.hidden_size,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(COMMON['dropout']))
        self.classifier=nn.Linear(128,18)
        # Los módulos compartidos se inicializan antes de los módulos añadidos.
        self.register_buffer('basis',torch.zeros(0,config.hidden_size) if basis is None else torch.as_tensor(basis,dtype=torch.float32))
        self.register_buffer('center',torch.zeros(config.hidden_size) if center is None else torch.as_tensor(center,dtype=torch.float32))
        if arm in ['style','memory']:
            self.style=nn.Sequential(nn.Linear(129,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(COMMON['dropout']),nn.Linear(128,128))
            self.style_head=nn.Linear(128,18)
            if arm=='memory':
                self.slots=nn.Parameter(torch.randn(18,2,128)*.05)
                self.slot_weight=nn.Parameter(torch.tensor(-1.))
        if arm in ['cnn','conv_transformer']:
            self.convs=nn.ModuleList([nn.Conv1d(128,32,k) for k in [2,3,4,5]])
            self.summary=nn.Parameter(torch.zeros(1,1,128))
            self.cnn_norm=nn.LayerNorm(128)
            self.cnn_head=nn.Linear(256,18)
            position=torch.arange(COMMON['max_length']+1).float().unsqueeze(1)
            freq=torch.exp(torch.arange(0,128,2).float()*(-math.log(10000)/128))
            pe=torch.zeros(COMMON['max_length']+1,128);pe[:,0::2]=torch.sin(position*freq);pe[:,1::2]=torch.cos(position*freq)
            self.register_buffer('positions',pe.unsqueeze(0))
            if arm=='conv_transformer':
                layer=nn.TransformerEncoderLayer(128,4,256,dropout=COMMON['dropout'],activation='gelu',batch_first=True,norm_first=True)
                self.attention=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
        for p in self.parameters():p.requires_grad_(True)

    def representations(self,input_ids,attention_mask):
        h=self.backbone(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        if self.arm=='subspace':
            h=h-COMMON['subspace_alpha']*((h-self.center)@self.basis.T)@self.basis
        x=self.project(h);mask=attention_mask.bool()
        pooled=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return x,pooled,mask

    def convolutional_scores(self,x,mask):
        if x.shape[1]<5:
            padding=5-x.shape[1];x=F.pad(x,(0,0,0,padding));mask=F.pad(mask,(0,padding))
        valid=mask.unfold(1,5,1).all(-1);width=x.shape[1]-4
        seq=torch.cat([F.gelu(conv(x.transpose(1,2)))[:,:,:width] for conv in self.convs],dim=1).transpose(1,2)
        seq=seq.masked_fill(~valid.unsqueeze(-1),0)
        seq=torch.cat([self.summary.expand(len(seq),-1,-1),seq],1)
        valid=torch.cat([torch.ones(len(seq),1,dtype=torch.bool,device=seq.device),valid],1)
        seq=self.cnn_norm(seq+.1*self.positions[:,:seq.shape[1]])
        if self.arm=='conv_transformer':seq=self.attention(seq,src_key_padding_mask=~valid)
        mean=(seq*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        maximum=seq.masked_fill(~valid.unsqueeze(-1),-torch.inf).amax(1)
        return self.cnn_head(torch.cat([mean,maximum],-1))

    def forward(self,input_ids,attention_mask,numeric):
        x,h,mask=self.representations(input_ids,attention_mask)
        logits=self.classifier(h);memory=None
        if self.arm in ['style','memory']:
            z=self.style(numeric);extra=self.style_head(z)
            if self.arm=='memory':
                similarity=torch.einsum('bd,ckd->bck',F.normalize(z,dim=-1),F.normalize(self.slots,dim=-1))
                memory=torch.logsumexp(similarity/.2,-1)-math.log(2)
                extra=extra+torch.sigmoid(self.slot_weight)*(memory-memory.mean(-1,keepdim=True))
            logits=logits+.25*extra
        if self.arm in ['cnn','conv_transformer']:logits=logits+.25*self.convolutional_scores(x,mask)
        return logits,F.normalize(h,dim=-1),memory


def triplet_loss(z,y,groups):
    same=y[:,None]==y[None,:];same_group=groups[:,None]==groups[None,:]
    positive=same&~same_group;negative=~same&same_group
    good=positive.any(-1)&negative.any(-1)
    if not good.any():return z.sum()*0
    distance=(z[:,None,:]-z[None,:,:]).square().sum(-1)
    hardest_positive=distance.masked_fill(~positive,-torch.inf).max(-1).values
    hardest_negative=distance.masked_fill(~negative,torch.inf).min(-1).values
    return F.relu(hardest_positive[good]-hardest_negative[good]+COMMON['triplet_margin']).mean()


def subspace_from_fit(embeddings,groups,rank):
    # Exclusivamente embeddings de las filas de ajuste, sin validación ni test.
    groups=np.asarray(groups);means=np.stack([embeddings[groups==g].mean(0) for g in sorted(set(groups))])
    center=means.mean(0);_,singular,vh=np.linalg.svd(means-center,full_matrices=False)
    r=min(rank,len(means)-1,int((singular>1e-7).sum()))
    if r<1:raise ValueError('No hay variación suficiente para estimar un subespacio')
    return vh[:r].astype(np.float32),center.astype(np.float32)




class TextRows(Dataset):
    def __init__(self,tokens,indices):self.tokens=tokens;self.indices=np.asarray(indices)
    def __len__(self):return len(self.indices)
    def __getitem__(self,item):
        i=int(self.indices[item]);return dict(input_ids=self.tokens['input_ids'][i],attention_mask=self.tokens['attention_mask'][i],row=i)


def paired_batches(frame,fit,seed,epoch):
    rng=np.random.RandomState(seed+1000*epoch)
    local=frame.iloc[fit].reset_index(drop=True)
    group_rows={g:part.index.to_numpy() for g,part in local.groupby('prompt_id',sort=True)}
    group_names=list(group_rows);rng.shuffle(group_names);batches=[]
    for start in range(0,len(group_names),2):
        names=group_names[start:start+2]
        pool=np.concatenate([group_rows[g] for g in names])
        authors=sorted(set(local.model.iloc[pool]));rng.shuffle(authors)
        for j in range(0,len(authors),COMMON['authors_per_batch']):
            selected=set(authors[j:j+COMMON['authors_per_batch']])
            batch=[int(k) for k in pool if local.model.iloc[k] in selected]
            rng.shuffle(batch);batches.append(batch)
    rng.shuffle(batches)
    assert sorted(k for b in batches for k in b)==list(range(len(fit)))
    return batches


def loader(tokens,indices,tokenizer,batches=None):
    collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
    def collate(rows):
        ix=np.array([r.pop('row') for r in rows]);return collator(rows),ix
    ds=TextRows(tokens,indices)
    if batches is None:return DataLoader(ds,batch_size=8,collate_fn=collate,num_workers=0)
    return DataLoader(ds,batch_sampler=batches,collate_fn=collate,num_workers=0)


def tensors(batch,ix,numeric,mean,scale,device):
    return dict(input_ids=batch['input_ids'].to(device),attention_mask=batch['attention_mask'].to(device),
                numeric=torch.as_tensor((numeric[ix]-mean)/scale,dtype=torch.float32,device=device))


def precision_context(device):
    bf16=str(device).startswith('cuda') and torch.cuda.is_bf16_supported()
    return torch.autocast('cuda' if str(device).startswith('cuda') else 'cpu',dtype=torch.bfloat16,enabled=bf16)


@torch.inference_mode()
def predict(model,tokens,indices,tokenizer,numeric,mean,scale,device):
    model.eval();scores=[]
    for batch,ix in loader(tokens,indices,tokenizer):
        with precision_context(device):logits,_,_=model(**tensors(batch,ix,numeric,mean,scale,device))
        scores.append(logits.float().softmax(-1).cpu().numpy())
    p=np.concatenate(scores);assert np.isfinite(p).all() and np.allclose(p.sum(-1),1,atol=1e-5)
    return p


@torch.inference_mode()
def initial_prompt_basis(base,config,frame,tokens,tokenizer,fit,device):
    backbone=AutoModel.from_pretrained(base,config=config,attn_implementation='sdpa',local_files_only=True).to(device).eval()
    means=[]
    for batch,ix in loader(tokens,fit,tokenizer):
        values={k:batch[k].to(device) for k in ['input_ids','attention_mask']}
        with precision_context(device):h=backbone(**values).last_hidden_state
        mask=values['attention_mask'].unsqueeze(-1)
        means.append(((h.float()*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy())
    del backbone;gc.collect();torch.cuda.empty_cache()
    return subspace_from_fit(np.concatenate(means),frame.prompt_id.iloc[fit].to_numpy(),COMMON['subspace_rank'])




def fit_arm(base,config,frame,tokens,tokenizer,numeric,splits,arm,seed,out,basis=None,center=None):
    seed_all(seed);device=torch.device('cuda:0')
    model=CommonModel(copy.deepcopy(config),arm,base,basis,center).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    total=sum(p.numel() for p in model.parameters());assert all(p.requires_grad for p in model.parameters())
    shared_initial=hashlib.sha256()
    for name,p in model.named_parameters():
        if name.startswith(('backbone.','project.','classifier.')):shared_initial.update(p.detach().cpu().numpy().tobytes())
    fit,dev,holdout=[splits[k] for k in ['fit','dev','holdout']]
    labels=sorted(frame.model.unique());y=frame.model.map(dict(zip(labels,range(18)))).to_numpy()
    groups=pd.factorize(frame.prompt_id,sort=True)[0]
    mean,scale=scaler_fit(numeric,fit)
    optimizer_groups=[]
    for trunk in [True,False]:
        for decay in [True,False]:
            params=[p for name,p in model.named_parameters() if name.startswith('backbone.')==trunk and (p.ndim>1)==decay]
            if params:optimizer_groups.append(dict(params=params,lr=COMMON['backbone_lr'] if trunk else COMMON['head_lr'],weight_decay=COMMON['weight_decay'] if decay else 0))
    optimizer=torch.optim.AdamW(optimizer_groups)
    batches=[paired_batches(frame,fit,seed,epoch) for epoch in range(1,COMMON['epochs']+1)]
    total_steps=sum(math.ceil(len(b)/COMMON['accumulation']) for b in batches)
    scheduler=get_linear_schedule_with_warmup(optimizer,round(.1*total_steps),total_steps)
    class_weights=torch.as_tensor(len(fit)/(18*np.bincount(y[fit],minlength=18)),device=device,dtype=torch.float32)
    # Predeclared Kimi class multiplier; applies to original and augmented training rows.
    class_weights[labels.index('kimi-k3')] *= KIMI_MULTIPLIER
    matrices=[(n,p) for n,p in model.named_parameters() if n.startswith('backbone.') and p.ndim>1]
    watch=[matrices[0],matrices[len(matrices)//2],matrices[-1]]
    before={n:p.detach().flatten()[:4096].float().cpu().clone() for n,p in watch}
    best=-1.;best_loss=float('inf');history=[];gradient_audit=None;started=time.monotonic()
    out.mkdir(parents=True,exist_ok=True);checkpoint=out/'selected.pt'
    # Reiniciar el RNG evita que crear módulos adicionales cambie el primer dropout del control.
    seed_all(seed)
    for epoch,epoch_batches in enumerate(batches,1):
        model.train();optimizer.zero_grad(set_to_none=True);loss_sum=0.;seen=0
        for step,(batch,ix) in enumerate(loader(tokens,fit,tokenizer,epoch_batches)):
            yy=torch.as_tensor(y[ix],device=device);gg=torch.as_tensor(groups[ix],device=device)
            start=step//COMMON['accumulation']*COMMON['accumulation']
            window_rows=sum(len(b) for b in epoch_batches[start:start+COMMON['accumulation']])
            with precision_context(device):
                logits,z,memory=model(**tensors(batch,ix,numeric,mean,scale,device))
                loss=F.cross_entropy(logits,yy,weight=class_weights,label_smoothing=COMMON['label_smoothing'])
                if arm=='triplet':loss=loss+COMMON['triplet_weight']*triplet_loss(z,yy,gg)
                if arm=='memory':loss=loss+COMMON['memory_weight']*F.cross_entropy(memory,yy,weight=class_weights)
            if not torch.isfinite(loss):raise FloatingPointError('Pérdida no finita: no se continúa con resultados inválidos')
            (loss*len(ix)/window_rows).backward();loss_sum+=float(loss.detach())*len(ix);seen+=len(ix)
            if (step+1)%COMMON['accumulation']==0 or step+1==len(epoch_batches):
                norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                if gradient_audit is None:
                    missing=[n for n,p in model.named_parameters() if p.grad is None]
                    assert not missing,missing
                    gradient_audit=dict(trainable_parameters=total,total_parameters=total,frozen_parameters=0,missing_gradients=missing,
                                        initial_shared_sha256=shared_initial.hexdigest(),first_gradient_norm=float(norm),
                                        watched_gradient_norms={n:float(p.grad.norm()) for n,p in watch})
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
        p=predict(model,tokens,dev,tokenizer,numeric,mean,scale,device)
        ba=float(balanced_accuracy_score(y[dev],p.argmax(-1)));ce=float(-np.log(p[np.arange(len(dev)),y[dev]].clip(1e-8)).mean())
        row=dict(arm=arm,seed=seed,epoch=epoch,loss=loss_sum/seen,dev_ba=ba,dev_ce=ce,elapsed_seconds=time.monotonic()-started)
        history.append(row);print(json.dumps(row),flush=True);save_json(out/'history.json',history)
        if ba>best+1e-12 or (abs(ba-best)<=1e-12 and ce<best_loss):
            best,best_loss=ba,ce
            torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,epoch=epoch,
                labels=labels,config=config.to_dict(),protocol=COMMON,mean=mean,scale=scale,basis=model.basis.cpu().numpy(),center=model.center.cpu().numpy()),checkpoint)
    gradient_audit['backbone_parameter_max_changes']={n:float((p.detach().flatten()[:4096].float().cpu()-before[n]).abs().max()) for n,p in watch}
    assert all(v>0 for v in gradient_audit['backbone_parameter_max_changes'].values())
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(ck['state'])
    heldout=predict(model,tokens,holdout,tokenizer,numeric,mean,scale,device)
    np.savez_compressed(out/'heldout.npz',probabilities=heldout,ids=frame.id.iloc[holdout].to_numpy(dtype=str),targets=y[holdout])
    save_json(out/'gradient_audit.json',gradient_audit)
    del model,optimizer,scheduler,ck;gc.collect();torch.cuda.empty_cache()
    return heldout,gradient_audit




def bootstrap_delta(y,control,variant,groups,iterations=3000):
    # Probabilidades [semilla, fila, clase]; el estimando es la media de BA entre semillas.
    a=control.argmax(-1);b=variant.argmax(-1);rows=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    rng=np.random.RandomState(20261109);delta=[]
    for _ in range(iterations):
        ix=np.concatenate([rows[j] for j in rng.randint(len(rows),size=len(rows))])
        delta.append(np.mean([balanced_accuracy_score(y[ix],bb[ix])-balanced_accuracy_score(y[ix],aa[ix]) for aa,bb in zip(a,b)]))
    return np.quantile(delta,[.025,.975]).tolist()


def run_experiment():
    if not torch.cuda.is_available():raise RuntimeError('Activa una GPU para el fine-tuning completo')
    torch.set_num_threads(2);data=locate_data();frame=pd.read_csv(data/'train.csv',dtype=str)
    assert len(frame)==2699 and frame.id.is_unique and frame.model.nunique()==18
    assert frame[['text','model','prompt_id']].notna().all().all()
    labels=sorted(frame.model.unique());y=frame.model.map(dict(zip(labels,range(18)))).to_numpy();splits=split_rows(frame)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root=Path('/kaggle/working') if Path('/kaggle/working').exists() else data.parent
    out=root/'outputs'/COMMON['protocol']/EXPERIMENT/stamp;out.mkdir(parents=True,exist_ok=False)
    base=BASE_DIR_OVERRIDE
    if base is None:
        from huggingface_hub import snapshot_download
        base=snapshot_download(COMMON['model'],revision=COMMON['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    config=AutoConfig.from_pretrained(base,local_files_only=True);config.reference_compile=False
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True);tokenizer.save_pretrained(out/'tokenizer')
    raw=tokenizer(frame.text.tolist(),truncation=False);lengths=np.array([len(ids) for ids in raw['input_ids']]);del raw
    tokens=tokenizer(frame.text.tolist(),truncation=True,max_length=COMMON['max_length'])
    numeric,names=style_matrix(frame.text.tolist())
    protocol=dict(experiment=EXPERIMENT,config=COMMON,arms=ARMS,comparisons=COMPARISONS,train_sha256=sha_file(data/'train.csv'),
        partitions={k:frame.id.iloc[ix].tolist() for k,ix in splits.items()},labels=labels,feature_names=names,
        truncated_rows=int((lengths>COMMON['max_length']).sum()),gpu=torch.cuda.get_device_name(0),
        precision='BF16' if torch.cuda.is_bf16_supported() else 'FP32',
        versions={k:importlib.metadata.version(k) for k in ['torch','transformers','numpy','pandas','scikit-learn']},
        scope='Three training seeds, one shared historical prompt holdout; best checkpoint chosen on separate development prompts. No augmentation; no public score.',
        core_sha256=COMMON_CORE_SHA256)
    save_json(out/'protocol.json',protocol)
    basis=center=None
    if 'subspace' in ARMS:
        basis,center=initial_prompt_basis(base,config,frame,tokens,tokenizer,splits['fit'],'cuda:0')
        np.savez(out/'prompt_basis.npz',basis=basis,center=center,fit_ids=frame.id.iloc[splits['fit']].to_numpy(dtype=str))
    predictions={arm:[] for arm in ARMS};audits={}
    for seed in COMMON['seeds']:
        initial=[]
        for arm in ARMS:
            p,audit=fit_arm(base,config,frame,tokens,tokenizer,numeric,splits,arm,seed,out/f'{arm}_seed{seed}',basis if arm=='subspace' else None,center if arm=='subspace' else None)
            predictions[arm].append(p);audits[f'{arm}_{seed}']=audit;initial.append(audit['initial_shared_sha256'])
        assert len(set(initial))==1,'La inicialización compartida difiere entre brazos'
    holdout=splits['holdout'];yy=y[holdout];groups=frame.prompt_id.iloc[holdout].to_numpy(dtype=str)
    predictions={arm:np.stack(p) for arm,p in predictions.items()}
    scores={arm:dict(per_seed_ba=[float(balanced_accuracy_score(yy,p.argmax(-1))) for p in values],
        mean_seed_ba=float(np.mean([balanced_accuracy_score(yy,p.argmax(-1)) for p in values])),
        probability_ensemble_ba=float(balanced_accuracy_score(yy,values.mean(0).argmax(-1)))) for arm,values in predictions.items()}
    comparisons={}
    for control,variant in COMPARISONS:
        delta=scores[variant]['mean_seed_ba']-scores[control]['mean_seed_ba']
        ci=bootstrap_delta(yy,predictions[control],predictions[variant],groups,COMMON['bootstrap'])
        comparisons[f'{variant}_minus_{control}']=dict(delta=delta,paired_prompt_95_interval=ci,
            decision='confirmar_en_mas_prompts' if delta>=COMMON['minimum_gain'] and ci[0]>0 else 'inconcluso' if ci[0]<=0<=ci[1] else 'sin_criterio_de_promocion')
    result=dict(scores=scores,comparisons=comparisons,scope=protocol['scope'],status='complete',protocol_sha256=sha_file(out/'protocol.json'))
    save_json(out/'comparison.json',result);save_json(out/'gradient_audits.json',audits)
    np.savez_compressed(out/'heldout_all_seeds.npz',ids=frame.id.iloc[holdout].to_numpy(dtype=str),labels=np.array(labels),targets=yy,groups=groups,**predictions)
    print('Resultados reales:',out);display(pd.DataFrame(scores).T);display(pd.DataFrame(comparisons).T)
    return out,result




def predict_saved(checkpoint,texts,tokenizer_directory,device='cuda:0'):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False) # Solo checkpoints propios.
    if ck['protocol']!=COMMON:raise ValueError('El checkpoint pertenece a otro protocolo')
    config=ModernBertConfig.from_dict(ck['config']);model=CommonModel(config,ck['arm'],basis=ck['basis'],center=ck['center'])
    model.load_state_dict(ck['state']);model.to(device).eval()
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_directory,local_files_only=True)
    tokens=tokenizer(list(texts),truncation=True,max_length=COMMON['max_length'])
    numeric,_=style_matrix(texts)
    p=predict(model,tokens,np.arange(len(texts)),tokenizer,numeric,ck['mean'],ck['scale'],device)
    del model;gc.collect()
    if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return p,ck['labels']




def run_technical_checks():
    cfg=ModernBertConfig(vocab_size=100,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,max_position_embeddings=64,local_attention=16,
        global_attn_every_n_layers=2,reference_compile=False,pad_token_id=0)
    shared=[];checked=[]
    for arm in ARMS:
        seed_all(42)
        basis=np.eye(32,dtype=np.float32)[:3] if arm=='subspace' else None
        model=CommonModel(copy.deepcopy(cfg),arm,basis=basis,center=np.zeros(32,dtype=np.float32))
        shared.append({n:p.detach().clone() for n,p in model.named_parameters() if n.startswith(('backbone.','project.','classifier.'))})
        inputs=dict(input_ids=torch.randint(1,99,(4,12)),attention_mask=torch.ones(4,12,dtype=torch.long),numeric=torch.randn(4,129))
        before=model.backbone.embeddings.tok_embeddings.weight.detach().clone()
        scores,z,memory=model(**inputs);y=torch.tensor([0,1,0,1]);groups=torch.tensor([0,0,1,1])
        loss=F.cross_entropy(scores,y)
        if arm=='triplet':loss=loss+.3*triplet_loss(z,y,groups)
        if arm=='memory':loss=loss+.05*F.cross_entropy(memory,y)
        loss.backward()
        assert all(p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001);optimizer.step()
        assert not torch.equal(before,model.backbone.embeddings.tok_embeddings.weight)
        model.eval()
        with torch.no_grad():
            original=model(**inputs)[0]
            padded=dict(inputs,input_ids=F.pad(inputs['input_ids'],(0,8)),attention_mask=F.pad(inputs['attention_mask'],(0,8)))
            extended=model(**padded)[0]
        torch.testing.assert_close(original,extended,atol=2e-5,rtol=2e-5)
        checked.append(arm)
    assert all(all(torch.equal(value,state[key]) for key,value in shared[0].items()) for state in shared[1:])
    matrix,names=style_matrix(['Example text.', '', 'However, this is not only a test but also an example.'])
    assert matrix.shape==(3,129) and np.isfinite(matrix).all()
    print('Comprobaciones técnicas superadas:',checked,'; no constituyen evaluación de clasificación.')
    return checked


# Orquestación autocontenida: siete brazos únicos, tres semillas y una reserva común.
from sklearn.metrics import accuracy_score
from IPython.display import display, Markdown
import matplotlib.pyplot as plt

ALL_ARMS=['control','style','memory','triplet','cnn','conv_transformer','subspace']
ALL_COMPARISONS=[['control',a] for a in ALL_ARMS[1:]]+[['style','memory'],['cnn','conv_transformer']]
DISPLAY_NAMES={'control':'ModernBERT sin añadidos','style':'+ características estilométricas','memory':'+ estilometría y memoria',
               'triplet':'+ pérdida triplet','cnn':'+ CNN','conv_transformer':'+ CNN y atención','subspace':'+ proyección de subespacio'}
RUN_ID='20261109_augmentation_v1'




def completed_scores():
    rows=[];holdout=SPLITS['holdout'];y=TARGETS[holdout]
    for seed in COMMON['seeds']:
        control_file=OUT/f'control_seed{seed}'/'complete.json'
        baseline=json.loads(control_file.read_text()) if control_file.exists() else None
        for arm in ALL_ARMS:
            folder=OUT/f'{arm}_seed{seed}'
            if not (folder/'complete.json').exists():continue
            record=json.loads((folder/'complete.json').read_text())
            rows.append(dict(modelo=DISPLAY_NAMES[arm],brazo=arm,semilla=seed,accuracy=record['accuracy'],
                balanced_accuracy=record['balanced_accuracy'],delta_ba=None if baseline is None else record['balanced_accuracy']-baseline['balanced_accuracy'],
                aciertos=record['correct'],total=len(y),epoca=record['epoch'],minutos=record['elapsed_seconds']/60))
    return pd.DataFrame(rows)


def show_progress():
    scores=completed_scores()
    if scores.empty:
        display(Markdown('**Pendiente:** todavía no hay entrenamientos terminados.'));return
    scores.to_csv(OUT/'scores_per_seed.csv',index=False)
    visible=scores.drop(columns='brazo').rename(columns={'modelo':'Modelo','semilla':'Semilla','accuracy':'Accuracy','balanced_accuracy':'Balanced accuracy','delta_ba':'Cambio BA (pp)','aciertos':'Aciertos','total':'Textos','epoca':'Época elegida','minutos':'Minutos'})
    visible['Cambio BA (pp)']*=100
    display(visible.style.format({'Accuracy':'{:.2%}','Balanced accuracy':'{:.2%}','Cambio BA (pp)':'{:+.2f}','Minutos':'{:.1f}'},na_rep='—').hide(axis='index'))
    print(f"Completados {len(scores)}/{len(ALL_ARMS)*len(COMMON['seeds'])} entrenamientos. Las filas son resultados de una semilla, no medias finales.",flush=True)


def train_member(seed,arm):
    folder=OUT/f'{arm}_seed{seed}';started=time.monotonic()
    if (folder/'complete.json').exists():
        record=json.loads((folder/'complete.json').read_text())
        assert record['protocol_sha256']==sha_file(OUT/'protocol.json')
        assert record['checkpoint_sha256']==sha_file(folder/'selected.pt')
        print('Reutilizando ejecución completa verificada:',arm,seed,flush=True);show_progress();return
    if folder.exists():
        stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        target=OUT/'incomplete_attempts'/f'{folder.name}_{stamp}';target.parent.mkdir(exist_ok=True);folder.rename(target)
        STATE['attempt_history'].append(dict(arm=arm,seed=seed,archived=str(target.relative_to(OUT))))
    STATE.update(status='running',active_arm=arm,active_seed=seed,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat());save_json(OUT/'state.json',STATE)
    p,audit=fit_arm(BASE,CONFIG,FRAME,TOKENS,TOKENIZER,NUMERIC,SPLITS,arm,seed,folder,
                    BASIS if arm=='subspace' else None,CENTER if arm=='subspace' else None)
    if arm!='control':
        baseline=json.loads((OUT/f'control_seed{seed}'/'gradient_audit.json').read_text())
        assert audit['initial_shared_sha256']==baseline['initial_shared_sha256']
    y=TARGETS[SPLITS['holdout']];pred=p.argmax(-1)
    history=json.loads((folder/'history.json').read_text());chosen=max(history,key=lambda x:(x['dev_ba'],-x['dev_ce'],-x['epoch']))
    record=dict(arm=arm,seed=seed,accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
       correct=int((y==pred).sum()),rows=len(y),epoch=chosen['epoch'],elapsed_seconds=time.monotonic()-started,
       protocol_sha256=sha_file(OUT/'protocol.json'),checkpoint_sha256=sha_file(folder/'selected.pt'),
       heldout_sha256=sha_file(folder/'heldout.npz'),scope='One seed with augmentation; evaluated only on exact original reserved prompts')
    save_json(folder/'complete.json',record)
    STATE['completed'].append(dict(arm=arm,seed=seed));STATE.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status='running')
    save_json(OUT/'state.json',STATE)
    show_progress()


def finalize_comparison():
    holdout=SPLITS['holdout'];y=TARGETS[holdout];groups=FRAME.prompt_id.iloc[holdout].to_numpy(dtype=str)
    probabilities={};scores={};comparisons={}
    for arm in ALL_ARMS:
        parts=[];records=[]
        for seed in COMMON['seeds']:
            folder=OUT/f'{arm}_seed{seed}';record=json.loads((folder/'complete.json').read_text())
            assert record['heldout_sha256']==sha_file(folder/'heldout.npz')
            arr=np.load(folder/'heldout.npz',allow_pickle=False)
            assert arr['ids'].tolist()==FRAME.id.iloc[holdout].tolist() and np.array_equal(arr['targets'],y)
            parts.append(arr['probabilities']);records.append(record)
        p=np.stack(parts);probabilities[arm]=p
        scores[arm]=dict(per_seed_ba=[r['balanced_accuracy'] for r in records],per_seed_accuracy=[r['accuracy'] for r in records],
            mean_seed_ba=float(np.mean([r['balanced_accuracy'] for r in records])),mean_seed_accuracy=float(np.mean([r['accuracy'] for r in records])),
            probability_ensemble_ba=float(balanced_accuracy_score(y,p.mean(0).argmax(-1))),
            probability_ensemble_accuracy=float(accuracy_score(y,p.mean(0).argmax(-1))),
            total_training_seconds=sum(r['elapsed_seconds'] for r in records))
    for control,variant in ALL_COMPARISONS:
        delta=scores[variant]['mean_seed_ba']-scores[control]['mean_seed_ba']
        ci=bootstrap_delta(y,probabilities[control],probabilities[variant],groups,COMMON['bootstrap'])
        comparisons[f'{variant}_minus_{control}']=dict(delta=delta,paired_prompt_95_interval=ci,
            per_seed_deltas=(np.array(scores[variant]['per_seed_ba'])-np.array(scores[control]['per_seed_ba'])).tolist(),
            decision='confirmar_en_mas_prompts' if delta>=COMMON['minimum_gain'] and ci[0]>0 else 'inconcluso' if ci[0]<=0<=ci[1] else 'sin_criterio_de_promocion')
    result=dict(status='complete',scores=scores,comparisons=comparisons,protocol_sha256=sha_file(OUT/'protocol.json'),
                scope='Three training seeds on 540 reserved original texts from 30 historical prompts. Selection uses other prompts. Means across seeds are not independent extra texts; not leaderboard scores.')
    save_json(OUT/'comparison.json',result)
    np.savez_compressed(OUT/'heldout_all_seeds.npz',ids=FRAME.id.iloc[holdout].to_numpy(dtype=str),labels=np.array(LABELS),targets=y,groups=groups,**probabilities)
    STATE.update(status='analyzing',active_arm=None,active_seed=None,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat());save_json(OUT/'state.json',STATE)
    return result


def show_final_results(result):
    rows=[]
    for arm in ALL_ARMS:
        s=result['scores'][arm];c=result['comparisons'].get(f'{arm}_minus_control')
        rows.append({'Modelo':DISPLAY_NAMES[arm],'Accuracy media (%)':100*s['mean_seed_accuracy'],
          'BA media (%)':100*s['mean_seed_ba'],'Cambio BA (pp)':0. if c is None else 100*c['delta'],
          'IC95 del cambio (pp)':'—' if c is None else '[{:+.2f}; {:+.2f}]'.format(*[100*x for x in c['paired_prompt_95_interval']]),
          'Minutos totales':s['total_training_seconds']/60})
    table=pd.DataFrame(rows)
    display(Markdown('## Resultado principal: cada idea frente al mismo control\n\nLas medias utilizan las tres semillas. El intervalo remuestrea prompts completos. Un intervalo que cruza cero deja el efecto incierto.'))
    display(table.style.format({'Accuracy media (%)':'{:.2f}','BA media (%)':'{:.2f}','Cambio BA (pp)':'{:+.2f}','Minutos totales':'{:.1f}'}).hide(axis='index'))
    table.to_csv(OUT/'readable_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    names=[DISPLAY_NAMES[a] for a in ALL_ARMS];values=[100*result['scores'][a]['mean_seed_ba'] for a in ALL_ARMS]
    axes[0].barh(names,values,color=['#64748b']+['#2563eb']*6);axes[0].invert_yaxis();axes[0].set_xlim(0,100)
    axes[0].set_xlabel('Balanced accuracy media (%)');axes[0].set_title('Más alto es mejor')
    for i,v in enumerate(values):axes[0].text(v+1,i,f'{v:.2f} %',va='center',fontsize=9)
    for i,arm in enumerate(ALL_ARMS[1:]):
        c=result['comparisons'][f'{arm}_minus_control'];lo,hi=np.array(c['paired_prompt_95_interval'])*100;delta=c['delta']*100
        color='#15803d' if lo>0 else '#b91c1c' if hi<0 else '#64748b'
        axes[1].plot([lo,hi],[i,i],color=color,lw=2);axes[1].scatter(delta,i,color=color)
    axes[1].axvline(0,color='black',linestyle='--');axes[1].set_yticks(range(6),[DISPLAY_NAMES[a] for a in ALL_ARMS[1:]])
    axes[1].invert_yaxis();axes[1].set_xlabel('Cambio frente al control (puntos porcentuales)');axes[1].set_title('Punto: cambio; línea: intervalo del 95 %')
    fig.savefig(OUT/'comparison.png',dpi=160,bbox_inches='tight');fig.savefig(OUT/'comparison.pdf',bbox_inches='tight');plt.show()
    display(Markdown('### ¿Qué parte aporta?\n\nAdemás de comparar con el control, estas dos diferencias separan el añadido de memoria y el de atención.'))
    parts=[]
    for key,title in [('memory_minus_style','Memoria frente a la misma rama estilométrica'),('conv_transformer_minus_cnn','Atención frente a la misma CNN')]:
        c=result['comparisons'][key];parts.append({'Comparación':title,'Cambio BA (pp)':100*c['delta'],'IC95 (pp)':'[{:+.2f}; {:+.2f}]'.format(*[100*x for x in c['paired_prompt_95_interval']])})
    display(pd.DataFrame(parts).style.format({'Cambio BA (pp)':'{:+.2f}'}).hide(axis='index'))
    display(Markdown('**Límite de la conclusión:** estos son resultados locales sobre prompts reservados del train, no resultados de Kaggle. El mismo conjunto ha intervenido en el historial de investigación. Una mejora prometedora debe confirmarse en más particiones.'))


# Augmentation replaces microbatches; optimizer budget and class exposure stay fixed.
ORIGINAL_PAIRED_BATCHES=paired_batches
ORIGINAL_LOADER=loader
AUGMENTATION_FRACTION=.25
SCHEDULE_CACHE={}


def paired_batches(frame,fit,seed,epoch):
    key=(int(seed),int(epoch))
    if key in SCHEDULE_CACHE:return SCHEDULE_CACHE[key]
    original=ORIGINAL_PAIRED_BATCHES(frame,fit,seed,epoch)
    rng=np.random.RandomState(seed+1000*epoch+730000)
    choices=[]
    for i,batch in enumerate(original):
        original_global=np.asarray(fit)[batch]
        authors=sorted(set(frame.model.iloc[original_global]))
        common=set.intersection(*(AUG_PROMPTS_BY_MODEL.get(m,set()) for m in authors))
        if len(common)>=2:choices.append((i,sorted(common)))
    target=round(AUGMENTATION_FRACTION*len(original))
    assert len(choices)>=target,('Insufficient eligible batches',seed,epoch,len(choices),target)
    chosen=rng.permutation(len(choices))[:target]
    result=[list(b) for b in original];records=[]
    areas=['philosophy','physics','mathematics','biology','computing','creative']
    for slot,which in enumerate(chosen):
        batch_index,common=choices[which]
        preferred=[p for p in common if AUG_DOMAIN_BY_PROMPT[p]==areas[slot%6]]
        candidates=preferred if len(preferred)>=2 else common
        p1,p2=rng.choice(candidates,size=2,replace=False)
        source_rows=frame.iloc[np.asarray(fit)[original[batch_index]]]
        original_prompts=sorted(set(source_rows.prompt_id));assert len(original_prompts)==2
        mapping=dict(zip(original_prompts,[p1,p2]));replacement=[]
        for row in source_rows.itertuples():
            global_index=AUG_ROW_BY_KEY[(row.model,mapping[row.prompt_id])]
            replacement.append(FIT_LOCAL_BY_GLOBAL[global_index])
            records.append(dict(seed=seed,epoch=epoch,batch=batch_index,id=frame.id.iloc[global_index],model=row.model,
                prompt_id=frame.prompt_id.iloc[global_index],domain=AUG_DOMAIN_BY_PROMPT[frame.prompt_id.iloc[global_index]],
                subtopic=AUG_SUBTOPIC_BY_PROMPT[frame.prompt_id.iloc[global_index]]))
        result[batch_index]=replacement
    for before,after in zip(original,result):
        assert len(before)==len(after)
        assert frame.model.iloc[np.asarray(fit)[before]].tolist()==frame.model.iloc[FIT_DATASET_INDICES[after]].tolist()
    used=[i for b in result for i in FIT_DATASET_INDICES[b]]
    assert not set(used)&set(SPLITS['dev']) and not set(used)&set(SPLITS['holdout'])
    assert len(result)==len(original) and sum(map(len,result))==len(fit)
    audit_dir=OUT/'sampling';audit_dir.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(audit_dir/f'seed{seed}_epoch{epoch}.csv',index=False)
    save_json(audit_dir/f'seed{seed}_epoch{epoch}.json',dict(seed=seed,epoch=epoch,microbatches=len(result),
       replaced_microbatches=target,original_equivalent_rows=len(fit),synthetic_exposures=len(records),
       synthetic_unique_rows=len({r['id'] for r in records}),optimizer_steps=math.ceil(len(result)/COMMON['accumulation']),
       class_order_and_counts_preserved=True,original_evaluation_rows_used_in_training=0))
    SCHEDULE_CACHE[key]=result
    return result


def loader(tokens,indices,tokenizer,batches=None):
    # fit_arm receives the original fit for class weights and numeric normalization.
    # Only its training loader gains access to accepted augmented indices.
    if batches is not None:return ORIGINAL_LOADER(tokens,FIT_DATASET_INDICES,tokenizer,batches)
    return ORIGINAL_LOADER(tokens,indices,tokenizer,batches)


def initialize_comparison():
    global FRAME,LABELS,TARGETS,SPLITS,OUT,BASE,CONFIG,TOKENIZER,TOKENS,NUMERIC,BASIS,CENTER,STATE,BASE_RUN
    global FIT_DATASET_INDICES,FIT_LOCAL_BY_GLOBAL,AUG_ROW_BY_KEY,AUG_PROMPTS_BY_MODEL,AUG_DOMAIN_BY_PROMPT,AUG_SUBTOPIC_BY_PROMPT
    if not torch.cuda.is_available():raise RuntimeError('GPU required for full fine-tuning')
    torch.set_num_threads(2);data=locate_data()
    root=data.parent
    BASE_RUN=root/'outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1'
    OUT=root/'outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1'
    snapshot=json.loads((OUT/'snapshot_manifest.json').read_text())
    base_protocol=json.loads((BASE_RUN/'protocol.json').read_text())
    assert sha_file(BASE_RUN/'protocol.json')==snapshot['base_protocol_sha256']
    assert sha_file(data/'train.csv')==snapshot['original_train_sha256']
    assert base_protocol['config']==COMMON and base_protocol['common_core_sha256']==COMMON_CORE_SHA256
    assert json.loads((BASE_RUN/'state.json').read_text())['status']=='complete'
    original=pd.read_csv(data/'train.csv',dtype=str)
    assert len(original)==2699 and original.id.is_unique
    assert sha_file(OUT/'accepted_augmentation.csv')==snapshot['accepted_csv_sha256']
    augmented=pd.read_csv(OUT/'accepted_augmentation.csv',dtype=str,keep_default_na=False)
    FRAME=pd.concat([original,augmented[['id','prompt_id','text','model']]],ignore_index=True)
    assert FRAME.id.is_unique
    LABELS=sorted(original.model.unique());TARGETS=FRAME.model.map(dict(zip(LABELS,range(18)))).to_numpy()
    assert not pd.isna(TARGETS).any()
    ids_to_index={x:i for i,x in enumerate(FRAME.id)}
    SPLITS={name:np.array([ids_to_index[x] for x in ids]) for name,ids in base_protocol['partitions'].items()}
    for key in ['dev','holdout']:
        pd.testing.assert_frame_equal(pd.read_csv(OUT/f'{key}_originals.csv',dtype=str),FRAME.iloc[SPLITS[key]].reset_index(drop=True))
    assert set(FRAME.prompt_id.iloc[SPLITS['fit']]).isdisjoint(FRAME.prompt_id.iloc[SPLITS['dev']])
    assert set(FRAME.prompt_id.iloc[SPLITS['fit']]).isdisjoint(FRAME.prompt_id.iloc[SPLITS['holdout']])
    FIT_DATASET_INDICES=np.r_[SPLITS['fit'],np.arange(len(original),len(FRAME))]
    FIT_LOCAL_BY_GLOBAL={int(g):i for i,g in enumerate(FIT_DATASET_INDICES)}
    AUG_ROW_BY_KEY={(row.model,row.prompt_id):len(original)+i for i,row in enumerate(augmented.itertuples())}
    AUG_PROMPTS_BY_MODEL={m:set(p.prompt_id) for m,p in augmented.groupby('model')}
    AUG_DOMAIN_BY_PROMPT=dict(zip(augmented.prompt_id,augmented.domain));AUG_SUBTOPIC_BY_PROMPT=dict(zip(augmented.prompt_id,augmented.subtopic))
    protocol=dict(experiment='comparacion_augmentation',config=COMMON,arms=ALL_ARMS,comparisons=ALL_COMPARISONS,
       train_sha256=sha_file(data/'train.csv'),common_core_sha256=COMMON_CORE_SHA256,
       snapshot_manifest_sha256=sha_file(OUT/'snapshot_manifest.json'),base_protocol_sha256=sha_file(BASE_RUN/'protocol.json'),
       partitions=base_protocol['partitions'],labels=LABELS,augmentation_fraction=AUGMENTATION_FRACTION,
       sampling='Matched-author microbatch replacement; same rows per batch, original class weights, original numeric scaler, original optimizer step budget.',
       ensemble_policy={'global':'weights proportional to development balanced accuracy; uniform control',
          'class_correction':'recall smoothed toward macro recall with 48 pseudoexamples; inverse smoothed recall, clipped to [0.9,1.1]; development only'},
       scope='Same original dev and holdout as baseline; 21 new fits with augmentation, matched to 21 completed no-augmentation fits. Three seeds. Identity and overlap-screen limitations remain.',
       versions={k:importlib.metadata.version(k) for k in ['torch','transformers','numpy','pandas','scikit-learn']})
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:save_json(OUT/'protocol.json',protocol)
    # Validate all 15 schedules before any training.
    SCHEDULE_CACHE.clear()
    for seed in COMMON['seeds']:
        for epoch in range(1,COMMON['epochs']+1):paired_batches(FRAME,SPLITS['fit'],seed,epoch)
    schedules=pd.concat([pd.read_csv(p) for p in sorted((OUT/'sampling').glob('*.csv'))],ignore_index=True)
    schedules.groupby(['model','domain']).size().rename('training_exposures_per_arm_across_three_seeds').reset_index().to_csv(OUT/'effective_coverage.csv',index=False)
    BASE=BASE_DIR_OVERRIDE
    if BASE is None:
        from huggingface_hub import snapshot_download
        BASE=snapshot_download(COMMON['model'],revision=COMMON['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    CONFIG=AutoConfig.from_pretrained(BASE,local_files_only=True);CONFIG.reference_compile=False
    TOKENIZER=AutoTokenizer.from_pretrained(BASE,local_files_only=True);TOKENIZER.save_pretrained(OUT/'tokenizer')
    TOKENS=TOKENIZER(FRAME.text.tolist(),truncation=True,max_length=COMMON['max_length'])
    NUMERIC,names=style_matrix(FRAME.text.tolist())
    cache=np.load(BASE_RUN/'prompt_basis.npz',allow_pickle=False)
    assert cache['fit_ids'].tolist()==FRAME.id.iloc[SPLITS['fit']].tolist()
    BASIS,CENTER=cache['basis'],cache['center']
    STATE=json.loads((OUT/'state.json').read_text()) if (OUT/'state.json').exists() else dict(status='prepared',completed=[],attempt_history=[])
    save_json(OUT/'state.json',STATE)
    display(Markdown('**Augmentation solo en ajuste.** Desarrollo: 432 originales. Validación: 540 originales. Mismos pasos y etiquetas por microbatch que el control anterior.'))
    display(pd.DataFrame({'Clase':snapshot['rows_by_model'].keys(),'Pool aumentado aceptado':snapshot['rows_by_model'].values()}))
    print('Schedules checked:',len(SCHEDULE_CACHE),'Augmented pool:',len(augmented),'Missing classes:',snapshot['models_without_augmentation'],flush=True)
