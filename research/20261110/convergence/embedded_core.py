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



from IPython.display import display, Markdown
import matplotlib.pyplot as plt
