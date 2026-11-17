"""Trainable linguistic branch and class-slot memory beside a frozen Qwen-LoRA.

Own implementation. No synthetic text and no inference-time labels or writes.
The Qwen checkpoint was fitted on 2,159 originals; only its 540 held-out rows
are outer evaluation. Inner head development is NOT held out from that Qwen.
"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
import argparse
import copy
import gc
import hashlib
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

LABELS = ['gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra',
 'gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash',
 'claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','claude-fable-5',
 'qwen3.8-max','glm-5.3','glm-5.3-flash','kimi-k3']
CFG = dict(max_words=384, max_tokens=447, layers=[2,4,6,9,13,17,22,27], keep=27,
 hidden=5120, context=64, style=128, slots=2, dropout=.15, epochs=18,
 lr=.0004, weight_decay=.03, contrast=.1, memory_loss=.1, temperature=.2,
 seeds=[42,43,44], split_seed=20261023, inner_seed=20261108, bootstrap=5000)
ARMS = ['control','linguistic','memory']
POS = ['<PAD>','<UNK>','#','$',"''",'(',')',',','--','.',':','CC','CD','DT','EX',
 'FW','IN','JJ','JJR','JJS','LS','MD','NN','NNP','NNPS','NNS','PDT','POS','PRP',
 'PRP$','RB','RBR','RBS','RP','SYM','TO','UH','VB','VBD','VBG','VBN','VBP','VBZ',
 'WDT','WP','WP$','WRB','``','-LRB-','-RRB-']
POS_INDEX = {x:i for i,x in enumerate(POS)}


def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def load_style_definitions():
    # STYLE_CODE is embedded by the builder from the audited 129-variable cell.
    ns={'re':re,'np':np,'Counter':Counter,'MATTR_WINDOW':50}
    exec(STYLE_CODE,ns)
    assert len(ns['extract_style'](''))==129
    return ns


def linguistic_features(texts, nltk_root):
    import nltk
    from nltk.tag import PerceptronTagger
    from nltk.tokenize import TreebankWordTokenizer
    nltk.data.path.insert(0,str(nltk_root))
    tagger=PerceptronTagger(lang='eng'); tokenizer=TreebankWordTokenizer()
    style=load_style_definitions(); extract=style['extract_style']
    names=sorted(extract('').keys())
    words={w:i+1 for i,w in enumerate(style['FUNCTION_WORDS'])}
    # Aligned word positions; shape is a fixed token category, never an author.
    seq=np.zeros((len(texts),CFG['max_words'],3),dtype=np.int64)
    numeric=np.zeros((len(texts),len(names)),dtype=np.float32)
    for i,text in enumerate(texts):
        text=str(text); v=extract(text);numeric[i]=[v[k] for k in names]
        tokens=tokenizer.tokenize(text)[:CFG['max_words']]
        tagged=tagger.tag(tokens)
        for j,(word,pos) in enumerate(tagged):
            if word.isalpha(): shape=1 if word.islower() else 2 if word.istitle() else 3 if word.isupper() else 4
            elif word.isdigit():shape=5
            elif re.fullmatch(r'[^\w\s]+',word):
                shape={',':6,';':7,':':8,'.':9,'?':10,'!':11,'—':12,'-':13,
                       '(':14,')':15,'``':16,"''":17}.get(word,18)
            else:shape=19
            seq[i,j]=[POS_INDEX.get(pos,1),shape,words.get(word.casefold(),0)]
    assert np.isfinite(numeric).all()
    return numeric,seq,names


def linguistic_batches(numeric,seq,indices,mean,scale,device):
    return (torch.as_tensor((numeric[indices]-mean)/scale,device=device),
            torch.as_tensor(seq[indices],dtype=torch.long,device=device))


class LinguisticEncoder(nn.Module):
    def __init__(self,p=129):
        super().__init__()
        self.pos=nn.Embedding(len(POS),16,padding_idx=0)
        self.shape=nn.Embedding(20,8,padding_idx=0)
        self.function=nn.Embedding(75,8,padding_idx=0)
        self.widths=[1,2,3,5]
        self.conv=nn.ModuleList([nn.Conv1d(32,32,k) for k in self.widths])
        self.numeric=nn.Sequential(nn.Linear(p,64),nn.LayerNorm(64),nn.GELU())
        self.project=nn.Sequential(nn.Linear(320,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(CFG['dropout']))

    def forward(self,numeric,seq):
        mask=seq[:,:,0]!=0
        x=torch.cat([self.pos(seq[:,:,0]),self.shape(seq[:,:,1]),self.function(seq[:,:,2])],-1)
        x=(x*mask.unsqueeze(-1)).transpose(1,2)
        pooled=[]
        for k,conv in zip(self.widths,self.conv):
            a=F.gelu(conv(x))
            valid=mask.unfold(1,k,1).all(-1).unsqueeze(1)
            mean=(a*valid).sum(-1)/valid.sum(-1).clamp(min=1)
            maximum=a.masked_fill(~valid,-torch.inf).max(-1).values
            maximum=torch.where(valid.any(-1),maximum,torch.zeros_like(maximum))
            pooled.extend([mean,maximum])
        return self.project(torch.cat([self.numeric(numeric),*pooled],-1))


def memory_scores(style,slots):
    # Fixed equal K; log-mean-exp avoids a class advantage from slot count.
    similarities=torch.einsum('bd,ckd->bck',F.normalize(style,dim=-1),F.normalize(slots,dim=-1))
    return torch.logsumexp(similarities/CFG['temperature'],dim=-1)-math.log(slots.shape[1])


class StyleMemoryClassifier(nn.Module):
    def __init__(self,arm,p=129,context_dim=40960):
        super().__init__();assert arm in ARMS;self.arm=arm
        # Every arm instantiates the same modules to preserve initialization.
        self.context=nn.Sequential(nn.LayerNorm(context_dim,elementwise_affine=False),
            nn.Linear(context_dim,64,bias=False),nn.GELU(),nn.Dropout(CFG['dropout']))
        self.context_head=nn.Linear(64,18)
        self.style=LinguisticEncoder(p);self.style_head=nn.Linear(128,18)
        self.slots=nn.Parameter(torch.randn(18,CFG['slots'],128)*.05)
        self.gate=nn.Linear(64+128+2,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-1.)
        self.log_temp=nn.Parameter(torch.tensor(0.))
        self.memory_weight=nn.Parameter(torch.tensor(-1.))

    def forward(self,context,base,numeric,seq):
        h=self.context(context);z=self.style(numeric,seq)
        result=base/self.log_temp.exp().clamp(.5,5.)+.25*self.context_head(h)
        m=memory_scores(z,self.slots)
        p=base.softmax(-1);top=p.topk(2,dim=-1).values
        cues=torch.stack([-(p*p.clamp_min(1e-8).log()).sum(-1)/math.log(18),top[:,0]-top[:,1]],-1)
        gate=.5*torch.sigmoid(self.gate(torch.cat([h,z,cues],-1)))
        if self.arm!='control':
            extra=self.style_head(z)
            if self.arm=='memory':extra=extra+torch.sigmoid(self.memory_weight)*(m-m.mean(-1,keepdim=True))
            result=result+gate*extra
        return result,z,m,gate


def contrastive_loss(z,y,prompts):
    z=F.normalize(z,dim=-1);scores=z@z.T/CFG['temperature']
    same=y[:,None]==y[None,:];group=prompts[:,None]==prompts[None,:]
    positive=same&~group
    negative=~same&group
    allowed=positive|negative
    good=positive.any(-1)&negative.any(-1)
    if not good.any():return z.sum()*0
    scores=scores[good];positive=positive[good];allowed=allowed[good]
    logp=scores-torch.logsumexp(scores.masked_fill(~allowed,-torch.inf),dim=-1,keepdim=True)
    return -((logp*positive).sum(-1)/positive.sum(-1)).mean()


def grouped_batches(frame,seed):
    rng=np.random.RandomState(seed)
    groups=[np.asarray(i) for i in frame.groupby('prompt_id',sort=True).indices.values()]
    order=rng.permutation(len(groups))
    chunks=[order[i:i+3] for i in range(0,len(order),3)]
    if len(chunks)>1 and len(chunks[-1])==1:
        last=chunks.pop();chunks[-1]=np.r_[chunks[-1],last]
    return [np.concatenate([groups[g] for g in chunk]) for chunk in chunks]


@torch.inference_mode()
def predict(model,h,base,numeric,seq,mean,scale,indices,device,batch_size=96):
    model.eval();out=[]
    for start in range(0,len(indices),batch_size):
        ix=indices[start:start+batch_size]
        a,b=linguistic_batches(numeric,seq,ix,mean,scale,device)
        logits,_,_,_=model(torch.as_tensor(h[ix],dtype=torch.float32,device=device),
            torch.as_tensor(base[ix],device=device),a,b)
        out.append(logits.softmax(-1).cpu().numpy())
    return np.concatenate(out)


def fit_head(frame,h,base,numeric,seq,fit_idx,dev_idx,arm,seed,device,epochs=None):
    seed_all(seed);model=StyleMemoryClassifier(arm,numeric.shape[1],h.shape[1]).to(device)
    mean=numeric[fit_idx].mean(0);scale=numeric[fit_idx].std(0);scale[scale<1e-6]=1
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    y=frame.model.map({l:i for i,l in enumerate(LABELS)}).to_numpy()
    prompt=pd.factorize(frame.prompt_id,sort=True)[0]
    fit_frame=frame.iloc[fit_idx].reset_index(drop=True)
    weights=len(fit_idx)/(18*np.bincount(y[fit_idx],minlength=18));weights=torch.as_tensor(weights,dtype=torch.float32,device=device)
    limit=epochs or CFG['epochs'];best=-1.;chosen=None;trace=[];started=time.monotonic()
    for epoch in range(limit):
        model.train();losses=[]
        for local in grouped_batches(fit_frame,seed+1000*epoch):
            ix=fit_idx[local];a,b=linguistic_batches(numeric,seq,ix,mean,scale,device)
            yy=torch.as_tensor(y[ix],device=device);gg=torch.as_tensor(prompt[ix],device=device)
            logits,z,m,gate=model(torch.as_tensor(h[ix],dtype=torch.float32,device=device),torch.as_tensor(base[ix],device=device),a,b)
            loss=F.cross_entropy(logits,yy,weight=weights)
            if arm!='control':loss=loss+CFG['contrast']*contrastive_loss(z,yy,gg)
            if arm=='memory':loss=loss+CFG['memory_loss']*F.cross_entropy(m,yy,weight=weights)
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite linguistic training loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()))
        if len(dev_idx):
            p=predict(model,h,base,numeric,seq,mean,scale,dev_idx,device)
            score=balanced_accuracy_score(y[dev_idx],p.argmax(1))
        else:score=0.
        trace.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),dev_ba=float(score)))
        if score>best or not len(dev_idx):
            best=score;chosen=dict(state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},epoch=epoch+1,dev_ba=float(score))
        if epoch==0 or (epoch+1)%3==0 or epoch+1==limit:
            print(json.dumps(dict(arm=arm,seed=seed,**trace[-1],seconds=round(time.monotonic()-started))),flush=True)
    model.load_state_dict(chosen['state']);chosen.update(arm=arm,seed=seed,mean=mean,scale=scale,trace=trace,
      fit_ids=frame.iloc[fit_idx].id.tolist(),dev_ids=frame.iloc[dev_idx].id.tolist())
    return model,chosen


def paired_interval(frame,indices,before,after):
    # Correctness averaged across seeds; samples grouped by prompt, classes reweighted.
    target=frame.iloc[indices].model.map({l:i for i,l in enumerate(LABELS)}).to_numpy()
    groups=pd.factorize(frame.iloc[indices].prompt_id,sort=True)[0]
    diff=np.mean([p.argmax(1)==target for p in after],axis=0)-np.mean([p.argmax(1)==target for p in before],axis=0)
    counts=np.zeros((groups.max()+1,18));sums=np.zeros_like(counts)
    np.add.at(counts,(groups,target),1);np.add.at(sums,(groups,target),diff)
    rng=np.random.RandomState(20261108);boot=[]
    for _ in range(CFG['bootstrap']):
        ix=rng.randint(0,len(counts),len(counts));n=counts[ix].sum(0)
        boot.append(np.mean(sums[ix].sum(0)[n>0]/n[n>0]))
    return np.quantile(boot,[.025,.975]).tolist()


def evaluate_and_refit(frame,h,base,numeric,seq,outer_fit,outer_valid,out,device):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=CFG['inner_seed']).split(frame.iloc[outer_fit],groups=frame.iloc[outer_fit].prompt_id))
    inner_fit,inner_dev=outer_fit[a],outer_fit[b]
    assert set(frame.iloc[outer_fit].prompt_id).isdisjoint(frame.iloc[outer_valid].prompt_id)
    assert set(frame.iloc[inner_fit].prompt_id).isdisjoint(frame.iloc[inner_dev].prompt_id)
    ys=frame.iloc[outer_valid].model.map({l:i for i,l in enumerate(LABELS)}).to_numpy()
    probs={};selection={};scores={};checkpoints={}
    for arm in ARMS:
        probs[arm]=[];selection[arm]=[];scores[arm]=[];checkpoints[arm]=[]
        for seed in CFG['seeds']:
            model,ck=fit_head(frame,h,base,numeric,seq,inner_fit,inner_dev,arm,seed,device)
            selection[arm].append(ck['dev_ba']);epochs=ck['epoch']
            del model
            model,refit=fit_head(frame,h,base,numeric,seq,outer_fit,np.array([],dtype=int),arm,seed,device,epochs=epochs)
            p=predict(model,h,base,numeric,seq,refit['mean'],refit['scale'],outer_valid,device)
            scores[arm].append(float(balanced_accuracy_score(ys,p.argmax(1))));probs[arm].append(p)
            refit['selected_on_inner']=dict(epochs=epochs,dev_ba=ck['dev_ba'])
            torch.save(refit,out/f'{arm}_seed{seed}_heldout.pt');checkpoints[arm].append(refit)
            del model;gc.collect()
    # Select between the two new architectures on inner development only.
    selected=max(['linguistic','memory'],key=lambda k:(float(np.mean(selection[k])),k=='linguistic'))
    frozen=float(balanced_accuracy_score(ys,base[outer_valid].argmax(1)))
    result=dict(config=CFG,selection=selection,selected=selected,frozen_qwen_ba=frozen,
      scope='One historical 540-row prompt holdout, three head seeds; frozen Qwen trained only on outer fit. Inner head dev was previously seen by Qwen. Not full-ensemble validation.',
      selection_rule='Highest mean inner-head-development BA among linguistic and memory; tie favors linguistic; outer labels do not choose architecture.',
      outer_fit_ids=frame.iloc[outer_fit].id.tolist(),outer_valid_ids=frame.iloc[outer_valid].id.tolist(),
      inner_fit_ids=frame.iloc[inner_fit].id.tolist(),inner_dev_ids=frame.iloc[inner_dev].id.tolist(),
      arms={k:dict(per_seed_ba=scores[k],mean_seed_ba=float(np.mean(scores[k])),
         ensemble_ba=float(balanced_accuracy_score(ys,np.mean(probs[k],0).argmax(1)))) for k in ARMS})
    for k in ['linguistic','memory']:
        result['arms'][k].update(delta_vs_control=float(np.mean(scores[k])-np.mean(scores['control'])),
          paired_prompt_bootstrap_95=paired_interval(frame,outer_valid,probs['control'],probs[k]))
    np.savez_compressed(out/'heldout_probabilities.npz',**{k:np.asarray(v) for k,v in probs.items()},
       ids=frame.iloc[outer_valid].id.to_numpy(dtype=str),labels=np.array(LABELS),targets=ys)
    write_json(out/'comparison.json',result)
    print('COMPARISON',json.dumps(result['arms']), 'SELECTED',selected,flush=True)
    all_rows=np.arange(len(frame));final=[]
    for seed,previous in zip(CFG['seeds'],checkpoints[selected]):
        epochs=previous['selected_on_inner']['epochs']
        model,ck=fit_head(frame,h,base,numeric,seq,all_rows,np.array([],dtype=int),selected,seed,device,epochs=epochs)
        ck.update(config=CFG,labels=LABELS,context_dim=h.shape[1],numeric_dim=numeric.shape[1],scope='Final all-original head fit; Qwen adapter remains frozen on its original 2159-row fit.')
        torch.save(ck,out/f'final_seed{seed}.pt');final.append(out/f'final_seed{seed}.pt');del model
    return result,final


def extract_qwen(base_path,adapter_path,heads_path,texts,batch_size=4):
    from transformers import AutoConfig,AutoModel,AutoTokenizer,BitsAndBytesConfig
    from peft import PeftModel
    from safetensors.torch import load_file
    config=AutoConfig.from_pretrained(base_path,local_files_only=True)
    assert config.model_type=='qwen3' and config.hidden_size==5120
    config.num_hidden_layers=27;config.use_cache=False
    if getattr(config,'layer_types',None):config.layer_types=config.layer_types[:27]
    dtype=torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 else torch.float16
    kw=dict(config=config,local_files_only=True,dtype=dtype,device_map={'':0},attn_implementation='sdpa',output_loading_info=True)
    if not getattr(config,'quantization_config',None):
        kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    base,loading=AutoModel.from_pretrained(base_path,**kw)
    assert not loading['missing_keys'] and not loading['mismatched_keys'] and not loading['error_msgs'],loading
    for key in loading['unexpected_keys']:
        match=re.search(r'(?:^|[.])layers[.](\d+)[.]',key)
        assert key.endswith('lm_head.weight') or (match and int(match[1])>=27),key
    base.norm=nn.Identity()
    # Lookup on CPU keeps the 8GB laptop viable and is identical to our old run.
    class CPUEmbedding(nn.Embedding):
        def forward(self,ids):
            return F.embedding(ids.cpu(),self.weight,self.padding_idx).to('cuda:0')
    emb=base.embed_tokens
    base.embed_tokens=CPUEmbedding(emb.num_embeddings,emb.embedding_dim,padding_idx=emb.padding_idx,
       _weight=emb.weight.detach().cpu(),_freeze=True)
    del emb;torch.cuda.empty_cache()
    model=PeftModel.from_pretrained(base,str(adapter_path),is_trainable=False).eval()
    heads=load_file(str(heads_path))
    norms=nn.ModuleList([nn.LayerNorm(5120) for _ in CFG['layers']]).to('cuda:0').float().eval()
    norms.load_state_dict({k[6:]:v for k,v in heads.items() if k.startswith('norms.')})
    weight=heads['plain.weight'].float().numpy();bias=heads['plain.bias'].float().numpy()
    tok=AutoTokenizer.from_pretrained(base_path,local_files_only=True);tok.padding_side='right'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    ids=[i+[151643] for i in tok(list(texts),truncation=True,max_length=CFG['max_tokens'],add_special_tokens=False)['input_ids']]
    order=np.argsort([len(x) for x in ids],kind='stable');features=np.zeros((len(ids),40960),np.float16)
    with torch.inference_mode():
        for start in range(0,len(order),batch_size):
            ix=order[start:start+batch_size]
            batch=tok.pad({'input_ids':[ids[i] for i in ix]},return_tensors='pt').to('cuda:0')
            states=model(**batch,output_hidden_states=True,use_cache=False).hidden_states
            mask=batch['attention_mask'].unsqueeze(-1).float();mask[:,0]=0
            z=torch.cat([norm((states[k].float()*mask).sum(1)/mask.sum(1).clamp(min=1)) for k,norm in zip(CFG['layers'],norms)],-1)
            if not torch.isfinite(z).all():raise FloatingPointError('Non-finite Qwen representation')
            features[ix]=z.cpu().numpy().astype(np.float16)
            if start%(batch_size*25)==0:print('QWEN',min(start+batch_size,len(ids)),len(ids),flush=True)
    logits=features.astype(np.float32)@weight.T+bias
    assert np.isfinite(features).all() and np.isfinite(logits).all()
    del model,base,norms;gc.collect();torch.cuda.empty_cache()
    return features,logits


def load_final(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['labels']==LABELS and ck['config']==CFG
    model=StyleMemoryClassifier(ck['arm'],ck['numeric_dim'],ck['context_dim']).to(device)
    model.load_state_dict(ck['state']);model.eval()
    return model,ck

STYLE_CODE = 'TOKEN_RE = re.compile("[A-Za-z]+(?:[\'’][A-Za-z]+)?")\nFUNCTION_WORDS = \'a an the and or but if because while although as of to in on at by for from with without into through over under between among this that these those it its they their we our you your he she his her i my is are was were be been being have has had do does did can could may might must shall should will would not no nor than then so yet\'.split()\nCONNECTORS = (\'however\', \'therefore\', \'moreover\', \'nevertheless\', \'consequently\', \'perhaps\', \'probably\', \'arguably\', \'clearly\', \'indeed\', \'in fact\', \'for example\', \'for instance\', \'in contrast\', \'on the other hand\', \'in other words\', \'in short\', \'ultimately\', \'rather than\', \'even though\', \'as a result\', \'for this reason\')\nPUNCTUATION = {\'comma\': \',\', \'semicolon\': \';\', \'colon\': \':\', \'em_dash\': \'—\', \'en_dash\': \'–\', \'hyphen\': \'-\', \'open_parenthesis\': \'(\', \'question\': \'?\', \'exclamation\': \'!\', \'straight_quote\': \'"\', \'curly_double_quote\': \'“\', \'ellipsis_character\': \'…\'}\n\ndef mattr(tokens, window=MATTR_WINDOW):\n    if not tokens:\n        return 0.0\n    if len(tokens) <= window:\n        return len(set(tokens)) / len(tokens)\n    counts = Counter(tokens[:window])\n    total = len(counts) / window\n    for right in range(window, len(tokens)):\n        left = tokens[right - window]\n        counts[left] -= 1\n        if not counts[left]:\n            del counts[left]\n        counts[tokens[right]] += 1\n        total += len(counts) / window\n    return total / (len(tokens) - window + 1)\n\ndef extract_style(text):\n    original = TOKEN_RE.findall(text)\n    tokens = [t.casefold().replace(\'’\', "\'") for t in original]\n    counts = Counter(tokens)\n    n = max(len(tokens), 1)\n    chars = max(len(text), 1)\n    lengths = np.array([len(t) for t in tokens], dtype=float)\n    sentences = [TOKEN_RE.findall(s) for s in re.split(\'[.!?]+(?:\\\\s+|$)\', text)]\n    sentence_lengths = np.array([len(s) for s in sentences if s], dtype=float)\n    frequencies = np.array(list(counts.values()), dtype=float) / n\n    f = {\'lexical__mattr50\': mattr(tokens), \'lexical__type_token_ratio\': len(counts) / n, \'lexical__hapax_token_ratio\': sum((v == 1 for v in counts.values())) / n, \'lexical__repeated_token_ratio\': sum((v for v in counts.values() if v > 1)) / n, \'lexical__mean_word_length\': float(lengths.mean()) if len(lengths) else 0.0, \'lexical__std_word_length\': float(lengths.std()) if len(lengths) else 0.0, \'lexical__long_word_ratio\': float((lengths >= 8).mean()) if len(lengths) else 0.0, \'lexical__entropy\': float(-(frequencies * np.log2(frequencies)).sum()), \'construction__contraction_ratio\': sum(("\'" in t for t in tokens)) / n, \'construction__negation_ratio\': sum((counts[w] for w in (\'not\', \'no\', \'never\', \'neither\'))) / n, \'construction__uppercase_word_ratio\': sum((t.isupper() and len(t) > 1 for t in original)) / n, \'construction__titlecase_word_ratio\': sum((t.istitle() for t in original)) / n, \'rhythm__mean_sentence_words\': float(sentence_lengths.mean()) if len(sentence_lengths) else 0.0, \'rhythm__std_sentence_words\': float(sentence_lengths.std()) if len(sentence_lengths) else 0.0, \'rhythm__sentence_length_cv\': float(sentence_lengths.std() / max(sentence_lengths.mean(), 1)) if len(sentence_lengths) else 0.0, \'rhythm__sentences_per_word\': len(sentence_lengths) / n, \'format__digit_character_ratio\': sum((c.isdigit() for c in text)) / chars, \'format__non_ascii_character_ratio\': sum((ord(c) > 127 for c in text)) / chars, \'format__newlines_per_word\': text.count(\'\\n\') / n, \'format__spaces_per_character\': text.count(\' \') / chars}\n    for word in FUNCTION_WORDS:\n        f[\'function__\' + word] = counts[word] / n\n    normalized = \' \' + \' \'.join(tokens) + \' \'\n    for connector in CONNECTORS:\n        pattern = \'\\\\b\' + re.escape(connector) + \'\\\\b\'\n        f[\'connector__\' + connector.replace(\' \', \'_\')] = len(re.findall(pattern, normalized)) / n\n    for name, mark in PUNCTUATION.items():\n        f[\'punctuation__\' + name] = text.count(mark) / n\n    f[\'construction__not_only_but_also\'] = float(\'not only\' in normalized and \'but also\' in normalized)\n    return f'
