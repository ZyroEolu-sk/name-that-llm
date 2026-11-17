"""Constituency extraction; embedded verbatim in the experiment notebook."""
import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('USE_FLAX','0')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from pathlib import Path
import datetime as dt
import hashlib
import importlib.metadata
import json
import fcntl
import time
import numpy as np
import pandas as pd

ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
SYNTAX_OUT=ROOT/'outputs/syntax_labels_v1'
LEVELS=4
BOUNDARIES=['B','I','E','S']


def feature_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def feature_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def tree_word_paths(tree,inventory):
    """Nearest phrase ancestors first; skip POS preterminals and artificial TOP."""
    paths=[[] for _ in tree.leaves()]
    spans=[]
    def visit(node,start,ancestors):
        if isinstance(node,str):return start+1
        end=start+len(node.leaves())
        preterminal=len(node)==1 and isinstance(node[0],str)
        if not preterminal and node.label() not in ['TOP','ROOT','']:
            assert node.label() in inventory, node.label()
            ancestors=ancestors+[(node.label(),start,end)]
            spans.append(dict(label=node.label(),start=start,end=end))
        if preterminal:
            paths[start]=list(reversed(ancestors))[:LEVELS]
            return end
        current=start
        for child in node:current=visit(child,current,ancestors)
        assert current==end
        return end
    visit(tree,0,[])
    encoded=np.zeros((len(paths),LEVELS),dtype=np.int64)
    for i,path in enumerate(paths):
        for k,(label,a,b) in enumerate(path):
            boundary='S' if b-a==1 else 'B' if i==a else 'E' if i==b-1 else 'I'
            encoded[i,k]=1+4*inventory.index(label)+BOUNDARIES.index(boundary)
    return encoded,spans


def align_paths(offsets,word_spans,paths):
    out=np.zeros((384,LEVELS),dtype=np.int64)
    assignments=np.full(384,-1,dtype=np.int64)
    cursor=0
    for t,(a,b) in enumerate(offsets):
        if b<=a:continue
        while cursor<len(word_spans) and word_spans[cursor][1]<=a:cursor+=1
        candidates=[];j=cursor
        while j<len(word_spans) and word_spans[j][0]<b:
            x,y=word_spans[j];overlap=max(0,min(b,y)-max(a,x))
            if overlap:candidates.append((overlap,-j))
            j+=1
        if candidates:
            j=-max(candidates)[1];out[t]=paths[j];assignments[t]=j
    return out,assignments


def prepare_syntax():
    import torch,nltk,spacy,benepar
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    assert torch.cuda.is_available(), 'User requires GPU for syntactic parsing'
    torch.set_num_threads(2)
    SYNTAX_OUT.mkdir(parents=True,exist_ok=True)
    lock=(SYNTAX_OUT/'features.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=(ROOT/'outputs/ideas_convergence_v1/training.lock').open('a')
    fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    resource=SYNTAX_OUT/'parser_resources'
    nltk.data.path.insert(0,str(resource))
    parser=benepar.Parser('benepar_en3',batch_size=8)
    parser._parser.eval()
    for parameter in parser._parser.parameters():parameter.requires_grad_(False)
    # Inventory comes entirely from the pretrained parser, never evaluation rows.
    labels=set()
    for compound in parser._parser.label_vocab:
        labels.update(compound.split('::') if isinstance(compound,str) else compound)
    inventory=sorted(labels-{'','TOP','ROOT'})
    assert 'NP' in inventory and 'VP' in inventory
    nlp=spacy.blank('en');nlp.add_pipe('sentencizer')
    base=snapshot_download('answerdotai/ModernBERT-base',revision='8949b909ec900327062f0ebf497f51aef5e6f0c8',local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    frame=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False)
    encoded=tokenizer(frame.text.tolist(),truncation=True,max_length=384,return_offsets_mapping=True)
    model_dir=resource/'models/benepar_en3'
    identity=dict(source_sha256=feature_sha(ROOT/'data/train.csv'),feature_source_sha256=FEATURES_SHA256,
        model='benepar_en3',parser_files_sha256={p.name:feature_sha(p) for p in sorted(model_dir.iterdir()) if p.is_file()},
        device=torch.cuda.get_device_name(0),precision='fp32',
        inventory=inventory,levels=LEVELS,boundaries=BOUNDARIES,
        versions={p:importlib.metadata.version(p) for p in ['benepar','spacy','torch','transformers','sentencepiece','protobuf']},
        segmentation='spaCy blank English tokenizer + rule-based sentencizer; whitespace tokens excluded',
        parser_context='Only original prefix visible at ModernBERT max_length=384; incomplete final sentence retained',
        alignment='Maximum character overlap; earliest word on ties',
        shuffle='Stable per-document RNG; reassign complete paths among words within each sentence, all splits; text and POS untouched',
        shuffle_seed=20261113)
    features=SYNTAX_OUT/'features';features.mkdir(exist_ok=True)
    ip=features/'identity.json'
    if ip.exists():assert json.loads(ip.read_text())==identity,'Feature identity changed'
    else:feature_save(ip,identity)
    identity_sha=feature_sha(ip)
    records=features/'rows';records.mkdir(exist_ok=True)
    started=time.monotonic()
    for row,(text,offsets) in enumerate(zip(frame.text,encoded['offset_mapping'])):
        path=records/f'{row:04d}.json'
        if path.exists():
            previous=json.loads(path.read_text())
            assert previous['id']==frame.id.iloc[row] and previous['identity_sha256']==identity_sha
            continue
        visible_end=max(b for a,b in offsets);visible=text[:visible_end]
        doc=nlp(visible)
        sentences=[[t for t in sent if not t.is_space] for sent in doc.sents]
        sentences=[tokens for tokens in sentences if tokens]
        inputs=[benepar.InputSentence(words=[t.text for t in tokens],space_after=[bool(t.whitespace_) for t in tokens]) for tokens in sentences]
        # TreeCRF uses autograd internally to decode argmax spans. Its own
        # no_grad/enable_grad scopes must remain usable; weights stay frozen.
        trees=list(parser.parse_sents(inputs))
        assert len(trees)==len(sentences)
        all_spans=[];all_paths=[];shuffled_paths=[];sentence_records=[]
        seed=int.from_bytes(hashlib.sha256((frame.id.iloc[row]+':20261113').encode()).digest()[:4],'little')
        rng=np.random.RandomState(seed)
        for tokens,tree in zip(sentences,trees):
            assert len(tree.leaves())==len(tokens)
            paths,spans=tree_word_paths(tree,inventory)
            order=rng.permutation(len(tokens));permuted=paths[order]
            assert sorted(map(tuple,paths.tolist()))==sorted(map(tuple,permuted.tolist()))
            all_spans.extend([(t.idx,t.idx+len(t.text)) for t in tokens])
            all_paths.extend(paths.tolist());shuffled_paths.extend(permuted.tolist())
            sentence_records.append(dict(words=[t.text for t in tokens],offsets=[(t.idx,t.idx+len(t.text)) for t in tokens],
                tree=tree.pformat(margin=100000),spans=spans,paths=paths.tolist(),shuffle_indices=order.tolist()))
        paths=np.asarray(all_paths,dtype=np.int64)
        real,assignments=align_paths(offsets,all_spans,paths)
        shuffled,assignments2=align_paths(offsets,all_spans,np.asarray(shuffled_paths,dtype=np.int64))
        assert np.array_equal(assignments,assignments2)
        for t,(a,b) in enumerate(offsets):
            if b>a and assignments[t]<0:assert text[a:b].isspace(),(row,t,text[a:b])
        assert real.any()
        feature_save(path,dict(id=frame.id.iloc[row],identity_sha256=identity_sha,
            visible_characters=visible_end,token_count=len(offsets),sentences=sentence_records,
            real=real.tolist(),shuffled=shuffled.tolist(),assignments=assignments.tolist()))
        if row%25==0 or row==len(frame)-1:
            state=dict(status='extracting',rows=row+1,total=len(frame),elapsed_seconds=time.monotonic()-started,
                updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),pid=os.getpid())
            feature_save(SYNTAX_OUT/'features_state.json',state);print(json.dumps(state),flush=True)
    real=[];shuffled=[];audits=[]
    for row in range(len(frame)):
        record=json.loads((records/f'{row:04d}.json').read_text())
        assert record['id']==frame.id.iloc[row] and record['identity_sha256']==identity_sha
        a=np.asarray(record['real']);b=np.asarray(record['shuffled'])
        real.append(a);shuffled.append(b)
        audits.append(dict(id=record['id'],sentences=len(record['sentences']),
            syntax_tokens=int(a.any(-1).sum()),changed_tokens=int((a!=b).any(-1).sum()),
            maximum_levels=int((a>0).sum(-1).max())))
    np.save(features/'syntax_ids.npy',np.asarray(real,dtype=np.int64),allow_pickle=False)
    np.save(features/'shuffled_ids.npy',np.asarray(shuffled,dtype=np.int64),allow_pickle=False)
    pd.DataFrame(audits).to_csv(features/'alignment.csv',index=False)
    manifest=dict(identity=identity,identity_sha256=identity_sha,rows=len(frame),
        vocabulary_size=1+4*len(inventory),rows_changed=sum(a['changed_tokens']>0 for a in audits),
        files_sha256={name:feature_sha(features/name) for name in ['syntax_ids.npy','shuffled_ids.npy','alignment.csv']},
        row_files_sha256={p.name:feature_sha(p) for p in sorted(records.glob('*.json'))})
    feature_save(features/'manifest.json',manifest)
    feature_save(SYNTAX_OUT/'features_state.json',dict(status='complete',rows=len(frame),total=len(frame),
        elapsed_seconds=time.monotonic()-started,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    print('FEATURES_COMPLETE',json.dumps({k:v for k,v in manifest.items() if k not in ['identity','row_files_sha256']}),flush=True)


def test_syntax_encoding():
    from nltk import Tree
    inventory=['NP','PP','S','VP']
    tree=Tree.fromstring('(TOP (S (NP (DT The) (NN cat)) (VP (VBZ sleeps) (PP (IN on) (NP (DT the) (NN sofa))))))')
    paths,_=tree_word_paths(tree,inventory)
    expected=[('NP','E'),('PP','E'),('VP','E'),('S','E')]
    assert paths[-1].tolist()==[1+4*inventory.index(a)+BOUNDARIES.index(b) for a,b in expected]
    # The same type in another hierarchical position has a distinct table index.
    assert paths[0,0]!=0 and paths[0,1]!=0 and not paths[0,2:].any()
    aligned,assigned=align_paths([(0,0),(0,2),(2,3),(4,7),(0,0)],[(0,3),(4,7)],paths[:2])
    assert np.array_equal(aligned[1],aligned[2]) and not aligned[0].any() and not aligned[4:].any()
    assert assigned[1]==assigned[2]==0 and assigned[3]==1
    print('Tree hierarchy, boundaries, subtoken alignment and padding tests passed.')
