"""Paired three-seed ensembles: more augmentation, then Kimi loss weight x2."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score
from transformers import AutoConfig, AutoTokenizer
from huggingface_hub import snapshot_download

import core as c
from prepare import ROOT, OUT, OLD, BASE, prepare, sha, save

CONDITIONS = {'more_data': 1., 'more_data_kimi2': 2.}


def initialize():
    manifest = prepare()
    base_protocol = json.loads((BASE / 'protocol.json').read_text())
    assert base_protocol['config'] == c.COMMON
    original = pd.read_csv(ROOT / 'data/train.csv', dtype=str)
    augmented = pd.read_csv(OUT / 'accepted_augmentation.csv', dtype=str, keep_default_na=False)
    c.FRAME = pd.concat([original, augmented[['id','prompt_id','text','model']]], ignore_index=True)
    c.LABELS = sorted(original.model.unique())
    c.TARGETS = c.FRAME.model.map(dict(zip(c.LABELS, range(18)))).to_numpy()
    index = {x:i for i,x in enumerate(c.FRAME.id)}
    c.SPLITS = {k:np.array([index[x] for x in v]) for k,v in base_protocol['partitions'].items()}
    c.FIT_DATASET_INDICES = np.r_[c.SPLITS['fit'], np.arange(len(original),len(c.FRAME))]
    c.FIT_LOCAL_BY_GLOBAL = {int(g):i for i,g in enumerate(c.FIT_DATASET_INDICES)}
    c.AUG_ROW_BY_KEY = {(r.model,r.prompt_id):len(original)+i for i,r in enumerate(augmented.itertuples())}
    c.AUG_PROMPTS_BY_MODEL = {m:set(d.prompt_id) for m,d in augmented.groupby('model')}
    c.AUG_DOMAIN_BY_PROMPT = dict(zip(augmented.prompt_id,augmented.domain))
    c.AUG_SUBTOPIC_BY_PROMPT = dict(zip(augmented.prompt_id,augmented.subtopic))
    c.AUGMENTATION_FRACTION = .5
    c.OUT = OUT
    c.SCHEDULE_CACHE.clear()
    for seed in c.COMMON['seeds']:
        for epoch in range(1,c.COMMON['epochs']+1):
            c.paired_batches(c.FRAME,c.SPLITS['fit'],seed,epoch)
    schedules = pd.concat([pd.read_csv(p) for p in sorted((OUT/'sampling').glob('*.csv'))])
    schedules.groupby(['model','domain']).agg(exposures=('id','size'), unique_texts=('id','nunique')).to_csv(OUT/'effective_coverage.csv')
    old_exposures = pd.concat([pd.read_csv(p) for p in (OLD/'sampling').glob('*.csv')])
    protocol = dict(config=c.COMMON, arms=c.ALL_ARMS, conditions=CONDITIONS,
        augmentation_fraction=.5, historical_augmentation_fraction=.25,
        training_core_sha256=sha(Path(c.__file__)), runner_sha256=sha(__file__),
        preparation_sha256=sha(Path(__file__).with_name('prepare.py')),
        snapshot_manifest_sha256=sha(OUT/'snapshot_manifest.json'),
        original_train_sha256=sha(ROOT/'data/train.csv'),
        previous_protocol_sha256=sha(OLD/'protocol.json'),
        base_protocol_sha256=sha(BASE/'protocol.json'), partitions=base_protocol['partitions'],
        labels=c.LABELS, added_accepted_rows=manifest['added_ids'],
        exposure_audit=dict(previous=len(old_exposures),current=len(schedules),
            previous_unique=int(old_exposures.id.nunique()),current_unique=int(schedules.id.nunique()),
            kimi_exposures=int(schedules.model.eq('kimi-k3').sum()),
            kimi_unique=int(schedules.loc[schedules.model.eq('kimi-k3'),'id'].nunique())),
        comparisons=['more_data minus previous augmentation', 'more_data_kimi2 minus more_data',
                     'more_data_kimi2 minus previous augmentation', 'each versus originals only'],
        controls='Identical original fit/dev/holdout, seeds, initial weights, class sequence, batch sizes, optimizer steps, epochs and scaler. New conditions use identical augmentation schedules.',
        weight_definition='Multiply original-fit class weight for Kimi by 2 in main cross entropy and memory auxiliary cross entropy; includes original and augmented Kimi, no posthoc score multiplier.',
        selection='Checkpoints by original dev BA, ties dev cross entropy. Ensemble arm weights proportional to dev BA after averaging three seeds. No tuning on holdout.',
        limitations=['Historical holdout has already been inspected; exploratory evidence.',
          'Larger pool and 25% to 50% augmentation exposure change together; their effects are not isolated.',
          'Only two eligible historical Kimi augmentations; cannot infer thematic generalization from them.',
          'Configured and UI identities remain experimental. No public leaderboard claim.'])
    path = OUT/'protocol.json'
    if path.exists(): assert json.loads(path.read_text()) == protocol
    else: save(path,protocol)
    print(json.dumps({'stage':'preflight','pool':manifest['accepted_rows'],'exposure_audit':protocol['exposure_audit']}),flush=True)
    return protocol


def load_features():
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    c.BASE = snapshot_download(c.COMMON['model'],revision=c.COMMON['revision'],local_files_only=True)
    c.CONFIG = AutoConfig.from_pretrained(c.BASE,local_files_only=True);c.CONFIG.reference_compile=False
    c.TOKENIZER = AutoTokenizer.from_pretrained(c.BASE,local_files_only=True)
    c.TOKENIZER.save_pretrained(OUT/'tokenizer')
    c.TOKENS = c.TOKENIZER(c.FRAME.text.tolist(),truncation=True,max_length=c.COMMON['max_length'])
    c.NUMERIC,_ = c.style_matrix(c.FRAME.text.tolist())
    cache=np.load(BASE/'prompt_basis.npz',allow_pickle=False)
    assert cache['fit_ids'].tolist()==c.FRAME.id.iloc[c.SPLITS['fit']].tolist()
    c.BASIS,c.CENTER=cache['basis'],cache['center']


def train():
    for seed in c.COMMON['seeds']:
        for arm in c.ALL_ARMS:
            for condition,weight in CONDITIONS.items():
                folder=OUT/condition/f'{arm}_seed{seed}'
                if (folder/'complete.json').exists():
                    record=json.loads((folder/'complete.json').read_text())
                    assert record['protocol_sha256']==sha(OUT/'protocol.json')
                    assert record['checkpoint_sha256']==sha(folder/'selected.pt')
                    assert record['heldout_sha256']==sha(folder/'heldout.npz')
                    continue
                if folder.exists():
                    archive=OUT/'incomplete_attempts'/f'{condition}_{arm}_{seed}_{time.time_ns()}'
                    archive.parent.mkdir(exist_ok=True);folder.rename(archive)
                save(OUT/'state.json',dict(status='training',condition=condition,arm=arm,seed=seed,
                    completed=len(list(OUT.glob('*/*/complete.json'))),total=42,
                    updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
                c.KIMI_MULTIPLIER=weight
                started=time.monotonic()
                p,audit=c.fit_arm(c.BASE,c.CONFIG,c.FRAME,c.TOKENS,c.TOKENIZER,c.NUMERIC,c.SPLITS,
                    arm,seed,folder,c.BASIS if arm=='subspace' else None,c.CENTER if arm=='subspace' else None)
                old_audit=json.loads((OLD/f'{arm}_seed{seed}'/'gradient_audit.json').read_text())
                assert audit['initial_shared_sha256']==old_audit['initial_shared_sha256']
                dev=c.predict_saved(folder/'selected.pt',c.FRAME.text.iloc[c.SPLITS['dev']].tolist(),OUT/'tokenizer')[0]
                np.savez_compressed(folder/'development_predictions.npz',probabilities=dev,
                    ids=c.FRAME.id.iloc[c.SPLITS['dev']].to_numpy(dtype=str),checkpoint_sha256=sha(folder/'selected.pt'))
                targets=c.TARGETS[c.SPLITS['holdout']]
                record=dict(condition=condition,arm=arm,seed=seed,kimi_loss_multiplier=weight,
                    balanced_accuracy=float(balanced_accuracy_score(targets,p.argmax(-1))),
                    protocol_sha256=sha(OUT/'protocol.json'),checkpoint_sha256=sha(folder/'selected.pt'),
                    heldout_sha256=sha(folder/'heldout.npz'),elapsed_seconds=time.monotonic()-started)
                save(folder/'complete.json',record)
                print(json.dumps({'complete':record,'count':len(list(OUT.glob('*/*/complete.json')))}),flush=True)
    save(OUT/'state.json',dict(status='analyzing',completed=42,total=42))


def ensemble(folder):
    dev=[];test=[];by_seed=[]
    for arm in c.ALL_ARMS:
        d=[];h=[]
        for seed in c.COMMON['seeds']:
            member=folder/f'{arm}_seed{seed}'
            rec=json.loads((member/'complete.json').read_text())
            assert rec['checkpoint_sha256']==sha(member/'selected.pt')
            a=np.load(member/'development_predictions.npz',allow_pickle=False)
            b=np.load(member/'heldout.npz',allow_pickle=False)
            assert a['ids'].tolist()==c.FRAME.id.iloc[c.SPLITS['dev']].tolist()
            assert str(a['checkpoint_sha256'])==rec['checkpoint_sha256']
            assert b['ids'].tolist()==c.FRAME.id.iloc[c.SPLITS['holdout']].tolist()
            d.append(a['probabilities']);h.append(b['probabilities'])
        dev.append(np.mean(d,axis=0));test.append(np.mean(h,axis=0));by_seed.append(h)
    ydev=c.TARGETS[c.SPLITS['dev']]
    scores=np.array([balanced_accuracy_score(ydev,p.argmax(-1)) for p in dev])
    weights=scores/scores.sum()
    return dict(weights=weights.tolist(),dev_ba=scores.tolist(),
                weighted=np.einsum('a,anc->nc',weights,np.array(test)),
                uniform=np.mean(test,axis=0),
                weighted_dev=np.einsum('a,anc->nc',weights,np.array(dev)),
                by_seed=np.einsum('a,asnc->snc',weights,np.array(by_seed)))


def analyze():
    sources={'original_only':BASE,'previous_augmentation':OLD,
             **{name:OUT/name for name in CONDITIONS}}
    ensembles={name:ensemble(folder) for name,folder in sources.items()}
    y=c.TARGETS[c.SPLITS['holdout']];groups=c.FRAME.prompt_id.iloc[c.SPLITS['holdout']].to_numpy()
    labels=c.LABELS;k=labels.index('kimi-k3');stats={};class_rows=[]
    for name,e in ensembles.items():
        pred=e['weighted'].argmax(-1)
        recall=recall_score(y,pred,labels=np.arange(18),average=None,zero_division=0)
        precision=precision_score(y,pred,labels=np.arange(18),average=None,zero_division=0)
        stats[name]=dict(balanced_accuracy=float(recall.mean()),
            uniform_balanced_accuracy=float(balanced_accuracy_score(y,e['uniform'].argmax(-1))),
            development_ba=float(balanced_accuracy_score(c.TARGETS[c.SPLITS['dev']],e['weighted_dev'].argmax(-1))),
            kimi_recall=float(recall[k]),kimi_precision=float(precision[k]),
            kimi_correct=int(((y==k)&(pred==k)).sum()),kimi_support=int((y==k).sum()),
            kimi_false_positives=int(((y!=k)&(pred==k)).sum()),
            per_seed_ensemble_ba=[float(balanced_accuracy_score(y,p.argmax(-1))) for p in e['by_seed']],
            weights=dict(zip(c.ALL_ARMS,e['weights'])))
        for i,label in enumerate(labels):
            class_rows.append(dict(condition=name,model=label,recall=recall[i],precision=precision[i],support=int((y==i).sum())))
        np.savez_compressed(OUT/f'{name}_ensemble.npz',probabilities=e['weighted'],uniform=e['uniform'],
                            by_seed=e['by_seed'],targets=y,groups=groups,labels=np.array(labels),
                            ids=c.FRAME.id.iloc[c.SPLITS['holdout']].to_numpy(dtype=str))
    # Paired bootstrap of entire prompts, not individual texts or repeated seeds.
    unique=np.unique(groups);indices=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(20261109)
    sampled=rng.integers(0,len(unique),size=(5000,len(unique)))
    count=np.array([np.bincount(y[ix],minlength=18) for ix in indices])
    correct={name:np.array([np.bincount(y[ix],weights=(e['weighted'].argmax(-1)[ix]==y[ix]),minlength=18) for ix in indices])
             for name,e in ensembles.items()}
    comparisons={}
    for before,after in [('previous_augmentation','more_data'),('more_data','more_data_kimi2'),
                         ('previous_augmentation','more_data_kimi2'),('original_only','more_data'),
                         ('original_only','more_data_kimi2')]:
        delta=(correct[after]-correct[before])[sampled].sum(1)/count[sampled].sum(1)
        comparisons[f'{after}_minus_{before}']=dict(
            delta_ba=stats[after]['balanced_accuracy']-stats[before]['balanced_accuracy'],
            paired_prompt_ci95=np.quantile(delta.mean(1),[.025,.975]).tolist(),
            delta_kimi_recall=stats[after]['kimi_recall']-stats[before]['kimi_recall'],
            kimi_recall_ci95=np.quantile(delta[:,k],[.025,.975]).tolist())
    result=dict(status='complete',protocol_sha256=sha(OUT/'protocol.json'),scores=stats,comparisons=comparisons,
        interpretation='Exploratory comparison on historical 540 original texts / 30 prompts. Paired intervals condition on the fitted ensembles, not all sources of training uncertainty. No leaderboard result.')
    save(OUT/'results.json',result)
    pd.DataFrame(stats).T.drop(columns=['weights','per_seed_ensemble_ba']).to_csv(OUT/'summary.csv')
    pd.DataFrame(class_rows).to_csv(OUT/'class_metrics.csv',index=False)
    import matplotlib.pyplot as plt
    names=list(stats);titles=['Solo originales','Augmentation anterior','Más datos','Más datos + Kimi ×2']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,metric,title in zip(axes,['balanced_accuracy','kimi_recall'],['Balanced accuracy del ensemble','Recall de Kimi (30 textos)']):
        vals=[100*stats[n][metric] for n in names]
        ax.bar(range(4),vals,color=['#64748b','#94a3b8','#2563eb','#d97706'])
        ax.set_xticks(range(4),titles,rotation=15,ha='right');ax.set_ylim(0,100);ax.set_title(title);ax.set_ylabel('%')
        for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.2f}',ha='center')
    fig.savefig(OUT/'comparison.png',dpi=160);fig.savefig(OUT/'comparison.pdf');plt.close(fig)
    save(OUT/'state.json',dict(status='complete',completed=42,total=42,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');parser.add_argument('--analyze',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'execution.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        initialize()
        if args.preflight:return
        if not args.analyze:load_features();train()
        analyze()


if __name__=='__main__':main()
