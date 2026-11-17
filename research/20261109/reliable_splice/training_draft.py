# Experimento sobre el SVC de dominio del ensemble Reliable v2 (score público histórico 0.632).
from pathlib import Path
import os,json,hashlib,time,gc,re,math,sys,subprocess,warnings
from importlib import metadata
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack,vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score,accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.exceptions import ConvergenceWarning
from IPython.display import display,Markdown

OUT=Path('/kaggle/working/reliable_splice_training');OUT.mkdir(exist_ok=True)
ROOT=Path('/kaggle/input')
SPEC=dict(experiment='reliable_splice_v1',reference_submission=57711301,reference_public_score=.632,
    modified_component='domain LinearSVC only',domain_share=.5,official_weight=12.,
    augmentation_mass_per_source=12.,class_balance='pooled original plus filtered external; frozen before adding synthetic rows',
    augmentation_rows=163970,source_originals=1727,seed=42,C=.5,max_iter=5000,
    outer_seed=20261023,inner_seed=20261109,bootstrap=3000,
    pretrained_neural_members='unchanged, never used for local validation',
    reference_domain_model_sha256='302d19b0b7aa7e8570cc1a6767ba8c928fc1e3e371928d1cc944dfd1f9323c5b',
    original_train_sha256='40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707',
    public_pool_sha256='37750e899ff6634c147daa7888bfed048e92d3fb1381fe5d21f93bf72a84e8ec')

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)
def one(name):
    paths=list(ROOT.rglob(name));assert len(paths)==1,(name,paths);return paths[0]
def semantic_digest(frame):
    h=hashlib.sha256()
    for r in frame[['id','model','text']].itertuples(index=False,name=None):h.update((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    return h.hexdigest()
def build_splices(fit):
    rows=[]
    for model,g in fit.sort_values(['model','id']).groupby('model',sort=True):
        fragments=[]
        for r in g.itertuples(index=False):
            words=list(re.finditer(r'\S+',r.text));cut=words[len(words)//2].start()
            fragments.append((r.id,r.prompt_id,r.text[:cut].rstrip(),r.text[cut:]))
        for a in fragments:
            for b in fragments:
                if a[0]==b[0]:continue
                rows.append((f'splice_v1_{a[0]}_{b[0]}',model,a[2]+' '+b[3],a[0],b[0],a[1],b[1]))
    return pd.DataFrame(rows,columns=['id','model','text','source_id_a','source_id_b','source_prompt_group_a','source_prompt_group_b'])

def fit_vectors(texts):
    vectors=[]
    for view,lo,hi,limit,weight in VIEWS:
        analyzer='char' if view=='shape' else 'word' if view=='small' else view
        options=dict(analyzer=analyzer,ngram_range=(lo,hi),lowercase=False,sublinear_tf=True,min_df=2,max_features=limit,dtype=np.float32)
        if analyzer=='word':options['token_pattern']=r'(?u)\b\w+\b|[^\w\s]'
        vec=TfidfVectorizer(**options);vec.fit(prepare(texts,view));vectors.append((view,weight,vec))
        print('VOCABULARY',view,len(vec.vocabulary_),flush=True)
    return vectors

def transform(vectors,texts,batch_size=4096):
    pieces=[]
    for start in range(0,len(texts),batch_size):
        block=texts[start:start+batch_size]
        pieces.append(hstack([vec.transform(prepare(block,view))*w for view,w,vec in vectors],format='csr'))
        if start%(batch_size*10)==0:print('FEATURE ROWS',start,'/',len(texts),flush=True)
    result=vstack(pieces,format='csr');del pieces;gc.collect();return result

def fit_svc(matrix,y,sample_weights,class_weights):
    model=LinearSVC(C=SPEC['C'],random_state=SPEC['seed'],max_iter=SPEC['max_iter'],class_weight=dict(enumerate(class_weights)))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always');model.fit(matrix,y,sample_weight=sample_weights)
    if any(issubclass(w.category,ConvergenceWarning) for w in captured):raise RuntimeError('SVC failed to converge; preserve diagnostics and do not promote this artifact.')
    assert np.array_equal(model.classes_,np.arange(18)) and np.isfinite(model.coef_).all()
    return model

def sample_weights(original_frame,pool,splices):
    base_y=np.r_[encode(original_frame),encode(pool)];aug_y=encode(splices)
    cw=len(base_y)/(18*np.bincount(base_y,minlength=18))
    base_weights=np.r_[np.full(len(original_frame),SPEC['official_weight']),np.ones(len(pool))]
    source_counts=splices.groupby('model').source_id_a.nunique()
    aug_weights=splices.model.map(SPEC['augmentation_mass_per_source']/(source_counts-1)).to_numpy(dtype=np.float64)
    source_mass=pd.Series(aug_weights).groupby(splices.source_id_a.reset_index(drop=True)).sum()
    assert np.allclose(source_mass,SPEC['augmentation_mass_per_source'])
    mass_control=base_weights.copy()
    source_ids=set(splices.source_id_a)
    mass_control[:len(original_frame)]+=original_frame.id.isin(source_ids).to_numpy()*SPEC['augmentation_mass_per_source']
    for c in range(18):
        assert np.isclose(mass_control[base_y==c].sum(),base_weights[base_y==c].sum()+aug_weights[aug_y==c].sum())
    return base_y,aug_y,cw,base_weights,mass_control,aug_weights

def bootstrap(y,ref,new,groups):
    rng=np.random.RandomState(20261109);indices=[np.flatnonzero(groups==g) for g in sorted(set(groups))];values=[]
    for _ in range(SPEC['bootstrap']):
        ix=np.concatenate([indices[i] for i in rng.randint(len(indices),size=len(indices))])
        values.append(balanced_accuracy_score(y[ix],new[ix])-balanced_accuracy_score(y[ix],ref[ix]))
    return np.quantile(values,[.025,.975]).tolist()

def run_training():
    started=time.monotonic()
    paths=[p for p in [ROOT/'competitions/name-that-llm',ROOT/'name-that-llm'] if (p/'train.csv').exists()];assert len(paths)==1
    official_path=paths[0]/'train.csv';pool_path=one('pool_v4.parquet')
    assert sha(official_path)==SPEC['original_train_sha256'] and sha(pool_path)==SPEC['public_pool_sha256']
    original=pd.read_csv(official_path,dtype=str,keep_default_na=False);pool=pd.read_parquet(pool_path)[['text','model']].astype(str)
    outer,holdout=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SPEC['outer_seed']).split(original,groups=original.prompt_id))
    fi,de=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SPEC['inner_seed']).split(original.iloc[outer],groups=original.prompt_id.iloc[outer]))
    fit,dev=outer[fi],outer[de];assert(len(fit),len(dev),len(holdout))==(1727,432,540)
    groups=[set(original.prompt_id.iloc[ix]) for ix in [fit,dev,holdout]]
    assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    splices=build_splices(original.iloc[fit]);assert len(splices)==163970 and splices.id.is_unique
    assert semantic_digest(splices)==EXPECTED_SPLICES_SHA256,'Remote reconstruction differs from local frozen splices.'
    assert set(splices.source_prompt_group_a)|set(splices.source_prompt_group_b)==groups[0]
    splices.to_parquet(OUT/'synthetic_splices.parquet',compression='zstd',index=False)
    save(OUT/'split.json',{k:original.id.iloc[ix].tolist() for k,ix in [('fit',fit),('dev',dev),('holdout',holdout)]})
    # Exactly the historical filtered corpus; no claim of verified external prompt independence.
    clean=clean_validation_pool(pool,original,threshold=.30);assert len(clean)==74928
    report=dict(status='validating',specification=SPEC,splices_semantic_sha256=semantic_digest(splices),
        synthetic_rows=len(splices),reserved_ancestors=0,validation_results={},
        area_policy='Same six official areas; per-prompt original area and subtopic unavailable. No thematic-balance claim.',
        external_pool_limitation='Historical cosine filter uses unlabelled official texts; cannot certify independent external prompts.',
        validation_scope='SVC component only. Fresh fit-only vocabularies. Neural ensemble checkpoints saw official training labels and are not locally validated.',
        public_score=None,competition_submission_performed=False)
    save(OUT/'augmentation_report.json',report)
    fitted_originals=original.iloc[fit].reset_index(drop=True)
    base_y,aug_y,cw,w0,w_repeat,w_aug=sample_weights(fitted_originals,clean,splices)
    vectors=fit_vectors(fitted_originals.text.tolist()+clean.text.tolist())
    x=transform(vectors,fitted_originals.text.tolist()+clean.text.tolist())
    evaluations={name:transform(vectors,original.text.iloc[ix].tolist()) for name,ix in [('development',dev),('heldout',holdout)]}
    predictions={name:{} for name in evaluations}
    for condition,weights in [('reference_domain',w0),('matched_source_mass',w_repeat)]:
        t=time.monotonic();model=fit_svc(x,base_y,weights,cw)
        for name,xx in evaluations.items():predictions[name][condition]=model.decision_function(xx)
        report['validation_results'][condition]={'seconds':time.monotonic()-t,'solver_iterations':int(np.max(model.n_iter_))};save(OUT/'augmentation_report.json',report)
        del model;gc.collect()
    xa=transform(vectors,splices.text.tolist());xx=vstack([x,xa],format='csr');del x,xa;gc.collect()
    t=time.monotonic();model=fit_svc(xx,np.r_[base_y,aug_y],np.r_[w0,w_aug],cw)
    for name,matrix in evaluations.items():predictions[name]['augmented_domain']=model.decision_function(matrix)
    report['validation_results']['augmented_domain']={'seconds':time.monotonic()-t,'solver_iterations':int(np.max(model.n_iter_))}
    for name,ix in [('development',dev),('heldout',holdout)]:
        y=encode(original.iloc[ix]);prompt=original.prompt_id.iloc[ix].to_numpy(dtype=str)
        scores={c:float(balanced_accuracy_score(y,logits.argmax(-1))) for c,logits in predictions[name].items()}
        report[name]={'balanced_accuracy':scores}
        if name=='heldout':
            report[name]['comparisons']={}
            for ref in ['reference_domain','matched_source_mass']:
                delta=scores['augmented_domain']-scores[ref]
                ci=bootstrap(y,predictions[name][ref].argmax(-1),predictions[name]['augmented_domain'].argmax(-1),prompt)
                report[name]['comparisons'][f'augmented_minus_{ref}']={'delta':delta,'paired_prompt_95_interval':ci}
        np.savez_compressed(OUT/f'{name}_predictions.npz',ids=original.id.iloc[ix].to_numpy(dtype=str),targets=y,prompt_ids=prompt,labels=np.array(LABELS),**predictions[name])
    save(OUT/'augmentation_report.json',report)
    display(pd.DataFrame(report['heldout']['balanced_accuracy'],index=['BA original de reserva']).T.style.format('{:.2%}'))
    del model,xx,vectors,evaluations,predictions;gc.collect()
    # Competition final fit: all 2699 originals; the same 163970 fit-only splices.
    # Freeze the exact deployed vocabularies/IDF, replace only the domain classifier.
    reference_path=one('domain_svc_model.joblib');assert sha(reference_path)==SPEC['reference_domain_model_sha256']
    reference=joblib.load(reference_path);assert reference['labels']==LABELS and reference['domain_config']['official_weight']==12.
    vectors=reference['vectors']
    x=transform(vectors,original.text.tolist()+clean.text.tolist());xa=transform(vectors,splices.text.tolist())
    xx=vstack([x,xa],format='csr');del x,xa;gc.collect()
    base_y,aug_y,cw,w0,_,w_aug=sample_weights(original,clean,splices)
    classifier=fit_svc(xx,np.r_[base_y,aug_y],np.r_[w0,w_aug],cw)
    final=dict(reference,classifier=classifier,augmentation=SPEC)
    model_path=OUT/'augmented_domain_svc.joblib';joblib.dump(final,model_path,compress=3)
    check=joblib.load(model_path)
    example=splices.text.iloc[:12].tolist();np.testing.assert_allclose(predict(final,example),predict(check,example),atol=0,rtol=0)
    report.update(status='complete',model_sha256=sha(model_path),model_bytes=model_path.stat().st_size,reload_verified=True,
        final_fit_originals=2699,final_fit_external=len(clean),final_fit_splices=len(splices),
        final_fit_saw_all_official_labels=True,local_metrics_from_separate_validation_models=True,
        final_solver_iterations=int(np.max(classifier.n_iter_)),seconds=time.monotonic()-started,
        environment={name:metadata.version(name) for name in ['numpy','scipy','scikit-learn','joblib','pandas']})
    save(OUT/'augmentation_report.json',report);print('COMPLETE',json.dumps(report),flush=True)
    return report
