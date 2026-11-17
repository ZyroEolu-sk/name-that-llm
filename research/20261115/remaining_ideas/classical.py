"""Classical boosting and pair experts on verified frozen Qwen features."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'research/20261115/metric_diagnostics'))
from evaluate import metrics, bootstrap
OUT=ROOT/'outputs/remaining_classical_v1'
BASE=ROOT/'outputs/pca_qwen_lora_v1'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)


def expert_probs(p,x,experts,gap):
    out=p.copy();top=np.argsort(p,axis=1)[:,-2:]
    for a,b,model in experts:
        mask=(np.sort(top,axis=1)==[a,b]).all(1)&(np.abs(p[:,a]-p[:,b])<=gap)
        if mask.any():
            mass=p[mask,a]+p[mask,b]
            q=model.predict_proba(x[mask]);out[mask,a]=mass*q[:,0];out[mask,b]=mass*q[:,1]
    assert np.allclose(out.sum(1),1) and np.isfinite(out).all()
    return out


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'results.json').exists():print('Already complete');return
    proto=json.loads((BASE/'protocol.json').read_text());audit=json.loads((BASE/'final_audit.json').read_text());assert audit['passed']
    frame=pd.read_csv(ROOT/'data/train.csv',dtype=str);assert sha(ROOT/'data/train.csv')==proto['data_sha256']
    labels=proto['labels'];y=frame.model.map(dict(zip(labels,range(18)))).to_numpy()
    lookup=dict(zip(frame.id,range(len(frame))));splits={k:np.array([lookup[i] for i in v]) for k,v in proto['partitions'].items()};fit,dev,held=[splits[k] for k in ['fit','dev','holdout']]
    for a,b in [('fit','dev'),('fit','holdout'),('dev','holdout')]:assert set(frame.prompt_id.iloc[splits[a]]).isdisjoint(frame.prompt_id.iloc[splits[b]])
    meanspath=ROOT/'outputs/qwen_followup_v1/means.npy';mp=meanspath.with_name('means_manifest.json');manifest=json.loads(mp.read_text())
    assert sha(meanspath)==manifest['sha256'] and sha(BASE/'features/manifest.json')==manifest['source_manifest_sha256']
    means=np.load(meanspath,mmap_mode='r')[:,:8,:].copy();means=(means-means.mean(-1,keepdims=True))/np.sqrt(means.var(-1,keepdims=True)+1e-5)
    pca=np.load(BASE/'many8_normalized_pca.npz');assert pca['fit_ids'].tolist()==proto['partitions']['fit']
    x=(means.reshape(len(means),-1)-pca['center'])@pca['components'].T;del means
    scaler=StandardScaler().fit(x[fit]);x=scaler.transform(x);joblib.dump(scaler,OUT/'scaler.joblib')
    specs=[]
    for c in [.1,1.,10.]:specs.append(('logistic',dict(C=c)))
    for n in [100,400]:
        specs.extend([('adaboost',dict(n_estimators=n)),('lightgbm',dict(n_estimators=n)),('xgboost',dict(n_estimators=n)),('catboost',dict(iterations=n))])
    protocol=dict(parent_protocol_sha256=sha(BASE/'protocol.json'),source_sha256=sha(Path(__file__)),means_manifest_sha256=sha(mp),pca_sha256=sha(BASE/'many8_normalized_pca.npz'),partitions=proto['partitions'],labels=labels,specs=specs,threads=2,seed=44,selection='dev BA, then log loss; all choices before holdout',specialists='Top 5 dev confusion pairs; binary logistic fit only; top-two gate; dev gap choice 0/.05/.15/.3',scope='Frozen supervised encoder already selected on this dev; exploratory historical holdout; not a complete generative specialist test')
    protocol=json.loads(json.dumps(protocol))
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:save(OUT/'protocol.json',protocol)
    count=np.bincount(y[fit],minlength=18);weights=len(fit)/(18*count[y[fit]])
    candidates=[];models={};probdev={}
    for family,params in specs:
        name=family+'_'+str(next(iter(params.values())))
        save(OUT/'state.json',dict(status='training',trial=name,pid=os.getpid()))
        path=OUT/(name+'.joblib')
        if path.exists():model=joblib.load(path)
        else:
            if family=='logistic':model=LogisticRegression(**params,max_iter=1500,random_state=44)
            elif family=='adaboost':model=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2,random_state=44),**params,learning_rate=.1,random_state=44)
            elif family=='lightgbm':model=LGBMClassifier(**params,num_leaves=15,max_depth=5,learning_rate=.05,reg_lambda=1,n_jobs=2,verbosity=-1,random_state=44)
            elif family=='xgboost':model=XGBClassifier(**params,max_depth=4,learning_rate=.05,reg_lambda=1,n_jobs=2,tree_method='hist',device='cpu',random_state=44)
            else:model=CatBoostClassifier(**params,depth=5,learning_rate=.05,l2_leaf_reg=3,thread_count=2,random_seed=44,verbose=False,allow_writing_files=False)
            model.fit(x[fit],y[fit],sample_weight=weights);joblib.dump(model,path)
        assert model.classes_.tolist()==list(range(18))
        p=model.predict_proba(x[dev]);score=metrics(y[dev],p,labels)[0]
        candidates.append(dict(name=name,family=family,params=params,development=score,model_sha256=sha(path)))
        models[name]=model;probdev[name]=p
        print(name,score,flush=True)
    key=lambda r:(r['development']['balanced_accuracy'],-r['development']['log_loss'])
    selected={f:max([r for r in candidates if r['family']==f],key=key) for f in sorted(set(r['family'] for r in candidates))}
    reference=selected['logistic']['name'];p=probdev[reference]
    cm=confusion_matrix(y[dev],p.argmax(1),labels=range(18));pairs=sorted([(int(cm[a,b]+cm[b,a]),a,b) for a in range(18) for b in range(a+1,18)],reverse=True)[:5]
    experts=[]
    for _,a,b in pairs:
        subset=fit[np.isin(y[fit],[a,b])];model=LogisticRegression(C=1,max_iter=1500,random_state=44).fit(x[subset],y[subset]==b)
        experts.append((a,b,model))
    gaps=[0,.05,.15,.3];gscore={g:metrics(y[dev],p if g==0 else expert_probs(p,x[dev],experts,g),labels)[0] for g in gaps}
    gap=max(gaps,key=lambda g:(gscore[g]['balanced_accuracy'],-gscore[g]['log_loss'],-g))
    joblib.dump(experts,OUT/'experts.joblib')
    selection=dict(models=selected,candidates=candidates,expert_pairs=[list(z) for z in pairs],expert_gap=gap,expert_dev_scores=gscore,expert_sha256=sha(OUT/'experts.joblib'))
    selection=json.loads(json.dumps(selection))
    if (OUT/'selection.json').exists():assert json.loads((OUT/'selection.json').read_text())==selection
    else:save(OUT/'selection.json',selection)
    sealed=sha(OUT/'selection.json');print('Selection sealed',sealed,flush=True)
    prediction={f:models[r['name']].predict_proba(x[held]) for f,r in selected.items()}
    prediction['pair_specialists']=prediction['logistic'] if gap==0 else expert_probs(prediction['logistic'],x[held],experts,gap)
    scores={k:metrics(y[held],p,labels)[0] for k,p in prediction.items()};groups=frame.prompt_id.iloc[held].to_numpy()
    baseboot=bootstrap(y[held],prediction['logistic'],groups,labels);rows=[]
    for name,p in prediction.items():
        boot=bootstrap(y[held],p,groups,labels);ci=100*np.quantile(boot['balanced_accuracy']-baseboot['balanced_accuracy'],[.025,.975])
        rows.append(dict(model=name,**scores[name],correct=int((p.argmax(1)==y[held]).sum()),delta_ba_pp=100*(scores[name]['balanced_accuracy']-scores['logistic']['balanced_accuracy']),ci_low_pp=ci[0],ci_high_pp=ci[1]))
    np.savez_compressed(OUT/'holdout_predictions.npz',ids=frame.id.iloc[held].to_numpy(dtype=str),labels=np.array(labels),targets=y[held],**prediction)
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    assert sha(OUT/'selection.json')==sealed
    save(OUT/'results.json',dict(status='complete',selection_sha256=sealed,protocol_sha256=sha(OUT/'protocol.json'),prediction_sha256=sha(OUT/'holdout_predictions.npz'),summary=rows))
    save(OUT/'state.json',dict(status='complete',pid=os.getpid()))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':main()
