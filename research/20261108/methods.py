"""Reproducible CPU experiments: cross-prompt feature stability and distorted views.

Source is embedded verbatim in the standalone notebooks generated for this study.
No synthetic rows or globally fitted vocabularies enter these comparisons.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, classification_report, log_loss
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

PARTITION_SEEDS = [20261108, 20261109]
C_GRID = [.5, 2.]
WEIGHT_GRID = [0., .5, 1.]
DISTORTION_GRID = [0., .25, .5]
STABILITY_SPLITS = 4
ANCHOR_BETA = .20
ANCHOR_MARGIN = .40
FUNCTION_DISCOURSE = frozenset('''a an the of to in on at for from with without by as about
above below over under between among into through during before after since until upon
and or but nor yet so because although though whereas while if unless whether than that
this these those it its itself they their theirs them themselves we our ours us ourselves
you your yours yourself yourselves i me my mine myself he him his himself she her hers herself
who whom whose which what when where why how all any each every either neither both few
many much more most other another such some same no not only also even still just very
rather quite too enough almost already always never often sometimes usually perhaps
maybe however therefore moreover furthermore thus hence indeed instead otherwise then
there here now again once together away can could may might must shall should will would
am is are was were be been being do does did done doing have has had having thereupon
n't'''.split())
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+", re.UNICODE)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def distort(text, multiple=False):
    """Fixed lexicon; spelling/case/punctuation are preserved only as documented."""
    def replace(match):
        word = match.group()
        if word.casefold() in FUNCTION_DISCOURSE:
            return word
        if word.isdigit():
            return '#' * len(word) if multiple else '#'
        if multiple:
            return ''.join('X' if c.isupper() else 'x' if c.isalpha() else c for c in word)
        return 'X' if word[0].isupper() else 'x'
    return WORD_RE.sub(replace, str(text))


class Views:
    def __init__(self, include_distortion):
        self.include_distortion = include_distortion
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                   max_features=60000, lowercase=False, dtype=np.float32)
        self.char = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=3,
                                   sublinear_tf=True, max_features=100000,
                                   lowercase=False, dtype=np.float32)
        if include_distortion:
            self.short = TfidfVectorizer(analyzer='word', token_pattern=r'(?u)\b\w+\b|[^\w\s]',
                                        ngram_range=(1, 3), min_df=2, sublinear_tf=True,
                                        max_features=40000, lowercase=False, dtype=np.float32)
            self.long = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=3,
                                       sublinear_tf=True, max_features=60000,
                                       lowercase=False, dtype=np.float32)

    def fit_transform(self, texts):
        raw = normalize(sparse.hstack([self.word.fit_transform(texts) * .7,
                                      self.char.fit_transform(texts)], format='csr'))
        extra = None
        if self.include_distortion:
            short = [distort(t) for t in texts]
            long = [distort(t, multiple=True) for t in texts]
            extra = normalize(sparse.hstack([self.short.fit_transform(short),
                                             self.long.fit_transform(long)], format='csr'))
        return raw, extra

    def transform(self, texts):
        raw = normalize(sparse.hstack([self.word.transform(texts) * .7,
                                      self.char.transform(texts)], format='csr'))
        extra = None
        if self.include_distortion:
            extra = normalize(sparse.hstack([self.short.transform([distort(t) for t in texts]),
                     self.long.transform([distort(t, multiple=True) for t in texts])], format='csr'))
        return raw, extra

    def feature_names(self):
        return np.concatenate([np.char.add('word:', self.word.get_feature_names_out().astype(str)),
                               np.char.add('char:', self.char.get_feature_names_out().astype(str))])


def balanced_prompt_rows(labels, groups, n_classes):
    table = pd.DataFrame({'label': labels, 'group': groups})
    valid = [g for g, f in table.groupby('group') if len(f) == n_classes and f.label.nunique() == n_classes]
    return np.flatnonzero(np.isin(groups, valid)), np.asarray(sorted(valid))


def cross_prompt_reliability(X, labels, groups, n_classes, seed):
    """Replicability of author contrasts across disjoint *training* prompts."""
    selected, complete = balanced_prompt_rows(labels, groups, n_classes)
    assert len(complete) >= 4
    rng = np.random.default_rng(seed)
    correlations = []
    for _ in range(STABILITY_SPLITS):
        shuffled = rng.permutation(complete)
        halves = [shuffled[:len(shuffled)//2], shuffled[len(shuffled)//2:]]
        effects = []
        for half in halves:
            rows = selected[np.isin(groups[selected], half)]
            assert set(np.unique(labels[rows])) == set(range(n_classes))
            counts = np.bincount(labels[rows], minlength=n_classes)
            assert np.all(counts == len(half))
            A = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32) / counts[labels[rows]],
                                  (labels[rows], np.arange(len(rows)))), shape=(n_classes, len(rows)))
            means = (A @ X[rows]).toarray()
            # Equal author composition makes this the mean within-prompt
            # residual, not evidence that lexical content has disappeared.
            effects.append(means - means.mean(axis=0, keepdims=True))
        a, b = effects
        numerator = np.sum(a * b, axis=0)
        denominator = np.sqrt(np.sum(a*a, axis=0) * np.sum(b*b, axis=0))
        cosine = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-15)
        correlations.append(np.clip(cosine, -1., 1.))
    weights = np.maximum(np.mean(correlations, axis=0), 0.).astype(np.float32)
    assert weights.shape == (X.shape[1],) and np.isfinite(weights).all()
    assert np.all((weights >= 0) & (weights <= 1.000001))
    return weights, {'complete_training_prompts': len(complete), 'splits': STABILITY_SPLITS,
                     'positive_weight_fraction': float(np.mean(weights > 0)),
                     'mean_weight': float(weights.mean())}


def representation(raw, extra, reliability, family, strength):
    if strength == 0:
        return raw
    if family == 'stability':
        w = (1. - strength) + strength * reliability
        return normalize(raw.multiply(w).tocsr())
    assert family == 'distortion' and extra is not None
    return normalize(sparse.hstack([raw * np.sqrt(1. - strength), extra * np.sqrt(strength)], format='csr'))


def make_classifier(c):
    return LinearSVC(C=c, class_weight='balanced', dual='auto', random_state=42, max_iter=6000)


def select_recipe(frame, labels, mode, seed):
    include = mode in ('distortion', 'fusion')
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(frame, groups=frame.prompt_id))
    assert set(frame.iloc[a].prompt_id).isdisjoint(frame.iloc[b].prompt_id)
    views = Views(include)
    fit_raw, fit_extra = views.fit_transform(frame.iloc[a].text)
    dev_raw, dev_extra = views.transform(frame.iloc[b].text)
    reliability, diag = cross_prompt_reliability(fit_raw, labels[a], frame.iloc[a].prompt_id.to_numpy(),
                                                len(np.unique(labels)), seed + 1000)
    families = ['raw', *(['stability'] if mode in ('stability', 'fusion') else []),
                *(['distortion'] if include else [])]
    records = []
    for family in families:
        strengths = [0.] if family == 'raw' else (WEIGHT_GRID[1:] if family == 'stability' else DISTORTION_GRID[1:])
        for strength in strengths:
            f = representation(fit_raw, fit_extra, reliability, family, strength)
            d = representation(dev_raw, dev_extra, reliability, family, strength)
            for c in C_GRID:
                model = make_classifier(c).fit(f, labels[a])
                scores = model.decision_function(d)
                pred = model.classes_[scores.argmax(1)]
                records.append({'family': family, 'strength': strength, 'c': c,
                                'dev_balanced_accuracy': float(balanced_accuracy_score(labels[b], pred))})
    def key(r):
        return (-r['dev_balanced_accuracy'], r['strength'] > 0, r['strength'], r['c'], r['family'])
    control = sorted([r for r in records if r['family'] == 'raw'], key=key)[0]
    chosen = sorted(records, key=key)[0]
    return control, chosen, {'inner_fit_ids': frame.iloc[a].id.tolist(), 'inner_dev_ids': frame.iloc[b].id.tolist(),
                            'candidates': records, 'reliability': diag}


def fit_recipe(frame, labels, targets, recipe, mode, seed):
    views = Views(mode in ('distortion', 'fusion'))
    raw, extra = views.fit_transform(frame.text)
    rel, diag = cross_prompt_reliability(raw, labels, frame.prompt_id.to_numpy(), len(np.unique(labels)), seed + 1000)
    X = representation(raw, extra, rel, recipe['family'], recipe['strength'])
    classifier = make_classifier(recipe['c']).fit(X, labels)
    traw, textra = views.transform(targets.text)
    T = representation(traw, textra, rel, recipe['family'], recipe['strength'])
    logits = classifier.decision_function(T)
    assert np.isfinite(logits).all()
    return logits, {'views': views, 'reliability': rel, 'classifier': classifier, 'recipe': recipe,
                    'diagnostics': diag}, X


def paired_interval(targets, before_correct, after_correct, seed=42):
    # Correctness may be averaged across partition seeds; this is a mean of
    # accuracies, never a probability ensemble or an inflated sample size.
    g, group_names = pd.factorize(targets.prompt_id, sort=True)
    y, classes = pd.factorize(targets.model, sort=True)
    counts = np.zeros((len(group_names), len(classes)))
    delta = np.zeros_like(counts)
    np.add.at(counts, (g, y), 1)
    np.add.at(delta, (g, y), np.asarray(after_correct, dtype=float) - np.asarray(before_correct, dtype=float))
    indices = np.random.default_rng(seed).integers(0, len(group_names), size=(5000, len(group_names)))
    changes = (delta[indices].sum(1) / counts[indices].sum(1)).mean(1)
    return np.quantile(changes, [.025, .975]).tolist()


def run_nested(project, mode, partition_seeds=PARTITION_SEEDS, folds=5):
    assert mode in ('stability', 'distortion')
    project = Path(project)
    out = project / 'outputs/research_20261108' / mode
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(project / 'data/train.csv')
    labels = sorted(data.model.unique())
    y = data.model.map({c:i for i,c in enumerate(labels)}).to_numpy()
    assert len(labels) == 18 and data.id.is_unique and len(data) == 2699
    if (out/'protocol.json').exists():
        assert json.loads((out/'protocol.json').read_text())['data_sha256'] == sha(project/'data/train.csv')
    protocol = {'status': 'declared_before_outer_evaluation', 'declared_utc': utcnow(), 'method': mode,
                'partition_seeds': list(partition_seeds), 'outer_folds': folds,
                'inner': 'Single grouped 20% dev split in each outer train; vocabularies and reliability fit on inner fit only.',
                'c_grid': C_GRID, 'strength_grid': WEIGHT_GRID if mode == 'stability' else DISTORTION_GRID,
                'implementation_sha256': globals().get('NOTEBOOK_IMPLEMENTATION_SHA256') or sha(__file__),
                'stability_splits': STABILITY_SPLITS, 'data_sha256': sha(project/'data/train.csv'),
                'data': 'Only 2699 official original rows; no augmentation or test rows used.',
                'scope': 'Historical research data, not an untouched test or a leaderboard score.',
                'primary': 'Mean pooled-OOF balanced accuracy across two outer-partition seeds; no probability ensembling.',
                'uncertainty': 'Prompt bootstrap conditional on these fitted models; overlap between training folds and historical research exposure remain.',
                'novelty': 'Project proposal/adaptation; global scientific novelty is not established.',
                'tie_rule': 'Higher dev BA, then no intervention, lower strength, lower C.'}
    if (out/'protocol.json').exists():
        old = json.loads((out/'protocol.json').read_text())
        for key in ['implementation_sha256','data_sha256','partition_seeds','outer_folds','c_grid','strength_grid']:
            assert old[key] == protocol[key], f'Existing study differs in {key}; create a new version'
    else:
        save_json(out/'protocol.json', protocol)
    all_predictions, selections = [], []
    started = time.monotonic()
    with threadpool_limits(limits=2):
        for seed in partition_seeds:
            control = np.full(len(data), -1, dtype=int)
            variant = np.full(len(data), -1, dtype=int)
            fold_ids = np.full(len(data), -1, dtype=int)
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            for fold, (a, b) in enumerate(cv.split(data.text, y, groups=data.prompt_id)):
                path = out/f'seed{seed}_fold{fold}.npz'
                fit, val = data.iloc[a].reset_index(drop=True), data.iloc[b].reset_index(drop=True)
                assert set(fit.prompt_id).isdisjoint(val.prompt_id)
                if path.exists():
                    with np.load(path,allow_pickle=False) as z:
                        assert np.array_equal(z['ids'],val.id.to_numpy(dtype=str))
                        control[b], variant[b], fold_ids[b] = z['control'], z['variant'], fold
                    selections.append(json.loads((out/f'seed{seed}_fold{fold}.json').read_text()))
                    continue
                c0, c1, detail = select_recipe(fit, y[a], mode, seed + fold)
                p0, obj0, _ = fit_recipe(fit, y[a], val, c0, mode, seed + fold)
                if c0 == c1:
                    p1, obj1 = p0.copy(), obj0
                else:
                    p1, obj1, _ = fit_recipe(fit, y[a], val, c1, mode, seed + fold)
                control[b], variant[b], fold_ids[b] = p0.argmax(1), p1.argmax(1), fold
                item = {'partition_seed': seed, 'fold': fold, 'control': c0, 'variant': c1,
                        'outer_fit_ids': fit.id.tolist(), 'outer_valid_ids': val.id.tolist(), **detail,
                        'control_ba': float(balanced_accuracy_score(y[b],control[b])),
                        'variant_ba': float(balanced_accuracy_score(y[b],variant[b]))}
                selections.append(item)
                np.savez_compressed(path, ids=val.id.to_numpy(dtype=str), control=control[b], variant=variant[b],
                                    control_logits=p0, variant_logits=p1, labels=np.asarray(labels,dtype=str))
                save_json(out/f'seed{seed}_fold{fold}.json', item)
                joblib.dump({'control':obj0,'variant':obj1,'labels':labels}, out/f'seed{seed}_fold{fold}.joblib',compress=3)
                print(json.dumps({'method':mode,'seed':seed,'fold':fold,'control_ba':item['control_ba'],
                         'variant_ba':item['variant_ba'],'selected':c1,'seconds':round(time.monotonic()-started)}),flush=True)
            assert np.all(control>=0) and np.all(variant>=0) and np.all(fold_ids>=0)
            all_predictions.append({'seed':seed,'control':control,'variant':variant})
            data[['id','prompt_id','model']].assign(fold=fold_ids,control=np.asarray(labels)[control],
                            variant=np.asarray(labels)[variant]).to_csv(out/f'oof_seed{seed}.csv',index=False)
    correct0 = np.mean([p['control']==y for p in all_predictions],axis=0)
    correct1 = np.mean([p['variant']==y for p in all_predictions],axis=0)
    scores = [{'partition_seed':p['seed'],'control_oof_ba':float(balanced_accuracy_score(y,p['control'])),
                'variant_oof_ba':float(balanced_accuracy_score(y,p['variant']))} for p in all_predictions]
    result = {'method':mode,'per_partition_seed':scores,
              'control_mean_oof_ba':float(np.mean([r['control_oof_ba'] for r in scores])),
              'variant_mean_oof_ba':float(np.mean([r['variant_oof_ba'] for r in scores])),
              'paired_prompt_95_interval':paired_interval(data,correct0,correct1),
              'nonzero_intervention_folds':sum(r['variant']['strength']>0 for r in selections),
              'outer_models':len(selections),'seconds':time.monotonic()-started,
              'scope':protocol['scope'],'uncertainty':protocol['uncertainty']}
    result['delta']=result['variant_mean_oof_ba']-result['control_mean_oof_ba']
    per_class=[]
    for i,c in enumerate(labels):
        mask=y==i;per_class.append({'model':c,'support':int(mask.sum()),
            'control_recall_mean':float(correct0[mask].mean()),'variant_recall_mean':float(correct1[mask].mean()),
            'delta_recall':float((correct1-correct0)[mask].mean())})
    pd.DataFrame(per_class).to_csv(out/'per_class.csv',index=False)
    save_json(out/'comparison.json',result)
    save_json(out/'inner_selections.json',selections)
    print(json.dumps(result,indent=2),flush=True)
    return result


def predict_object(obj, texts):
    raw, extra = obj['views'].transform(texts)
    recipe = obj['recipe']
    X = representation(raw, extra, obj['reliability'], recipe['family'], recipe['strength'])
    return obj['classifier'].decision_function(X)


def evaluate_external(project, mode):
    project = Path(project)
    out = project/'outputs/research_20261108'/mode
    extpath = project/'outputs/research_20261108/external_snapshot/v006_cli_labeled.csv'
    manifest = json.loads((extpath.parent/'manifest.json').read_text())
    assert sha(extpath) == manifest['sha256']
    ext = pd.read_csv(extpath, keep_default_na=False)
    paths = sorted(out.glob('seed*_fold*.joblib'))
    protocol = json.loads((out/'protocol.json').read_text())
    assert len(paths) == len(protocol['partition_seeds'])*protocol['outer_folds']
    # Fixed rank averaging avoids choosing a score temperature on this corpus.
    ranks = {k:np.zeros((len(ext),18),dtype=float) for k in ['control','variant']}
    classes = None
    with threadpool_limits(limits=2):
        for path in paths:
            bundle = joblib.load(path); classes = bundle['labels']
            for key in ranks:
                scores = predict_object(bundle[key], ext.text)
                rank = np.argsort(np.argsort(scores,axis=1,kind='stable'),axis=1,kind='stable')/17.
                ranks[key] += rank / len(paths)
    predictions = {k:np.asarray(classes)[a.argmax(1)] for k,a in ranks.items()}
    correct0 = predictions['control'] == ext.model
    correct1 = predictions['variant'] == ext.model
    # Length variants of one subtopic remain in the same bootstrap block.
    blocks = ext.assign(prompt_id=ext.domain+':'+ext.subtopic)
    result = {'rows':len(ext),'represented_classes':len(manifest['models']),'candidate_classes':18,
              'control_ba_9_classes':float(np.mean([correct0[ext.model.eq(c)].mean() for c in manifest['models']])),
              'variant_ba_9_classes':float(np.mean([correct1[ext.model.eq(c)].mean() for c in manifest['models']])),
              'paired_subtopic_95_interval':paired_interval(blocks,correct0,correct1),
              'prediction_rule':'Mean normalized class ranks over ten outer models, fixed before external evaluation.',
              'limitations':'Synthetic domain shift diagnostic with nine represented labels and recorded identity limits; not the competition 18-class score. No tuning uses these outcomes.',
              'frozen_input_sha256':manifest['sha256']}
    result['delta']=result['variant_ba_9_classes']-result['control_ba_9_classes']
    ext[['id','prompt_id','domain','subtopic','model']].assign(control=predictions['control'],
                   variant=predictions['variant']).to_csv(out/'external_predictions.csv',index=False)
    areas=[]
    for domain in sorted(ext.domain.unique()):
        mask=ext.domain.eq(domain).to_numpy()
        areas.append({'domain':domain,'rows':int(mask.sum()),'control_ba_9_classes':float(correct0[mask].mean()),
                      'variant_ba_9_classes':float(correct1[mask].mean())})
    pd.DataFrame(areas).to_csv(out/'external_by_area.csv',index=False)
    save_json(out/'external_comparison.json',result)
    print(json.dumps(result,indent=2),flush=True)
    return result


def fit_temperature(logits, y):
    def objective(log_t):
        return log_loss(y,softmax(logits/np.exp(log_t),axis=1),labels=np.arange(logits.shape[1]))
    opt=minimize_scalar(objective,bounds=(-3.,2.),method='bounded')
    assert opt.success
    return float(np.exp(opt.x))


def fuse_probabilities(qwen, extra):
    ordered=np.sort(qwen,axis=1)
    margin=ordered[:,-1]-ordered[:,-2]
    gate=ANCHOR_BETA*np.clip(1.-margin/ANCHOR_MARGIN,0.,1.)
    result=(1.-gate[:,None])*qwen+gate[:,None]*extra
    assert np.allclose(result.sum(1),1.)
    return result


def run_anchor(project):
    project=Path(project);out=project/'outputs/research_20261108/fusion';out.mkdir(parents=True,exist_ok=True)
    original=pd.read_csv(project/'data/train.csv')
    labels=sorted(original.model.unique());mapping={c:i for i,c in enumerate(labels)}
    source=project/'outputs/augmentation_v004/qwen14b_paired'
    provenance=json.loads((source/'experiment.json').read_text())
    assert provenance['sha256']['data/train.csv']==sha(project/'data/train.csv')
    run=json.loads((source/'baseline/run.json').read_text())
    assert run['arm']=='baseline' and run['training_rows']==2159 and run['steps']==300
    with np.load(source/'baseline/validation_logits.npz',allow_pickle=False) as z:
        ids=z['ids'].copy();qlabels=z['labels'].copy();qlogits=z['logits'].copy()
    valid=original.set_index('id',drop=False).loc[ids].reset_index(drop=True)
    fit=original[~original.prompt_id.isin(valid.prompt_id.unique())].reset_index(drop=True)
    assert len(valid)==540 and len(fit)==2159 and set(fit.prompt_id).isdisjoint(valid.prompt_id)
    qlogits=qlogits[:,[list(qlabels).index(c) for c in labels]]
    qprob=softmax(qlogits.astype(float),axis=1)
    y=fit.model.map(mapping).to_numpy();yv=valid.model.map(mapping).to_numpy()
    protocol={'declared_utc':utcnow(),'qwen_logits_sha256':sha(source/'baseline/validation_logits.npz'),
              'qwen_training':'Official-only local baseline, 2159 rows; these 540 prompts and their rows were excluded.',
              'data_sha256':sha(project/'data/train.csv'),'beta':ANCHOR_BETA,'margin':ANCHOR_MARGIN,
              'selection':'Raw, stability and distortion selected on grouped inner development of the 2159 fit rows. Outer outcomes never choose the family or mixing rule.',
              'calibration':'One temperature per selected auxiliary classifier fitted only on inner development.',
              'scope':'Secondary comparison on a historically observed one-holdout Qwen component; not full ensemble or leaderboard.'}
    save_json(out/'protocol.json',protocol)
    with threadpool_limits(limits=2):
        c0,c1,detail=select_recipe(fit,y,'fusion',20261108)
        byid=fit.set_index('id',drop=False)
        small=byid.loc[detail['inner_fit_ids']].reset_index(drop=True)
        dev=byid.loc[detail['inner_dev_ids']].reset_index(drop=True)
        ys=small.model.map(mapping).to_numpy();yd=dev.model.map(mapping).to_numpy()
        scores0,_,_=fit_recipe(small,ys,dev,c0,'fusion',20261108)
        if c0==c1:scores1=scores0
        else:scores1,_,_=fit_recipe(small,ys,dev,c1,'fusion',20261108)
        t0,t1=fit_temperature(scores0,yd),fit_temperature(scores1,yd)
        s0,obj0,_=fit_recipe(fit,y,valid,c0,'fusion',20261108)
        if c0==c1:s1,obj1=s0,obj0
        else:s1,obj1,_=fit_recipe(fit,y,valid,c1,'fusion',20261108)
    p0=fuse_probabilities(qprob,softmax(s0/t0,axis=1));p1=fuse_probabilities(qprob,softmax(s1/t1,axis=1))
    predq,pred0,pred1=qprob.argmax(1),p0.argmax(1),p1.argmax(1)
    result={'qwen_ba':float(balanced_accuracy_score(yv,predq)),
            'qwen_plus_raw_ba':float(balanced_accuracy_score(yv,pred0)),
            'qwen_plus_selected_ba':float(balanced_accuracy_score(yv,pred1)),
            'selected_auxiliary':c1,'control_auxiliary':c0,
            'delta_vs_qwen':float(balanced_accuracy_score(yv,pred1)-balanced_accuracy_score(yv,predq)),
            'delta_vs_raw_fusion':float(balanced_accuracy_score(yv,pred1)-balanced_accuracy_score(yv,pred0)),
            'paired_prompt_interval_vs_qwen':paired_interval(valid,predq==yv,pred1==yv),
            'paired_prompt_interval_vs_raw_fusion':paired_interval(valid,pred0==yv,pred1==yv),
            'temperature_raw':t0,'temperature_selected':t1,'scope':protocol['scope']}
    save_json(out/'comparison.json',result);save_json(out/'inner_selection.json',detail)
    joblib.dump({'raw':obj0,'selected':obj1,'labels':labels,'temperature_raw':t0,'temperature_selected':t1,
                 'beta':ANCHOR_BETA,'margin':ANCHOR_MARGIN,'qwen_source':str(source)},out/'fusion_model.joblib',compress=3)
    np.savez_compressed(out/'probabilities.npz',ids=ids,labels=np.asarray(labels),qwen=qprob,raw=p0,selected=p1)
    valid[['id','prompt_id','model']].assign(qwen=np.asarray(labels)[predq],raw_fusion=np.asarray(labels)[pred0],
                   selected_fusion=np.asarray(labels)[pred1]).to_csv(out/'predictions.csv',index=False)
    print(json.dumps(result,indent=2),flush=True)
    return result


def plot_comparison(result, out):
    import matplotlib.pyplot as plt
    if 'qwen_ba' in result:
        names=['Qwen','Qwen + raw','Qwen + selected'];values=[result['qwen_ba'],result['qwen_plus_raw_ba'],result['qwen_plus_selected_ba']]
    else:
        names=['Control','Propuesta'];values=[result['control_mean_oof_ba'],result['variant_mean_oof_ba']]
    fig,ax=plt.subplots(figsize=(6.5,3.7));bars=ax.bar(names,np.array(values)*100,color=['#586b7b','#168573','#cf8b2f'][:len(names)])
    ax.set_ylabel('Balanced accuracy (%)');ax.set_ylim(0,max(values)*125)
    for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.6,f'{100*v:.2f}%',ha='center')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(Path(out)/'comparison.png',dpi=170);plt.show()
