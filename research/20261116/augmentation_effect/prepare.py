"""Freeze published augmentation and the existing matched control, without training."""
from collections import Counter
from datetime import datetime, timezone
import hashlib,json,re,runpy,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/augmentation_effect_v1'
SOURCE=Path(__file__).parent
CONTROL=ROOT/'outputs/screening_qwen_combo_v1/many8_mean'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def norm(t):return re.sub(r'\s+',' ',t).strip().casefold()
def main():
    if (OUT/'frozen.json').exists():
        f=json.loads((OUT/'frozen.json').read_text())
        for name,h in f['files_sha256'].items():assert digest(OUT/name)==h
        print(json.dumps({'already_frozen':True,'augmentation_rows':f['augmentation_rows']}));return
    OUT.mkdir(parents=True,exist_ok=True)
    control_protocol=json.loads((CONTROL/'protocol.json').read_text())
    parent=json.loads((CONTROL.parent/'protocol.json').read_text())
    audit=json.loads((CONTROL/'final_audit.json').read_text())
    assert audit['passed'] and audit['zero_dev_and_holdout_exposure']
    assert digest(CONTROL/'encoder/selected.pt')==audit['selected_sha256']
    assert digest(CONTROL/'holdout_predictions.npz')==audit['predictions_sha256']
    assert digest(ROOT/'research/20261115/screening/qwen_combo.py')==control_protocol['code_sha256']
    original=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False)
    assert digest(ROOT/'data/train.csv')==parent['data_sha256']
    batches=[];sources=[];provenance=[];prompts=[]
    for state in ['augmentation_publisher','augmentation_v008_publisher']:
        published=json.loads((ROOT/'outputs/shared'/state/'last_pushed.json').read_text())
        assert published['remote_verified']
        folder=Path(published['snapshot']);runpy.run_path(str(folder/'load_data.py'))['verify'](folder)
        dest=OUT/'published_snapshots'/state
        assert not dest.exists(),'Incomplete preparation: review existing copy before retry'
        shutil.copytree(folder,dest)
        rows=pd.read_csv(dest/'samples.csv',dtype=str,keep_default_na=False)
        batches.append(rows)
        provenance.extend(json.loads(line) for line in (dest/'provenance.jsonl').read_text().splitlines())
        prompts.append(pd.read_csv(dest/'prompts.csv',dtype=str,keep_default_na=False))
        sources.append({'state':state,'commit':published['commit'],'rows':len(rows),'manifest_sha256':digest(dest/'manifest.json')})
    pool=pd.concat(batches,ignore_index=True)
    assert pool.id.is_unique and not pool.duplicated(['model','prompt_id']).any()
    assert pool.text.map(norm).is_unique
    reserved_groups=set(original.loc[original.id.isin(parent['partitions']['dev']+parent['partitions']['holdout']),'prompt_id'])
    official_hashes=set(original.text.map(norm))|set(pd.read_csv(ROOT/'data/test.csv',dtype=str).text.map(norm))
    rejected={}
    for row in pool.to_dict('records'):
        reasons=[]
        if row['label_status']=='experimental_platform_selected_bot':reasons.append('poe_excluded')
        if row['source_prompt_group'] in reserved_groups:reasons.append('reserved_source_prompt')
        if norm(row['text']) in official_hashes:reasons.append('official_text_duplicate')
        assert row['model']==row['training_target'] and row['model'] in parent['labels']
        if reasons:rejected[row['id']]=reasons
    # Predeclared label-blind lexical screen against every official text, not selection by score.
    official=original.text.tolist()+pd.read_csv(ROOT/'data/test.csv',dtype=str).text.tolist()
    vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(5,5),min_df=1,dtype=np.float32)
    a=vectorizer.fit_transform(official)
    b=vectorizer.transform(pool.text)
    nearest=[]
    for start in range(0,len(pool),128):
        scores=(b[start:start+128]@a.T).toarray()
        for j,values in enumerate(scores):
            ix=int(values.argmax());v=float(values[ix]);rid=pool.id.iloc[start+j]
            if v>=.95:
                rejected.setdefault(rid,[]).append('official_char5_cosine_ge_0.95')
                nearest.append({'id':rid,'cosine':v,'official_row_index':ix})
    kept=pool.loc[~pool.id.isin(rejected)].sort_values(['source_batch','model','prompt_id']).reset_index(drop=True)
    assert len(kept)>0 and set(kept.source_prompt_group)=={''}
    assert set(kept.prompt_id).isdisjoint(original.prompt_id)
    kept.to_csv(OUT/'augmentation.csv',index=False)
    original.to_csv(OUT/'original.csv',index=False)
    pp=pd.concat(prompts,ignore_index=True);assert pp.prompt_id.is_unique
    pp.to_csv(OUT/'prompts.csv',index=False)
    ids=set(kept.id)
    (OUT/'provenance.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in provenance if r['id'] in ids))
    save(OUT/'excluded.json',{'rows':rejected,'near_official':nearest,'near_duplicate_rule':'char5 TF-IDF cosine >=0.95, fixed before labels/performance; not proof of thematic independence'})
    (OUT/'control').mkdir(exist_ok=True)
    for name in ['protocol.json','encoder/complete.json','encoder/development.npz','holdout_predictions.npz','final_audit.json']:
        target=OUT/'control'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(CONTROL/name,target)
    frozen=dict(utc=datetime.now(timezone.utc).isoformat(),sources=sources,augmentation_rows=len(kept),excluded_rows=len(rejected),
        rows_by_model=dict(Counter(kept.model)),rows_by_identity=dict(Counter(kept.label_status)),rows_by_source=dict(Counter(kept.source_batch)),
        labels=parent['labels'],partitions=parent['partitions'],original_data_sha256=parent['data_sha256'],
        control_dir=str(CONTROL.relative_to(ROOT)),control_checkpoint_sha256=audit['selected_sha256'],
        control_source_sha256=control_protocol['code_sha256'],control_lora=control_protocol['lora'],
        base_provenance=json.loads((ROOT/'outputs/augmentation_v004/base_provenance.json').read_text()),
        selection='Development only; both new arms selected and sealed before loading holdout probabilities.',
        policy={'arms':['natural','balanced'],'seed':44,'steps':300,'batch':16,'original_per_step':8,'synthetic_per_step':8,
                'balanced':'Uniform authors among those with accepted synthetic rows; no surrogates for missing authors.',
                'loss':'Same fixed original-fit inverse-frequency weights as control; never recomputed from synthetic class counts.',
                'budget':'Equal optimizer steps/examples (4800), not equal original exposure, epochs, tokens or wall time.',
                'baseline_reused':True,'automatic_expansion':False,'development_expansion_threshold_pp':1.0},
        limitations=['Historical development and holdout; exploratory single seed.','300 steps is a pilot, not a convergence claim.',
                     'Identity/configuration of non-Claude rows remains experimental; no claim of identical competition snapshots.',
                     'Synthetic and original texts can share themes despite exact-prompt and lexical filters.'])
    frozen['files_sha256']={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='frozen.json'}
    save(OUT/'frozen.json',frozen)
    print(json.dumps({k:frozen[k] for k in ['augmentation_rows','excluded_rows','rows_by_model','rows_by_identity','rows_by_source']}))
if __name__=='__main__':main()
