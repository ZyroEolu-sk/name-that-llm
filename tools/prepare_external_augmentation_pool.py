"""Separate public alternatives into a strict six-area set and a review pool.

No publisher model claim becomes independent provider verification. No source
weights derived from competition train are imported. Nothing trains a model.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
from . import ROOT
from .augmentation_pilot import save,write_frame
from .data_registry import text_hash

SOURCE=ROOT/'data/external/research_20261107'
OUT=ROOT/'data/external/augmentation_v006_alternatives'
AREAS={'philosophy':'philosophy','physics':'physics','mathematics':'mathematics',
       'biology':'biology','computer science':'computing','creative prose':'creative'}

def base_filter(frame,forbidden):
    text=frame.text.fillna('').astype(str)
    words=text.str.split().str.len()
    hashes=text.map(text_hash)
    mask=words.between(40,250)&~text.str.contains(r'[\r\n]',regex=True)&~hashes.isin(forbidden)
    return frame.loc[mask].copy()

def compatible(served,target):
    s=str(served).split('/')[-1].split('@')[0]
    return s==target or s.startswith(target+'-')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    official=pd.read_csv(ROOT/'data/train.csv');labels=set(official.model)
    files=[ROOT/'data/train.csv',ROOT/'data/test.csv']
    files += list((ROOT/'data/augmentation').glob('pilot_*/samples.csv'))
    forbidden={text_hash(t) for p in files for t in pd.read_csv(p).text}
    source_hashes={}

    prvsiyan=SOURCE/'prvsiyan__prvsiyans-extended-name-that-llm-dataset/passages_clean.csv'
    f=pd.read_csv(prvsiyan)
    f=f[f['split'].isin(['new','new2'])&f.domain.isin(AREAS)&f.source_prompt_id.isna()&f.model.isin(labels)].copy()
    f=f[[compatible(s,m) for s,m in zip(f.served_model_id,f.model)]]
    for flag in ['is_refusal','is_truncated','is_empty']:
        f=f[~f[flag].astype(str).str.lower().isin(['true','1','1.0'])]
    f=base_filter(f,forbidden)
    f['domain']=f.domain.map(AREAS)
    f['source_dataset']='prvsiyan/prvsiyans-extended-name-that-llm-dataset'
    f['source_id']=f.id
    f['source_split']=f['split']
    f['training_target']=f.model
    f['reported_generator_model']=f.served_model_id
    f['synthetic_prompt_group']='external:prvsiyan:'+f.prompt_id.astype(str)
    f['source_prompt_group']=''
    f['label_status']='experimental_publisher_served_model_record'
    f['identity_limitation']='Publisher recorded compatible served-model slug; not our independent provider verification.'
    f['source_license']='CC BY 4.0, as declared by publisher'
    f['text_sha256']=f.text.map(text_hash)
    f=f.drop_duplicates('text_sha256')
    f['id']='external_prvsiyan_'+f.id.astype(str)
    strict_cols=['id','text','model','training_target','reported_generator_model','prompt_id',
        'synthetic_prompt_group','source_prompt_group','domain','topic','target_words','prompt_sent','source_split',
        'source_dataset','source_id','label_status','identity_limitation','source_license',
        'provider_route','served_model_id','served_provider','reasoning_setting','reasoning_tokens','text_sha256']
    strict=f[strict_cols].copy()
    assert strict.model.nunique()==18 and set(strict.domain)==set(AREAS.values())
    write_frame(OUT/'six_area_candidates.csv',strict)
    strict.to_parquet(OUT/'six_area_candidates.parquet',index=False)
    source_hashes[str(prvsiyan.relative_to(ROOT))]=hashlib.sha256(prvsiyan.read_bytes()).hexdigest()

    pool_path=SOURCE/'crtproduction__name-that-llm-open-pool/ntl_open_pool.parquet'
    pool=pd.read_parquet(pool_path)
    pool=pool[pool.model.isin(labels)].copy()
    for flag in ['flag_train_prompt_regen','flag_near_train_prompt','flag_gemini37_routing_risk']:
        pool=pool[~pool[flag].astype(str).str.lower().isin(['true','1','1.0'])]
    pool=base_filter(pool,forbidden|set(strict.text_sha256))
    pool['text_sha256']=pool.text.map(text_hash)
    conflicts=pool.groupby('text_sha256').model.nunique()
    assert not conflicts.gt(1).any()
    pool=pool.drop_duplicates('text_sha256')
    pool['domain']=''
    pool['area_review_status']='unreviewed_not_an_additional_official_area'
    pool['label_status']='experimental_publisher_asserted_model'
    pool['identity_limitation']='Aggregated publisher model claim; independent served-version evidence not available here.'
    pool['source_id']=pool.id
    pool['training_target']=pool.model
    pool['reported_generator_model']=pool.model
    pool['served_model_id']=''
    prompt_table=pd.read_parquet(SOURCE/'crtproduction__name-that-llm-open-pool/prompts.parquet')
    assert prompt_table.prompt_canon.is_unique
    pool=pool.merge(prompt_table[['prompt_canon','prompt_text']],on='prompt_canon',how='left',validate='many_to_one')
    pool['id']='external_openpool_'+pool.id.astype(str)
    # Deliberately omit match_weight, max_cos_train and other train-derived scores.
    columns=['id','text','model','training_target','reported_generator_model','served_model_id',
        'domain','area_review_status','prompt_group','prompt_canon','prompt_text',
        'source_dataset','source_file','source_license','source_id','origin_hint','prompt_evidence',
        'flag_kb_proxy','label_status','identity_limitation','text_sha256']
    review=pool[columns].copy()
    review.to_parquet(OUT/'broad_review_pool.parquet',index=False)
    blocked=['gpt-5.5','kimi-k3','glm-5.3','gemini-3.7-flash','qwen3.8-max']
    review[review.model.isin(blocked)].to_parquet(OUT/'blocked_model_review_pool.parquet',index=False)
    source_hashes[str(pool_path.relative_to(ROOT))]=hashlib.sha256(pool_path.read_bytes()).hexdigest()
    assert set(strict.text_sha256).isdisjoint(review.text_sha256)
    counts=pd.DataFrame({'model':sorted(labels)})
    counts['six_area_candidates']=counts.model.map(strict.model.value_counts()).fillna(0).astype(int)
    counts['broad_review_only']=counts.model.map(review.model.value_counts()).fillna(0).astype(int)
    write_frame(OUT/'per_model.csv',counts)
    report={'updated_utc':datetime.now(timezone.utc).isoformat(),
        'six_area_candidate_rows':len(strict),'broad_review_rows':len(review),
        'blocked_model_review_rows':int(review.model.isin(blocked).sum()),
        'per_model':counts.to_dict('records'),'source_sha256':source_hashes,
        'source_urls':['https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset',
                       'https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool'],
        'filters':['40-250 words, one paragraph','official and own exact normalized overlaps removed',
            'strict set uses new/new2, declared six areas, no declared official ancestry, compatible served slug',
            'broad pool excludes explicit regeneration, near-official-prompt and routing-risk flags',
            'cross-source exact deduplication; no imported train-derived match weights'],
        'limits':['Not newly generated calls; not included in own accepted generation counts.',
            'Strict means filtering policy, not independently verified authorship.',
            'Broad pool area is unreviewed; it is not a six-area accepted training set.',
            'No exact overlap does not rule out shared prompts, paraphrases or undisclosed ancestry.',
            'No training or performance claim; freeze and re-audit against each experiment split before use.']}
    save(OUT/'manifest.json',report)
    save(ROOT/'reports/augmentation_v006_external_alternatives.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['per_model','source_sha256']},indent=2))

if __name__=='__main__':main()
