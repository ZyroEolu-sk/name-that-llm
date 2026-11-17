"""Freeze active generation batches and screen them using the historical protocol."""
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1'
OLD = ROOT / 'outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1'
BASE = ROOT / 'outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1'
BATCHES = ['pilot_v004', 'pilot_v005_low', 'pilot_v006_six_areas',
           'pilot_v006_poe', 'pilot_v007_six_areas_low']
AREAS = ['philosophy', 'physics', 'mathematics', 'biology', 'computing', 'creative']
ALLOWED = {'provider_metadata_verified', 'experimental_configured_model',
           'experimental_ui_selected_model', 'experimental_platform_selected_model'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_hash(text):
    return hashlib.sha256(re.sub(r'\s+', ' ', text).strip().casefold().encode()).hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'snapshot_manifest.json').exists():
        result = json.loads((OUT / 'snapshot_manifest.json').read_text())
        assert sha(OUT / 'accepted_augmentation.csv') == result['accepted_sha256']
        return result
    protocol = json.loads((BASE / 'protocol.json').read_text())
    official = pd.read_csv(ROOT / 'data/train.csv', dtype=str)
    assert sha(ROOT / 'data/train.csv') == protocol['train_sha256']
    by_id = official.set_index('id', drop=False)
    fit = by_id.loc[protocol['partitions']['fit']]
    reserved = by_id.loc[protocol['partitions']['dev'] + protocol['partitions']['holdout']]
    reserved_groups = set(reserved.prompt_id)
    all_labels = set(official.model)
    forbidden_hashes = {text_hash(t) for t in official.text}
    test = pd.read_csv(ROOT / 'data/test.csv', dtype=str)
    forbidden_hashes.update(text_hash(t) for t in test.text)
    forbidden_ids = set(official.id) | set(test.id)
    snapshots = {}; generated = []; planned = []; evidence = []; rejected = []; candidates = []
    seen_hashes = set(); seen_pairs = set()
    # v005 documents area/subtopic assignments for the same historical v004 prompts.
    mappings = {}
    for batch in BATCHES:
        source = ROOT / 'data/augmentation' / batch
        dest = OUT / 'sources' / batch
        dest.mkdir(parents=True, exist_ok=True)
        for name in ['samples.csv', 'plan.json']:
            if not (dest / name).exists():
                (dest / name).write_bytes((source / name).read_bytes())
        snapshots[batch] = {name: sha(dest / name) for name in ['samples.csv', 'plan.json']}
    v5 = json.loads((OUT / 'sources/pilot_v005_low/plan.json').read_text())
    mappings = {j['prompt_id']: j for j in v5['jobs']}
    for batch in BATCHES:
        dest = OUT / 'sources' / batch
        samples = pd.read_csv(dest / 'samples.csv', dtype=str, keep_default_na=False)
        plan = json.loads((dest / 'plan.json').read_text())
        jobs = {(j['model'], j['prompt_id']): j for j in plan['jobs']}
        for j in plan['jobs']:
            if j['model'] != j.get('training_target', j['model']):
                continue
            meta = mappings.get(j['prompt_id'], {}) if batch == 'pilot_v004' else j
            planned.append(dict(model=j['model'], prompt_id=j['prompt_id'],
                                domain=meta.get('domain', ''), batch=batch))
        for row in samples.to_dict('records'):
            row['source_batch'] = batch
            job = jobs.get((row['model'], row['prompt_id']))
            if batch == 'pilot_v004':
                meta = mappings.get(row['prompt_id'], {})
                row['domain'] = meta.get('domain', '')
                row['subtopic'] = meta.get('subtopic', row['topic'])
                row['area_assignment_source'] = 'v005 plan for identical historical instruction'
            generated.append(row.copy())
            reasons = []
            if job is None: reasons.append('missing_planned_job')
            if row['model'] not in all_labels or row['model'] != row['training_target']:
                reasons.append('proxy_or_unknown_label')
            if row['label_status'] not in ALLOWED: reasons.append('unapproved_identity_status')
            if row.get('domain') not in AREAS: reasons.append('unknown_area')
            ancestors = set(filter(None, row.get('source_prompt_group', '').replace(';', ',').split(',')))
            if job:
                if 'source_prompt_group' not in job: reasons.append('unrecorded_ancestry')
                ancestors.update(filter(None, str(job.get('source_prompt_group', '')).replace(';', ',').split(',')))
            if ancestors & reserved_groups: reasons.append('reserved_ancestor_prompt')
            digest = text_hash(row['text']); pair = (row['model'], row['prompt_id'])
            if digest != row['text_sha256']: reasons.append('text_hash_mismatch')
            if digest in forbidden_hashes or row['id'] in forbidden_ids: reasons.append('official_overlap')
            if digest in seen_hashes or pair in seen_pairs: reasons.append('duplicate_augmentation')
            if not 40 <= len(row['text'].split()) <= 250: reasons.append('outside_official_length_range')
            path = ROOT / row['evidence_file']
            if not path.is_file(): reasons.append('missing_evidence')
            else:
                raw = path.read_bytes(); ev = json.loads(raw)
                if ev.get('text') != row['text']: reasons.append('evidence_text_mismatch')
                if ev.get('model') != row['model'] or ev.get('training_target', row['model']) != row['model']:
                    reasons.append('evidence_label_mismatch')
                if job and ev.get('prompt') != job.get('prompt'): reasons.append('instruction_mismatch')
                if job and batch != 'pilot_v004' and any(row.get(k) != str(job.get(k)) for k in ['domain', 'subtopic']):
                    reasons.append('plan_metadata_mismatch')
                evidence.append(dict(id=row['id'], source_batch=batch, evidence_file=row['evidence_file'],
                    evidence_sha256=hashlib.sha256(raw).hexdigest(), evidence=ev,
                    source_prompt_groups=sorted(ancestors), label_status=row['label_status'],
                    requested_reasoning_effort=row.get('requested_reasoning_effort', 'unknown'),
                    observed_reasoning_effort=row.get('observed_reasoning_effort', 'unknown')))
            if reasons:
                rejected.append(dict(id=row['id'], model=row['model'], prompt_id=row['prompt_id'], reasons=';'.join(reasons)))
            else:
                candidates.append(row); seen_hashes.add(digest); seen_pairs.add(pair)
    initial = pd.DataFrame(candidates).fillna('')
    vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2, dtype=np.float32)
    vectorizer.fit(fit.text.tolist())
    reference = vectorizer.transform(reserved.text.tolist())
    similarities = []
    for start in range(0, len(initial), 256):
        matrix = vectorizer.transform(initial.text.iloc[start:start+256]) @ reference.T
        similarities.extend(np.asarray(matrix.max(axis=1).toarray()).ravel().tolist())
    initial['max_reserved_text_similarity'] = similarities
    blocked = set(initial.loc[initial.max_reserved_text_similarity >= .35, 'prompt_id'])
    # Preserve all prior exclusions, even if a source row is no longer active.
    blocked.update(json.loads((OLD / 'snapshot_manifest.json').read_text())['blocked_prompt_groups'])
    for row in initial[initial.prompt_id.isin(blocked)].to_dict('records'):
        rejected.append(dict(id=row['id'], model=row['model'], prompt_id=row['prompt_id'], reasons='prompt_group_flagged_by_reserved_text_overlap'))
    accepted = initial[~initial.prompt_id.isin(blocked)].sort_values(['prompt_id', 'model']).reset_index(drop=True)
    assert accepted.id.is_unique and not accepted.duplicated(['model', 'prompt_id']).any()
    accepted.to_csv(OUT / 'accepted_augmentation.csv', index=False)
    pd.DataFrame(rejected).to_csv(OUT / 'rejections.csv', index=False)
    keep = set(accepted.id)
    with (OUT / 'provenance.jsonl').open('w') as f:
        for ev in evidence:
            if ev['id'] in keep: f.write(json.dumps(ev, ensure_ascii=False) + '\n')
    ix = pd.MultiIndex.from_product([sorted(all_labels), AREAS], names=['model', 'domain'])
    coverage = pd.DataFrame(index=ix)
    for name, df in [('planned_unique_cells', pd.DataFrame(planned).drop_duplicates(['model','prompt_id'])),
                     ('generated', pd.DataFrame(generated)), ('accepted', accepted)]:
        coverage[name] = df.groupby(['model', 'domain']).size().reindex(ix, fill_value=0)
    coverage['distinct_subtopics'] = accepted.groupby(['model','domain']).subtopic.nunique().reindex(ix, fill_value=0)
    coverage.reset_index().to_csv(OUT / 'coverage.csv', index=False)
    accepted.assign(words=accepted.text.str.split().str.len()).groupby('model').words.describe().to_csv(OUT / 'lengths.csv')
    previous = pd.read_csv(OLD / 'accepted_augmentation.csv', dtype=str)
    result = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), sources=snapshots,
        accepted_sha256=sha(OUT / 'accepted_augmentation.csv'), original_train_sha256=sha(ROOT / 'data/train.csv'),
        base_protocol_sha256=sha(BASE / 'protocol.json'), previous_protocol_sha256=sha(OLD / 'protocol.json'),
        generated_rows=len(generated), accepted_rows=len(accepted), rejected_rows=len(rejected),
        previous_pool=len(previous), added_ids=len(keep-set(previous.id)), previous_ids_excluded=sorted(set(previous.id)-keep),
        by_model=accepted.model.value_counts().to_dict(), by_area=accepted.domain.value_counts().to_dict(),
        identity_counts=accepted.label_status.value_counts().to_dict(), blocked_prompt_groups=sorted(blocked),
        reserved_groups=sorted(reserved_groups), lexical_screen_threshold=.35,
        limitation='Historical holdout already inspected in prior research; exploratory, not fresh confirmation. Experimental identities remain experimental.')
    save(OUT / 'snapshot_manifest.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))
