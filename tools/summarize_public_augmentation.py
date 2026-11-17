"""Audit coverage, direct provenance fields, exact overlap and basic format."""
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd

from . import ROOT
from .audit_external_data_sources import OUT, REPORT

TABLES = {
    'crtproduction/name-that-llm-open-pool': 'ntl_open_pool.parquet',
    'prvsiyan/prvsiyans-extended-name-that-llm-dataset': 'passages_clean.csv',
    'enaimaan/ntl-openai-generated-responses': 'train.parquet',
    'danielandresmiranda/ntl-openrouter-glm-kimi': 'ntl_openrouter_glm_kimi.csv',
    'zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations': 'ntl_proxy_generations.csv',
    'kilupy/ntl-claude-family-passages': 'ntl_claude_family_passages.parquet',
    'kilupy/ntl-18-model-corpus': 'ntl_18model_passages.parquet',
    'zeminglii/ntl-own-exact-route-generations': 'passages.csv',
    'olegzholobov/name-that-llm-response-corpus': 'external_short_wide.parquet',
}


def digest(text):
    return hashlib.sha256(' '.join(str(text).split()).casefold().encode()).hexdigest()


def truth(series):
    return series.astype(str).str.lower().isin(['true', '1', '1.0'])


def normalize_model(value):
    return str(value).split('/')[-1].split('@')[0]


def main():
    official = pd.read_csv(ROOT / 'data/train.csv')
    valid = pd.read_csv(ROOT / 'outputs/augmentation_v005_low/qwen14b_paired/validation.csv')
    labels = set(official.model)
    train_hash = set(official.text.map(digest))
    valid_hash = set(valid.text.map(digest))
    own = pd.concat([pd.read_csv(ROOT / p) for p in [
        'data/augmentation/pilot_v004/samples.csv', 'data/augmentation/pilot_v005_low/samples.csv']], ignore_index=True)
    own_hash = set(own.text.map(digest))
    summaries, per_class, source_hashes, hash_labels = [], [], {}, {}
    for ref, name in TABLES.items():
        path = OUT / ref.replace('/', '__') / name
        frame = pd.read_parquet(path) if path.suffix == '.parquet' else pd.read_csv(path)
        if 'text' not in frame:
            columns = sorted(labels.intersection(frame.columns))
            frame = frame.melt(id_vars=['id', 'prompt'], value_vars=columns,
                               var_name='model', value_name='text').dropna(subset=['text'])
        frame = frame.copy()
        frame['text'] = frame.text.fillna('').astype(str)
        hashes = frame.text.map(digest)
        words = frame.text.str.split().str.len()
        paragraphs = ~frame.text.str.strip().str.contains(r'[\r\n]', regex=True)
        overlap = hashes.isin(train_hash)
        flags = pd.Series(False, index=frame.index)
        exclusions = {}
        if 'split' in frame:
            flagged = frame['split'].eq('train_regen')
            exclusions['explicit_train_regen_rows'] = int(flagged.sum())
            flags |= flagged
        for field in ['flag_train_prompt_regen', 'flag_near_train_prompt', 'flag_gemini37_routing_risk']:
            if field in frame:
                flagged = truth(frame[field]); exclusions[field] = int(flagged.sum()); flags |= flagged
        eligible = frame.model.isin(labels) & words.between(40, 250) & paragraphs & ~overlap & ~flags
        metadata_path = path.parent / 'dataset-metadata.json'
        info = json.loads(metadata_path.read_text()); info = info.get('info', info)
        record = {'ref': ref, 'file': str(path.relative_to(ROOT)), 'rows': len(frame),
                  'per_model': frame.model.value_counts().to_dict(), 'distinct_models': frame.model.nunique(),
                  'length_40_250_rows': int(words.between(40, 250).sum()),
                  'single_paragraph_rows': int(paragraphs.sum()),
                  'normalized_unique_texts': int(hashes.nunique()),
                  'internal_duplicate_rows': int(hashes.duplicated().sum()),
                  'normalized_exact_official_overlap_rows': int(overlap.sum()),
                  'normalized_exact_holdout_overlap_rows': int(hashes.isin(valid_hash).sum()),
                  'normalized_exact_own_active_overlap_rows': int(hashes.isin(own_hash).sum()),
                  'basic_format_and_explicit_flag_eligible_rows': int(eligible.sum()),
                  'exclusions': exclusions, 'licenses_declared_in_metadata': info.get('licenses'),
                  'provenance_columns': [c for c in frame.columns if any(k in c.lower() for k in
                      ['reason', 'think', 'provider', 'served', 'model_seen', 'source', 'route', 'prompt', 'setting'])]}
        if 'split' in frame:
            record['split_counts'] = frame['split'].value_counts().to_dict()
        for c in ['reasoning', 'setting', 'route', 'provider_route', 'response_license', 'source_license']:
            if c in frame:
                record[c + '_counts'] = frame[c].value_counts(dropna=False).head(25).to_dict()
        if 'reasoning_setting' in frame:
            # Preserve protocols without printing a unique token-count string per row.
            settings = frame.reasoning_setting.fillna('missing').str.replace(r'; observed:.*$', '', regex=True)
            record['reasoning_protocol_counts'] = settings.value_counts().head(20).to_dict()
        for token_col in ['reasoning_tokens', 'think_tokens']:
            if token_col in frame:
                record[token_col + '_by_model'] = {}
                for model, group in frame.groupby('model'):
                    values = pd.to_numeric(group[token_col], errors='coerce')
                    record[token_col + '_by_model'][model] = {
                        'reported': int(values.notna().sum()), 'positive': int(values.gt(0).sum()),
                        'median': float(values.median()) if values.notna().any() else None}
        served = next((c for c in ['served_model_id', 'model_seen', 'openrouter_model'] if c in frame), None)
        if served:
            values = frame[served].fillna('').map(normalize_model)
            matches = pd.Series([value == target or value.startswith(target + '-')
                                 for value, target in zip(values, frame.model)], index=frame.index)
            present = frame[served].notna() & frame[served].astype(str).ne('')
            record['served_model_field'] = served
            record['served_label_compatible_rows'] = int((present & matches).sum())
            record['served_label_missing_rows'] = int((~present).sum())
            record['served_label_mismatch_rows'] = int((present & ~matches).sum())
        group_col = next((c for c in ['prompt_canon', 'cv_group', 'prompt_group', 'prompt_id', 'id'] if c in frame), None)
        if group_col:
            sizes = frame.groupby(group_col).model.nunique()
            record['prompt_group_field'] = group_col
            record['prompt_groups'] = len(sizes)
            record['groups_with_all_18_labels'] = int(sizes.eq(18).sum())
            record['groups_with_all_five_claude_labels'] = int(
                frame[frame.model.str.startswith('claude-')].groupby(group_col).model.nunique().eq(5).sum())
        for model in sorted(labels):
            m = frame.model.eq(model)
            per_class.append({'source': ref, 'model': model, 'rows': int(m.sum()),
                              'basic_eligible_rows': int((m & eligible).sum())})
        source_hashes[ref] = set(hashes)
        for h, model in zip(hashes, frame.model):
            hash_labels.setdefault(h, set()).add(model)
        summaries.append(record)
        print(json.dumps({'source': ref, 'rows': len(frame), 'models': frame.model.nunique(),
                          'basic_eligible': int(eligible.sum()), 'train_overlap': int(overlap.sum()),
                          'exclusions': exclusions}), flush=True)
    overlap_table = []
    refs = list(TABLES)
    for i, ref in enumerate(refs):
        for other in refs[i + 1:]:
            overlap_table.append({'source_a': ref, 'source_b': other,
                                  'shared_normalized_texts': len(source_hashes[ref] & source_hashes[other])})
    pd.DataFrame(per_class).to_csv(REPORT / 'per_model_coverage.csv', index=False)
    pd.DataFrame(overlap_table).to_csv(REPORT / 'cross_source_overlap.csv', index=False)
    result = {'sources': summaries, 'source_count': len(summaries),
              'unique_normalized_texts_across_sources': len(hash_labels),
              'texts_with_conflicting_author_labels': sum(len(v) > 1 for v in hash_labels.values()),
              'cross_source_overlap': overlap_table,
              'limitations': ['Basic eligibility is a format/explicit-flag screen, not acceptance for training.',
                              'Exact-overlap checks do not establish absence of paraphrase or shared-prompt leakage.',
                              'Source model and generation claims are not independently verified server records.',
                              'Open Pool aggregates other releases: never sum their row counts or merge without deduplication.',
                              'Open Pool match_weight uses official training text; recompute from fit prompts only for holdout experiments.'],
              'used_in_current_experiment': False}
    (REPORT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'sources': len(summaries), 'unique_texts': len(hash_labels),
                      'conflicting_texts': result['texts_with_conflicting_author_labels']}, indent=2))


if __name__ == '__main__':
    main()
