"""Prepare a small, six-area public-data candidate for review, not training."""
import hashlib
import json

import pandas as pd

from . import ROOT
from .audit_external_data_sources import OUT, REPORT
from .summarize_public_augmentation import digest

DOMAINS = {'physics': 'physics', 'biology': 'biology', 'mathematics': 'mathematics',
           'philosophy': 'philosophy', 'computer science': 'computing', 'creative prose': 'creative'}


def main():
    path = OUT / 'prvsiyan__prvsiyans-extended-name-that-llm-dataset/passages_clean.csv'
    source = pd.read_csv(path)
    official = pd.read_csv(ROOT / 'data/train.csv')
    labels = set(official.model)
    # Use independently written "new" prompts only. In particular exclude
    # reconstructed official prompts even when a released file is named clean.
    eligible = source[source['split'].eq('new') & source.domain.isin(DOMAINS)].copy()
    words = eligible.text.str.split().str.len()
    eligible = eligible[words.between(40, 250) & ~eligible.text.str.contains(r'[\r\n]', regex=True)]
    eligible['official_area'] = eligible.domain.map(DOMAINS)
    counts = eligible.groupby('prompt_id').model.nunique()
    complete = set(counts[counts.eq(18)].index)
    panels = eligible[eligible.prompt_id.isin(complete)][['prompt_id', 'official_area']].drop_duplicates()
    chosen = []
    for area in sorted(DOMAINS.values()):
        options = panels[panels.official_area.eq(area)].sort_values('prompt_id')
        assert len(options) >= 10, (area, len(options))
        chosen.extend(options.sample(10, random_state=20261107).prompt_id)
    candidate = eligible[eligible.prompt_id.isin(chosen)].sort_values(['official_area', 'prompt_id', 'model'])
    assert len(candidate) == 1080 and candidate.model.value_counts().eq(60).all()
    assert candidate.official_area.value_counts().eq(180).all()
    assert candidate.groupby('prompt_id').model.apply(set).map(lambda x: x == labels).all()
    known = set(official.text.map(digest))
    assert set(candidate.text.map(digest)).isdisjoint(known)
    assert candidate.text.map(digest).is_unique
    assert candidate.source_prompt_id.isna().all(), 'Unexpected declared prompt ancestry'
    candidate['source_dataset'] = 'prvsiyan/prvsiyans-extended-name-that-llm-dataset'
    candidate['identity_evidence'] = 'publisher_served_model_record; compatible label checked, not independent server verification'
    dest = OUT / 'review_candidate_prvsiyan_six_areas.csv'
    candidate.to_csv(dest, index=False)
    report = {'candidate': str(dest.relative_to(ROOT)), 'rows': len(candidate),
              'source': 'https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset',
              'source_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'candidate_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
              'prompts': 60, 'models': 18, 'rows_per_model': 60, 'prompts_per_official_area': 10,
              'rows_per_official_area': 180, 'seed': 20261107,
              'filters': ['split=new only', 'six official areas only', 'complete 18-label prompt panels',
                          '40-250 words, one paragraph', 'no normalized exact official overlaps', 'unique normalized texts'],
              'in_current_training': False,
              'limitations': ['This is a review candidate, not an established performance gain.',
                              'Served labels are publisher records, not our independent API verification.',
                              'Exact overlap absence does not rule out semantic prompt overlap.']}
    (REPORT / 'review_candidate.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
