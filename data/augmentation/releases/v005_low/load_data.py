"""Verify the standalone release and prepare prompt-held-out training tables."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parent


def text_hash(text):
    return hashlib.sha256(re.sub(r'\s+', ' ', text).strip().casefold().encode()).hexdigest()


def verify(root=ROOT):
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        assert Path(name).name == name, 'Invalid release filename'
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, f'File changed: {name}'
    records = [json.loads(line) for line in (root / 'provenance.jsonl').read_text().splitlines() if line]
    evidence = {r['id']: r for r in records}
    assert len(evidence) == len(records) == 812
    prompts = pd.read_csv(root / 'prompts.csv').set_index('prompt_id')
    tables = {}
    for selection in ['active', 'evaluation']:
        data = pd.read_csv(root / (selection + '_samples.csv'))
        assert len(data) == manifest[selection + '_rows']
        assert data.id.is_unique and data.text.notna().all()
        assert data.model.eq(data.training_target).all() and not data.model.eq('gpt-5.5').any()
        assert data.text.map(text_hash).equals(data.text_sha256)
        assert data.text.map(text_hash).is_unique
        assert data.source_prompt_group.notna().all()
        assert data.text.str.split().str.len().between(40, 250).all()
        assert not data.text.str.contains(r'[\r\n]', regex=True).any()
        for row in data.to_dict('records'):
            record = evidence[row['provenance_id']]
            assert record['id'] == row['id']
            assert all(record[k] == row[k] for k in
                       ['model', 'training_target', 'prompt_id', 'source_prompt_group', 'text_sha256'])
            assert record['prompt'] == prompts.loc[row['prompt_id'], 'prompt']
        tables[selection] = data
    assert set(tables['evaluation'].id).issubset(set(tables['active'].id))
    a = tables['active'].set_index('id')
    assert a.loc[tables['evaluation'].id, 'text'].tolist() == tables['evaluation'].text.tolist()
    return manifest, tables


def prepare(official_train, dataset='evaluation', official_test=None, root=ROOT):
    manifest, tables = verify(root)
    extra = tables[dataset].copy()
    official = pd.read_csv(official_train)
    assert {'id', 'prompt_id', 'text', 'model'}.issubset(official.columns)
    assert official.id.is_unique and official[['text', 'model', 'prompt_id']].notna().all().all()
    assert set(extra.model).issubset(set(official.model))
    assert set(extra.source_prompt_group).issubset(set(official.prompt_id))
    assert set(extra.id).isdisjoint(set(official.id))
    forbidden = set(official.text.map(text_hash))
    if official_test is not None:
        test = pd.read_csv(official_test)
        forbidden.update(test.text.map(text_hash))
        assert set(extra.id).isdisjoint(set(test.id))
    assert set(extra.text.map(text_hash)).isdisjoint(forbidden)
    recipe = manifest['evaluation_recipe']
    fit_idx, valid_idx = next(GroupShuffleSplit(n_splits=1, test_size=recipe['test_size'],
        random_state=recipe['split_seed']).split(official, groups=official.prompt_id))
    fit, valid = official.iloc[fit_idx].copy(), official.iloc[valid_idx].copy()
    reserved = set(valid.prompt_id)
    kept = extra[~extra.source_prompt_group.isin(reserved)].copy()
    excluded = extra[extra.source_prompt_group.isin(reserved)].copy()
    assert set(fit.prompt_id).isdisjoint(reserved)
    assert set(kept.source_prompt_group).isdisjoint(reserved)
    for frame in [fit, valid]:
        frame['target'] = frame.model
        frame['sampling_group'] = 'official:' + frame.prompt_id
    kept['target'] = kept.model
    kept['sampling_group'] = 'augmented:' + kept.prompt_id
    report = {'dataset': dataset, 'official_fit_rows': len(fit), 'validation_rows': len(valid),
              'extra_total_rows': len(extra), 'extra_fit_rows': len(kept), 'extra_excluded_rows': len(excluded),
              'extra_fit_by_model': kept.model.value_counts().to_dict(),
              'validation_prompt_groups': sorted(reserved),
              'split_seed': recipe['split_seed'], 'test_size': recipe['test_size'], 'surrogate_rows': 0}
    # Enforce the published reference only when the original corpus shape matches.
    if len(official) == 2699 and official.prompt_id.nunique() == 150:
        assert len(fit) == 2159 and len(valid) == 540
        assert len(kept) == recipe[dataset + '_extra_fit_rows']
        assert len(excluded) == recipe[dataset + '_extra_excluded_rows']
    return {'fit_original': fit, 'validation': valid, 'extra_fit': kept,
            'excluded_by_source_group': excluded,
            'fit_augmented': pd.concat([fit, kept], ignore_index=True)}, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--dataset', choices=['active', 'evaluation'], default='evaluation')
    parser.add_argument('--official-train', type=Path)
    parser.add_argument('--official-test', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.verify_only:
        manifest, _ = verify()
        print(json.dumps({'verified': True, 'active_rows': manifest['active_rows'],
                          'evaluation_rows': manifest['evaluation_rows']}, indent=2))
        return
    if args.official_train is None or args.out is None:
        parser.error('--official-train and --out are required unless --verify-only is used')
    frames, report = prepare(args.official_train, args.dataset, args.official_test)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(args.out / (name + '.csv'), index=False)
    (args.out / 'split_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
