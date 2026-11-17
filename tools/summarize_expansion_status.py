"""Read-only aggregation of active v006 direct and optional Poe collections."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import pandas as pd
from . import ROOT
from .augmentation_pilot import save, write_frame
from .data_registry import text_hash

COLLECTIONS = ['pilot_v006_six_areas', 'pilot_v006_poe']
BASELINE_COLLECTIONS = ['pilot_v004', 'pilot_v005_low']

def summary():
    frames, prior, issues, pending, progress = [], [], [], [], []
    for name in BASELINE_COLLECTIONS + COLLECTIONS:
        path = ROOT / 'data/augmentation' / name
        samples = path / 'samples.csv'
        if samples.exists():
            f = pd.read_csv(samples, keep_default_na=False)
            f['collection'] = name
            (frames if name in COLLECTIONS else prior).append(f)
        if name not in COLLECTIONS:
            continue
        for p in (path / 'blocked').glob('*.json'):
            r = json.loads(p.read_text())
            issues.append({'collection': name, 'model': p.stem, **r})
        for p in (path / 'requests').glob('*.json'):
            if not (path / 'responses' / p.name).exists():
                r = json.loads(p.read_text())
                pending.append({'collection': name, 'id': r['id'], 'model': r['model'],
                                'requested_at': r.get('requested_at')})
    fresh = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    previous = pd.concat(prior, ignore_index=True)
    assert fresh.id.is_unique
    assert not fresh.duplicated(['model', 'prompt_id']).any(), 'Overlapping accepted model/prompt pair'
    hashes = fresh.text.map(text_hash)
    assert hashes.is_unique and set(hashes).isdisjoint(previous.text.map(text_hash))
    assert fresh.model.eq(fresh.training_target).all()
    assert not fresh.label_status.eq('experimental_surrogate').any()
    models = sorted(pd.read_csv(ROOT / 'data/train.csv').model.unique())
    for m in models:
        own = fresh[fresh.model == m]
        progress.append({'model': m, 'planned_unique_cells': 240, 'new_accepted': len(own),
            'previous_active': int(previous.model.eq(m).sum()),
            'areas_covered': own.domain.nunique(),
            'distinct_subtopics': own[['domain','subtopic']].drop_duplicates().shape[0],
            'pending': sum(r['model'] == m for r in pending),
            'blocked_routes': sum(r['model'] == m for r in issues)})
    table = pd.DataFrame(progress)
    coverage = fresh.groupby(['model','domain']).agg(accepted=('id','size'),
                subtopics=('subtopic','nunique'), requested_lengths=('target_words','nunique')).reset_index()
    target = ROOT / 'reports/augmentation_v006_status.json'
    value = {'updated_utc': datetime.now(timezone.utc).isoformat(),
        'new_accepted': len(fresh), 'previous_active': len(previous),
        'combined_active': len(fresh) + len(previous),
        'planned_unique_model_prompt_cells': 4320,
        'fallback_note': 'Poe reuses the v006 prompt IDs; its planned cells are alternatives, not additional unique cells.',
        'per_model': progress, 'issues': issues, 'pending': pending,
        'sources': COLLECTIONS, 'evaluation_status': 'Not evaluated; v005 results remain unchanged.'}
    save(target, value)
    write_frame(ROOT / 'reports/augmentation_v006_model_counts.csv', table)
    write_frame(ROOT / 'reports/augmentation_v006_coverage.csv', coverage)
    return value

def collectors_active():
    base = ROOT / 'data/augmentation/pilot_v006_six_areas'
    if list(base.glob('.browser*.runner.lock')):
        return True
    if list((ROOT / 'data/augmentation/pilot_v006_poe').glob('.poe*.runner.lock')):
        return True
    lock_path = base / '.cli.runner.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        result = summary()
        active = collectors_active()
        print(json.dumps({'updated_utc': result['updated_utc'], 'new_accepted': result['new_accepted'],
                          'combined_active': result['combined_active'], 'collectors_active': active}), flush=True)
        if not args.watch or not active:
            break
        time.sleep(30)

if __name__ == '__main__':
    main()
