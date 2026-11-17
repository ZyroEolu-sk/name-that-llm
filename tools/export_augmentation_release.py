"""Export the active synthetic data with a minimal, shareable provenance ledger."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from . import ROOT
from .data_registry import text_hash

DEST = ROOT / 'data/augmentation/releases/v005_low'
DOMAINS = {'game_theory': 'mathematics', 'data_science': 'computing',
           'language_cosmos': 'creative', 'vestibular_system': 'biology',
           'heat_death': 'creative', **{d: d for d in
           ['physics', 'biology', 'mathematics', 'computing', 'philosophy', 'creative']}}
SUBTOPICS = {'game_theory': 'nash_equilibrium', 'data_science': 'data_science_community',
             'language_cosmos': 'language_extinction_cosmos', 'vestibular_system': 'semicircular_canals',
             'heat_death': 'universe_heat_death', 'physics': 'cooper_pairs_superconductivity',
             'biology': 'ribosome_translation', 'mathematics': 'imaginary_numbers_rotation',
             'computing': 'conway_game_of_life', 'philosophy': 'hume_induction',
             'creative': 'generation_ship_morning'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / 'data/augmentation/pilot_v004/samples.csv',
               ROOT / 'data/augmentation/pilot_v005_low/samples.csv']
    frames = []
    for path in sources:
        frame = pd.read_csv(path)
        frame['source_batch'] = path.parent.name
        frames.append(frame)
    active = pd.concat(frames, ignore_index=True)
    snapshot_path = ROOT / 'outputs/augmentation_v005_low/qwen14b_paired/samples_evaluated.csv'
    snapshot = pd.read_csv(snapshot_path)
    assert len(active) == 812 and len(snapshot) == 800
    assert active.id.is_unique and active.text.map(text_hash).is_unique
    assert active.model.eq(active.training_target).all()
    assert set(snapshot.id).issubset(set(active.id))
    by_id = active.set_index('id')
    for r in snapshot.to_dict('records'):
        assert by_id.loc[r['id'], 'text'] == r['text']
        assert by_id.loc[r['id'], 'model'] == r['model']
    provenance = []
    for row in active.to_dict('records'):
        record = json.loads((ROOT / row['evidence_file']).read_text())
        assert record['disposition'] == 'accepted' and record['model'] == row['model']
        assert record['text_sha256'] == row['text_sha256'] == text_hash(row['text'])
        gp = record.get('generation_parameters') or {}
        settings = record.get('settings') or {}
        provenance.append({'id': row['id'], 'source_batch': row['source_batch'],
            'prompt_id': row['prompt_id'], 'source_prompt_group': row['source_prompt_group'],
            'prompt': record['prompt'], 'model': row['model'], 'training_target': row['training_target'],
            'label_status': row['label_status'], 'source_label_status': row['source_label_status'],
            'text_sha256': row['text_sha256'], 'generated_at': record.get('generated_at'),
            'interface': record.get('interface'), 'route': record.get('route'),
            'source_host': urlparse(record.get('conversation_url', '')).hostname,
            'provider': record.get('provider'), 'response_model': record.get('response_model'),
            'configured_models': record.get('configured_models'),
            'canonical_models': record.get('canonical_models'),
            'model_usage_models': record.get('model_usage_models'),
            'usage_providers': record.get('usage_providers'),
            'selected_model': record.get('selected_model'),
            'reasoning': {'requested_effort': gp.get('requested_reasoning_effort', gp.get('effort')),
                          'configured_efforts': record.get('configured_efforts'),
                          'observed_selector_text': settings.get('thinking_level'),
                          'effective_server_budget': None},
            'generation_settings': {k: settings[k] for k in
                ['temperature', 'tools', 'search_web', 'account_plan', 'parameters', 'mode'] if k in settings},
            'application_system_prompt': gp.get('system_prompt'),
            'identity_limitation': record.get('identity_limitation'),
            'source_record_sha256': sha(ROOT / row['evidence_file'])})
    (DEST / 'provenance.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in provenance))
    active['domain'] = active.topic.map(DOMAINS)
    active['subtopic'] = active.topic.map(SUBTOPICS)
    active['provenance_id'] = active.id
    active['evidence_file'] = 'provenance.jsonl'
    active['is_in_frozen_evaluation'] = active.id.isin(set(snapshot.id))
    active = active.sort_values(['source_batch', 'model', 'prompt_id']).reset_index(drop=True)
    active.to_csv(DEST / 'active_samples.csv', index=False)
    evaluation = active.set_index('id').loc[snapshot.id].reset_index()
    evaluation.to_csv(DEST / 'evaluation_samples.csv', index=False)
    prompts = pd.read_csv(ROOT / 'data/augmentation/pilot_v004/prompts.csv')
    prompts['domain'] = prompts.topic.map(DOMAINS)
    prompts['subtopic'] = prompts.topic.map(SUBTOPICS)
    prompts.to_csv(DEST / 'prompts.csv', index=False)
    active.groupby(['model', 'source_batch', 'domain'], dropna=False).size().reset_index(
        name='rows').to_csv(DEST / 'coverage.csv', index=False)
    manifest = {'schema_version': 1, 'release_id': 'v005_low',
                'exported_utc': datetime.now(timezone.utc).isoformat(),
                'active_rows': 812, 'evaluation_rows': 800, 'models_with_extra_data': 17,
                'missing_extra_model': 'gpt-5.5', 'surrogate_rows': 0,
                'source_batches': {'pilot_v004': 308, 'pilot_v005_low': 504},
                'active_rows_by_model': active.model.value_counts().to_dict(),
                'official_train_or_test_texts_included': False,
                'raw_cli_rollouts_included': False,
                'source_files_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sources + [snapshot_path]},
                'evaluation_recipe': {'splitter': 'GroupShuffleSplit', 'group': 'prompt_id',
                    'split_seed': 20261023, 'test_size': .2,
                    'exclude_extra_if': 'source_prompt_group belongs to official held-out prompt_ids',
                    'official_fit_rows': 2159, 'official_validation_rows': 540,
                    'evaluation_extra_fit_rows': 654, 'evaluation_extra_excluded_rows': 146,
                    'active_extra_fit_rows': 665, 'active_extra_excluded_rows': 147},
                'class_label': 'model', 'provenance_join_key': 'id == provenance_id',
                'identity_statuses': active.label_status.value_counts().to_dict(),
                'official_domains': sorted(set(DOMAINS.values())),
                'versions_at_export': {m: importlib.metadata.version(m) for m in ['pandas', 'scikit-learn']},
                'files_sha256': {p.name: sha(p) for p in sorted(DEST.iterdir())
                                 if p.is_file() and p.name != 'manifest.json'}}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'release': str(DEST), 'active_rows': 812, 'evaluation_rows': 800,
                      'provenance_records': len(provenance), 'files': sorted(manifest['files_sha256'])}, indent=2))


if __name__ == '__main__':
    main()
