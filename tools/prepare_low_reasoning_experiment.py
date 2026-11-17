"""Freeze low-reasoning replacements and package the paired Kaggle experiment."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd

from . import ROOT
from . import regenerate_low_reasoning as generation
from .evaluate_qwen_augmentation import CFG, LABELS, split_data

OUT = ROOT / 'outputs/augmentation_v005_low/qwen14b_paired'
INPUT = ROOT / 'outputs/augmentation_v005_low/kaggle_input'
NOTEBOOK = ROOT / 'notebooks/kaggle/augmentation_v005_low'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    manifest = generation.export()
    assert not manifest['pending_requests'], 'Generation still has pending calls'
    low = pd.read_csv(generation.OUT / 'samples.csv')
    assert len(low) and low.model.eq(low.training_target).all()
    assert set(low.model) == set(generation.MODELS), 'Need accepted direct samples for all nine replacement models'
    assert low.requested_reasoning_effort.eq('low').all()
    # Keep precisely the other providers used in v004, not the later browser
    # additions: changing them would confound the replacement experiment.
    original_extra = pd.read_csv(generation.FROZEN)
    retained = original_extra[~original_extra.model.str.startswith(('claude-', 'gpt-'))].copy()
    assert len(retained) == 296
    extra = pd.concat([retained, low], ignore_index=True)
    assert extra.model.eq(extra.training_target).all()
    train, test = pd.read_csv(ROOT / 'data/train.csv'), pd.read_csv(ROOT / 'data/test.csv')
    fit, valid, admitted, excluded = split_data(train, extra, test)
    assert not admitted.training_target.eq('gpt-5.5').any()
    assert len(fit) == 2159 and len(valid) == 540
    OUT.mkdir(parents=True, exist_ok=True)
    INPUT.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.mkdir(parents=True, exist_ok=True)
    frames = {'fit_original': fit, 'validation': valid, 'extra_fit': admitted,
              'excluded_by_source_group': excluded,
              'fit_augmented': pd.concat([fit, admitted], ignore_index=True)}
    for name, frame in frames.items():
        frame.to_csv(OUT / (name + '.csv'), index=False)
    extra.to_csv(OUT / 'samples_evaluated.csv', index=False)
    report = {'schema': 'ntl-qwen-low-reasoning-v1', 'config': CFG, 'labels': LABELS,
              'original_fit_rows': len(fit), 'validation_rows': len(valid),
              'validation_prompt_groups': sorted(valid.prompt_id.unique()),
              'extra_rows_total': len(extra), 'extra_fit_rows': len(admitted),
              'excluded_rows': len(excluded), 'excluded_source_groups': sorted(excluded.source_prompt_group.unique()),
              'extra_fit_by_class': admitted.target.value_counts().to_dict(), 'surrogate_fit_rows': 0,
              'prepared_sha256': {name: sha(OUT / (name + '.csv')) for name in frames},
              'sha256': {'data/train.csv': sha(ROOT / 'data/train.csv'),
                         'data/test.csv': sha(ROOT / 'data/test.csv'),
                         'new_direct_low_samples': sha(generation.OUT / 'samples.csv'),
                         'frozen_previous_samples': sha(generation.FROZEN)},
              'local_precision': 'NF4, FP16 compute on T4, FP32 trainables, paged AdamW8bit',
              'scope': 'Fresh Qwen3-14B 27-layer QLoRA component; official-only control versus unchanged v004 browser data plus new direct-author low-effort CLI samples.',
              'comparison': 'Same official split, initialization, hardware precision and 300 successful updates; proxy GPT-5.5 augmentation removed in the new arm.',
              'causal_limit': 'Versus v004, both reasoning and response realizations change, and 46 surrogate training targets are removed. This does not identify reasoning as the sole cause.',
              'generation_manifest': manifest,
              'primary_score': 'Plain-head balanced accuracy on 540 official held-out samples.'}
    write(OUT / 'experiment.json', report)
    # Use the exact source that produced v004, retaining its T4 FP16 scaler
    # adaptation. The remote launcher applies the same checked AMP retry patch.
    with zipfile.ZipFile(ROOT / 'outputs/augmentation_v004/kaggle_input/experiment_payload.zip') as old:
        source = old.read('tools/evaluate_qwen_augmentation.py')
    relative = OUT.relative_to(ROOT)
    with zipfile.ZipFile(INPUT / 'experiment_payload.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('tools/evaluate_qwen_augmentation.py', source)
        for name in [*frames, 'experiment']:
            suffix = '.json' if name == 'experiment' else '.csv'
            archive.write(OUT / (name + suffix), str(relative / (name + suffix)))
        archive.write(OUT / 'samples_evaluated.csv', str(relative / 'samples_evaluated.csv'))
    write(INPUT / 'dataset-metadata.json', {
        'title': 'NTL private low reasoning v005 inputs',
        'id': 'shengkaizhu/ntl-private-augmentation-v005-low-inputs',
        'licenses': [{'name': 'other'}],
        'description': 'Private paired reasoning replacement experiment. Direct model labels, no GPT-5.5 substitutes, official prompt-group holdout. No credentials.'})
    launcher = (ROOT / 'notebooks/kaggle/augmentation_v004/run_experiment.py').read_text()
    launcher = launcher.replace('outputs/augmentation_v004/qwen14b_paired',
                                'outputs/augmentation_v005_low/qwen14b_paired')
    (NOTEBOOK / 'run_experiment.py').write_text(launcher)
    metadata = json.loads((ROOT / 'notebooks/kaggle/augmentation_v004/kernel-metadata.json').read_text())
    metadata.update(id='shengkaizhu/ntl-qwen14b-augmentation-v005-low',
                    title='NTL Qwen14B Augmentation v005 Low Reasoning',
                    dataset_sources=['shengkaizhu/ntl-private-augmentation-v005-low-inputs'])
    write(NOTEBOOK / 'kernel-metadata.json', metadata)
    handoff = {'phase': 'prepared', 'updated_utc': datetime.now(timezone.utc).isoformat(),
               'kernel': metadata['id'], 'private_dataset': metadata['dataset_sources'][0],
               'kernel_directory': str(NOTEBOOK.relative_to(ROOT)),
               'input_directory': str(INPUT.relative_to(ROOT)), 'payload_sha256': sha(INPUT / 'experiment_payload.zip'),
               'cohort': {k: report[k] for k in ['original_fit_rows', 'validation_rows', 'extra_fit_rows', 'excluded_rows']},
               'proxy_rows': 0, 'comparison_limit': report['causal_limit']}
    write(ROOT / 'reports/augmentation_v005_low_kaggle_handoff.json', handoff)
    print(json.dumps(handoff, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
