"""Wait for generation, freeze inputs, run private Kaggle comparison, fetch results."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from . import ROOT
from . import regenerate_low_reasoning as generation

KAGGLE = '/home/sheng/venvs/ml/bin/kaggle'
KERNEL = 'shengkaizhu/ntl-qwen14b-augmentation-v005-low-reasoning'
OUT = ROOT / 'outputs/augmentation_v005_low'


def call(args):
    print('Running: ' + ' '.join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True)


def main(prepare_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / '.campaign.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while True:
        generation_lock = (generation.OUT / '.runner.lock').open('a')
        try:
            fcntl.flock(generation_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            m = json.loads((generation.OUT / 'manifest.json').read_text())
            print(json.dumps({'phase': 'generating', 'accepted': m['accepted_rows'],
                              'planned': 504, 'blocked': m['blocked']}, ensure_ascii=False), flush=True)
            generation_lock.close()
            time.sleep(45)
            continue
        else:
            generation_lock.close()
            break
    manifest = generation.export()
    assert not manifest['pending_requests'], 'Pending calls require inspection; no remote launch'
    assert all(r['accepted'] > 0 for r in manifest['counts']), 'A replacement model has no accepted data'
    # Every job must have an outcome, unless its provider has explicitly blocked.
    plan = json.loads((generation.OUT / 'plan.json').read_text())
    assert all((generation.OUT / 'responses' / (j['id'] + '.json')).exists()
               or j['model'] in manifest['blocked'] for j in plan['jobs'])
    payload = OUT / 'kaggle_input/experiment_payload.zip'
    if prepare_only or not payload.exists():
        call([sys.executable, '-B', '-m', 'tools.prepare_low_reasoning_experiment'])
    if prepare_only:
        print(json.dumps({'phase': 'ready_for_remote_approval',
                          'input_directory': 'outputs/augmentation_v005_low/kaggle_input',
                          'handoff': 'reports/augmentation_v005_low_kaggle_handoff.json'}), flush=True)
        return
    approval = json.loads((ROOT / 'reports/augmentation_v005_remote_approval.json').read_text())
    assert approval['status'] == 'explicitly_approved_by_user', 'Remote upload requires explicit user approval after automatic review rejection'
    assert hashlib.sha256(payload.read_bytes()).hexdigest() == approval['payload_sha256'], 'Prepared payload changed after approval'
    dataset = 'shengkaizhu/ntl-private-augmentation-v005-low-inputs'
    state = subprocess.run([KAGGLE, 'datasets', 'status', dataset], cwd=ROOT, capture_output=True, text=True)
    if state.returncode:
        call([KAGGLE, 'datasets', 'create', '-p', 'outputs/augmentation_v005_low/kaggle_input'])
    while True:
        state = subprocess.run([KAGGLE, 'datasets', 'status', dataset], cwd=ROOT, capture_output=True, text=True, check=True)
        if state.stdout.strip().splitlines()[-1].strip().lower() == 'ready':
            break
        print('Waiting for private dataset indexing: ' + state.stdout.strip(), flush=True)
        time.sleep(15)
    call([KAGGLE, 'kernels', 'push', '-p', 'notebooks/kaggle/augmentation_v005_low'])
    report = ROOT / 'reports/augmentation_v005_low_kaggle_handoff.json'
    status = json.loads(report.read_text())
    status['phase'] = 'launched'
    status['url'] = 'https://www.kaggle.com/code/' + KERNEL
    report.write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
    while True:
        result = subprocess.run([KAGGLE, 'kernels', 'status', KERNEL], cwd=ROOT,
                                capture_output=True, text=True, check=True)
        text = result.stdout + result.stderr
        print(text.strip(), flush=True)
        if 'COMPLETE' in text or 'ERROR' in text or 'CANCEL' in text:
            break
        time.sleep(45)
    call([KAGGLE, 'kernels', 'output', KERNEL, '-p', 'outputs/augmentation_v005_low/kaggle_results',
          '--file-pattern', r'(^comparison\.json$|^per_class\.csv$|/complete\.json$|/run\.json$|/experiment\.json$|/validation_logits\.npz$|/paired_predictions\.csv$)',
          '--page-size', '200'])
    status['phase'] = 'remote_complete' if 'COMPLETE' in text else 'remote_failed'
    status['results_directory'] = 'outputs/augmentation_v005_low/kaggle_results'
    report.write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n')
    assert 'COMPLETE' in text, text
    comparison = json.loads((OUT / 'kaggle_results/comparison.json').read_text())
    call([sys.executable, '-B', '-m', 'tools.summarize_low_reasoning_results'])
    print(json.dumps({'phase': 'complete', 'comparison': comparison}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Freeze and package locally; do not upload or launch')
    main(parser.parse_args().prepare_only)
