"""Kaggle-only ATLAS timing/parity diagnostic, without author-label evaluation."""
from pathlib import Path
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from likelihood_refiner import find_base, find_bundle, sha256


def main():
    root = Path('/kaggle/input')
    assert root.is_dir(), 'Only execute on Kaggle.'
    out = Path('/kaggle/working/likelihood_perf')
    code = Path(__file__).parent
    official = [p for p in [root / 'competitions/name-that-llm', root / 'name-that-llm']
                if (p / 'train.csv').is_file()]
    assert len(official) == 1, official
    # Reading only these columns prevents accidental use of author labels.
    rows = pd.read_csv(official[0] / 'train.csv', usecols=['id', 'text'], dtype=str,
                       keep_default_na=False)
    assert len(rows) == 2699 and rows.id.is_unique
    base = find_base(root)
    _, bundle = find_bundle(root)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokens = tokenizer(rows.text.tolist(), truncation=False)['input_ids']
    lengths = np.array([len(item) for item in tokens])
    selected = np.argsort(-lengths, kind='stable')[:12]
    diagnostic = rows.iloc[selected].reset_index(drop=True)
    text_path = out / 'diagnostic_rows.csv'
    diagnostic.to_csv(text_path, index=False)
    labels = np.array(bundle['labels'])
    placeholder = out / 'uniform_api_placeholders.npz'
    np.savez_compressed(placeholder, ids=diagnostic.id.to_numpy(dtype=str), labels=labels,
                        probabilities=np.full((12, 18), 1 / 18, dtype=np.float64))
    del tokens, tokenizer
    report = {
        'status': 'running', 'purpose': 'runtime, GPU memory and probability parity only',
        'accuracy_evaluated': False, 'author_labels_read': False,
        'competition_submission_performed': False, 'execution': 'private Kaggle two T4 GPUs',
        'rows': 12, 'selection': '12 longest official texts by untruncated tokenizer length',
        'ids': diagnostic.id.tolist(), 'untruncated_token_lengths': lengths[selected].tolist(),
        'effective_token_lengths': np.minimum(lengths[selected], 512).tolist(),
        'input_sha256': sha256(text_path), 'configurations': {},
        'parity_rtol': 1e-3, 'parity_atol': 1e-4,
        'eligibility': 'all rows processed, no OOM retries, probability parity passes, fewer inference seconds',
    }
    summary_path = out / 'performance_summary.json'

    def save():
        summary_path.write_text(json.dumps(report, indent=2) + '\n')

    save()
    print('PERF_INPUT', json.dumps({k: report[k] for k in ['rows', 'untruncated_token_lengths', 'effective_token_lengths']}), flush=True)
    arrays = {}
    for name, batch_size, source_chunk in [('baseline_2x2', 2, 2), ('candidate_4x3', 4, 3)]:
        destination = out / name
        command = [sys.executable, '-u', str(code / 'likelihood_refiner.py'),
                   '--texts-csv', str(text_path), '--base-probabilities', str(placeholder),
                   '--output-dir', str(destination), '--budget-seconds', '1800',
                   '--batch-size', str(batch_size), '--source-chunk', str(source_chunk)]
        started = time.monotonic()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        with (out / f'{name}.log').open('w') as log:
            for line in process.stdout:
                print(name, line, end='', flush=True)
                log.write(line)
        returncode = process.wait()
        details = {'returncode': returncode, 'process_seconds': time.monotonic() - started,
                   'batch_size': batch_size, 'source_chunk': source_chunk}
        if returncode == 0:
            worker = json.loads((destination / 'atlas_report.json').read_text())
            details['worker'] = worker
            with np.load(destination / 'atlas_probabilities.npz', allow_pickle=False) as archive:
                assert archive['ids'].tolist() == diagnostic.id.tolist()
                assert archive['labels'].tolist() == labels.tolist()
                assert archive['probabilities'].shape == (12, 18)
                arrays[name] = archive['probabilities'].copy()
                details['all_processed'] = bool(archive['processed_mask'].all())
        report['configurations'][name] = details
        save()
        print('PERF_CONFIGURATION_COMPLETE', name, json.dumps(details), flush=True)
        if name == 'baseline_2x2' and returncode != 0:
            raise RuntimeError('The baseline configuration failed; cannot compare performance.')

    baseline = report['configurations']['baseline_2x2']
    candidate = report['configurations']['candidate_4x3']
    eligible = False
    if candidate['returncode'] == 0:
        a, b = arrays['baseline_2x2'], arrays['candidate_4x3']
        parity = bool(np.allclose(a, b, rtol=1e-3, atol=1e-4))
        base_time = baseline['worker']['batch_seconds_total']
        candidate_time = candidate['worker']['batch_seconds_total']
        comparison = {
            'max_absolute_probability_difference': float(np.abs(a - b).max()),
            'mean_absolute_probability_difference': float(np.abs(a - b).mean()),
            'probability_parity_passes': parity,
            'argmax_disagreements': int((a.argmax(1) != b.argmax(1)).sum()),
            'inference_speed_ratio_baseline_over_candidate': base_time / candidate_time,
            'baseline_inference_seconds': base_time, 'candidate_inference_seconds': candidate_time,
            'baseline_seconds_per_row': base_time / 12,
            'candidate_seconds_per_row': candidate_time / 12,
        }
        eligible = bool(parity and candidate['all_processed'] and baseline['all_processed']
                        and candidate['worker']['oom_retries'] == 0
                        and baseline['worker']['oom_retries'] == 0 and candidate_time < base_time)
        report['comparison'] = comparison
    report.update(status='complete', candidate_configuration_eligible=eligible,
                  recommended_configuration='candidate_4x3' if eligible else 'baseline_2x2')
    save()
    assert not Path('/kaggle/working/submission.parquet').exists()
    print('PERFORMANCE_COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
