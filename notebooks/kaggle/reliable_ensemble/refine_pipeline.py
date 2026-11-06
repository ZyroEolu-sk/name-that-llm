"""Original domain adaptation and uncertainty-weighted likelihood refinement.

Run only inside a private Kaggle notebook. The historical Target60 members are
retained as the control; no official-training predictions from final-fit neural
checkpoints are used to select weights or claim held-out accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax

from run_pipeline import balanced_probabilities, checked_scores, exact_file, official_directory
from train_svc import LABELS, predict


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_probability(path, ids):
    with np.load(path, allow_pickle=False) as archive:
        assert archive['ids'].tolist() == ids, 'Probability row order changed'
        labels = archive['labels'].tolist()
        assert len(labels) == len(LABELS) and set(labels) == set(LABELS)
        probabilities = archive['probabilities'][:, [labels.index(x) for x in LABELS]].astype(np.float64)
        mask = archive['processed_mask'].astype(bool) if 'processed_mask' in archive else None
    assert probabilities.shape == (len(ids), len(LABELS))
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    if mask is not None:
        assert mask.shape == (len(ids),)
    return probabilities, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--output-dir', type=Path, default=Path('/kaggle/working/reliable_ensemble'))
    parser.add_argument('--domain-share', type=float, default=.5)
    parser.add_argument('--atlas-max-share', type=float, default=.18)
    parser.add_argument('--atlas-margin', type=float, default=.4)
    parser.add_argument('--total-budget-seconds', type=float, default=8 * 3600)
    args = parser.parse_args()
    assert Path('/kaggle/input').is_dir(), 'Execute this pipeline only on Kaggle.'
    assert 0 <= args.domain_share <= 1 and 0 <= args.atlas_max_share <= .25
    assert 0 < args.atlas_margin < 1
    started = time.monotonic()
    root, out = args.input_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).parent
    official = official_directory(root)
    train_csv, test_csv = official / 'train.csv', official / 'test.csv'
    test = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    ids = test.id.tolist()
    assert len(test) and test.id.is_unique and test.text.str.strip().ne('').all()

    # This is our verified previous notebook, unchanged, including its exact
    # cache hashes. Hidden input always invalidates the three-row sample cache.
    svc_report_path = exact_file(root, 'svc_report.json')
    resume_root = svc_report_path.parent
    if resume_root.name == 'svc':
        resume_root = resume_root.parent
    subprocess.run([
        sys.executable, '-u', str(code / 'run_pipeline.py'),
        '--input-dir', str(root), '--output-dir', str(out / 'base'),
        '--resume-root', str(resume_root),
    ], check=True)
    old_svc = checked_scores(out / 'base/svc/svc_test_logits.npz', ids, 'logits')
    neural = checked_scores(out / 'base/neural/neural_scores.npz', ids, 'log_scores')
    old_logp = np.log(np.clip(softmax(old_svc, axis=1), 1e-9, 1))
    joint = neural + old_logp
    control_raw = softmax(joint, axis=1)
    control = balanced_probabilities(control_raw) if len(test) >= 50 else control_raw

    domain_report, domain_used = None, False
    if args.domain_share > 0:
        domain_reports = list(root.rglob('experiment_report.json'))
        assert len(domain_reports) == 1, 'Attach exactly one private domain-SVC experiment'
        domain_report = json.loads(domain_reports[0].read_text())
        assert domain_report['status'] == 'completed', 'Domain experiment did not complete'
        assert domain_report['input_sha256']['train'] == digest(train_csv)
        assert domain_report['input_sha256']['public_pool'] == digest(exact_file(root, 'pool_v4.parquet'))
        domain_used = bool(domain_report['final_model_trained'])
    if domain_used:
        assert domain_report['selected_candidate']
        assert domain_report['comparison'][domain_report['selected_candidate']]['eligible']
        assert domain_report['reload_verified']
        model_path = domain_reports[0].parent / 'domain_svc_model.joblib'
        assert digest(model_path) == domain_report['model_sha256']
        model = joblib.load(model_path)
        assert model['labels'] == LABELS
        domain_scores = predict(model, test.text.tolist())
        domain_logp = np.log(np.clip(softmax(domain_scores, axis=1), 1e-9, 1))
        joint = neural + (1 - args.domain_share) * old_logp + args.domain_share * domain_logp
        np.savez_compressed(out / 'domain_test_logits.npz', logits=domain_scores,
                            ids=np.array(ids), labels=np.array(LABELS))
        del model
    proposal = softmax(joint, axis=1)
    np.savez_compressed(out / 'likelihood_input.npz', probabilities=proposal,
                        ids=np.array(ids), labels=np.array(LABELS))
    budget = args.total_budget_seconds - (time.monotonic() - started) - 300
    assert budget >= 600, 'Insufficient time for a verified likelihood refinement'
    subprocess.run([
        sys.executable, '-u', str(code / 'likelihood_refiner.py'),
        '--input-dir', str(root), '--texts-csv', str(test_csv),
        '--base-probabilities', str(out / 'likelihood_input.npz'),
        '--output-dir', str(out / 'atlas'), '--budget-seconds', str(budget),
        '--margin', str(args.atlas_margin),
    ], check=True)
    likelihood, processed = checked_probability(out / 'atlas/atlas_probabilities.npz', ids)
    assert processed is not None
    top = np.sort(proposal, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    # Smooth, bounded refinement: the pre-likelihood ensemble retains at least
    # 82% of each row before global balancing. This is not a fitted OOF weight.
    weight = args.atlas_max_share * np.clip(1 - margin / args.atlas_margin, 0, 1)
    weight *= processed
    mixture = (1 - weight[:, None]) * proposal + weight[:, None] * likelihood
    probabilities = balanced_probabilities(mixture) if len(test) >= 50 else mixture
    labels = np.array(LABELS)
    result = pd.DataFrame({'id': ids, 'model': labels[probabilities.argmax(1)]})
    assert result.id.is_unique and result.model.isin(LABELS).all()
    assert result.id.tolist() == test.id.tolist()
    result.to_parquet('/kaggle/working/submission.parquet', index=False)
    result.to_parquet(out / 'predictions.parquet', index=False)
    np.savez_compressed(out / 'ensemble_probabilities.npz', probabilities=probabilities,
                        raw_probabilities=mixture, control_probabilities=control,
                        domain_probabilities=proposal, atlas_weights=weight,
                        ids=np.array(ids), labels=labels)
    atlas_report = json.loads((out / 'atlas/atlas_report.json').read_text())
    report = {
        'status': 'complete', 'execution': 'Kaggle only', 'is_private': True,
        'competition': 'name-that-llm', 'rows': len(test), 'labels': LABELS,
        'reference_submission': 57571546, 'reference_public_score': .626,
        'own_public_score': None, 'full_ensemble_held_out_accuracy': None,
        'domain_component_used': domain_used,
        'domain_share': args.domain_share if domain_used else 0.,
        'domain_experiment': domain_report,
        'atlas_max_share': args.atlas_max_share, 'atlas_margin': args.atlas_margin,
        'atlas_weight_mean': float(weight.mean()), 'atlas': atlas_report,
        'changed_labels_vs_best_control': int((probabilities.argmax(1) != control.argmax(1)).sum()),
        'grouping': 'Historical 0.85 retained; wider clustering was not adopted after its precision audit.',
        'weight_selection': 'Fixed before submission; no official-training neural logits used for tuning.',
        'limitations': [
            'SVC prompt validation concerns only that component, not the complete ensemble.',
            'Public neural and ATLAS checkpoints saw all official training labels.',
            'External-pool cosine filtering does not certify external prompt independence.',
            'Equal soft class-mass balancing is an inherited heuristic.',
            'Budget-limited likelihood coverage is recorded; unprocessed rows retain the pre-likelihood mixture before global balancing.',
        ],
        'train_sha256': digest(train_csv), 'test_sha256': digest(test_csv),
        'source_sha256': {p.name: digest(p) for p in sorted(code.glob('*.py'))},
        'seconds': time.monotonic() - started,
        'competition_submission_performed_by_notebook': False,
    }
    (out / 'run_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print('RELIABLE_ENSEMBLE_COMPLETE', json.dumps({k: report[k] for k in [
        'rows', 'domain_component_used', 'changed_labels_vs_best_control', 'seconds']}), flush=True)
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
