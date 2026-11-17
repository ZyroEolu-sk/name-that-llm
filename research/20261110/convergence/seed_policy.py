"""Scheduling policy mirrored in notebooks/convergencia/politica_repeticiones.ipynb."""
import datetime
import fcntl
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] if '__file__' in globals() else next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / 'reports/convergence_execution_20261110.json').exists())
PLAN_PATH = ROOT / 'reports/convergence_execution_20261110.json'
OUT = ROOT / 'outputs/ideas_convergence_v1'


def job_key(job):
    return job['condition'], job['arm'], job['seed']


def atomic_json(path, value):
    tmp = path.with_suffix('.seed_policy.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def apply_policy():
    """Remove only unstarted local repeats; preserve active and completed fits."""
    with (OUT / 'seed_policy.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = json.loads(PLAN_PATH.read_text())
        queue = json.loads((OUT / 'queue_state.json').read_text())
        active = job_key(queue['job']) if queue.get('status') == 'executing_notebook' else None
        results = {}
        for job in plan['jobs']:
            folder = OUT / job['condition'] / f"{job['arm']}_seed{job['seed']}"
            if (folder / 'complete.json').exists():
                result = json.loads((folder / 'complete.json').read_text())
                if result.get('stop_reason') == 'development_plateau':
                    results[job_key(job)] = result
        evidence = {}
        for condition, arm, seed in results:
            if arm == 'control' and condition not in ('all_splices', 'matched_repeated_originals'):
                continue
            if condition in ('all_splices', 'matched_repeated_originals'):
                variant, control = ('all_splices', 'control', seed), ('matched_repeated_originals', 'control', seed)
                comparison = ('splices_paired', 'control')
            else:
                variant, control = (condition, arm, seed), (condition, 'control', seed)
                comparison = (condition, arm)
            if variant in results and control in results:
                evidence.setdefault(comparison, {})[seed] = 100 * (
                    results[variant]['accuracy'] - results[control]['accuracy'])
        removed = []
        kept = []
        for job in plan['jobs']:
            key = job_key(job)
            comparison = ('splices_paired', 'control') if job['condition'] in (
                'all_splices', 'matched_repeated_originals') else key[:2]
            paired = evidence.get(comparison, {})
            mean = sum(paired.values()) / len(paired) if paired else None
            folder = OUT / job['condition'] / f"{job['arm']}_seed{job['seed']}"
            unstarted = not (folder / 'complete.json').exists() and not (folder / 'resume.pt').exists()
            if (job['host'] == 'local' and key != active and unstarted and mean is not None
                    and mean < 1.0 - 1e-10):
                removed.append(dict(job, status='cancelled_small_observed_gain',
                    cancellation_reason='User: do not repeat gains below 1 percentage point',
                    mean_paired_accuracy_gain_pp=mean, paired_seed_gains_pp=paired))
            else:
                kept.append(job)
        policy = dict(threshold_pp=1.0, comparison='mean paired accuracy gain within condition',
            minimum_completed_pairs=1, completed_pairs_require='development_plateau',
            preserve_active=True, preserve_remote_already_submitted=True,
            preserve_ordinary_controls=True, splice_controls_cancelled_with_variant=True,
            scope='Exploratory resource allocation using previously examined original holdout; not independent confirmation')
        if removed or plan.get('seed_repeat_policy') != policy:
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            plan['jobs'] = kept
            plan.setdefault('cancelled_jobs', []).extend(removed)
            plan.update(total=len(kept), local_fits=sum(j['host'] == 'local' for j in kept),
                        remote_fits=sum(j['host'] == 'kaggle' for j in kept), seed_repeat_policy=policy,
                        updated_utc=stamp)
            atomic_json(PLAN_PATH, plan)
            with (OUT / 'seed_policy_events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(utc=stamp, removed=removed, total=len(kept), policy=policy), ensure_ascii=False) + '\n')
        return plan
