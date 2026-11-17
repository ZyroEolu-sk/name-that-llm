"""Persistent, paced recovery of the declared v006 generation plan.

The user's later retry authorization is recorded separately from immutable plans.
Accepted results and uncertain intents are never archived or resent. Quota
probes are daily, transient failures back off, and access/manual barriers are
reported rather than bypassed. No purchases or alternative model identities.
"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd
from . import ROOT
from .augmentation_pilot import save
from .summarize_expansion_status import summary
from .reviewed_pending import reviewed_pending, reviewed_block

NATIVE = ROOT / 'data/augmentation/pilot_v006_six_areas'
POE = ROOT / 'data/augmentation/pilot_v006_poe'
STATE = ROOT / 'reports/augmentation_v006_retry_state.json'
POLICY = ROOT / 'data/augmentation/v006_retry_policy.json'
STOP = ROOT / 'data/augmentation/v006_retry.stop'
LOGS = ROOT / 'outputs/augmentation_v006_retries'
FORMATS = {'word_count_out_of_range', 'word_count_outside_40_250',
           'not_single_paragraph', 'title_like_start', 'heading_or_list', 'duplicate_text'}

def utcnow():
    return datetime.now(timezone.utc)

def iso(value):
    return value.isoformat()

def timestamp(value, default):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc)
    except (ValueError, AttributeError):
        return default

def classify(block):
    text = json.dumps(block, ensure_ascii=False).casefold()
    if block.get('backend_completion_unknown') or block.get('pending_id'):
        return 'inspect_pending', None
    if any(x in text for x in ['verification', 'captcha', 'slider']):
        return 'manual_verification', None
    if any(x in text for x in ['not supported', 'unsupported', 'invalid model']):
        return 'access_change_required', None
    if any(x in text for x in ['insufficient', 'free quota', 'daily_model_limit',
                               'daily limit', 'used all your credits', 'out of points']):
        return 'quota_wait', 24 * 3600
    if any(x in text for x in ['rate limit', 'rate_limit', '429', 'too many requests']):
        return 'rate_limit_backoff', 15 * 60
    if any(x in text for x in ['capacity', 'too many people', 'overload', '503', 'internal error', '500', "model isn't available right now"]):
        return 'capacity_backoff', 5 * 60
    if any(x in text for x in ['permiso denegado', 'permission denied', '403']):
        return 'permission_backoff', 15 * 60
    if block.get('submitted') is False:
        return 'preflight_backoff', 2 * 60
    reasons = block.get('reason', [])
    if isinstance(reasons, list) and reasons and set(reasons) <= FORMATS:
        return 'format_backoff', 2 * 60
    return 'review_required', None

def retry_delay(block, failure_streak, model, policy):
    """Prioritize capacity recovery without shortening quotas or provider waits."""
    category, delay = classify(block)
    if delay is None:
        return None
    cap = 2 * 3600
    if category == 'capacity_backoff' and model in policy.get('priority_models', []):
        requested_cap = policy.get('priority_capacity_max_seconds', cap)
        if isinstance(requested_cap, int) and requested_cap >= delay:
            cap = min(cap, requested_cap)
    backoff = delay if category == 'quota_wait' else min(delay * 2 ** min(failure_streak, 8), cap)
    provider_after = block.get('retry_after_seconds')
    if isinstance(provider_after, (float, int)):
        backoff = max(backoff, provider_after)
    return backoff

def pending(directory, model):
    return [p.stem for p in (directory / 'requests').glob(model + '__*.json')
            if not (directory / 'responses' / p.name).exists()]

def archive_failed(directory, job_id, reason, at):
    """Move only a KNOWN rejected attempt, including reusable CLI raw paths."""
    response_path = directory / 'responses' / (job_id + '.json')
    if not response_path.exists():
        raise ValueError('No known outcome; cannot archive or resend: ' + job_id)
    record = json.loads(response_path.read_text())
    if record.get('disposition') != 'rejected' or record.get('backend_completion_unknown'):
        raise ValueError('Accepted or uncertain response cannot be replayed: ' + job_id)
    history = directory / 'attempt_history' / job_id
    history.mkdir(parents=True, exist_ok=True)
    dest = history / ('retry_' + at.strftime('%Y%m%dT%H%M%S%fZ'))
    dest.mkdir()
    artifacts = [directory / kind / (job_id + '.json') for kind in ['requests','responses','raw']]
    artifacts += list((directory / 'raw' / record['model']).glob(record['prompt_id'] + '.attempt*.jsonl'))
    relocation = []
    for source in artifacts:
        if not source.is_file():
            continue
        relative = source.relative_to(directory)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        source.rename(target)
        relocation.append({'original': str(relative), 'archived': str(target.relative_to(directory)), 'sha256': digest})
    save(dest / 'archive_manifest.json', {'utc': iso(at), 'reason': reason,
        'authorization': 'User requested continued attempts until working, then other means.',
        'artifacts': relocation})
    return dest

def release_known_failure(directory, model, block, at):
    if set(pending(directory, model)) - reviewed_pending(directory, model):
        raise ValueError('Pending call requires inspection: ' + model)
    job_id = block.get('failed_id') or block.get('failed_job')
    if job_id:
        destination = archive_failed(directory, job_id, block.get('reason'), at)
    elif block.get('submitted') is False:
        destination = directory / 'attempt_history' / model / ('preflight_' + at.strftime('%Y%m%dT%H%M%S%fZ'))
        destination.mkdir(parents=True)
        save(destination / 'retry_basis.json', {'utc': iso(at), 'reason': 'Confirmed unsubmitted preflight; retry authorized.'})
    else:
        raise ValueError('Block has no confirmed replayable outcome: ' + model)
    source = directory / 'blocked' / (model + '.json')
    source.rename(destination / 'blocked.json')

def normalize_failure_reason(record):
    reasons = record.get('reasons', [])
    return [r for r in reasons if not r.startswith('provider_error:')]

def remaining_jobs(directory, model, accepted):
    plan = json.loads((directory / 'plan.json').read_text())
    return [j for j in plan['jobs'] if j['model'] == model
            and (model, j['prompt_id']) not in accepted]

def external_collector_active(directory, model):
    """Allow a supervisor restart while an existing child finishes its queue."""
    pattern = '.poe*.runner.lock' if directory == POE else '.browser*.runner.lock'
    for lock in directory.glob(pattern):
        if model in lock.name or lock.name in ['.poe.runner.lock','.browser.runner.lock']:
            return True
    return False

def active_browser_slots():
    """Count shared browser locks, including children of a previous supervisor."""
    owners = set()
    for directory in [NATIVE, POE]:
        for path in [*directory.glob('.browser*.runner.lock'), *directory.glob('.poe*.runner.lock')]:
            try:
                value = json.loads(path.read_text())
                pid = value.get('pid') if isinstance(value, dict) else value
                if isinstance(pid, bool) or not isinstance(pid, (int, str)) or not str(pid).isdigit() or int(pid) <= 0:
                    raise ValueError('Invalid collector PID')
                owners.add(str(int(pid)))
            except (ValueError, KeyError, TypeError, OSError):
                owners.add('unknown:' + str(path))
    return owners

class Supervisor:
    def __init__(self, max_children=4):
        self.max_children = max_children
        self.children = {}
        self.state = json.loads(STATE.read_text()) if STATE.exists() else {'routes': {}}
        self.state['authorization'] = 'User requested persistent attempts and alternative means.'
        self.state['started_or_resumed_utc'] = iso(utcnow())
        self.state['pid'] = os.getpid()
        LOGS.mkdir(parents=True, exist_ok=True)

    def accepted(self):
        result = set()
        for directory in [NATIVE, POE]:
            f = pd.read_csv(directory / 'samples.csv', keep_default_na=False)
            result.update(zip(f.model, f.prompt_id))
        return result

    def reap(self):
        for key, task in list(self.children.items()):
            code = task['process'].poll()
            if code is None:
                continue
            task['log'].close()
            row = self.state['routes'][key]
            row.update(status='child_finished', exit_code=code, finished_utc=iso(utcnow()))
            del self.children[key]

    def cycle(self):
        self.reap()
        policy = json.loads(POLICY.read_text()) if POLICY.exists() else {}
        scheduling_policy = {k: policy.get(k) for k in
                             ['priority_models', 'priority_capacity_max_seconds']}
        accepted = self.accepted()
        busy = {r['model'] for r in self.children.values()}
        at = utcnow()
        for directory in [NATIVE, POE]:
            plan = json.loads((directory / 'plan.json').read_text())
            models = sorted(plan['models'], key=lambda m: (
                m not in policy.get('priority_models', []),
                sum(author == m for author, _ in accepted), m))
            for model in models:
                key = directory.name + ':' + model
                row = self.state['routes'].setdefault(key, {'attempts': 0, 'failure_streak': 0})
                jobs = remaining_jobs(directory, model, accepted)
                count = sum(m == model for m, _ in accepted)
                row.update(model=model, collection=directory.name, accepted_unique=count, target=240)
                if not jobs:
                    row['status'] = 'complete'
                    continue
                if model in busy:
                    if key not in self.children:
                        row['status'] = 'other_route_active'
                    continue
                if external_collector_active(directory, model):
                    row['status'] = 'external_collector_active'
                    continue
                held = reviewed_pending(directory, model)
                uncertain = pending(directory, model)
                unresolved = [job for job in uncertain if job not in held]
                row['reviewed_pending_skipped'] = sorted(held)
                if unresolved:
                    row.update(status='inspect_pending', pending_ids=unresolved)
                    continue
                block_path = directory / 'blocked' / (model + '.json')
                block = json.loads(block_path.read_text()) if block_path.exists() else None
                if block and reviewed_block(directory, model): block = None
                if block:
                    category, delay = classify(block)
                    row['category'] = category
                    if delay is None:
                        row.update(status=category, reason=block.get('reason'))
                        continue
                    fingerprint = hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()
                    new_failure = row.get('failure_fingerprint') != fingerprint
                    if new_failure:
                        if count > row.get('accepted_at_launch', count):
                            row['failure_streak'] = 0
                        elif row.get('attempts', 0):
                            row['failure_streak'] += 1
                        row['failure_fingerprint'] = fingerprint
                    if new_failure or row.get('scheduling_policy') != scheduling_policy:
                        backoff = retry_delay(block, row['failure_streak'], model, policy)
                        failed_at = timestamp(block.get('updated_utc'), at)
                        row['next_attempt_utc'] = iso(failed_at + timedelta(seconds=backoff))
                        row['scheduling_policy'] = scheduling_policy
                    due = timestamp(row['next_attempt_utc'], at)
                    if at < due:
                        row['status'] = 'waiting'
                        continue
                occupied = active_browser_slots() | {str(t['process'].pid) for t in self.children.values()}
                if len(occupied) >= self.max_children or STOP.exists():
                    row['status'] = 'queued'
                    continue
                route = next(j['route'] for j in jobs)
                if directory == POE:
                    native_block = NATIVE / 'blocked' / (model + '.json')
                    if not native_block.exists():
                        row['status'] = 'native_route_preferred'
                        continue
                try:
                    if block:
                        release_known_failure(directory, model, block, at)
                    # Retry known format-only rejects, never accepted or uncertain cells.
                    retryable_formats = []
                    for job in jobs:
                        path = directory / 'responses' / (job['id'] + '.json')
                        if not path.exists():
                            continue
                        record = json.loads(path.read_text())
                        reasons = record.get('reasons', [])
                        if (record.get('disposition') == 'rejected' and reasons
                            and set(reasons) <= FORMATS and not record.get('backend_completion_unknown')):
                            retryable_formats.append(job['id'])
                    if not block and retryable_formats:
                        next_format = timestamp(row.get('next_format_retry_utc'), at)
                        if at < next_format:
                            row.update(status='waiting_format_retry', next_attempt_utc=iso(next_format))
                            continue
                    for job_id in retryable_formats:
                        archive_failed(directory, job_id, 'Known format-only failure; paced retry.', at)
                    unsubmitted = [j for j in jobs if not (directory / 'responses' / (j['id'] + '.json')).exists()
                                   and not (directory / 'requests' / (j['id'] + '.json')).exists()]
                    if not unsubmitted:
                        row['status'] = 'no_replayable_cells'
                        continue
                    if directory == POE:
                        command = ['node', str(ROOT / 'tools/expand_poe_augmentation.cjs'), model]
                    elif route.endswith('-cli'):
                        command = [sys.executable,'-u','-B','-m','tools.expand_augmentation',
                                   'run-cli','--workers','1','--models',model]
                    else:
                        command = ['node', str(ROOT / 'tools/expand_browser_augmentation.cjs'), model]
                    # CLI collectors share their own exclusive runner lock.
                    if route.endswith('-cli') and any(t['route'].endswith('-cli') for t in self.children.values()):
                        row['status'] = 'queued_cli'
                        continue
                    log_path = LOGS / (directory.name + '_' + model + '_' + at.strftime('%Y%m%dT%H%M%S%fZ') + '.log')
                    log = log_path.open('w')
                    child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    self.children[key] = {'process':child,'log':log,'model':model,'route':route}
                    busy.add(model)
                    row.update(status='running', attempts=row['attempts']+1,
                        launched_utc=iso(at), accepted_at_launch=count,
                        next_format_retry_utc=iso(at+timedelta(minutes=min(2**min(row['attempts']+1,7),120))),
                        log=str(log_path.relative_to(ROOT)), pid=child.pid)
                except Exception as error:
                    row.update(status='review_required', supervisor_error=repr(error))
        self.state.update(updated_utc=iso(at), running_children=len(self.children),
            stop_requested=STOP.exists(), new_accepted=len(accepted))
        save(STATE,self.state)
        summary()
        return len(accepted) == 4320

    def run(self, once=False):
        with (ROOT / 'data/augmentation/.v006_retry_supervisor.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                done = self.cycle()
                print(json.dumps({'utc':iso(utcnow()),'accepted':self.state['new_accepted'],
                                  'running_children':len(self.children),'complete':done}),flush=True)
                if done or (STOP.exists() and not self.children):
                    break
                if once:
                    # A diagnostic cycle must not orphan newly launched generators.
                    for child in self.children.values():
                        child['process'].wait()
                    self.reap()
                    break
                time.sleep(15)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--max-children',type=int,default=4)
    args=parser.parse_args()
    if not POLICY.exists():
        save(POLICY,{'authorized_utc':iso(utcnow()),
            'authorization':'User: puedes intentarlo sin parar hasta que funcione; si no, intentamos otros medios.',
            'scope':'Complete the existing 240 unique prompts per model; stop accepted cells individually.',
            'transient_backoff':'2-15 minutes initially, exponential up to 2 hours.',
            'quota_probes':'At most once per 24 hours after an insufficient/daily quota result unless provider specifies a longer Retry-After.',
            'unknown_results':'Never resend; inspect and recover separately.',
            'manual_and_access':'No CAPTCHA solving, account changes, purchases or unsupported-model substitutions.',
            'stop_file':str(STOP.relative_to(ROOT)),
            'plan_history':'Original plans remain immutable; this file records later retry authorization.'})
    Supervisor(args.max_children).run(args.once)

if __name__=='__main__':
    main()
