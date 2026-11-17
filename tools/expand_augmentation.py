"""Versioned six-area expansion, direct authors, explicit low reasoning.

Every request has a durable intent record. Uncertain calls are never resent;
each model stops on an identity, transport, quota or authentication problem.
Historical evaluation snapshots and batches are not modified.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

import pandas as pd
from . import ROOT
from . import augmentation_pilot as pilot
from . import generate_claude_batch as claude
from . import generate_codex_batch as codex
from .data_registry import text_hash

OUT = ROOT / 'data/augmentation/pilot_v006_six_areas'
TOPICS = ROOT / 'config/augmentation_v006_topics.json'
DOMAINS = ['philosophy', 'physics', 'mathematics', 'biology', 'computing', 'creative']
LENGTHS = [60, 100, 150, 200]
ROUTES = {
    **{m: 'claude-cli' for m in ['claude-fable-5', 'claude-opus-4-6',
        'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']},
    **{m: 'codex-cli' for m in ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol',
        'gpt-5.6-terra', 'gpt-6-astra']},
    **{m: 'aistudio-browser' for m in ['gemini-3.1-pro-preview',
        'gemini-3.6-flash', 'gemini-3.8-flash']},
    'gemini-3.7-flash': 'genspark-browser', 'qwen3.8-max': 'qwen-browser',
    'glm-5.3': 'zai-browser', 'glm-5.3-flash': 'zai-browser',
    'kimi-k3': 'kimi-browser',
}
EXTRA_COLUMNS = ['domain', 'subtopic', 'domain_justification', 'requested_reasoning_effort',
                 'observed_reasoning_effort', 'reasoning_evidence_status',
                 'reasoning_observation_raw', 'interface', 'target_tokens_note']
_forbidden_cache = None

def now():
    return datetime.now(timezone.utc).isoformat()

def reasoning_evidence(record):
    raw = record.get('observed_reasoning_effort')
    if isinstance(raw, str) and ('\n' in raw or '\r' in raw):
        return {**record, 'observed_reasoning_effort': None,
                'reasoning_observation_raw': raw,
                'reasoning_evidence_status': 'ambiguous_selector_options_not_a_selected_value'}
    if record.get('reasoning_evidence_status', '').startswith('ambiguous_'):
        return record
    return {**record, 'reasoning_evidence_status': (
        'rollout_verified' if raw == 'low' and record.get('interface') == 'codex-cli'
        else 'ui_selected_value' if raw is not None else 'effective_budget_not_exposed')}

def load_plan():
    return json.loads((OUT / 'plan.json').read_text())

def prepare():
    topics = json.loads(TOPICS.read_text())
    assert set(topics) == set(DOMAINS)
    assert all(len(topics[d]) == 10 for d in DOMAINS)
    labels = sorted(pd.read_csv(ROOT / 'data/train.csv').model.unique())
    assert set(labels) == set(ROUTES)
    prompts = []
    # Interleave areas and vary lengths early, so a quota cutoff does not leave
    # the entire collected prefix in one area or at one requested length.
    for repetition in range(4):
        for topic_index in range(10):
            for domain_index, domain in enumerate(DOMAINS):
                subtopic, task = topics[domain][topic_index]
                words = LENGTHS[(repetition + topic_index + domain_index) % 4]
                prompts.append({
                    'prompt_id': f'aug_v6_{len(prompts)+1:03d}', 'domain': domain,
                    'subtopic': subtopic, 'topic': subtopic, 'target_words': words,
                    'source_prompt_group': '',
                    'domain_justification': ('Narrative scene in prose.' if domain == 'creative'
                        else f'The requested explanation or discussion concerns {domain}.'),
                    'prompt': task + f' Write one self-contained paragraph in English of approximately {words} words. '
                        'Return only the paragraph, without a title, a list, or introductory remarks.',
                })
    assert len(prompts) == 240 and len({p['prompt'] for p in prompts}) == 240
    jobs = [{**p, 'model': m, 'training_target': m, 'route': ROUTES[m],
             'id': m + '__' + p['prompt_id']} for m in labels for p in prompts]
    plan = {
        'schema_version': 1, 'batch_id': OUT.name, 'models': labels, 'jobs': jobs,
        'official_domains': DOMAINS, 'requested_reasoning_effort': 'low',
        'requested_lengths': LENGTHS, 'prompts_per_model': len(prompts),
        'subtopics_per_area': 10, 'prompts_per_area_and_model': 40,
        'proxy_mapping': {},
        'topics_sha256': hashlib.sha256(TOPICS.read_bytes()).hexdigest(),
        'official_sources': [
            'https://www.kaggle.com/competitions/name-that-llm/overview/abstract',
            'https://www.kaggle.com/competitions/name-that-llm/data'],
        'sources_read_utc_date': '2026-11-07',
        'source_method': 'Read rendered official overview and data pages through existing browser.',
        'prompt_origin': 'New project-authored tasks; no official response text or held-out prompt was used to design them.',
        'coverage_policy': 'Equal planned quotas are our experimental choice, not an official requirement. Ten distinct subtopics per area, four requested lengths each.',
        'identity_policy': 'Exact direct author only; browser selector evidence remains experimental. GPT-5.5 will be probed once, never replaced by another model.',
        'access_policy': 'Existing authenticated accounts/free web quotas; no plan purchases or new metered API setup.',
        'reasoning_policy': 'CLI low explicitly requested; Codex rollout verified. Web settings recorded per call; unavailable controls are reported, never inferred.',
        'retry_policy': 'One attempt per planned request; uncertain results require inspection; accepted rows never resent.',
        'historical_batches': 'v004/v005 and their evaluation snapshots remain separate and unchanged.',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ['requests', 'responses', 'raw', 'blocked', 'workdir', 'attempt_history']:
        (OUT / d).mkdir(exist_ok=True)
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan, 'Existing plan changed; create a new version.'
    else:
        pilot.save(path, plan)
    pilot.write_frame(OUT / 'prompts.csv', pd.DataFrame(prompts))
    (OUT / 'system_prompt.md').write_text(claude.SYSTEM_PROMPT + '\n')
    return plan

def forbidden():
    global _forbidden_cache
    if _forbidden_cache is None:
        paths = [ROOT / 'data/train.csv', ROOT / 'data/test.csv',
                 ROOT / 'data/augmentation/train_extra_astra_experimental.csv']
        paths += list((ROOT / 'data/generated').glob('*/train.csv'))
        paths += [p for p in (ROOT / 'data/augmentation').glob('pilot_*/samples.csv')
                  if p.parent != OUT]
        _forbidden_cache = {text_hash(t) for p in paths if p.exists()
                            for t in pd.read_csv(p, usecols=['text']).text}
    return set(_forbidden_cache)

def export():
    plan = load_plan()
    lock = (OUT / '.export.lock').open('a')
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = {j['id']: j for j in plan['jobs']}
        rows, outcomes, seen = [], [], forbidden()
        for path in sorted((OUT / 'responses').glob('*.json')):
            r = reasoning_evidence(json.loads(path.read_text()))
            j = expected[r['id']]
            assert all(r[k] == j[k] for k in ['model', 'training_target', 'prompt_id',
                'prompt', 'domain', 'subtopic', 'source_prompt_group']), path
            outcomes.append(r)
            if r['disposition'] != 'accepted':
                continue
            assert r['model'] == r['training_target'] and r['label_status'] != 'experimental_surrogate'
            assert r['text_sha256'] == text_hash(r['text']) and r['text_sha256'] not in seen, path
            assert not claude.format_problems(r), path
            if j['route'] == 'claude-cli':
                assert not claude.identity_problems(r), path
            if j['route'] == 'codex-cli':
                assert not codex.identity_problems(r), path
            seen.add(r['text_sha256'])
            rows.append({**r, 'id': OUT.name + '_' + r['id'],
                         'evidence_file': str(path.relative_to(ROOT))})
        columns = pilot.COLUMNS + EXTRA_COLUMNS
        pilot.write_frame(OUT / 'samples.csv', pd.DataFrame(rows, columns=columns))
        coverage = []
        blocks = {p.stem: json.loads(p.read_text()) for p in (OUT / 'blocked').glob('*.json')}
        for m in plan['models']:
            for d in DOMAINS:
                generated = [r for r in outcomes if r['model'] == m and r['domain'] == d]
                accepted = [r for r in rows if r['model'] == m and r['domain'] == d]
                coverage.append({'model': m, 'domain': d, 'planned': 40,
                    'generated': sum(bool(r.get('text')) for r in generated),
                    'accepted': len(accepted), 'rejected': len(generated) - len(accepted),
                    'planned_subtopics': 10,
                    'accepted_subtopics': len({r['subtopic'] for r in accepted}),
                    'accepted_requested_lengths': ','.join(map(str, sorted({int(r['target_words']) for r in accepted}))),
                    'min_words': min((r['word_count'] for r in accepted), default=None),
                    'max_words': max((r['word_count'] for r in accepted), default=None)})
        pilot.write_frame(OUT / 'coverage.csv', pd.DataFrame(coverage))
        pending = [j['id'] for j in plan['jobs'] if
            (OUT / 'requests' / (j['id'] + '.json')).exists() and
            not (OUT / 'responses' / (j['id'] + '.json')).exists()]
        counts = []
        for m in plan['models']:
            accepted = [r for r in rows if r['model'] == m]
            rejected = [r for r in outcomes if r['model'] == m and r['disposition'] != 'accepted']
            counts.append({'model': m, 'route': next(j['route'] for j in plan['jobs'] if j['model'] == m), 'planned': 240,
                'accepted': len(accepted), 'rejected': len(rejected),
                'pending': sum(i.startswith(m+'__') for i in pending),
                'areas_accepted': len({r['domain'] for r in accepted}),
                'subtopics_accepted': len({(r['domain'], r['subtopic']) for r in accepted}),
                'blocked': json.dumps(blocks[m].get('reason'), ensure_ascii=False) if m in blocks else ''})
        pilot.write_frame(OUT / 'counts.csv', pd.DataFrame(counts))
        summary = {k: v for k, v in plan.items() if k != 'jobs'}
        summary.update(updated_utc=now(), planned=len(plan['jobs']),
            accepted_rows=len(rows), outcomes=len(outcomes), pending_requests=pending,
            counts=counts, blocked=blocks, complete=len(rows) == len(plan['jobs']),
            training_integration='Not automatically trained or added to any completed evaluation.')
        pilot.save(OUT / 'manifest.json', summary)
        return summary

def collect_cli(j):
    pilot.save(OUT / 'requests' / (j['id'] + '.json'),
               {**j, 'requested_at': now(), 'requested_reasoning_effort': 'low'})
    if j['route'] == 'claude-cli':
        r = claude.generate_one(j, OUT, OUT.name, 'claude', reasoning_effort='low')
        reasons = claude.identity_problems(r)
        status, observed = claude.LABEL_STATUS, None
        completed = r.get('result_subtype') is not None
    else:
        r = codex.generate_one(j, OUT, OUT.name, 'codex', OUT / 'system_prompt.md', reasoning_effort='low')
        reasons = codex.identity_problems(r)
        status = codex.LABEL_STATUS
        observed = r.get('generation_parameters', {}).get('model_reasoning_effort')
        completed = bool(r.get('turn_completed'))
    reasons += claude.format_problems(r)
    # Preserve provider errors even when no assistant response was produced.
    evidence = []
    for attempt in r.get('attempts', []):
        evidence.extend(attempt.get('errors', []))
        if attempt.get('stderr_tail'):
            evidence.append(attempt['stderr_tail'])
        raw_file = ROOT / attempt.get('raw_file', '')
        if raw_file.is_file() and not completed:
            for line in raw_file.read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('type') in ['error', 'turn.failed', 'result']:
                    evidence.append(json.dumps(event, ensure_ascii=False)[:2500])
    error_text = '\n'.join(evidence)
    explicit_failure = any(t in error_text.lower() for t in [
        'not supported', 'unsupported', 'quota', 'limit', 'rate_limit',
        'overloaded', 'unauthorized', 'authentication', 'invalid model'])
    unknown = (not completed and not explicit_failure) or any(
        'TimeoutExpired' in a.get('error', '') for a in r.get('attempts', []))
    return {**r, **j, 'source_label_status': status, 'label_status': status,
        'requested_reasoning_effort': 'low', 'observed_reasoning_effort': observed,
        'provider_error_evidence': error_text[-6000:], 'backend_completion_unknown': unknown,
        'reasons': reasons, 'disposition': 'rejected' if reasons else 'accepted'}

def run_cli(workers, max_per_model, models=None):
    prepare()
    with (OUT / '.cli.runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_cli(workers, max_per_model, models)


def _run_cli(workers, max_per_model, models=None):
    plan = load_plan()
    selected = models or [m for m, route in ROUTES.items() if route.endswith('-cli')]
    assert all(ROUTES[m].endswith('-cli') for m in selected)
    summary = export()
    pending = [i for i in summary['pending_requests'] if any(i.startswith(m+'__') for m in selected)]
    assert not pending, 'Inspect pending results before resuming: ' + str(pending)
    codex.MAX_ATTEMPTS = claude.MAX_ATTEMPTS = 1
    queues = {m: [j for j in plan['jobs'] if j['model'] == m
        and not (OUT / 'responses' / (j['id'] + '.json')).exists()][:max_per_model]
        for m in selected if not (OUT / 'blocked' / (m + '.json')).exists()}
    seen = forbidden()
    if (OUT / 'samples.csv').exists():
        seen.update(pd.read_csv(OUT / 'samples.csv').text.map(text_hash))
    active, ready = {}, list(queues)
    format_only = {'word_count_out_of_range', 'not_single_paragraph', 'title_like_start', 'duplicate_text'}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while ready or active:
            while ready and len(active) < workers:
                model = ready.pop(0)
                if not queues[model]:
                    continue
                job = queues[model].pop(0)
                active[pool.submit(collect_cli, job)] = job
                print('Submitted', job['id'], flush=True)
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    record = future.result()
                except Exception as error:
                    pilot.save(OUT / 'blocked' / (job['model'] + '.json'), {
                        'reason': repr(error), 'pending_id': job['id'],
                        'backend_completion_unknown': True, 'updated_utc': now()})
                    print('Uncertain call; model stopped:', job['id'], repr(error), flush=True)
                    export()
                    continue
                if record['text_sha256'] in seen:
                    record['reasons'].append('duplicate_text')
                    record['disposition'] = 'rejected'
                if record['disposition'] == 'accepted':
                    seen.add(record['text_sha256'])
                pilot.save(OUT / 'raw' / (job['id'] + '.json'), record)
                pilot.save(OUT / 'responses' / (job['id'] + '.json'), record)
                print(record['disposition'], job['id'], record['word_count'], record['reasons'], flush=True)
                fatal = record['backend_completion_unknown'] or any(
                    r not in format_only for r in record['reasons'])
                if fatal:
                    pilot.save(OUT / 'blocked' / (job['model'] + '.json'), {
                        'reason': record['reasons'], 'failed_id': job['id'],
                        'provider_error': record['provider_error_evidence'],
                        'backend_completion_unknown': record['backend_completion_unknown'],
                        'updated_utc': now()})
                elif queues[job['model']]:
                    ready.append(job['model'])
                export()
    result = export()
    print(json.dumps({'accepted': result['accepted_rows'], 'blocked': list(result['blocked']),
                      'pending': result['pending_requests']}, indent=2), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run-cli', 'status'])
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--max-per-model', type=int, default=240)
    parser.add_argument('--models', nargs='+', choices=list(ROUTES))
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
        result = export()
    elif args.action == 'run-cli':
        return run_cli(args.workers, args.max_per_model, args.models)
    else:
        result = export()
    print(json.dumps({k: v for k, v in result.items() if k not in ['counts', 'blocked']}, indent=2))

if __name__ == '__main__':
    main()
