"""Replace the active CLI augmentation with direct-author, explicit-low calls.

Keeps the exact shared v004 instructions as a user-requested reasoning ablation.
Deletion affects the active v004 collection; completed evaluation artifacts remain
historical evidence and are never silently reinterpreted as the new experiment.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

from . import ROOT
from . import augmentation_pilot as pilot
from . import generate_claude_batch as claude
from . import generate_codex_batch as codex
from .data_registry import text_hash

SOURCE = ROOT / 'data/augmentation/pilot_v004'
OUT = ROOT / 'data/augmentation/pilot_v005_low'
FROZEN = ROOT / 'outputs/augmentation_v004/kaggle_v3_results/samples_evaluated.csv'
MODELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8',
          'claude-opus-5', 'claude-sonnet-5', 'gpt-5.6-luna', 'gpt-5.6-sol',
          'gpt-5.6-terra', 'gpt-6-astra']
DOMAINS = {'game_theory': 'mathematics', 'data_science': 'computing',
           'language_cosmos': 'creative', 'vestibular_system': 'biology',
           'heat_death': 'creative', **{d: d for d in
           ['physics', 'biology', 'mathematics', 'computing', 'philosophy', 'creative']}}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan():
    prompts = pd.read_csv(SOURCE / 'prompts.csv').to_dict('records')
    for p in prompts:
        p['domain'] = DOMAINS[p['topic']]
        p['subtopic'] = p['topic']
    jobs = [{**p, 'model': m, 'training_target': m,
             'id': m + '__' + p['prompt_id']} for m in MODELS for p in prompts]
    value = {'batch_id': OUT.name, 'models': MODELS, 'requested_reasoning_effort': 'low',
             'prompts_source': str((SOURCE / 'prompts.csv').relative_to(ROOT)),
             'prompts_sha256': sha(SOURCE / 'prompts.csv'), 'jobs': jobs,
             'proxy_mapping': {}, 'official_domains': sorted(set(DOMAINS.values())),
             'purpose': 'User requested identical shared prompts, changed reasoning, direct authors only.',
             'coverage_limitation': 'Historical prompts are intentionally held fixed for this ablation; not balanced across the six official areas.',
             'domain_assignment_note': 'Primary area follows the requested task. Lyrical heat-death prose is creative with secondary physics; Nash explanation is mathematics; data-science collaboration is computing with interdisciplinary content.'}
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ['requests', 'responses', 'raw', 'blocked', 'workdir']:
        (OUT / d).mkdir(exist_ok=True)
    file = OUT / 'plan.json'
    if file.exists():
        assert json.loads(file.read_text()) == value, 'Existing low-effort plan changed'
    else:
        pilot.save(file, value)
    pd.DataFrame(prompts).to_csv(OUT / 'prompts.csv', index=False)
    (OUT / 'system_prompt.md').write_text(claude.SYSTEM_PROMPT + '\n')
    pd.DataFrame([{'model': m, 'domain': d, 'planned': n,
                   'distinct_subtopics': len({p['subtopic'] for p in prompts if p['domain'] == d})}
                  for m in MODELS for d, n in Counter(p['domain'] for p in prompts).items()]
                 ).to_csv(OUT / 'planned_coverage.csv', index=False)
    return value


def purge_active_cli():
    marker = SOURCE / 'DELETED_CLI_GENERATIONS.json'
    if marker.exists():
        print('Active historical CLI data already deleted', flush=True)
        return
    assert FROZEN.exists()
    pending = [p.name for p in (SOURCE / 'requests').glob('*.json')
               if p.name.startswith(('gpt-', 'claude-')) and not (SOURCE / 'responses' / p.name).exists()]
    assert not pending, pending
    originals = {p: sha(ROOT / p) for p in ['data/train.csv', 'data/test.csv']}
    rows = pd.read_csv(SOURCE / 'samples.csv')
    removed = rows[rows.model.str.startswith(('gpt-', 'claude-'))]
    files = set()
    for folder in ['requests', 'responses', 'raw', 'blocked']:
        files.update(p for p in (SOURCE / folder).glob('*.json')
                     if p.name.startswith(('gpt-', 'claude-')))
    directories = [p for p in (SOURCE / 'raw').iterdir()
                   if p.is_dir() and p.name.startswith(('gpt-', 'claude-'))]
    for d in directories:
        files.update(p for p in d.rglob('*') if p.is_file())
    report = {'deleted_utc': now(), 'authorization': 'User explicitly requested deleting Claude/Codex generations and replacing them.',
              'scope': 'Active pilot_v004 CLI generations, including GPT-5.5 substitutes; official originals and completed evaluation snapshots excluded.',
              'deleted_rows': len(removed), 'deleted_by_generator': removed.model.value_counts().to_dict(),
              'deleted_files': [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for p in sorted(files)],
              'historical_evaluation_snapshot': str(FROZEN.relative_to(ROOT)), 'historical_snapshot_sha256': sha(FROZEN)}
    pilot.save(ROOT / 'reports/augmentation_v005_deletion.json', report)
    for p in files:
        assert SOURCE.resolve() in p.resolve().parents
        p.unlink()
    for d in directories:
        shutil.rmtree(d)
    pilot.save(marker, {k: v for k, v in report.items() if k != 'deleted_files'})
    previous = pilot.OUT
    try:
        pilot.OUT = SOURCE
        pilot.export()
    finally:
        pilot.OUT = previous
    assert all(sha(ROOT / p) == digest for p, digest in originals.items())
    print(f'Deleted {len(removed)} active CLI rows; originals unchanged', flush=True)


def forbidden():
    files = [ROOT / 'data/train.csv', ROOT / 'data/test.csv', FROZEN,
             ROOT / 'data/augmentation/train_extra_astra_experimental.csv']
    files += list((ROOT / 'data/generated').glob('*/train.csv'))
    files += [p for p in (ROOT / 'data/augmentation').glob('pilot_*/samples.csv') if p.parent != OUT]
    return {text_hash(t) for p in files if p.exists() for t in pd.read_csv(p).text}


def export():
    value = json.loads((OUT / 'plan.json').read_text())
    expected = {j['id']: j for j in value['jobs']}
    rows, results = [], []
    seen = forbidden()
    for f in sorted((OUT / 'responses').glob('*.json')):
        r = json.loads(f.read_text())
        j = expected[r['id']]
        assert all(r[k] == j[k] for k in ['model', 'training_target', 'prompt_id', 'prompt'])
        results.append(r)
        if r['disposition'] != 'accepted':
            continue
        assert r['model'] == r['training_target']
        issues = claude.identity_problems(r) if r['model'].startswith('claude-') else codex.identity_problems(r)
        assert not issues and not claude.format_problems(r), (r['id'], issues)
        assert r['generation_parameters'].get('effort', r['generation_parameters'].get('requested_reasoning_effort')) == 'low'
        assert r['text_sha256'] == text_hash(r['text']) and r['text_sha256'] not in seen
        seen.add(r['text_sha256'])
        rows.append({**r, 'id': OUT.name + '_' + r['id'], 'evidence_file': str(f.relative_to(ROOT))})
    cols = pilot.COLUMNS + ['domain', 'subtopic', 'requested_reasoning_effort']
    frame = pd.DataFrame(rows, columns=cols)
    pilot.write_frame(OUT / 'samples.csv', frame)
    counts = [{'model': m, 'planned': sum(j['model'] == m for j in value['jobs']),
               'accepted': sum(r['model'] == m for r in rows),
               'rejected': sum(r['model'] == m and r['disposition'] != 'accepted' for r in results)} for m in MODELS]
    pilot.write_frame(OUT / 'counts.csv', pd.DataFrame(counts))
    pending = [j['id'] for j in value['jobs'] if (OUT / 'requests' / (j['id'] + '.json')).exists()
               and not (OUT / 'responses' / (j['id'] + '.json')).exists()]
    manifest = {k: v for k, v in value.items() if k != 'jobs'}
    manifest.update(updated_utc=now(), accepted_rows=len(rows), counts=counts,
                    pending_requests=pending, complete=len(rows) == len(value['jobs']),
                    blocked={p.stem: json.loads(p.read_text()) for p in (OUT / 'blocked').glob('*.json')})
    pilot.save(OUT / 'manifest.json', manifest)
    if len(frame):
        pilot.write_frame(OUT / 'accepted_coverage.csv', frame.groupby(['model', 'domain']).agg(
            accepted=('id', 'size'), distinct_subtopics=('subtopic', 'nunique'),
            min_words=('text', lambda x: min(len(t.split()) for t in x)),
            max_words=('text', lambda x: max(len(t.split()) for t in x))).reset_index())
    return manifest


def run(max_per_model, workers, selected):
    value = plan()
    lock = (OUT / '.runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    summary = export()
    assert not summary['pending_requests'], 'Inspect pending calls before resuming: ' + str(summary['pending_requests'])
    codex.MAX_ATTEMPTS = claude.MAX_ATTEMPTS = 1
    queues = {m: [j for j in value['jobs'] if j['model'] == m and
                  not (OUT / 'responses' / (j['id'] + '.json')).exists()][:max_per_model]
              for m in selected}
    seen = forbidden()
    if (OUT / 'samples.csv').exists():
        seen.update(pd.read_csv(OUT / 'samples.csv').text.map(text_hash))

    def collect(j):
        pilot.save(OUT / 'requests' / (j['id'] + '.json'), {**j, 'requested_at': now(), 'requested_reasoning_effort': 'low'})
        if j['model'].startswith('claude-'):
            r = claude.generate_one(j, OUT, OUT.name, 'claude', reasoning_effort='low')
            issues = claude.identity_problems(r)
            status = claude.LABEL_STATUS
        else:
            r = codex.generate_one(j, OUT, OUT.name, 'codex', OUT / 'system_prompt.md', reasoning_effort='low')
            issues = codex.identity_problems(r)
            status = codex.LABEL_STATUS
        issues += claude.format_problems(r)
        return {**r, **j, 'source_label_status': status, 'label_status': status,
                'requested_reasoning_effort': 'low', 'reasons': issues,
                'disposition': 'rejected' if issues else 'accepted',
                'backend_completion_unknown': any('TimeoutExpired' in a.get('error', '') for a in r.get('attempts', []))}

    active, submitted = {}, Counter()
    def submit(pool, m):
        if queues[m]:
            j = queues[m].pop(0)
            active[pool.submit(collect, j)] = j
            submitted[m] += 1
            print('Submitted ' + j['id'] + ' effort=low', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ready = list(selected)
        while ready or active:
            while ready and len(active) < workers:
                submit(pool, ready.pop(0))
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                j = active.pop(future)
                try:
                    r = future.result()
                except Exception as error:
                    pilot.save(OUT / 'blocked' / (j['model'] + '.json'), {'reason': repr(error), 'pending_id': j['id']})
                    print(f'Pending inspection: {j["id"]}: {error}', flush=True)
                    continue
                if r['text_sha256'] in seen:
                    r['reasons'].append('duplicate_text')
                    r['disposition'] = 'rejected'
                if r['disposition'] == 'accepted':
                    seen.add(r['text_sha256'])
                pilot.save(OUT / 'raw' / (j['id'] + '.json'), r)
                pilot.save(OUT / 'responses' / (j['id'] + '.json'), r)
                print(f'{r["disposition"]} {j["id"]}: {r["word_count"]} words {r["reasons"]}', flush=True)
                fatal = r['backend_completion_unknown'] or any(x not in
                    ['word_count_out_of_range', 'not_single_paragraph', 'title_like_start', 'duplicate_text'] for x in r['reasons'])
                if fatal:
                    pilot.save(OUT / 'blocked' / (j['model'] + '.json'), {'reason': r['reasons'], 'failed_id': j['id']})
                elif queues[j['model']]:
                    ready.append(j['model'])
                export()
    export()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'purge', 'run', 'status'])
    parser.add_argument('--max-per-model', type=int, default=56)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    args = parser.parse_args()
    if args.action == 'prepare':
        plan(); print(json.dumps(export(), ensure_ascii=False, indent=2))
    elif args.action == 'purge':
        plan(); purge_active_cli()
    elif args.action == 'run':
        run(args.max_per_model, args.workers, args.models)
    else:
        print(json.dumps(export(), ensure_ascii=False, indent=2))
