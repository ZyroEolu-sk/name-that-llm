"""Publish verified additive snapshots to the existing shared repository."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.generate_claude_batch import identity_problems as claude_problems
from tools.generate_codex_batch import identity_problems as codex_problems

STATE = ROOT / 'outputs/shared/augmentation_publisher'
CLONE = ROOT / 'outputs/shared/publish_checkout'
REMOTE = 'git@github.com:ZyroEolu-sk/name-that-llm.git'
RELATIVE = Path('data/augmentation/releases/v006_v007')
TEMPLATES = Path(__file__).parent / 'templates'
SOURCES = ['pilot_v006_six_areas', 'pilot_v006_poe', 'pilot_v007_six_areas_low']
PROMPT_SOURCES = [SOURCES[0], SOURCES[2]]
PROMPT_COUNT = 480
PROMPT_FIELDS = ['prompt_id','domain','subtopic','target_words','source_prompt_group','domain_justification','prompt']
RELEASE_ID = 'v006_v007'
PLANNED_CELLS = dict(planned_unique_cells=6480,v006_planned_unique_cells=4320,v007_planned_unique_cells=2160)
EXTRA_FORBIDDEN = []
STATUSES = {'provider_metadata_verified', 'experimental_configured_model', 'experimental_ui_selected_model',
            'experimental_platform_selected_model', 'experimental_platform_selected_bot'}
DOMAINS = {'philosophy', 'physics', 'mathematics', 'biology', 'computing', 'creative'}

class ReviewRequired(RuntimeError): pass

def now(): return datetime.now(timezone.utc).isoformat()
def sha_bytes(value): return hashlib.sha256(value).hexdigest()
def sha(path): return sha_bytes(path.read_bytes())
def text_hash(text): return sha_bytes(re.sub(r'\s+', ' ', text).strip().casefold().encode())
def read_csv_bytes(data): return list(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
def read_csv(path): return read_csv_bytes(path.read_bytes())
def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n')
    temp.replace(path)
def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)

def build():
    inputs = [ROOT/'data/augmentation'/batch/'samples.csv' for batch in SOURCES]
    inputs += [ROOT/'data/augmentation'/batch/'prompts.csv' for batch in PROMPT_SOURCES]
    inputs += [TEMPLATES/name for name in ['README.md','AGENTS.md','load_data.py']]
    input_digest = sha_bytes(json.dumps({str(p.relative_to(ROOT)):sha(p) for p in inputs},sort_keys=True).encode())
    cached = STATE/'prepared.json'
    if cached.exists():
        previous = json.loads(cached.read_text())
        dest = Path(previous['snapshot'])
        if previous.get('input_digest') == input_digest and dest.is_dir():
            manifest = runpy.run_path(str(dest/'load_data.py'))['verify'](dest)
            return dest,manifest
    labels = json.loads((ROOT / 'data/augmentation/pilot_v006_six_areas/plan.json').read_text())['models']
    assert len(set(labels)) == 18
    prompts = []
    source_hashes = {}
    for batch in PROMPT_SOURCES:
        path = ROOT / 'data/augmentation' / batch / 'prompts.csv'
        raw = path.read_bytes(); source_hashes[str(path.relative_to(ROOT))] = sha_bytes(raw)
        for row in read_csv_bytes(raw):
            prompts.append({k: row[k] for k in PROMPT_FIELDS})
    prompt_lookup = {r['prompt_id']: r for r in prompts}
    assert len(prompt_lookup) == len(prompts) == PROMPT_COUNT
    forbidden = set()
    for path in [ROOT/'data/train.csv', ROOT/'data/test.csv', CLONE/'data/augmentation/releases/v005_low/active_samples.csv', *EXTRA_FORBIDDEN]:
        forbidden.update(text_hash(r['text']) for r in read_csv(path))
    rows, ledger, seen, pairs, ids = [], [], set(), set(), set()
    for batch in SOURCES:
        path = ROOT/'data/augmentation'/batch/'samples.csv'
        raw = path.read_bytes(); source_hashes[str(path.relative_to(ROOT))] = sha_bytes(raw)
        for row in read_csv_bytes(raw):
            evidence = (ROOT/row['evidence_file']).resolve()
            assert evidence.is_relative_to(ROOT/'data/augmentation'/batch/'responses')
            blob = evidence.read_bytes(); record = json.loads(blob)
            assert record['disposition'] == 'accepted' and not record.get('backend_completion_unknown') and not record.get('reasons')
            assert record['text'] == row['text'] and record['model'] == row['model'] == row['training_target'] == record['training_target']
            assert record['prompt_id'] == row['prompt_id'] and row['model'] in labels
            assert record['label_status'] == row['label_status'] and row['label_status'] in STATUSES
            digest = text_hash(row['text'])
            lower_hash = sha_bytes(re.sub(r'\s+', ' ', row['text']).strip().lower().encode())
            assert record['text_sha256'] == row['text_sha256'] and record['text_sha256'] in {digest, lower_hash}
            assert digest not in seen and digest not in forbidden
            assert row['id'] not in ids and (row['model'],row['prompt_id']) not in pairs
            assert 40 <= len(row['text'].split()) <= 250 and '\n' not in row['text'] and '\r' not in row['text']
            assert row['domain'] in DOMAINS
            prompt = prompt_lookup[row['prompt_id']]
            assert record['prompt'] == prompt['prompt']
            assert all(row[k] == prompt[k] for k in ['domain','subtopic','target_words','source_prompt_group'])
            if row['label_status'] == 'provider_metadata_verified': assert not claude_problems(record)
            if row['label_status'] == 'experimental_configured_model': assert not codex_problems(record)
            seen.add(digest); ids.add(row['id']); pairs.add((row['model'],row['prompt_id']))
            item = {k: row[k] for k in ['id','prompt_id','source_prompt_group','domain','subtopic','target_words','text','model',
                    'training_target','label_status','source_label_status','requested_reasoning_effort','observed_reasoning_effort','reasoning_evidence_status']}
            item.update(source_batch=batch, word_count=str(len(row['text'].split())), text_sha256=digest, provenance_id=row['id'])
            rows.append(item)
            settings = record.get('settings') or {}; gp = record.get('generation_parameters') or {}
            source_capture = record.get('response_capture') or {}
            provenance = {k:item[k] for k in ['id','model','training_target','prompt_id','source_batch','label_status','source_label_status','text_sha256']}
            provenance.update(prompt=record['prompt'], source_record_sha256=sha_bytes(blob), source_text_sha256=record['text_sha256'],
                generated_at=record.get('generated_at'), recovered_at=record.get('recovered_at'),
                recovery_kind=record.get('recovery_kind'), resubmitted=record.get('resubmitted'),
                interface=record.get('interface'), route=record.get('route'), source_host=urlparse(record.get('conversation_url') or '').hostname,
                provider=record.get('provider'), response_model=record.get('response_model'), configured_models=record.get('configured_models'),
                canonical_models=record.get('canonical_models'), selected_model=record.get('selected_model'),
                official_bot_author=record.get('official_bot_author'), identity_limitation=record.get('identity_limitation'),
                reasoning=dict(requested_effort=row['requested_reasoning_effort'] or gp.get('requested_reasoning_effort',gp.get('effort')),
                    observed_effort=row['observed_reasoning_effort'] or None, evidence_status=row['reasoning_evidence_status'],
                    configured_efforts=record.get('configured_efforts'), observed_selector_text=settings.get('thinking_level'),
                    effective_server_budget=None),
                generation_settings={k:settings[k] for k in ['temperature','tools','search_web','parameters','mode'] if k in settings},
                response_capture={k:source_capture[k] for k in ['method','implementation_sha256','source_sha256','text_rewritten'] if k in source_capture})
            ledger.append(provenance)
    rows.sort(key=lambda r:(r['source_batch'],r['model'],r['prompt_id']))
    ledger.sort(key=lambda r:(r['source_batch'],r['model'],r['prompt_id']))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = STATE/'snapshots'/stamp; dest.mkdir(parents=True)
    for name in ['README.md','AGENTS.md','load_data.py']: shutil.copy2(TEMPLATES/name,dest/name)
    write_csv(dest/'samples.csv',rows,list(rows[0]))
    write_csv(dest/'prompts.csv',sorted(prompts,key=lambda r:r['prompt_id']),list(prompts[0]))
    (dest/'provenance.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in ledger))
    coverage = Counter((r['model'],r['source_batch'],r['domain']) for r in rows)
    write_csv(dest/'coverage.csv',[dict(model=m,source_batch=b,domain=d,rows=n) for (m,b,d),n in sorted(coverage.items())],['model','source_batch','domain','rows'])
    content = {p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file()}
    content_digest = sha_bytes(json.dumps(content,sort_keys=True).encode())
    manifest = dict(schema_version=1,release_id=RELEASE_ID,exported_utc=now(),accepted_rows=len(rows),
        rows_by_source_batch=dict(Counter(r['source_batch'] for r in rows)), rows_by_model={m:sum(r['model']==m for r in rows) for m in sorted(labels)},
        class_labels=sorted(labels),identity_statuses=dict(Counter(r['label_status'] for r in rows)),official_domains=sorted(DOMAINS),
        source_files_sha256=source_hashes,files_sha256=content,content_digest=content_digest,
        official_train_or_test_texts_included=False,raw_cli_rollouts_included=False,private_conversation_urls_included=False,
        surrogate_rows=0,**PLANNED_CELLS,
        frozen_evaluation_snapshot=False,publication='Incremental; pin Git commit; do not concatenate revisions',
        identity_warning='UI/platform/configured identities remain experimental; Poe bots require explicit opt-in in loader')
    save(dest/'manifest.json',manifest)
    check = runpy.run_path(str(dest/'load_data.py'))['verify']; check(dest)
    for path in dest.iterdir():
        if re.search(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|\bghp_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{25,}|\bsk-proj-[A-Za-z0-9_-]{30,}',path.read_text()):
            raise ReviewRequired('Potential credential-like content in ' + path.name)
    save(STATE/'prepared.json',dict(snapshot=str(dest),accepted_rows=len(rows),content_digest=content_digest,input_digest=input_digest,verified=True,utc=now()))
    return dest, manifest

def git(*args, check=True):
    result = subprocess.run(['git','-C',str(CLONE),*args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
    if check and result.returncode: raise RuntimeError('git '+args[0]+': '+result.stderr[-2500:])
    return result.stdout.strip() if check else result

def own_changes(base, head):
    names = git('diff','--name-only',base,head).splitlines()
    if any(not name.startswith(str(RELATIVE)+'/') for name in names): raise ReviewRequired('Unrelated changes in publishing checkout')

def synchronize():
    if git('remote','get-url','origin') != REMOTE or git('branch','--show-current') != 'main':
        raise ReviewRequired('Unexpected destination or branch')
    if git('status','--porcelain'): raise ReviewRequired('Publishing checkout is not clean; preserve and review')
    git('fetch','origin','main')
    ahead,behind=map(int,git('rev-list','--left-right','--count','HEAD...origin/main').split())
    if ahead:
        own_changes(git('merge-base','HEAD','origin/main'),'HEAD')
        if behind:
            result=git('rebase','origin/main',check=False)
            if result.returncode:
                git('rebase','--abort');raise ReviewRequired('Concurrent changes conflict; remote untouched')
        push_and_verify()
    elif behind: git('merge','--ff-only','origin/main')

def push_and_verify():
    for attempt in range(2):
        result=git('push','origin','HEAD:main',check=False)
        if result.returncode==0: break
        git('fetch','origin','main')
        if git('merge-base','--is-ancestor','HEAD','origin/main',check=False).returncode==0: break
        if attempt: raise RuntimeError('Push not confirmed; preserve local commit for next cycle: '+result.stderr[-1500:])
        rebased=git('rebase','origin/main',check=False)
        if rebased.returncode:
            git('rebase','--abort');raise ReviewRequired('Concurrent package edit conflicts; no force push')
    commit=git('rev-parse','HEAD')
    remote=git('ls-remote','origin','refs/heads/main').split()[0]
    if remote!=commit:
        git('fetch','origin','main')
        if git('merge-base','--is-ancestor',commit,'origin/main',check=False).returncode:
            raise RuntimeError('Published commit not verified on remote')
    return commit,remote

def publish(snapshot=None):
    synchronize()
    if snapshot:
        dest=Path(snapshot).resolve(); assert dest.is_relative_to(STATE/'snapshots')
        manifest=runpy.run_path(str(dest/'load_data.py'))['verify'](dest)
    else: dest,manifest=build()
    target=CLONE/RELATIVE
    previous=None
    tracked = git('ls-files','--error-unmatch',str(RELATIVE/'manifest.json'),check=False).returncode == 0
    if tracked and (target/'manifest.json').exists():
        previous=runpy.run_path(str(target/'load_data.py'))['verify'](target)
        old={r['id']:r for r in read_csv(target/'samples.csv')}; new={r['id']:r for r in read_csv(dest/'samples.csv')}
        if not set(old)<=set(new): raise ReviewRequired('Snapshot would remove published rows')
        for key,row in old.items():
            if any(row[field]!=new[key][field] for field in ['text','model','training_target','prompt_id','source_batch','text_sha256']):
                raise ReviewRequired('Snapshot would alter an existing published sample')
        if previous['content_digest']==manifest['content_digest']:
            record=dict(status='up_to_date',utc=now(),accepted_rows=manifest['accepted_rows'],commit=git('rev-parse','HEAD'))
            save(STATE/'state.json',record);return record
    target.mkdir(parents=True,exist_ok=True)
    for path in dest.iterdir():
        if path.is_file(): shutil.copy2(path,target/path.name)
    runpy.run_path(str(target/'load_data.py'))['verify'](target)
    public_files = sorted([*manifest['files_sha256'], 'manifest.json'])
    git('add','-f','--',*[str(RELATIVE/name) for name in public_files])
    staged=git('diff','--cached','--name-only').splitlines()
    if not staged or any(not p.startswith(str(RELATIVE)+'/') for p in staged): raise ReviewRequired('Unexpected staged payload')
    count=manifest['accepted_rows']; old_count=previous['accepted_rows'] if previous else 0
    git('commit','-m',f'Publish augmentation {RELEASE_ID}: {count} accepted samples (+{count-old_count})')
    commit,remote=push_and_verify()
    record=dict(status='pushed',utc=now(),accepted_rows=count,added_rows=count-old_count,commit=commit,remote_head=remote,
        remote_verified=True,repository=REMOTE,branch='main',path=str(RELATIVE),snapshot=str(dest),
        url='https://github.com/ZyroEolu-sk/name-that-llm/tree/main/'+str(RELATIVE),rows_by_source_batch=manifest['rows_by_source_batch'])
    save(STATE/'state.json',record);save(STATE/'last_pushed.json',record)
    with (STATE/'history.jsonl').open('a') as handle:handle.write(json.dumps(record,sort_keys=True)+'\n')
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','publish','watch']);parser.add_argument('--snapshot');parser.add_argument('--interval',type=int,default=900);args=parser.parse_args()
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/'publisher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.action=='prepare':
            dest,m=build();print(json.dumps(dict(snapshot=str(dest),accepted_rows=m['accepted_rows'],rows_by_source_batch=m['rows_by_source_batch'],verified=True)));return
        if args.action=='publish':print(json.dumps(publish(args.snapshot)));return
        if args.interval<60:raise ValueError('Polling interval must be at least 60 seconds')
        while not (STATE/'STOP').exists():
            try:
                result=publish();print(json.dumps(result),flush=True)
            except ReviewRequired as error:
                save(STATE/'state.json',dict(status='review_required',utc=now(),pid=os.getpid(),error=str(error)));raise
            except Exception as error:
                save(STATE/'state.json',dict(status='retry_later',utc=now(),pid=os.getpid(),error=repr(error)));print(repr(error),flush=True)
            save(STATE/'watch_state.json',dict(pid=os.getpid(),utc=now(),interval_seconds=args.interval,next_check_unix=time.time()+args.interval))
            for _ in range(args.interval):
                if (STATE/'STOP').exists():break
                time.sleep(1)
        save(STATE/'watch_state.json',dict(pid=os.getpid(),status='stopped_by_marker',utc=now()))
if __name__=='__main__': main()
