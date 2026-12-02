"""Allow only new cells after explicit review of immutable uncertain requests."""
import hashlib
import json
from pathlib import Path
from . import ROOT

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def reviewed_pending(directory, model, root=ROOT):
    path = root / 'data/augmentation/v006_pending_reviews.json'
    if not path.exists(): return set()
    row = json.loads(path.read_text()).get('reviews', {}).get(directory.name + ':' + model, {})
    # Solo aplicamos las decisiones de revisión registradas para ese modelo y lote.
    if row.get('action') != 'skip_uncertain_and_continue_unsubmitted': return set()
    evidence = root / row.get('preflight_path', '')
    if not evidence.is_file() or sha(evidence) != row.get('preflight_sha256'): return set()
    check = json.loads(evidence.read_text())
    if check.get('model') != model or check.get('passed') is not True or check.get('submitted') is not False: return set()
    return {job for job, digest in row.get('requests', {}).items()
            if job.startswith(model + '__') and (directory / 'requests' / (job + '.json')).is_file()
            and sha(directory / 'requests' / (job + '.json')) == digest}

def reviewed_block(directory, model, root=ROOT):
    ids = reviewed_pending(directory, model, root)
    block = directory / 'blocked' / (model + '.json')
    if not ids or not block.exists(): return False
    row = json.loads((root / 'data/augmentation/v006_pending_reviews.json').read_text())['reviews'][directory.name + ':' + model]
    value = json.loads(block.read_text())
    return (sha(block) == row.get('block_sha256') and value.get('pending_id') in ids
            and value.get('backend_completion_unknown') is True)
