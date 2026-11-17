"""Download only the tensors needed for the 27-layer Qwen3 Base NF4 trunk.

Public HTTPS byte ranges are validated before writing. Tensor bytes are copied
unchanged; the safetensors headers/index are rebuilt for the selected layers.
This avoids downloading the language head and the thirteen unused upper layers.
"""
import os
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import struct
import time

import requests
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = 'unsloth/Qwen3-14B-Base-bnb-4bit'
REV = '19cac377299878fd3bc9711b2e5faa4720e8ea8c'
KEEP = 27
DEST = ROOT / 'outputs/augmentation_v004/base_qwen3_14b_nf4_27layers'
CHUNK = 16 * 1024**2


def get_range(name, start, end):
    url = f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
    for attempt in range(4):
        try:
            r = requests.get(url, params={'download': 'true', 'part': f'{start}-{end}'},
                             headers={'Range': f'bytes={start}-{end}'}, timeout=(15, 60))
            r.raise_for_status()
            assert r.status_code == 206
            assert r.headers['content-range'].split('/')[0] == f'bytes {start}-{end}'
            assert len(r.content) == end - start + 1
            return r.content
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def selected(name):
    match = re.match(r'model\.layers\.(\d+)\.', name)
    return int(match[1]) < KEEP if match else name.startswith(('model.embed_tokens.', 'model.norm.'))


def pack_header(header):
    tensors = sorted([(k, v) for k, v in header.items() if k != '__metadata__' and selected(k)],
                     key=lambda x: x[1]['data_offsets'][0])
    new = {'__metadata__': header.get('__metadata__', {'format': 'pt'})}
    segments = []
    offset = 0
    for key, value in tensors:
        a, b = value['data_offsets']
        new[key] = {**value, 'data_offsets': [offset, offset + b - a]}
        if segments and segments[-1][1] == a:
            segments[-1][1] = b
        else:
            segments.append([a, b, offset])
        offset += b - a
    raw = json.dumps(new, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    return new, struct.pack('<Q', len(raw)) + raw, segments, offset


def main():
    import shutil
    DEST.mkdir(parents=True, exist_ok=True)
    small = snapshot_download(REPO, revision=REV, allow_patterns=['*.json', '*.txt', '*.model', '*.jinja'], max_workers=4)
    for path in Path(small).iterdir():
        if path.is_file() and path.suffix in ['.json', '.txt', '.model', '.jinja'] and not path.name.endswith('safetensors.index.json'):
            shutil.copyfile(path, DEST / path.name)
    config = json.loads((DEST / 'config.json').read_text())
    config['num_hidden_layers'] = KEEP
    config['layer_types'] = config['layer_types'][:KEEP]
    (DEST / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    source_index = json.loads((Path(small) / 'model.safetensors.index.json').read_text())
    names = sorted(set(source_index['weight_map'].values()))
    weight_map, total_size, evidence = {}, 0, []
    t0 = time.monotonic()
    for name in names:
        first = get_range(name, 0, 262143)
        header_len = struct.unpack('<Q', first[:8])[0]
        assert header_len + 8 <= len(first)
        old_header = json.loads(first[8:8 + header_len])
        new_header, prefix, segments, size = pack_header(old_header)
        if not size:
            continue
        outname = 'trunk-' + name
        for key in new_header:
            if key != '__metadata__': weight_map[key] = outname
        total_size += size
        out = DEST / outname
        chunks = []
        for a, b, dest in segments:
            for start in range(a, b, CHUNK):
                end = min(b, start + CHUNK)
                chunks.append((8 + header_len + start, 8 + header_len + end - 1,
                               len(prefix) + dest + start - a))
        receipt_path = out.with_suffix('.ranges.json')
        done = set()
        expected = hashlib.sha256(prefix).hexdigest()
        if receipt_path.exists() and out.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt['header_sha256'] == expected and receipt['revision'] == REV
            done = set(receipt['done'])
        fd = os.open(out, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, len(prefix) + size)
        assert os.pwrite(fd, prefix, 0) == len(prefix)
        completed = 0
        last_print = 0
        def job(i):
            start, end, where = chunks[i]
            data = get_range(name, start, end)
            assert os.pwrite(fd, data, where) == len(data)
            return i, len(data)
        try:
            with ThreadPoolExecutor(max_workers=12) as pool:
                jobs = [pool.submit(job, i) for i in range(len(chunks)) if i not in done]
                for future in as_completed(jobs):
                    i, nbytes = future.result(); done.add(i); completed += nbytes
                    receipt_path.write_text(json.dumps({'revision': REV, 'header_sha256': expected, 'done': sorted(done)}))
                    now = time.monotonic()
                    if now - last_print > 5:
                        print(json.dumps({'shard': name, 'chunks_done': len(done), 'chunks_total': len(chunks),
                              'copied_this_run_mib': round(completed / 2**20), 'seconds': round(now - t0)}), flush=True)
                        last_print = now
        finally:
            os.close(fd)
        assert len(done) == len(chunks)
        h = hashlib.sha256()
        with out.open('rb') as stream:
            for data in iter(lambda: stream.read(16 * 1024**2), b''): h.update(data)
        evidence.append({'source_shard': name, 'local_shard': outname, 'sha256': h.hexdigest(), 'tensor_bytes': size,
                         'tensors': len(new_header) - 1})
    assert set(weight_map) == {k for k in source_index['weight_map'] if selected(k)}
    (DEST / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {'total_size': total_size}, 'weight_map': weight_map}, indent=2) + '\n')
    provenance = {'repo': REPO, 'revision': REV, 'base_model': 'Qwen/Qwen3-14B-Base',
                  'source_layers': 40, 'kept_layers': KEEP, 'quantization': 'NF4 double quantization, BF16 compute',
                  'transform': 'Copied selected tensor byte ranges unchanged; excluded lm_head and layers >=27, rebuilt storage headers and index.',
                  'files': evidence, 'license': 'Apache-2.0', 'local_snapshot': str(DEST)}
    (DEST.parent / 'base_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    (DEST.parent / 'qwen14b_snapshot.txt').write_text(str(DEST) + '\n')
    print('READY', DEST, 'tensor GiB', total_size / 2**30, flush=True)

if __name__ == '__main__': main()
