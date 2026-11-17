"""Inventory selected public augmentation sources without changing training data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

from . import ROOT

OUT = ROOT / 'data/external/research_20261107'
REPORT = ROOT / 'reports/external_data_20261107'
SOURCES = [
    'crtproduction/name-that-llm-open-pool',
    'prvsiyan/prvsiyans-extended-name-that-llm-dataset',
    'enaimaan/ntl-openai-generated-responses',
    'danielandresmiranda/ntl-openrouter-glm-kimi',
    'zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations',
    'kilupy/ntl-claude-family-passages',
    'kilupy/ntl-18-model-corpus',
    'zeminglii/ntl-own-exact-route-generations',
    'olegzholobov/name-that-llm-response-corpus',
    'maniceet/name-that-llm-openrouter-openai-generations',
]


def inspect(ref):
    api = KaggleApi(); api.authenticate()
    dest = OUT / ref.replace('/', '__')
    dest.mkdir(parents=True, exist_ok=True)
    record = {'ref': ref, 'url': 'https://www.kaggle.com/datasets/' + ref,
              'directory': str(dest.relative_to(ROOT))}
    try:
        response = api.dataset_list_files(ref, page_size=100)
        assert not response.next_page_token, 'Additional file pages need review'
        record['files'] = [{'name': f.name, 'bytes': f.total_bytes} for f in response.files]
        api.dataset_metadata(ref, str(dest))
        record['status'] = 'readable'
        meta = json.loads((dest / 'dataset-metadata.json').read_text())
        meta = meta.get('info', meta)
        record['title'] = meta.get('title')
        record['licenses'] = meta.get('licenses')
    except Exception as error:
        record['status'] = 'unavailable'
        record['error'] = str(error)
    (dest / 'inventory.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    return record


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(inspect, SOURCES))
    value = {'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'sources': records,
             'used_in_low_reasoning_experiment': False}
    (REPORT / 'dataset_inventory.json').write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
