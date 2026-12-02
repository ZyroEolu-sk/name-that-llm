"""Download selected public tables/docs into an isolated research directory."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from kaggle.api.kaggle_api_extended import KaggleApi

from .audit_external_data_sources import OUT, REPORT

FILES = {
    'crtproduction/name-that-llm-open-pool': ['ntl_open_pool.parquet', 'sources.csv', 'per_model.csv', 'panel_gaps.csv'],
    'prvsiyan/prvsiyans-extended-name-that-llm-dataset': ['README.md', 'passages_clean.csv', 'provenance_summary.json', 'label_summary.csv'],
    'enaimaan/ntl-openai-generated-responses': ['README.md', 'LICENSE.md', 'train.parquet', 'attribution.json'],
    'danielandresmiranda/ntl-openrouter-glm-kimi': ['README.md', 'ntl_openrouter_glm_kimi.csv'],
    'zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations': ['README.md', 'ntl_proxy_generations.csv'],
    'kilupy/ntl-claude-family-passages': ['README.md', 'ntl_claude_family_passages.parquet', 'stats.json'],
    'kilupy/ntl-18-model-corpus': ['README.md', 'ntl_18model_passages.parquet', 'stats.json'],
    'zeminglii/ntl-own-exact-route-generations': ['README.md', 'passages.csv'],
    'olegzholobov/name-that-llm-response-corpus': ['README.txt', 'external_short_wide.parquet', 'manifest.json', 'validation.json', 'data_dictionary.json', 'source_catalog.csv'],
}


def download(item):
    ref, files = item
    api = KaggleApi(); api.authenticate()
    dest = OUT / ref.replace('/', '__')
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    # Descargamos únicamente los archivos seleccionados de cada fuente.
    for name in files:
        target = dest / name
        if not target.exists():
            api.dataset_download_file(ref, name, path=str(dest), quiet=True)
        if not target.exists() and target.with_name(target.name + '.zip').exists():
            import zipfile
            archive_path = target.with_name(target.name + '.zip')
            with zipfile.ZipFile(archive_path) as archive:
                assert all('/' not in n and '\\' not in n for n in archive.namelist()), 'Unexpected archive paths'
                archive.extractall(dest)
        assert target.exists(), target
        records.append({'file': name, 'bytes': target.stat().st_size,
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        print('Downloaded ' + ref + '/' + name, flush=True)
    return {'ref': ref, 'files': records}


def main():
    # Normalizamos los metadatos de los inventarios anteriores.
    inventory = json.loads((REPORT / 'dataset_inventory.json').read_text())
    for r in inventory['sources']:
        if r['status'] == 'readable':
            path = OUT / r['ref'].replace('/', '__') / 'dataset-metadata.json'
            meta = json.loads(path.read_text()); meta = meta.get('info', meta)
            r['title'], r['licenses'] = meta.get('title'), meta.get('licenses')
    (REPORT / 'dataset_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + '\n')
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(download, FILES.items()))
    (REPORT / 'downloads.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    print('Research downloads complete; no training inputs modified', flush=True)


if __name__ == '__main__':
    main()
