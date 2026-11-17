import argparse,json,hashlib,os
from pathlib import Path
root=Path(__file__).resolve().parents[3];os.chdir(root)
assert not (root/'outputs/llm_boosting_v1/USER_PAUSED.json').exists(), 'Paused by user; explicit resume authorization required'
p=argparse.ArgumentParser();p.add_argument('--checks-only',action='store_true');p.add_argument('--after-solar',action='store_true');args=p.parse_args()
if args.after_solar and not args.checks_only:
    from solar_priority import wait_for_solar
    wait_for_solar(root/'outputs/llm_boosting_v1')
book=json.loads((root/'notebooks/convergencia/boosting_llm_lora.ipynb').read_text())
source=''.join(''.join(c['source']) for c in book['cells'] if c['metadata'].get('llm_boost_definition'))
assert hashlib.sha256(source.encode()).hexdigest()==book['metadata']['name_that_llm']['core_sha256']
assert source==(root/'research/20261114/llm_boosting/core.py').read_text()
ns={'CHECKS_ONLY':args.checks_only,'__name__':'__notebook__'}
for c in book['cells']:
    if c['cell_type']=='code' and (c['metadata'].get('llm_boost_definition') or c['id']=='train'):
        exec(compile(''.join(c['source']),c['id'],'exec'),ns)
