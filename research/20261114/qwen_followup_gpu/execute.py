"""Execute the chosen notebook stage with no additional experiment logic."""
import argparse,hashlib,json,os,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['cpu','gpu']);args=parser.parse_args()
if args.stage=='gpu':
    assert not (ROOT/'outputs/qwen_followup_gpu_v1/USER_PAUSED.json').exists(), 'Paused for shutdown; resume explicitly from saved checkpoint'
book=json.loads((ROOT/'notebooks/convergencia/qwen_lora_interpretacion.ipynb').read_text())
source=''.join(''.join(c['source']) for c in book['cells'] if c['metadata'].get('followup_definition'))
assert source==(ROOT/'research/20261114/qwen_followup_gpu/core.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest()==book['metadata']['name_that_llm']['core_sha256']
ns={}
exec(compile(source,'qwen_lora_interpretacion.ipynb:definitions','exec'),ns)
try:
 cell=next(c for c in book['cells'] if c['id']=='train-'+args.stage)
 exec(compile(''.join(cell['source']),'qwen_lora_interpretacion.ipynb:'+cell['id'],'exec'),ns)
except BaseException:
 ns['follow_status'](args.stage,'failed',traceback=traceback.format_exc())
 raise
