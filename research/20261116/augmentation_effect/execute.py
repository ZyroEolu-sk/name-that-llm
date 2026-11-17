"""Execute the notebook's frozen definitions; report failures without restarting."""
import argparse,hashlib,json,os,traceback
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/augmentation_effect_v1'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    manifest=json.loads((SOURCE/'build_manifest.json').read_text())
    for name,h in manifest['files_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    book=json.loads((ROOT/'notebooks/convergencia/qwen_augmentation_controlado.ipynb').read_text())
    assert ''.join(next(c for c in book['cells'] if c['id']=='definitions')['source'])==(SOURCE/'core.py').read_text()
    ns={'RUN_TRAINING':True,'PREFLIGHT_ONLY':args.preflight_only}
    try:
        for c in book['cells']:
            if c['cell_type']=='code':exec(compile(''.join(c['source']),'qwen_augmentation_controlado.ipynb:'+c['id'],'exec'),ns)
    except BaseException as error:
        record={'phase':'failed','pid':os.getpid(),'utc':datetime.now(timezone.utc).isoformat(),'error':repr(error),'traceback':traceback.format_exc()}
        p=OUT/'error.json';p.write_text(json.dumps(record,indent=2)+'\n');(OUT/'gpu_state.json').write_text(json.dumps(record,indent=2)+'\n')
        raise
if __name__=='__main__':main()
