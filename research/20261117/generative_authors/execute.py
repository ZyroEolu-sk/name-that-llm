from pathlib import Path
import argparse,json,hashlib,os,traceback
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT);SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/generative_authors_v1'
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--preflight-only',action='store_true');a=parser.parse_args()
 for name,h in json.loads((SOURCE/'build_manifest.json').read_text())['files_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
 book=json.loads((ROOT/'notebooks/convergencia/qwen_generativo_por_autor.ipynb').read_text())
 assert ''.join(next(c for c in book['cells'] if c['id']=='definitions')['source'])==(SOURCE/'core.py').read_text()
 ns={'RUN_TRAINING':True,'PREFLIGHT_ONLY':a.preflight_only}
 try:
  for c in book['cells']:
   if c['cell_type']=='code':exec(compile(''.join(c['source']),'qwen_generativo_por_autor.ipynb:'+c['id'],'exec'),ns)
 except BaseException as e:
  (OUT/'error.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc(),'pid':os.getpid()},indent=2)+'\n');raise
if __name__=='__main__':main()
