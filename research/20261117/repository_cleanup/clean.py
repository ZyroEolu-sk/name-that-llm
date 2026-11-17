import collections, hashlib, json, os, shutil, zipfile
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
os.chdir(ROOT)
AUDIT=ROOT/'reports/repository_cleanup_20261117'
AUDIT.mkdir(exist_ok=True)
assert not (AUDIT/'completed.json').exists(), 'Cleanup already applied'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(name,x):(AUDIT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
moves=[('notebooks/artifacts','outputs/notebook_artifacts',True),('docs/research_20261108','docs/estilometria',True),('research/20261117/resource_review','recursos_concurso/revision',True),('estado del arte.md','docs/referencias/estado_del_arte.md',False)]
for a,b,_ in moves:
 assert Path(a).exists() and not Path(a).is_symlink(),a
 assert not Path(b).exists(),b
# Preserve exact notebooks and operational code; index is the sole editable notebook.
protected={}
for base in ['notebooks','tools','research','config']:
 for p in Path(base).rglob('*'):
  if p.is_file() and p.suffix in ('.ipynb','.py','.cjs','.json') and '__pycache__' not in p.parts and p!=Path('notebooks/indice.ipynb') and not str(p).startswith('research/20261117/repository_cleanup/'):
   protected[str(p)]=sha(p)
dump('protected_before.json',protected)
# Hash the relocated trained artifacts as well.
artifact_hashes={str(p):sha(p) for p in Path('notebooks/artifacts').rglob('*') if p.is_file()}
dump('artifact_hashes_before.json',artifact_hashes)
by_size=collections.defaultdict(list)
for p in Path('recursos_concurso').rglob('*'):
 if p.is_file() and not p.is_symlink():by_size[p.stat().st_size].append(p)
duplicates=[];hashes={}
for p in Path('research/20261117/resource_review').rglob('*'):
 if not p.is_file() or p.is_symlink() or p.stat().st_size==0:continue
 for q in by_size[p.stat().st_size]:
  for f in [p,q]:
   if str(f) not in hashes:hashes[str(f)]=sha(f)
  if hashes[str(p)]==hashes[str(q)]:
   duplicates.append({'old':str(p),'canonical':str(q),'sha256':hashes[str(p)],'bytes':p.stat().st_size});break
caches=[]
for base in ['tools','tests','research']:
 for p in Path(base).rglob('*.pyc'):
  if '__pycache__' in p.parts and not p.is_symlink():
   source_name=p.name.split('.cpython-')[0]+'.py'
   source=p.parent.parent/source_name
   if source.exists():caches.append({'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'source':str(source)})
# Refuse relocation if a process has an open file or working directory in any tree.
prefixes=[str(ROOT/a) for a,_,_ in moves if Path(a).is_dir()]
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  paths=[os.readlink(proc/'cwd')]
  for fd in (proc/'fd').iterdir():
   try:paths.append(os.readlink(fd))
   except (FileNotFoundError,PermissionError):pass
  assert not any(t==x or t.startswith(x+'/') for t in paths for x in prefixes), 'Active file in relocation scope: '+proc.name
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
plan={'created_utc':datetime.now(timezone.utc).isoformat(),'moves':moves,'duplicates':duplicates,'caches':caches,'no_git_root':not Path('.git').exists()}
dump('plan.json',plan)
with zipfile.ZipFile(AUDIT/'documentation_before.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ['README.md','.gitignore','notebooks/indice.ipynb','estado del arte.md']:
  z.write(name,name)
with zipfile.ZipFile(AUDIT/'documentation_before.zip') as z:assert z.testzip() is None
Path('docs/historial').mkdir(parents=True,exist_ok=True)
# Literal historical copy: .txt avoids rendering old relative links as current links.
shutil.copy2('README.md','docs/historial/README_original_20261107.txt')
for a,b,alias in moves:
 Path(b).parent.mkdir(parents=True,exist_ok=True);Path(a).rename(b)
 if alias:Path(a).symlink_to(os.path.relpath(b,Path(a).parent),target_is_directory=True)
for item in duplicates:
 old=Path(item['old']);canonical=Path(item['canonical'])
 assert sha(old)==sha(canonical)==item['sha256']
 # Resolve the parent because the old review directory is now a compatibility link.
 physical=old.parent.resolve()/old.name
 physical.unlink();physical.symlink_to(os.path.relpath(canonical.resolve(),physical.parent))
 assert sha(old)==item['sha256']
for item in caches:
 p=Path(item['path'])
 if p.exists() and sha(p)==item['sha256']:p.unlink()
for parent in sorted({Path(x['path']).parent for x in caches},reverse=True):
 if parent.exists() and not any(parent.iterdir()):parent.rmdir()
ignore=Path('.gitignore');text=ignore.read_text()
addition='\n# Local parser environment and disposable caches\n.venv-syntax-parser/\n.ruff_cache/\n.mypy_cache/\n\n# Staging copies of reviewed public resources\nrecursos_concurso/revision/\n'
if '.venv-syntax-parser/' not in text:ignore.write_text(text+addition)
for name,h in protected.items():assert Path(name).exists() and sha(Path(name))==h,name
for name,h in artifact_hashes.items():assert sha(Path(name))==h,name
result={'completed_utc':datetime.now(timezone.utc).isoformat(),'moves':moves,'duplicate_copies_replaced_by_links':len(duplicates),'duplicate_bytes_removed':sum(x['bytes'] for x in duplicates),'cache_files_removed':len(caches),'cache_bytes_removed':sum(x['bytes'] for x in caches),'protected_files_verified':len(protected),'artifact_files_verified':len(artifact_hashes),'protected_sources_unchanged':True,'checkpoints_deleted':0,'git_remote_changed':False,'compatibility_aliases':[a for a,b,alias in moves if alias]}
dump('completed.json',result);print(json.dumps(result,ensure_ascii=False))
