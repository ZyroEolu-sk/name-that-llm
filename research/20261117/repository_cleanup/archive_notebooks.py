import csv,hashlib,json,os,shutil,subprocess,tempfile,zipfile
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
REPORT=Path('reports/repository_cleanup_20261117');ARCH=Path('notebooks/archivo/20261117')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (REPORT/'archivo_manifest.json').exists(),'Archive already started; inspect before resuming'
rows=list(csv.DictReader(open('docs/notebooks/catalogo.csv')))
arch=[r for r in rows if r['recomendacion']=='Archivar']
removed=[r for r in rows if r['recomendacion'] in ('Consolidar copia','Copia de lectura opcional')]
retained=[r for r in rows if r['recomendacion'].startswith('Conservar')]
assert (len(rows),len(arch),len(removed),len(retained))==(82,54,5,23)
for r in rows:assert sha(r['ruta'])==r['sha256'],r['ruta']
for r in removed:
 if r['recomendacion']=='Consolidar copia':
  a=json.loads(Path(r['ruta']).read_text());b=json.loads(Path(r['copia_canonica']).read_text())
  parts=lambda n:[(''.join(c.get('source',[])),c.get('outputs',[])) for c in n['cells'] if c['cell_type']=='code']
  assert parts(a)==parts(b),r['ruta']
before={r['ruta']:json.loads(Path(r['ruta']).read_text()) for r in retained}
moves=[{'original':r['ruta'],'archivo':str(ARCH/Path(r['ruta']).relative_to('notebooks')),'sha256':r['sha256'],'proposito':r['proposito']} for r in arch]
sidecars=[];copies=[]
for r in arch:
 p=Path(r['ruta'])
 if 'kaggle' not in p.parts:continue
 for f in p.parent.iterdir():
  if f.suffix=='.json' and f.name.startswith('kernel-metadata'):
   assert json.loads(f.read_text()).get('code_file')==p.name
   sidecars.append({'original':str(f),'archivo':str(ARCH/f.relative_to('notebooks')),'sha256':sha(f)})
  elif f.suffix=='.py':copies.append({'original':str(f),'archivo':str(ARCH/f.relative_to('notebooks')),'sha256':sha(f)})
for m in moves+sidecars+copies:assert not Path(m['archivo']).exists()
ARCH.mkdir(parents=True)
backup=ARCH/'copias_y_documentacion_antes.zip'
backups=[r['ruta'] for r in removed]+['notebooks/indice.ipynb','notebooks/eda.ipynb','README.md','notebooks/README.md','docs/README.md','docs/estructura.md','.gitignore','research/20261117/repository_cleanup/build_catalog.py']+[str(p) for p in Path('docs/notebooks').iterdir() if p.is_file()]
with zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as z:
 for f in backups:z.write(f,f)
with zipfile.ZipFile(backup) as z:
 assert z.testzip() is None
 for f in backups:assert z.read(f)==Path(f).read_bytes(),f
shutil.copy2('docs/notebooks/catalogo.csv',REPORT/'catalogo_antes_archivo.csv')
manifest={'utc':datetime.now(timezone.utc).isoformat(),'status':'prepared','retained':retained,'archived':moves,'metadata_moved':sidecars,'python_companions_copied':copies,'removed_with_backup':removed,'backup':str(backup),'backup_sha256':sha(backup),'archive_root':str(ARCH),'ignore_rule':'/notebooks/archivo/','limitations':'Restaurar las rutas archivadas antes de usar antiguos lanzadores. No se modifican fuentes de experimentos congelados ni se ejecutan campañas.'}
(REPORT/'archivo_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
p=Path('.gitignore');p.write_text(p.read_text()+'\n# Historical notebooks and recoverable redundant copies\n/notebooks/archivo/\n')
for m in moves+sidecars:
 dest=Path(m['archivo']);dest.parent.mkdir(parents=True,exist_ok=True);Path(m['original']).rename(dest)
for m in copies:shutil.copy2(m['original'],m['archivo'])
for r in removed:Path(r['ruta']).unlink()
for p in sorted({Path(r['ruta']).parent for r in arch+removed},key=lambda p:len(p.parts),reverse=True):
 if p.is_dir() and not any(p.iterdir()):p.rmdir()
p=Path('notebooks/eda.ipynb');s=p.read_text();assert '](prompt_reconstruction.ipynb)' in s
p.write_text(s.replace('](prompt_reconstruction.ipynb)','](archivo/20261117/prompt_reconstruction.ipynb)'))
p=Path('research/20261117/repository_cleanup/build_catalog.py');s=p.read_text();needle="DEST=Path('docs/notebooks');DEST.mkdir(parents=True,exist_ok=True)"
assert needle in s
p.write_text(s.replace(needle,"if Path('reports/repository_cleanup_20261117/archivo_manifest.json').exists():\n import runpy\n runpy.run_path(str(Path(__file__).with_name('refresh_catalog.py')),run_name='__main__')\n raise SystemExit\n"+needle,1))
p=Path('README.md');s=p.read_text().replace('Revisión de los 82 notebooks: qué hacen y cuáles conservar o archivar','Los 23 notebooks conservados: propósito y evidencia').replace('Experimentos, análisis y entregas. Las rutas ejecutables se conservan mientras se decide su reorganización.','23 cuadernos conservados; 54 históricos en archivo/, excluido de Git.')
s=s.replace('- [Índice en Jupyter]','- [Archivo de 54 notebooks y copias retiradas](docs/notebooks/archivo.md).\n- [Índice en Jupyter]');p.write_text(s)
p=Path('docs/README.md');p.write_text(p.read_text().replace('Qué hace cada notebook y propuesta de conservación','Qué contiene cada notebook conservado'))
p=Path('docs/estructura.md');s=p.read_text();a=s.index('## Notebooks pendientes de decisión');b=s.index('## Limpieza aplicada',a)
s=s[:a]+'## Notebooks organizados\n\nQuedan 23 notebooks: 9 en la raíz, 9 en convergencia/ y 5 en kaggle/. Los 54 históricos están en notebooks/archivo/20261117/, excluido mediante /notebooks/archivo/ en .gitignore. Tres copias de código y dos presentaciones AAPI se retiraron con respaldo ZIP verificable dentro del archivo.\n\nEl [catálogo](notebooks/README.md) explica qué aporta cada uno. El [índice del archivo](notebooks/archivo.md) conserva rutas originales, propósitos e instrucciones de recuperación. Archivar no clasifica un experimento como fallido: sus resultados y checkpoints permanecen en outputs/ y reports/.\n\nLas fuentes de las campañas actuales mantienen rutas y bytes. Los lanzadores históricos necesitan restaurar las rutas archivadas; no se modificaron sus fuentes congeladas. Los metadatos Kaggle se trasladaron junto a los notebooks. Los dos scripts Python compañeros se conservaron también en sus ubicaciones originales.\n\n'+s[b:];p.write_text(s)
manifest['status']='moved';(REPORT/'archivo_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
subprocess.run(['python3','research/20261117/repository_cleanup/refresh_catalog.py'],check=True)
for m in moves+sidecars:assert sha(m['archivo'])==m['sha256'] and not Path(m['original']).exists(),m
for m in copies:assert sha(m['archivo'])==m['sha256']==sha(m['original'])
for r in removed:assert not Path(r['ruta']).exists()
for r in retained:
 p=Path(r['ruta']);now=json.loads(p.read_text());old=before[str(p)]
 if p.name=='indice.ipynb':assert all(c['cell_type']=='markdown' for c in now['cells'])
 elif p.name=='eda.ipynb':
  assert [c for c in now['cells'] if c['cell_type']!='markdown']==[c for c in old['cells'] if c['cell_type']!='markdown']
  assert now['metadata']==old['metadata']
 else:assert sha(p)==r['sha256'],str(p)
active=[p for p in Path('notebooks').rglob('*.ipynb') if 'archivo' not in p.parts and 'artifacts' not in p.parts]
assert len(active)==23
assert len(list(ARCH.rglob('*.ipynb')))==54
with tempfile.TemporaryDirectory(prefix='ntl-ignore-check-') as tmp:
 subprocess.run(['git','init','-q',tmp],check=True);shutil.copy2('.gitignore',Path(tmp)/'.gitignore')
 q=subprocess.run(['git','-C',tmp,'check-ignore','--stdin'],input='notebooks/archivo/20261117/modelo.ipynb\nnotebooks/eda.ipynb\n',capture_output=True,text=True)
 assert q.stdout.splitlines()==['notebooks/archivo/20261117/modelo.ipynb'],q.stdout
v={'utc':datetime.now(timezone.utc).isoformat(),'passed':True,'retained_notebooks':23,'archived_notebooks_sha256_verified':54,'removed_copies_backed_up':5,'retained_byte_identical':21,'retained_code_outputs_unchanged_except_markdown_index':True,'markdown_only_changes':['notebooks/indice.ipynb','notebooks/eda.ipynb'],'metadata_moved':len(sidecars),'python_companions_originals_preserved':len(copies),'gitignore_checked_with_git':True,'backup_verified':str(backup),'experiment_execution':False}
(REPORT/'archivo_verificacion.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
manifest['status']='complete';(REPORT/'archivo_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(v,ensure_ascii=False))
