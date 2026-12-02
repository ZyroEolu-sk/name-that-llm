"""Organize data without cleaning rows, changing labels, or touching live batches."""
import csv,hashlib,json,os,re,shutil,sys,zipfile,collections
from pathlib import Path
from datetime import datetime,timezone
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
OUT=Path('reports/data_organization_20261117');OUT.mkdir(exist_ok=True)
assert not (OUT/'completed.json').exists(),'Already organized; inspect reports before repeating'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,d):
 Path(p).parent.mkdir(parents=True,exist_ok=True)
 Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def rel(p):return str(Path(p).resolve().relative_to(ROOT))
def alias(old,new):
 old,new=Path(old),Path(new);old.parent.mkdir(parents=True,exist_ok=True)
 assert not old.exists() and not old.is_symlink(),str(old)
 old.symlink_to(os.path.relpath(new,old.parent),target_is_directory=new.is_dir())
def csvout(p,rows,fields=None):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def metadata(path):
 p=Path(path)
 try:
  d=json.loads(p.read_text());return d.get('info',d)
 except (OSError,ValueError):return {}
def source_info(folder):
 d=metadata(Path(folder)/'dataset-metadata.json')
 owner=d.get('ownerUser','');slug=d.get('datasetSlug','')
 licenses=d.get('licenses',[])
 return {'source_url':f'https://www.kaggle.com/datasets/{owner}/{slug}' if owner and slug else '',
         'license_declared':'; '.join(x.get('name','') for x in licenses if isinstance(x,dict)) or 'not_recorded',
         'upstream_version':d.get('currentVersionNumber',d.get('versionNumber')),
         'source_id':owner+'__'+slug if owner and slug else Path(folder).name}
operations=[];datasets=[];active_views=[]
def add_dataset(identifier,category,path,version,old='',live=False,source=None):
 datasets.append({'dataset_id':identifier,'category':category,'path':str(path),'version':version,'legacy_path':str(old),'live':live,**(source or {'source_url':'','license_declared':'project_provenance','upstream_version':None})})
def move(old,new):
 old,new=Path(old),Path(new);assert old.exists() and not old.is_symlink(),str(old)
 assert not new.exists(),str(new)
 operations.append({'old':str(old),'new':str(new),'kind':'directory' if old.is_dir() else 'file'})
# Official files and the historical materialized catalog.
for name in ['train.csv','test.csv','sample_submission.parquet','name-that-llm.zip']:
 move('data/'+name,'data/original/'+name)
add_dataset('official','original','data/original','official_snapshot','data/',source={'source_url':'https://www.kaggle.com/competitions/name-that-llm','license_declared':'competition_terms','upstream_version':None})
move('data/all_data.csv','data/derived/historical_catalog_v001/all_data.csv')
add_dataset('historical_catalog_v001','derived','data/derived/historical_catalog_v001','historical','data/all_data.csv')
# Four completed early generated batches; keep the legacy discovery directory as a view.
for p in sorted(Path('data/generated').iterdir()):
 if p.is_dir():
  dest=Path('data/augmentation/batches')/p.name;move(p,dest)
  add_dataset(p.name,'generated',dest,'historical',p)
# Do not move any batch read by the active collectors or publishers.
for p in sorted(Path('data/augmentation').glob('pilot_*')):
 if not p.is_dir():continue
 dest=Path('data/augmentation/batches')/p.name
 if p.name in {'pilot_v003','pilot_v004','pilot_v005_low'}:
  move(p,dest);add_dataset(p.name,'generated',dest,'historical',p)
 else:
  active_views.append({'view':str(dest),'target':str(p)})
  add_dataset(p.name,'generated',dest,'live_or_published_source',p,live=True)
# Existing publication paths are not changed.
for p in sorted(Path('data/augmentation/releases').iterdir()):
 if p.is_dir():add_dataset('release_'+p.name,'release',p,p.name,p,live=p.name!='v005_low')
# Legacy source registry remains compatible and is inventoried explicitly.
add_dataset('legacy_augmentation_registry','generated_registry','data/augmentation','historical_registry','data/augmentation')
for p in sorted(Path('data/experiments').iterdir()):
 if p.is_dir():
  dest=Path('data/derived')/p.name;move(p,dest);add_dataset(p.name,'derived',dest,'frozen_historical',p)
# Older downloaded datasets get their own source/version directory.
for p in sorted(Path('data/external/research_20261107').iterdir()):
 if p.is_dir():
  info=source_info(p);dest=Path('data/external')/info['source_id']/'snapshot_20261107'/'raw'
  move(p,dest);add_dataset(info['source_id']+'__20261107','external',dest,'snapshot_20261107',p,source=info)
 elif p.suffix=='.csv':
  dest=Path('data/derived/external_candidates_20261107')/p.name;move(p,dest)
add_dataset('external_candidates_20261107','derived','data/derived/external_candidates_20261107','historical','data/external/research_20261107')
p=Path('data/external/augmentation_v006_alternatives')
# This pool belongs to the ongoing supervisor: only add a view, not a physical move.
view=Path('data/derived/augmentation_v006_alternatives')
active_views.append({'view':str(view),'target':str(p)})
add_dataset('augmentation_v006_alternatives','external_candidates',view,'existing_filtered_pool',p,live=True)
p=Path('data/external/reconstructed_prompts_20261116');info=source_info(p)
view=Path('data/external')/info['source_id']/'snapshot_20261116'/'raw'
active_views.append({'view':str(view),'target':str(p)})
add_dataset(info['source_id']+'__20261116','reconstructed_prompts',view,'snapshot_20261116',p,live=True,source=info)
# Move dataset payloads out of the resource library; keep fichas/code and compatibility links.
resource_datasets={'02_external_training_candidates','03_vertex_gemini_proxy_gpt','04_openrouter_harvest','06_prvsiyan_extended','07_open_pool','08_tells_v4','10_keisuke_extra_gen','13_ntl_130k_clean'}
metadata_copies=[]
for name in sorted(resource_datasets):
 p=Path('recursos_concurso')/name;info=source_info(p)
 dest=Path('data/external')/info['source_id']/'snapshot_20261117'/'raw'
 assert not dest.exists(),str(dest)
 for f in sorted(p.rglob('*')):
  if f.is_file() and not f.is_symlink() and f.suffix in {'.csv','.parquet','.jsonl'}:
   move(f,dest/f.relative_to(p))
 for filename in ['dataset-metadata.json','LICENSE','LICENSE.md']:
  f=p/filename
  if f.exists():metadata_copies.append({'old':str(f),'new':str(dest/filename)})
 add_dataset(info['source_id']+'__20261117','external',dest,'snapshot_20261117',p,source=info)
# Collect immutable hashes before moving anything. Live trees are excluded.
before={}
for op in operations:
 p=Path(op['old']);files=sorted(p.rglob('*')) if p.is_dir() else [p]
 for f in files:
  if f.is_file() and not f.is_symlink():before[str(f)]=sha(f)
protected_code={str(p):sha(p) for p in Path('notebooks').rglob('*.ipynb') if 'artifacts' not in p.parts}
# Live processes are recorded, not paused, restarted, or modified.
live=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  b=p.read_bytes()
  if any(x in b for x in [b'publish_augmentation/publish.py',b'publish_augmentation/v008/publish.py',b'publish_augmentation/v009/publish.py',b'tools.retry_augmentation',b'execute_staged.py']):
   live.append({'pid':int(p.parent.name),'cmdline_sha256':hashlib.sha256(b).hexdigest()})
 except OSError:pass
plan={'utc':datetime.now(timezone.utc).isoformat(),'operations':operations,'active_views':active_views,'metadata_copies':metadata_copies,'datasets':datasets,'files_before_sha256':before,'notebooks_before_sha256':protected_code,'live_processes_observed':live}
dump(OUT/'plan.json',plan)
with zipfile.ZipFile(OUT/'metadata_before.zip','x',zipfile.ZIP_DEFLATED) as z:
 for name in ['tools/build_dataset.py','tests/test_build_dataset.py','AGENTS.md','.gitignore','README.md','docs/estructura.md','recursos_concurso/README.md']:z.write(name,name)
# Apply relocations with old paths resolving to identical bytes.
for op in operations:
 old,new=Path(op['old']),Path(op['new']);new.parent.mkdir(parents=True,exist_ok=True);old.rename(new);alias(old,new)
for v in active_views:alias(v['view'],v['target'])
for c in metadata_copies:
 Path(c['new']).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(c['old'],c['new'])
# Accept two paths only when they refer to the same physical original file.
p=Path('tools/build_dataset.py');s=p.read_text()
needle='    if len(originals) != 1:'
replacement='''    # A compatibility alias is the same source, not a second dataset.
    unique_originals = []
    for path in originals:
        if not any(path.samefile(other) for other in unique_originals):
            unique_originals.append(path)
    originals = unique_originals
    if len(originals) != 1:'''
assert needle in s;s=s.replace(needle,replacement,1);p.write_text(s)
# Only deduplicate byte-identical inactive downloaded payloads; never frozen outputs/live batches.
payloads=[]
for d in datasets:
 if d['category']!='external' or d['live']:continue
 for p in Path(d['path']).rglob('*'):
  if p.is_file() and not p.is_symlink() and p.suffix in {'.csv','.parquet','.jsonl'} and p.stat().st_size>=4096:payloads.append(p)
by_hash=collections.defaultdict(list)
for p in payloads:by_hash[(p.stat().st_size,sha(p))].append(p)
duplicates=[]
for (size,h),group in by_hash.items():
 if len(group)<2:continue
 group.sort(key=lambda p:('snapshot_20261117' not in str(p),str(p)));canonical=group[0]
 for duplicate in group[1:]:
  assert duplicate.read_bytes()==canonical.read_bytes()
  tmp=duplicate.with_name(duplicate.name+'.dedup-link');assert not tmp.exists()
  tmp.symlink_to(os.path.relpath(canonical,duplicate.parent));os.replace(tmp,duplicate)
  duplicates.append({'duplicate':str(duplicate),'canonical':str(canonical),'sha256':h,'bytes_redundant_removed':size,'recovery':'copy canonical bytes back to duplicate path after removing its symlink'})
dump(OUT/'exact_file_duplicates.json',duplicates)
# Expose frozen input tables from outputs without relocating or modifying those files.
snapshots=collections.defaultdict(list)
names={'original.csv','augmentation.csv','train.csv','test.csv','fit_rows.csv','dev_rows.csv','holdout_rows.csv','fit_originals.parquet','dev_originals.parquet','holdout_originals.parquet'}
for base,dirs,files in os.walk('outputs'):
 dirs[:]=[d for d in dirs if d not in ['shared','notebook_backups','models','pretrained','__pycache__']]
 for name in files:
  if name not in names:continue
  p=Path(base)/name
  if p.is_symlink():continue
  try:
   columns=pq.ParquetFile(p).schema.names if p.suffix=='.parquet' else next(csv.reader(p.open()))
  except (ValueError,OSError,StopIteration):continue
  if not ('text' in columns or ('id' in columns and 'prompt_id' in columns)):continue
  campaign=p.parts[1];view=Path('data/derived/frozen_snapshots')/Path(*p.parts[1:])
  alias(view,p);snapshots[campaign].append({'source':str(p),'view':str(view),'sha256':sha(p)})
for campaign,files in snapshots.items():
 add_dataset('snapshot_'+campaign,'frozen_snapshot',Path('data/derived/frozen_snapshots')/campaign,'existing_experiment',Path('outputs')/campaign)
dump(OUT/'frozen_input_views.json',dict(snapshots))
# Export existing partitions by ID. Never draw a new split.
official={r['id']:r for r in csv.DictReader(open('data/original/train.csv'))}
split_index=[]
for campaign in ['generative_authors_v1','augmentation_effect_v1','pca_qwen_lora_v1']:
 source=Path('outputs')/campaign/'protocol.json';protocol=json.loads(source.read_text());parts=protocol['partitions']
 assert set(parts)=={'fit','dev','holdout'}
 for ids in parts.values():assert isinstance(ids,list) and set(ids)<=set(official) and len(ids)==len(set(ids))
 ids_sets={k:set(v) for k,v in parts.items()};prompt_sets={k:{official[i]['prompt_id'] for i in ids} for k,ids in parts.items()}
 for a,b in [('fit','dev'),('fit','holdout'),('dev','holdout')]:assert ids_sets[a].isdisjoint(ids_sets[b]) and prompt_sets[a].isdisjoint(prompt_sets[b])
 fingerprint=hashlib.sha256(json.dumps({k:sorted(v) for k,v in sorted(parts.items())},sort_keys=True).encode()).hexdigest()
 folder=Path('data/splits')/('prompt_'+fingerprint[:12]);folder.mkdir(parents=True,exist_ok=True)
 for kind,ids in parts.items():
  p=folder/(kind+'_ids.csv');rows=[{'id':i,'prompt_id':official[i]['prompt_id']} for i in sorted(ids)]
  if not p.exists():csvout(p,rows)
 manifest=folder/'manifest.json';meta=json.loads(manifest.read_text()) if manifest.exists() else {'partition_sha256':fingerprint,'rows':{k:len(v) for k,v in parts.items()},'prompt_disjoint':True,'source_protocols':[]}
 entry={'campaign':campaign,'path':str(source),'sha256':sha(source)}
 if entry not in meta['source_protocols']:meta['source_protocols'].append(entry)
 dump(manifest,meta);split_index.append({'campaign':campaign,'folder':str(folder),'partition_sha256':fingerprint,'source_protocol':str(source)})
csvout('data/splits/catalog.csv',split_index)
# CSV/Parquet tables are indexed independently of dataset totals, which can overlap.
file_rows=[];catalog=[]
for d in datasets:
 folder=Path(d['path']);tables=[]
 # Root registry only indexes its own files; do not ingest every pilot/release again.
 paths=folder.glob('*') if d['category']=='generated_registry' else folder.rglob('*')
 for p in sorted(paths):
  if not p.is_file() or p.suffix not in {'.csv','.parquet'}:continue
  # Raw response folders may contain transcripts; table discovery remains conservative.
  try:
   if p.suffix=='.parquet':
    pf=pq.ParquetFile(p);columns=pf.schema.names;n=pf.metadata.num_rows
   else:
    with p.open(newline='') as f:
     reader=csv.reader(f);columns=next(reader);n=sum(1 for _ in reader)
  except (OSError,ValueError,StopIteration,UnicodeError):continue
  text_col=next((x for x in ['text','response','passage','generated_text'] if x in columns),'')
  label_col=next((x for x in ['model','training_target','label','author'] if x in columns),'')
  role='labeled_text_candidate' if text_col and label_col else 'unlabeled_text' if text_col else 'metadata_or_split'
  if d['category']=='reconstructed_prompts':role='reconstructed_prompt_source'
  if p.name=='test.csv':role='official_unlabeled_test'
  h=sha(p);item={'file_id':hashlib.sha256((d['dataset_id']+'|'+str(p)).encode()).hexdigest()[:16],'dataset_id':d['dataset_id'],'path':str(p),'physical_path':rel(p),'role':role,'rows':n,'bytes':p.stat().st_size,'sha256':h,'columns':json.dumps(columns,ensure_ascii=False),'text_column':text_col,'label_column':label_col,'live':d['live'],'license_declared':d['license_declared']}
  file_rows.append(item);tables.append(item)
 mf=Path('data/catalog_manifests')/(d['dataset_id']+'.json')
 detail={**d,'physical_path':rel(folder),'table_files':tables,'rights_status':'declared_license_only_pending_full_review' if d['category'] in ['external','external_candidates','reconstructed_prompts'] else 'preserve_original_provenance','cleaning_status':'not_cleaned_by_this_operation','input_bytes_unchanged':True,'raw_policy':'Do not edit sources in place. Export reviewed versions to data/cleaned/.','organization_utc':datetime.now(timezone.utc).isoformat()}
 dump(mf,detail)
 catalog.append({k:d[k] for k in ['dataset_id','category','version','path','legacy_path','live','source_url','license_declared']}|{'physical_path':rel(folder),'manifest':str(mf),'table_files':len(tables),'text_tables':sum(x['role']=='labeled_text_candidate' for x in tables),'status':'live_do_not_move' if d['live'] else 'source_preserved'})
csvout('data/catalog.csv',catalog);csvout('data/catalog_files.csv',file_rows)
for name,body in {
'data/cleaned/README.md':'# Versiones limpiadas\\n\\nCrear aquí <dataset_id>/<recipe_version>/ con una versión nueva, manifiesto, reglas y hashes de entrada. No hay ninguna limpieza aplicada todavía. No sobrescribir raw, originales, releases ni snapshots.\\n',
'data/quarantine/README.md':'# Decisiones y cuarentena\\n\\nRegistrar exclusiones por ID estable, fuente/hash, fila, motivo y versión de regla. No borrar la respuesta original. Los rechazos de colectores y las llamadas inciertas permanecen en sus lotes de origen.\\n',
'data/augmentation/batches/README.md':'# Lotes de generaciones\\n\\nLos históricos inactivos se encuentran aquí. Los lotes leídos por colectores/publicadores son enlaces a sus rutas existentes y no se han movido. accepted/samples no significa que todas las filas sean aptas para cualquier entrenamiento. Conservar identidad, source_prompt_group, prompts, raw y rechazos. No concatenar releases y sus lotes como fuentes disjuntas.\\n'
}.items():Path(name).parent.mkdir(parents=True,exist_ok=True);Path(name).write_text(body.replace('\\n','\n'))
Path('data/README.md').write_text('''# Datos del proyecto

- original/: archivos oficiales intactos; las rutas data/train.csv y data/test.csv siguen como enlaces de compatibilidad.
- external/<fuente>/<snapshot>/raw/: versiones descargadas sin limpiar.
- augmentation/batches/: lotes propios, con respuestas, prompts y procedencia; los activos mantienen su ubicación física anterior.
- augmentation/releases/: paquetes publicados; sin cambios.
- derived/: mezclas históricas y vistas de los inputs congelados de outputs/.
- splits/: particiones existentes exportadas por ID y verificadas por prompt; no se han creado nuevos cortes.
- cleaned/: futuras versiones limpiadas. Está preparada, sin datasets transformados.
- quarantine/: futuros registros de exclusión y decisión, conservando las fuentes.
- catalog.csv: inventario por dataset/lote.
- catalog_files.csv: tablas concretas, esquema, filas, hash, rol y estado vivo.
- catalog_manifests/: procedencia y límites de cada fuente.

La limpieza exhaustiva se hará después: esta operación solo organiza y elimina copias de archivos idénticos mediante enlaces. No deduplica muestras, normaliza textos, corrige etiquetas ni descarta filas. Los tamaños/recuentos de varias vistas del mismo corpus no se suman.

Las rutas antiguas siguen accesibles por enlaces para los protocolos congelados. Para nuevo trabajo usar las rutas del catálogo. No recorrer indiscriminadamente todos los CSV: hay predicciones, estadísticas, prompts, particiones y exports solapados. Seleccionar por file_id y role, y congelar el hash antes de limpiar.

Conservar el texto exacto y calcular versiones normalizadas únicamente para diagnóstico. Revisar conflictos entre etiquetas/proveedores, procedencia, licencia y derivación de prompts; una etiqueta declarada no es identidad verificada. No filtrar por longitud, estilo, fórmulas o calidad lingüística sin justificar el criterio para atribución de autores.

Los filtros aprendidos y umbrales se ajustan solo con FIT; DEV y reserva no deciden reglas de limpieza. source_prompt_group y todos los ancestros de una mezcla deben conservarse para excluir derivados reservados. No concatenar versiones sucesivas ni el v004 ya incluido en v005.

Los enlaces de inputs en derived/frozen_snapshots/ son vistas de evidencia de experimentos anteriores, no fuentes nuevas para entrenar. Los datos vivos requieren una copia fijada antes de cualquier evaluación.

La reorganización es local: no publica datos nuevos ni modifica checkouts o releases del equipo.
''')
p=Path('recursos_concurso/README.md');s=p.read_text();p.write_text(s+'\n## Ubicación de datasets\n\nLos archivos de datos se han organizado bajo data/external/<fuente>/<snapshot>/raw/. Aquí se conservan fichas, licencias, código de referencia y enlaces de compatibilidad. [Catálogo de datos](../data/catalog.csv) · [Estructura y política de limpieza](../data/README.md).\n')
p=Path('AGENTS.md');s=p.read_text();header='''## Organización de datos — 17 de noviembre

El usuario autorizó organizar los datos y aclaró que la limpieza exhaustiva vendrá después. Fuentes intactas en data/original/, data/external/<fuente>/<snapshot>/raw/ y data/augmentation/batches/. Rutas anteriores conservadas por enlaces. Los lotes/pools que usan colectores/publicadores no se movieron físicamente; sus entradas en batches/external son vistas. Releases y checkouts intactos.

Consultar data/README.md, data/catalog.csv y data/catalog_files.csv; manifiestos en data/catalog_manifests/. Solo se consolidaron archivos descargados idénticos, no muestras. NO limpiar raw, originales, snapshots ni releases en sitio: producir versiones nuevas en data/cleaned/ y decisiones por ID en data/quarantine/. Mantener texto exacto, etiqueta/procedencia y source_prompt_group/ancestros; no convertir la etiqueta declarada en identidad verificada. No ajustar filtros con reserva.

Particiones existentes en data/splits/, verificadas por IDs y grupos, sin nuevos cortes. derived/frozen_snapshots/ enlaza inputs históricos en outputs/; no tratarlos como muestras nuevas. tools/build_dataset acepta alias del mismo fichero oficial, pero sigue rechazando dos originales independientes.

El usuario pidió recomendaciones sobre notebooks de limpieza y prohibió crearlos: no se ha creado ninguno. No interpretar esta organización como autorización para entrenar, aplicar filtros o publicar datasets.

'''
pos=s.index('\n')+1;p.write_text(s[:pos]+'\n'+header+s[pos:])
# Verify old paths still yield identical content, including deduplicated payloads.
for path,h in before.items():assert Path(path).is_file() and sha(path)==h,path
for path,h in protected_code.items():assert sha(path)==h,path
for v in active_views:assert Path(v['view']).resolve()==Path(v['target']).resolve()
completed={'utc':datetime.now(timezone.utc).isoformat(),'passed':True,'relocations':len(operations),'files_verified_via_legacy_paths':len(before),'datasets_cataloged':len(catalog),'table_files_cataloged':len(file_rows),'active_views':len(active_views),'exact_file_duplicates_replaced':len(duplicates),'redundant_bytes_removed':sum(d['bytes_redundant_removed'] for d in duplicates),'frozen_input_views':sum(map(len,snapshots.values())),'split_protocols_exported':len(split_index),'unique_partitions':len({r['partition_sha256'] for r in split_index}),'notebooks_unchanged':len(protected_code),'notebooks_created':0,'sample_rows_deleted':0,'labels_changed':0,'training_started':False,'new_publication':False}
dump(OUT/'completed.json',completed);print(json.dumps(completed,ensure_ascii=False))
