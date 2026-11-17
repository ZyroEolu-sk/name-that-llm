import hashlib,json,os,re,shutil,subprocess,zipfile
from pathlib import Path
from urllib.parse import urlsplit,unquote
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
REPORT=Path('reports/repository_cleanup_20261117');target=REPORT/'organization_manifest.json'
assert not target.exists(),'Organization already started; inspect before resuming'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
mapping={}
for folder,stems in {'analisis':['eda','auditoria_epocas_y_parada','auditoria_validacion_original','comparacion_todos_los_experimentos'],'baselines':['benchmark','bert_lora','modernbert_large','tfidf_tuning']}.items():
 for stem in stems:mapping[f'notebooks/{stem}.ipynb']=f'notebooks/{folder}/{stem}.ipynb'
for a,b in mapping.items():assert Path(a).is_file() and not Path(b).exists()
protected={str(p):sha(p) for p in Path('notebooks/convergencia').glob('*.ipynb')}
backup=REPORT/'organization_before.zip'
files=list(mapping)+['AGENTS.md','.gitignore','README.md','notebooks/README.md','notebooks/indice.ipynb','docs/estructura.md','docs/README.md','reports/README.md','research/20261117/repository_cleanup/refresh_catalog.py']+[str(p) for p in Path('docs/notebooks').iterdir() if p.is_file()]
with zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f)
with zipfile.ZipFile(backup) as z:
 assert z.testzip() is None
 for f in files:assert z.read(f)==Path(f).read_bytes()
manifest={'utc':datetime.now(timezone.utc).isoformat(),'status':'prepared','moves':[{'original':a,'destino':b,'sha256_before':sha(a)} for a,b in mapping.items()],'frozen_notebooks':protected,'backup':str(backup),'ignore_rules':['/notebooks/archivo/','/notebooks/kaggle/']}
target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
for a,b in mapping.items():
 old=Path(a);new=Path(b);d=json.loads(old.read_text());before=json.loads(old.read_text());new.parent.mkdir(exist_ok=True)
 def relink(match):
  value=match.group(1);u=urlsplit(value)
  if u.scheme or not u.path or u.path.startswith('/'):return match.group(0)
  resolved=(old.parent/unquote(u.path)).resolve()
  if not resolved.is_relative_to(ROOT):return match.group(0)
  relative=str(resolved.relative_to(ROOT));dest=Path(mapping.get(relative,relative))
  if not dest.exists() and relative not in mapping:return match.group(0)
  link=os.path.relpath(dest,new.parent)
  if u.fragment:link+='#'+u.fragment
  return ']('+link+')'
 for c in d['cells']:
  if c['cell_type']=='markdown':
   waslist=isinstance(c['source'],list);s=re.sub(r'\]\(([^)]+)\)',relink,''.join(c['source']))
   c['source']=s.splitlines(keepends=True) if waslist else s
 assert [c for c in d['cells'] if c['cell_type']!='markdown']==[c for c in before['cells'] if c['cell_type']!='markdown']
 assert d['metadata']==before['metadata']
 if d==before:old.rename(new)
 else:new.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n');old.unlink()
for m in manifest['moves']:m['sha256_after']=sha(m['destino'])
p=Path('.gitignore');s=p.read_text()
if '/notebooks/kaggle/' not in s:s+='\n# Local Kaggle kernels and submission notebooks\n/notebooks/kaggle/\n'
p.write_text(s)
# Preserve the entire previous instruction history; keep operational sections verbatim.
history=Path('docs/historial/AGENTS_antes_organizacion_20261117.md')
assert not history.exists();shutil.copy2('AGENTS.md',history)
old=Path('AGENTS.md').read_text();sections=re.split(r'(?=^## )',old,flags=re.M)
keep=[
'Generativos18 reanudados','Pausa de entrenamientos — 17','Generativos por autor y seguimiento','Ablación sin GLM autorizada',
'Augmentation reanudado — 17 de noviembre, tarde','Generación con prompts reconstruidos autorizada','Claude/GPT ampliados',
'Publicación incremental autorizada','Ampliar generación de modelos pendientes','Pilotos completos',
'Prioridad vigente: clasificación','Organización de notebooks siguiendo AAPI','Fuente de verdad y categorías',
'Diseño y auditoría','Procedencia y evaluación','Repositorio compartido']
header='# Instrucciones vigentes para Name That LLM\n\n## Organización y consulta\n\nEl usuario autorizó conservar evidencia favorable y desfavorable. Los resultados negativos deben figurar en el registro actual; la preferencia histórica de ocultarlos queda superada para esta organización.\n\nEntradas: reports/indice.html y reports/indice.csv; notebooks/indice.ipynb; docs/notebooks/README.md. Los ocho notebooks generales se movieron a notebooks/analisis/ y notebooks/baselines/. Mapa verificable: reports/repository_cleanup_20261117/organization_manifest.json. Los nueve de notebooks/convergencia/ conservan sus rutas y bytes congelados. notebooks/experimentos/ es el destino de nuevas campañas, no una orden para migrar las existentes. No recrear las rutas antiguas con constructores históricos sin revisar el mapa.\n\nnotebooks/archivo/ y notebooks/kaggle/ están ignorados por Git. El archivo conserva 54 notebooks y un ZIP de cinco copias retiradas. No borrar evidencia, predicciones ni checkpoints por esta reorganización. Este workspace carece de .git; no inicializarlo ni modificar los checkouts de los publicadores como parte de la limpieza.\n\n## Historial y alcance de las instrucciones\n\n[Historial íntegro anterior](docs/historial/AGENTS_antes_organizacion_20261117.md). Las secciones operativas siguientes se conservaron literalmente. Antes de intervenir en una campaña histórica, leer también su sección en ese historial y sus informes/protocolos. Trasladar una instrucción al historial NO cancela sus límites ni renueva autorizaciones de ejecución; prevalecen las peticiones posteriores del usuario y los estados vivos. No reanudar trabajos por abrir el proyecto.\n\nPara los experimentos nuevos, usar el mismo identificador en research/<id>/, reports/experimentos/<id>/ y outputs/<id>/, y registrarlos en reports/indice.csv mediante el generador. Las campañas históricas conservan sus rutas por fecha y sus datos congelados. Cada conclusión debe distinguir desarrollo, reserva histórica y Kaggle, y enlazar su evidencia. Los IDs, PIDs y contadores históricos no sustituyen comprobar procesos y locks.\n\n'
selected=[s for s in sections[1:] if any(s.startswith('## '+key) for key in keep)]
assert len(selected)==len(keep),(len(selected),len(keep))
Path('AGENTS.md').write_text(header+''.join(selected))
manifest['instruction_history']=str(history);manifest['history_sha256']=sha(history);manifest['operational_sections_preserved']=len(selected)
# Teach the existing catalog to apply the relocation map without changing historical manifests.
p=Path('research/20261117/repository_cleanup/refresh_catalog.py');s=p.read_text()
needle="rows=M['retained'];esc=html.escape"
replacement=needle+"\nORG=json.loads(Path('reports/repository_cleanup_20261117/organization_manifest.json').read_text())\nRELOCATIONS={r['original']:r['destino'] for r in ORG['moves']}\nfor r in rows:\n r['ruta']=RELOCATIONS.get(r['ruta'],r['ruta'])\n if '/analisis/' in r['ruta']:r['grupo']='Análisis y auditorías'\n elif '/baselines/' in r['ruta']:r['grupo']='Baselines'\n"
assert needle in s;s=s.replace(needle,replacement)
s=s.replace("paths={r['original']:r['archivo'] for r in M['archived']}","paths={r['original']:r['archivo'] for r in M['archived']};paths.update(RELOCATIONS)")
s=s.replace('La raíz contiene 9 notebooks de consulta y baselines; convergencia/, 9 de comparaciones y campañas; kaggle/, 5 de referencia y entrega. Las campañas actuales mantienen sus rutas. archivo/ está excluido en .gitignore.','La raíz contiene el índice; analisis/ contiene 4 cuadernos y baselines/, otros 4. convergencia/ conserva 9 cuadernos de campañas con rutas congeladas. kaggle/ conserva 5 notebooks. archivo/ y kaggle/ están excluidos en .gitignore. experimentos/ es el destino de campañas nuevas.')
s=s.replace('[Resultados completos del 17 de noviembre](../../reports/classification_results_20261117/tabla_completa.html)','[Registro de experimentos](../../reports/indice.html) · [Resultados completos del 17 de noviembre](../../reports/classification_results_20261117/tabla_completa.html)')
p.write_text(s)
target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
subprocess.run(['python3','research/20261117/repository_cleanup/refresh_catalog.py'],check=True)
subprocess.run(['python3','research/20261117/repository_cleanup/build_registry.py'],check=True)
Path('notebooks/experimentos').mkdir(exist_ok=True)
Path('notebooks/experimentos/README.md').write_text('# Experimentos nuevos\n\nDestino para nuevos notebooks de comparaciones controladas. Usar un nombre que identifique la idea y el mismo ID de campaña en código, informe y outputs.\n\nLos nueve notebooks existentes permanecen en [convergencia](../convergencia/) porque sus rutas forman parte de fuentes y auditorías congeladas. No se duplican aquí.\n\n[Registro y conclusiones](../../reports/indice.html) · [Catálogo de notebooks](../../docs/notebooks/README.md).\n')
Path('README.md').write_text('# Name That LLM\n\nClasificación de textos por su modelo generador. El proyecto conserva resultados favorables, negativos e inconclusos con sus controles y evidencia.\n\n## Consultar el trabajo\n\n- [Registro de experimentos: estado, controles y conclusiones](reports/indice.html) y [CSV](reports/indice.csv).\n- [Todas las mediciones recopiladas](reports/classification_results_20261117/tabla_completa.html).\n- [Qué contienen los 23 notebooks conservados](docs/notebooks/README.md) e [índice Jupyter](notebooks/indice.ipynb).\n- [Recursos externos y licencias](recursos_concurso/README.md).\n- [Ideas pendientes](reports/classification_results_20261117/catalogo_y_pendientes.csv).\n\n## Resultados de referencia\n\nLa reproducción pública 0,687 tiene puntuación registrada en Kaggle. El envío separado del 0,702 debe consultarse en su [estado](reports/public_notebook_submission_0702_20261117.json): el título no prueba su puntuación.\n\nEn reserva local, el piloto Qwen media8 obtuvo 39,44%; atención8, 36,30%. El augmentation natural/equilibrado obtuvo 35,37%/35,74% frente al control 39,44%; no hay mejora demostrada con esa receta. Son pilotos exploratorios, no convergencia ni cifras comparables directamente con Kaggle. [Evidencia de pilotos](reports/screening_completion_20261116.json) · [Augmentation](reports/augmentation_effect_results_20261116.json).\n\n## Estructura\n\n| Carpeta | Contenido |\n|---|---|\n| notebooks/analisis/ | EDA, auditorías y comparación general |\n| notebooks/baselines/ | TF-IDF, BERT y ModernBERT |\n| notebooks/convergencia/ | Nueve campañas con rutas congeladas |\n| notebooks/experimentos/ | Destino de experimentos nuevos |\n| notebooks/kaggle/ | Entregas y reproducciones; ignorado por Git |\n| notebooks/archivo/ | Histórico recuperable; ignorado por Git |\n| research/ | Fuentes específicas de campañas; históricos por fecha |\n| tools/, config/, tests/ | Herramientas, configuración y comprobaciones |\n| reports/ | Registro, resultados pequeños y auditorías |\n| outputs/ | Pesos, predicciones y logs locales |\n| data/ | Originales, datos externos y augmentation |\n| recursos_concurso/ | Recursos aprobados y procedencia |\n| docs/, paper/ | Metodología, historial y artículo |\n\n[Organización y compatibilidad](docs/estructura.md). Las rutas de datos y campañas congeladas permanecen estables. Las excepciones de publicación de augmentation se conservan.\n\n## Trabajo y ejecución\n\nLeer [AGENTS.md](AGENTS.md) y los estados vivos antes de ejecutar o reanudar. Mover documentación no inicia entrenamientos. [Historial íntegro de instrucciones](docs/historial/AGENTS_antes_organizacion_20261117.md).\n\nEste workspace no contiene .git. Los checkouts de publicación en outputs/shared/ tienen estado independiente: esta organización local no publica cambios ni sustituye sus README o .gitignore.\n')
Path('docs/estructura.md').write_text('# Organización del repositorio\n\nLa entrada principal es [el registro de experimentos](../reports/indice.html). El catálogo de notebooks conserva los propósitos; cada ficha en reports/experimentos/ conecta conclusiones, controles y fuentes originales.\n\n## Notebooks\n\nUn índice en la raíz, cuatro notebooks en analisis/, cuatro en baselines/, nueve en convergencia/ y cinco en kaggle/: 23 en total. Los 54 históricos permanecen en archivo/. Tanto archivo/ como kaggle/ están excluidos en .gitignore. experimentos/ recibe nuevos trabajos; los nueve cuadernos de convergencia conservan rutas y hashes congelados.\n\n[Mapa de los ocho movimientos](../reports/repository_cleanup_20261117/organization_manifest.json) · [Archivo anterior](notebooks/archivo.md).\n\nLos ocho cuadernos movidos buscan la raíz recorriendo los directorios superiores. Sus celdas de código, salidas y metadatos se conservan; solo se adaptan enlaces Markdown relativos. Los constructores y auditores históricos que escriben las rutas antiguas no se ejecutaron ni reescribieron: antes de reutilizarlos, resolver la ruta con el mapa y revisar sus expectativas de hashes. No sobrescribir una fuente congelada.\n\n## Experimentos y evidencia\n\nPara trabajo nuevo, usar el mismo identificador en research/<id>/, reports/experimentos/<id>/ y outputs/<id>/. Separar código, conclusiones y archivos pesados. Cada ficha debe indicar pregunta, control, datos/partición, configuración, métrica, diferencia/incertidumbre, conclusión y enlaces a predicciones. Los campos sin enlace directo deben quedar explícitamente pendientes, nunca inventados.\n\nEl índice inicial agrupa 232 comparaciones en 38 familias y añade cuatro seguimientos; no son ensayos independientes. Las 432 mediciones históricas y las ideas pendientes siguen accesibles desde el registro. Generador: research/20261117/repository_cleanup/build_registry.py, que solo lee evidencia y escribe documentación.\n\n## Datos, fuentes e historial\n\nLos originales conservan sus rutas data/train.csv, data/test.csv y archivos oficiales asociados; moverlos ahora rompería contratos congelados. data/external/ y data/augmentation/ ya separan fuentes externas y generación. Los nuevos datasets deben incluir procedencia, licencia, versión/hash y separación de particiones.\n\nresearch/ conserva fuentes históricas por fecha; tools/ agrupa utilidades compartidas. AGENTS.md contiene instrucciones operativas y remite al [historial íntegro](historial/AGENTS_antes_organizacion_20261117.md). Las restricciones de una campaña no caducan al mover su relato al historial.\n\n## Compatibilidad previa\n\nnotebooks/artifacts/ enlaza a outputs/notebook_artifacts/; docs/research_20261108/ enlaza a docs/estilometria/; research/20261117/resource_review/ enlaza a recursos_concurso/revision/. Son accesos de compatibilidad, no copias nuevas. Las revisiones históricas con enlaces a recursos aprobados se mantienen para consulta; nuevas descargas van en carpetas nuevas.\n\nLa organización local no modifica los checkouts de publicación en outputs/shared/. Git conserva código, configuraciones, notebooks seleccionados e informes pequeños; quedan fuera checkpoints, descargas y cachés según .gitignore, además de Kaggle y archivo. Se mantienen las excepciones de releases autorizadas.\n')
p=Path('reports/README.md');s=p.read_text();s=s.replace('# Informes y auditorías','# Informes y auditorías\n\n[Registro central con búsqueda](indice.html) · [CSV](indice.csv) · [Fichas por experimento](experimentos/).\n\nEl registro conserva resultados favorables, negativos e inconclusos. Agrupa comparaciones históricas y seguimientos; no cuenta ensayos independientes.');p.write_text(s)
p=Path('docs/README.md');s=p.read_text();s=s.replace('## Notebooks y resultados','## Notebooks y resultados\n\n- [Registro central de experimentos y conclusiones](../reports/indice.html).');s+='\n[Historial íntegro de instrucciones antes de organizar](historial/AGENTS_antes_organizacion_20261117.md).\n';p.write_text(s)
for name,h in protected.items():assert sha(name)==h
with zipfile.ZipFile(backup) as z:
 for a,b in mapping.items():
  old=json.loads(z.read(a));now=json.loads(Path(b).read_text())
  assert [c for c in old['cells'] if c['cell_type']!='markdown']==[c for c in now['cells'] if c['cell_type']!='markdown']
  assert old['metadata']==now['metadata']
 assert history.read_bytes()==z.read('AGENTS.md')
manifest['status']='complete';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'moved':len(mapping),'frozen_preserved':len(protected),'AGENTS_before_bytes':history.stat().st_size,'AGENTS_after_bytes':Path('AGENTS.md').stat().st_size},ensure_ascii=False))
