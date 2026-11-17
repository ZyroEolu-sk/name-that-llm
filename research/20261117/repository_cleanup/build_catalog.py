import collections,csv,hashlib,html,json,os,re
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
if Path('reports/repository_cleanup_20261117/archivo_manifest.json').exists():
 import runpy
 runpy.run_path(str(Path(__file__).with_name('refresh_catalog.py')),run_name='__main__')
 raise SystemExit
DEST=Path('docs/notebooks');DEST.mkdir(parents=True,exist_ok=True)
# Reviewed purposes. Execution state must be read from campaign state, not these titles.
DESCRIPTIONS='''auditoria_epocas_y_parada|Auditoría|Revisar historiales, épocas, parada y presupuesto de los ajustes.
auditoria_validacion_original|Auditoría|Verificar originales, hashes, particiones por prompt y contaminación.
benchmark|Entrenamiento y evaluación|Comparar TF-IDF/SVM original con 50 textos experimentales de Astra.
bert_lora|Entrenamiento y evaluación|Ajustar BERT Mini completo o con LoRA y preparar predicciones.
cnn_embeddings|Entrenamiento y evaluación|Comparar CNN sobre estados ModernBERT con promedio de tokens.
comparacion_todos_los_experimentos|Consulta de resultados|Reunir resultados y protocolos de las campañas históricas.
conv_transformer|Entrenamiento y evaluación|Comparar CNN más atención adicional con el control ModernBERT.
eda|Análisis de datos|Explorar calidad, cobertura, longitud, estilo y grupos de los textos oficiales.
ensemble_0632_augmentation_entrenamiento|Preparación y entrenamiento|Borrador Kaggle para añadir mezclas al componente de dominio de Reliable.
estado_y_reanudacion_20261109|Seguimiento histórico|Consultar el estado y las opciones de continuación del 9 de noviembre.
estado_y_reanudacion_20261110|Seguimiento histórico|Consultar el estado y las opciones de continuación del 10 de noviembre.
experimento_mezclas_originales|Entrenamiento y evaluación|Comparar fragmentos recombinados del mismo autor con su control.
indice|Navegación|Localizar notebooks y propósitos; contiene solo Markdown.
modernbert_large|Entrenamiento y evaluación|Ajustar ModernBERT-large y compararlo con TF-IDF/SVM.
preparacion_augmentation_validacion|Preparación de datos|Congelar y filtrar augmentation conservando procedencia y grupos reservados.
preparacion_mezclas_originales|Preparación de datos|Construir mezclas de fragmentos del mismo autor conservando las particiones.
prompt_reconstruction|Investigación y preparación|Estudiar reconstrucción de prompts y preparar un piloto desde respuestas agrupadas.
prompt_subspace|Entrenamiento y evaluación|Atenuar direcciones asociadas al contenido del prompt.
siamese_hard_negatives|Entrenamiento y evaluación|Comparar pérdida triplet y negativos difíciles con clasificación convencional.
style_memory|Entrenamiento y evaluación|Comparar memoria de prototipos estilométricos por autor con el control.
stylometry_tfidf|Entrenamiento y evaluación|Añadir características estilométricas explícitas al encoder ModernBERT.
tfidf_tuning|Entrenamiento y evaluación|Seleccionar regularización y pesos de vistas del clasificador TF-IDF/SVM.
validacion_ideas_augmentation|Entrenamiento y evaluación|Comparar control y seis ideas con augmentation y distintas semillas.
validacion_ideas_modernbert|Entrenamiento y evaluación|Comparar control y seis ideas con originales y presupuesto común.
avisos_finalizacion|Seguimiento|Observar ajustes terminados y emitir avisos sin entrenar.
boosting_llm_lora|Entrenamiento y evaluación|Comparar correctores Qwen con LoRA secuenciales con la combinación por promedio.
boosting_neuronal_secuencial|Entrenamiento y evaluación|Entrenar correctores FC sobre un encoder congelado y comparar con promedio.
cnn_atencion_sintaxis|Entrenamiento y evaluación|Comparar texto, POS y sintaxis con CNN y atención.
cnn_sintaxis_comparacion_capas|Entrenamiento y evaluación|Comparar ajuste completo, últimos cuatro bloques y encoder congelado.
comparacion_permutacion_omision|Consulta de resultados|Contrastar resultados pareados de permutar y omitir palabras.
focal_gram_controlado|Entrenamiento y evaluación|Campaña extensa de focal loss, Gram y covarianza con controles de capacidad.
mezclas_originales|Entrenamiento y evaluación|Comparar mezclas del mismo autor con controles y parada por desarrollo.
modelo_base|Entrenamiento y evaluación|Entrenar el control ModernBERT con selección y parada por desarrollo.
omision_palabras|Entrenamiento y evaluación|Medir el efecto de omitir parte de las palabras de ajuste.
originales_recuperados|Reanudación de entrenamiento|Continuar ajustes recuperados de Kaggle preservando checkpoint, optimizador y RNG.
pca_angulos_fc|Extracción y clasificación|Comparar PCA, ángulos y cabezas FC sobre ModernBERT congelado.
permutacion_frases|Entrenamiento y evaluación|Medir el efecto de cambiar el orden de frases completas.
permutacion_palabras|Entrenamiento y evaluación|Medir el efecto de reordenar parte de las palabras.
piloto_focal_gram|Entrenamiento y evaluación|Piloto reducido de CE, focal, media y Gram con cinco ajustes.
piloto_qwen_multicapa_pooling|Entrenamiento y evaluación|Comparar media de ocho capas y atención en pilotos Qwen de 300 pasos.
piloto_referencia_local|Extracción y clasificación|Añadir rasgos de sorpresa por token obtenidos de Qwen3-8B Base.
piloto_ultimos_bloques|Entrenamiento y evaluación|Ajustar los últimos cuatro bloques y reutilizar el control completo.
politica_repeticiones|Consulta de resultados|Consultar criterios históricos de repetición de semillas; AGENTS contiene la política vigente.
qwen_augmentation_controlado|Entrenamiento y evaluación|Comparar Qwen control con muestreo sintético natural y equilibrado.
qwen_augmentation_sin_glm|Entrenamiento y evaluación|Excluir GLM del ajuste y evaluar las 18 clases frente a controles con GLM.
qwen_capas_contrastes_interpretacion|Extracción y clasificación|Estudiar capas y PCA contrastivo de Qwen y sus representaciones de autoría.
qwen_diagnostico_metricas|Consulta de resultados|Mostrar métricas por autor, confusiones, incertidumbre y complementariedad.
qwen_generativo_por_autor|Entrenamiento y evaluación|Ajustar 18 adaptadores Qwen y clasificar por probabilidad media del texto.
qwen_lora_interpretacion|Entrenamiento y evaluación|Comparar pooling, CNN y R-Drop en Qwen; IG histórico inválido por NaN.
qwen_multicapa_pooling_rdrop|Entrenamiento y evaluación|Campaña extensa de lectura multicapa, atención y R-Drop.
qwen_pca_angulos_fc|Entrenamiento y clasificación|Ajustar LoRA limpio y comparar capas, PCA y cabezas geométricas.
referencias_locales_sorpresa|Extracción y clasificación|Comparar sorpresa de dos LLM locales completos sin generar continuaciones.
seis_ideas_ensemble_qwen|Entrenamiento y evaluación|Medir seis variantes ModernBERT y su complementariedad con Qwen.
sintaxis_jerarquica|Entrenamiento y evaluación|Comparar texto, POS, sintaxis y sintaxis desordenada.
sintaxis_jerarquica_cabeza_profunda|Entrenamiento y evaluación|Comparar vistas sintácticas con una cabeza profunda común.
texto_y_etiquetas_pos|Entrenamiento y evaluación|Comparar texto original con texto más categorías gramaticales POS.
distortion|Entrenamiento y evaluación|Comparar dos vistas de distorsión del texto para atribución.
fusion|Entrenamiento y evaluación|Combinar representaciones Qwen con vistas lingüísticas de forma controlada.
stability|Entrenamiento y evaluación|Ponderar rasgos según su estabilidad entre prompts.
transformer_style_memory|Entrenamiento y evaluación|Añadir rama lingüística entrenable y memoria de estilo a Qwen congelado.
full_finetune_weighted_ensemble|Entrenamiento y evaluación|Entrenar dos ModernBERT y SVM y seleccionar su combinación.
full_finetune_weighted_ensemble_inference|Inferencia|Aplicar el ensemble completo sin internet y escribir submission.parquet.
baseline|Entrenamiento e inferencia|Baseline CPU autónomo TF-IDF/SVM para la entrega de Kaggle.
bert_submission|Inferencia|Aplicar BERT Mini guardado sobre el test de Kaggle.
modernbert_submission|Inferencia|Aplicar la receta seleccionada ModernBERT y TF-IDF con pesos guardados.
tfidf_tuned_submission|Entrenamiento e inferencia|Ajustar la receta TF-IDF experimental fijada y generar la entrega.
0-687-it-actually-works|Reproducción externa|Copia del ensemble público; reproducción histórica con score 0.687.'''
PURPOSE={k:(r,d) for k,r,d in (line.split('|',2) for line in DESCRIPTIONS.splitlines())}
rows=[]
for p in sorted(Path('notebooks').rglob('*.ipynb')):
 if 'artifacts' in p.parts:continue
 d=json.loads(p.read_text());md='\n'.join(''.join(c.get('source',[])) for c in d['cells'] if c['cell_type']=='markdown')
 titles=re.findall(r'^# ([^\n]+)',md,re.M);title=titles[0] if titles else p.stem
 if p.stem in PURPOSE:role,purpose=PURPOSE[p.stem]
 elif p.name=='train.ipynb':
  role='Entrenamiento remoto'
  if 'convergence_continue' in str(p):purpose='Continuación remota histórica desde checkpoint; semilla '+('42' if '42' in str(p) else '43')+'.'
  elif 'convergence_originals' in str(p):purpose='Control y seis variantes ModernBERT en Kaggle; semilla '+('42' if '42' in str(p) else '43')+'.'
  elif 'full_finetune' in str(p):purpose=PURPOSE['full_finetune_weighted_ensemble'][1]
  elif 'reliable_splice' in str(p):purpose='Borrador del SVC de dominio de Reliable con mezclas de originales.'
  else:raise ValueError(str(p))
 elif p.name=='inference.ipynb':role,purpose=PURPOSE['full_finetune_weighted_ensemble_inference']
 else:raise ValueError('Purpose not reviewed: '+str(p))
 group=('Presentación AAPI' if 'aapi' in p.parts else 'Convergencia y pilotos' if 'convergencia' in p.parts else 'Kaggle' if 'kaggle' in p.parts else 'Investigación 20261108' if 'research_20261108' in p.parts else 'Investigación 20261109' if 'research_20261109' in p.parts else 'Generales')
 notes=[]
 if group=='Presentación AAPI':notes.append('Copia para lectura del original; no es otro experimento.')
 if p.stem in ['focal_gram_controlado','qwen_multicapa_pooling_rdrop','referencias_locales_sorpresa','cnn_atencion_sintaxis','cnn_sintaxis_comparacion_capas']:notes.append('Campaña amplia o histórica; consultar protocolos y cola vigente antes de ejecutar.')
 if p.stem=='qwen_lora_interpretacion':notes.append('No interpretar los gradientes integrados históricos; incidencia conservada.')
 if group=='Investigación 20261109':notes.append('También existe copia de despliegue en Kaggle; no es otro ensayo independiente.')
 rows.append(dict(ruta=str(p),grupo=group,funcion=role,proposito=purpose,titulo=title,kernel=d.get('metadata',{}).get('kernelspec',{}).get('name',''),celdas_codigo=sum(c['cell_type']=='code' for c in d['cells']),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),notas=' '.join(notes)))
# Recommendations concern retention, not execution. No notebook is deleted here.
DUPLICATES={
 'notebooks/ensemble_0632_augmentation_entrenamiento.ipynb':'notebooks/kaggle/reliable_splice_train/train.ipynb',
 'notebooks/research_20261109/full_finetune_weighted_ensemble.ipynb':'notebooks/kaggle/full_finetune_ensemble_train/train.ipynb',
 'notebooks/research_20261109/full_finetune_weighted_ensemble_inference.ipynb':'notebooks/kaggle/full_finetune_ensemble_inference/inference.ipynb'}
CURRENT={'qwen_generativo_por_autor','qwen_augmentation_sin_glm','qwen_augmentation_controlado'}
USEFUL={'eda','indice','comparacion_todos_los_experimentos','auditoria_epocas_y_parada','auditoria_validacion_original','qwen_diagnostico_metricas','piloto_focal_gram','piloto_qwen_multicapa_pooling','piloto_referencia_local','piloto_ultimos_bloques','qwen_pca_angulos_fc'}
REFERENCE={'benchmark','bert_lora','modernbert_large','tfidf_tuning','baseline','bert_submission','modernbert_submission','tfidf_tuned_submission','0-687-it-actually-works'}
SUPERSEDED={'focal_gram_controlado':'piloto_focal_gram.ipynb','qwen_multicapa_pooling_rdrop':'piloto_qwen_multicapa_pooling.ipynb','referencias_locales_sorpresa':'piloto_referencia_local.ipynb','cnn_sintaxis_comparacion_capas':'piloto_ultimos_bloques.ipynb'}
source_files=[]
for base in ['tools','research','config']:
 for p in Path(base).rglob('*'):
  if not p.is_file() or p.suffix not in ['.py','.cjs','.json'] or 'repository_cleanup' in p.parts or 'resource_review' in p.parts:continue
  if p.stat().st_size<2000000:source_files.append((str(p),p.read_text(errors='replace')))
for r in rows:
 path=Path(r['ruta']);stem=path.stem
 r['referencias_codigo']='; '.join(name for name,text in source_files if r['ruta'] in text)
 r['copia_canonica']=''
 if r['ruta'] in DUPLICATES:
  target=DUPLICATES[r['ruta']];a=json.loads(path.read_text());b=json.loads(Path(target).read_text())
  code=lambda n:'\n'.join(''.join(c.get('source',[])) for c in n['cells'] if c['cell_type']=='code')
  outputs=lambda n:[c.get('outputs',[]) for c in n['cells'] if c['cell_type']=='code']
  assert code(a)==code(b) and outputs(a)==outputs(b)
  r.update(recomendacion='Consolidar copia',puede_borrarse='Sí, tras conservar el Markdown propio y actualizar las referencias.',motivo='Código y salidas idénticos a la copia de Kaggle; diferencias de presentación conservadas en el respaldo.',copia_canonica=target,carpeta_propuesta='archivo/copias_consolidadas')
 elif r['grupo']=='Presentación AAPI':
  r.update(recomendacion='Copia de lectura opcional',puede_borrarse='Sí, si no se necesita esta presentación; conservar el original ejecutable.',motivo='Misma campaña con las celdas divididas para lectura. No es un ensayo nuevo.',copia_canonica=str(Path('notebooks/convergencia')/path.name),carpeta_propuesta='lectura/aapi')
 elif stem in CURRENT:
  why={'qwen_generativo_por_autor':'Vinculado al entrenamiento de 18 adaptadores en curso al revisar.','qwen_augmentation_sin_glm':'Campaña pausada con checkpoint recuperable; mantener la fuente congelada.','qwen_augmentation_controlado':'Control y comparación de augmentation ya evaluados; referencia para la ablación sin GLM.'}[stem]
  r.update(recomendacion='Conservar fuente de campaña',puede_borrarse='No ahora.',motivo=why,carpeta_propuesta='experimentos/qwen')
 elif stem in USEFUL:
  r.update(recomendacion='Conservar para consulta',puede_borrarse='No recomendado; aporta análisis, resultados o un protocolo de referencia.',motivo='Es una entrada útil al proyecto o documenta una comparación propia que debe poder consultarse.',carpeta_propuesta='consulta' if r['funcion'] in ['Auditoría','Consulta de resultados','Navegación','Análisis de datos'] else 'experimentos/pilotos')
 elif stem in REFERENCE:
  r.update(recomendacion='Conservar como referencia',puede_borrarse='Prescindible para la campaña actual, pero conservar archivado antes de retirar.',motivo='Baseline, entrenamiento o entrega histórica que explica resultados anteriores.',carpeta_propuesta='referencias/kaggle' if r['grupo']=='Kaggle' else 'referencias/baselines')
 else:
  why='Campaña o preparación histórica: conserva una receta y contexto propios, aunque no sea una entrada de uso diario.'
  if stem in SUPERSEDED:why='Plan amplio sustituido en la cola por '+SUPERSEDED[stem]+'. Puede servir para una ampliación futura.'
  if stem.startswith('estado_y_reanudacion'):why='Fotografía de una fecha pasada; no representa el estado actual.'
  if stem=='qwen_lora_interpretacion':why='Entrenamientos finalizados; atribuciones IG históricas inválidas por NaN. Conservar para reproducir y entender la incidencia.'
  r.update(recomendacion='Archivar',puede_borrarse='No sin conservar su fuente y resultados; primero archivar y resolver las referencias.',motivo=why,carpeta_propuesta='archivo/kaggle' if r['grupo']=='Kaggle' else 'archivo/experimentos')
assert len(rows)==82,len(rows)
summary={'generado_utc':datetime.now(timezone.utc).isoformat(),'notebooks_de_trabajo':len(rows),'por_grupo':dict(collections.Counter(x['grupo'] for x in rows)),'por_funcion':dict(collections.Counter(x['funcion'] for x in rows)),'por_recomendacion':dict(collections.Counter(x['recomendacion'] for x in rows)),'alcance':'Archivos ipynb de notebooks, sin artefactos ni respaldos. Incluye2copias AAPI y copias de despliegue; no equivale a82experimentos independientes.'}
intro='# Catálogo de notebooks\n\nHay **82 notebooks de trabajo**. Incluyen dos copias de presentación AAPI y copias de despliegue en Kaggle; no son 82 experimentos independientes. La función describe lo que hace cada cuaderno, no si su ejecución sigue activa. Consultar los estados de campaña antes de ejecutar.\n\n[Catálogo con búsqueda](catalogo.html) · [Tabla CSV](catalogo.csv) · [Resumen](resumen.json)\n\n'
md=intro;sections=[{'cell_type':'markdown','id':'catalogo-intro','metadata':{},'source':intro.replace('(catalogo.html)','(../docs/notebooks/catalogo.html)').replace('(catalogo.csv)','(../docs/notebooks/catalogo.csv)').replace('(resumen.json)','(../docs/notebooks/resumen.json)')}]
for group in sorted(summary['por_grupo']):
 section='## '+group+'\n\n| Notebook | Función | Propósito |\n|---|---|---|\n';index_section=section
 for r in rows:
  if r['grupo']==group:
   section+=f"| [{r['ruta'].removeprefix('notebooks/')}]({'../../'+r['ruta']}) | {r['funcion']} | {r['proposito']} {r['notas']} |\n"
   index_section+=f"| [{Path(r['ruta']).name}]({r['ruta'].removeprefix('notebooks/')}) | {r['funcion']} | {r['proposito']} |\n"
 md+=section+'\n';sections.append({'cell_type':'markdown','id':'grupo-'+str(len(sections)),'metadata':{},'source':index_section})
(DEST/'README.md').write_text(md)
index=Path('notebooks/indice.ipynb');old=json.loads(index.read_text());assert all(c['cell_type']=='markdown' for c in old['cells']);old['cells']=sections;index.write_text(json.dumps(old,ensure_ascii=False,indent=1)+'\n')
for r in rows:
 if r['ruta']==str(index):r['sha256']=hashlib.sha256(index.read_bytes()).hexdigest()
with (DEST/'catalogo.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
esc=html.escape
tr=''.join('<tr><td><a href="../../'+r['ruta']+'">'+esc(r['ruta'].removeprefix('notebooks/'))+'</a></td><td>'+esc(r['grupo'])+'</td><td>'+esc(r['funcion'])+'</td><td>'+esc(r['proposito'])+('<small>'+esc(r['notas'])+'</small>' if r['notas'] else '')+'</td></tr>' for r in rows)
page='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Catálogo de notebooks de Name That LLM</title><style>body{font:16px system-ui;margin:40px auto;max-width:1400px;padding:0 24px;color:#182c38;background:#f8fafb}h1{font-size:30px}p{max-width:900px;line-height:1.5}input{font:inherit;padding:12px;width:min(600px,90%);border:1px solid #9aafb8;border-radius:6px}table{border-collapse:collapse;width:100%;background:white;margin-top:20px}th,td{padding:12px;border-bottom:1px solid #dde5e9;text-align:left;vertical-align:top}th{background:#e7f0f3;position:sticky;top:0}a{color:#095c8a}small{display:block;margin-top:8px;color:#526770}td:first-child{overflow-wrap:anywhere;min-width:220px}</style><h1>Notebooks de Name That LLM</h1><p>82 cuadernos de trabajo: incluye 2 copias AAPI y copias para Kaggle. No equivalen a 82 experimentos independientes. Ejecutar celdas puede entrenar o generar archivos.</p><p><a href="../../README.md">Proyecto</a> · <a href="catalogo.csv">CSV</a> · <a href="resumen.json">Recuento</a></p><label for="search">Buscar por modelo, propósito, función o carpeta</label><br><input id="search" type="search" placeholder="Qwen, auditoría, sintaxis, inferencia"><p id="count">82 de 82 notebooks</p><table><thead><tr><th>Notebook</th><th>Grupo</th><th>Función</th><th>Propósito</th></tr></thead><tbody>'''+tr+'''</tbody></table><script>const input=document.querySelector('#search'), rows=[...document.querySelectorAll('tbody tr')];input.addEventListener('input',()=>{let count=0;const query=input.value.toLocaleLowerCase();rows.forEach(row=>{const show=row.textContent.toLocaleLowerCase().includes(query);row.hidden=!show;count+=show;});document.querySelector('#count').textContent=`${count} de ${rows.length} notebooks`;});</script></html>'''
(DEST/'catalogo.html').write_text(page)
reviewrows=''.join('<tr><td><a href="../../'+r['ruta']+'">'+esc(r['ruta'].removeprefix('notebooks/'))+'</a></td><td>'+esc(r['proposito'])+'</td><td><b>'+esc(r['recomendacion'])+'</b><small>'+esc(r['motivo'])+'</small></td><td>'+esc(r['puede_borrarse'])+('<small>Referencias en código: '+esc(r['referencias_codigo'])+'</small>' if r['referencias_codigo'] else '')+('<small>Copia que conservar: <a href="../../'+r['copia_canonica']+'">'+esc(r['copia_canonica'])+'</a></small>' if r['copia_canonica'] else '')+'</td><td>'+esc(r['carpeta_propuesta'])+'</td></tr>' for r in rows)
review=page.replace('Catálogo de notebooks de Name That LLM','Revisión para conservar o archivar notebooks').replace('<h1>Notebooks de Name That LLM</h1>','<h1>Qué conservar, consolidar o archivar</h1>').replace('Buscar por modelo, propósito, función o carpeta','Buscar por nombre, propósito o recomendación').replace('<th>Notebook</th><th>Grupo</th><th>Función</th><th>Propósito</th>','<th>Notebook</th><th>Qué hace</th><th>Recomendación</th><th>¿Puede borrarse?</th><th>Carpeta propuesta</th>').replace('<tbody>'+tr+'</tbody>','<tbody>'+reviewrows+'</tbody>')
review=review.replace('82 cuadernos de trabajo: incluye 2 copias AAPI y copias para Kaggle. No equivalen a 82 experimentos independientes. Ejecutar celdas puede entrenar o generar archivos.','82 notebooks revisados. Esta tabla es una propuesta de conservación y organización: no se ha borrado ni trasladado ninguno. Tres copias tienen código y salidas idénticos; otras dos son versiones AAPI de lectura. Archivar conserva la evidencia de los experimentos. Las referencias encontradas son coincidencias directas, no un análisis completo de rutas dinámicas.')
(DEST/'revision_para_limpieza.html').write_text(review)

allrows=[]
for base,dirs,files in os.walk(ROOT,followlinks=False):
 dirs[:]=[d for d in dirs if d!='.git' and not d.startswith('.venv') and d not in ['__pycache__','.ipynb_checkpoints']]
 for name in files:
  if not name.endswith('.ipynb'):continue
  p=Path(base)/name
  if p.is_symlink():continue
  rel=str(p.relative_to(ROOT));origin=('Trabajo' if rel.startswith('notebooks/') else 'Respaldo' if '/notebook_backups/' in rel else 'Recurso externo o revisión' if rel.startswith('recursos_concurso/') else 'Ejecución, despliegue o archivo' if rel.startswith('outputs/') else 'Investigación o copia pública')
  allrows.append({'ruta':rel,'tipo':origin,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
with (DEST/'inventario_todas_las_copias.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['ruta','tipo','sha256']);w.writeheader();w.writerows(sorted(allrows,key=lambda r:r['ruta']))
summary.update(archivos_ipynb_fisicos_en_workspace=len(allrows),archivos_ipynb_por_tipo=dict(collections.Counter(x['tipo'] for x in allrows)),contenidos_ipynb_exactos_distintos=len(set(x['sha256'] for x in allrows)))
(DEST/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False))
