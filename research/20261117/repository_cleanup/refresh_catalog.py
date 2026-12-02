import csv,hashlib,html,json,os,collections
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
DEST=Path('docs/historial/notebooks')
M=json.loads(Path('reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json').read_text())
rows=[r for r in M['retained'] if r['ruta'] != 'notebooks/indice.ipynb'];esc=html.escape
ORG=json.loads(Path('reports/archivo/organizacion/repository_cleanup_20261117/organization_manifest.json').read_text())
RELOCATIONS={r['original']:r['destino'] for r in ORG['moves']}
RELOCATIONS.update({
 'notebooks/eda.ipynb': 'notebooks/analisis/eda_datos_oficiales.ipynb',
 'notebooks/benchmark.ipynb': 'notebooks/baselines/benchmark_ampliacion_datos.ipynb',
})
for archived_analysis in Path('notebooks/archivo/analisis').glob('*.ipynb'):
 RELOCATIONS['notebooks/' + archived_analysis.name] = str(archived_analysis)
with Path('reports/experimentos/por_baseline/rutas_de_implementacion.csv').open(newline='') as stream:
 RELOCATIONS.update({r['ruta_anterior']: r['cuaderno'] for r in csv.DictReader(stream)})
for r in rows:
 r['ruta']=RELOCATIONS.get(r['ruta'],r['ruta'])
 if '/analisis/' in r['ruta']:r['grupo']='Análisis y auditorías'
 elif '/baselines/' in r['ruta']:r['grupo']='Baselines'

notes={
'comparacion_todos_los_experimentos':'Resultados y protocolos históricos; completar con la tabla del 17 de noviembre enlazada arriba.',
'auditoria_epocas_y_parada':'Presupuesto, épocas y parada; distingue pilotos limitados de convergencia.',
'auditoria_validacion_original':'Hashes, originales y separación por prompt: evidencia sobre la validez de las comparaciones.',
'eda_datos_oficiales':'Distribución por autor, longitud, estilo y grupos; contexto de los datos, no una mejora de clasificación.',
'piloto_focal_gram':'Piloto completo. Focal y Gram no alcanzan +1 pp en desarrollo para ampliar; no es un descarte universal.',
'piloto_qwen_multicapa_pooling':'Reserva: media8 39,44%, atención8 36,30%. Desarrollo 38,89%/38,66%. 300 pasos, sin convergencia; intervalo de diferencia incluye cero.',
'piloto_referencia_local':'Reserva: PCA 36,30%, +sorpresa 36,85%. +0,56 pp con intervalo que incluye cero; mejora no demostrada.',
'piloto_ultimos_bloques':'Reserva: últimos4 33,70%, full 30,00%. Desarrollo empatado 34,72%; intervalo de diferencia incluye cero.',
'qwen_augmentation_controlado':'Reserva: control 39,44%, natural 35,37%, equilibrado 35,74%. No hay mejora demostrada con los 7.322 sintéticos y 300 pasos.',
'qwen_augmentation_sin_glm':'Pausada en paso75; reserva sin evaluar y equilibrado sin iniciar. Sin conclusión final.',
'qwen_generativo_por_autor':'18 adaptadores generativos y clasificación por log-probabilidad. En curso al organizar; consultar estado vivo, sin resultado final atribuido.',
'qwen_diagnostico_metricas':'Métricas por autor, confusiones e intervalos de pooling/CNN/R-Drop; no valida los gradientes integrados históricos con NaN.',
'qwen_pca_angulos_fc':'LoRA limpio y comparación de capas, PCA y cabezas FC; referencia de representaciones y controles.',
'benchmark_ampliacion_datos':'Baseline y prueba con 50 textos experimentales de Astra; no generalizar a todos los autores.',
'bert_lora':'Comparación BERT Mini completo/LoRA; baseline y origen de su entrega.',
'modernbert_large':'Entrenamiento ModernBERT-large frente a TF-IDF; referencia del encoder de otras ideas.',
'tfidf_tuning':'La configuración elegida no mejora los folds de confirmación: delta medio −0,046 pp. Negativo conservado.',
'baseline':'Entrega CPU reproducible TF-IDF/SVM; no otro ensayo independiente.',
'bert_submission':'Inferencia del BERT Mini guardado; pareja de despliegue del entrenamiento.',
'modernbert_submission':'Inferencia ModernBERT + TF-IDF con pesos guardados.',
'tfidf_tuned_submission':'Entrega de la receta experimental; conservar junto al resultado negativo del tuning.',
'0-687-it-actually-works':'Reproducción histórica con score Kaggle 0,687; distinta del envío del 0,702 y de las métricas locales.'}
for r in rows:
 p=Path(r['ruta']);r['evidencia']=notes[p.stem];r['carpeta_propuesta']=str(p.parent)
 r['puede_borrarse']='Conservado tras revisión del 17 de noviembre.'
intro=f'# Catálogo de la selección histórica\n\nEsta selección documenta {len(rows)} cuadernos de la revisión del 17 de noviembre. Para recorrer el proyecto actual, empieza por la [guía de notebooks](../../../notebooks/README.md).\n\n[Comparaciones por baseline](../../../reports/experimentos/por_baseline/README.md) · [Catálogo CSV](catalogo.csv) · [Archivo y recuperación](../../notebooks/archivo.md) · [Registro de experimentos](../../../reports/indice.md) · [Resultados completos del 17 de noviembre](../../../reports/experimentos/sintesis_historicas/classification_results_20261117/resultados_completos.csv)\n\nLos cuadernos bajo `notebooks/archivo/` y `notebooks/kaggle/` se abren en la copia local. También se pueden consultar el [manifiesto del archivo](../../../reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json) y el [registro de entregas de Kaggle](../../../reports/kaggle/entregas_kaggle.csv).\n\nLos estados y las métricas corresponden a la revisión histórica. Cada informe distingue el desarrollo, la reserva local y el test de Kaggle.\n\n'
md=intro
for group in sorted(set(r['grupo'] for r in rows)):
 md+='## '+group+'\n\n| Notebook | Qué contiene | Qué evidencia conserva |\n|---|---|---|\n'
 for r in rows:
  if r['grupo']==group:md+=f"| [{r['ruta'].removeprefix('notebooks/')}](../../../{r['ruta']}) | {r['proposito']} | {r['evidencia']} |\n"
 md+='\n'
(DEST/'README.md').write_text(md)
for r in rows:r['sha256']=hashlib.sha256(Path(r['ruta']).read_bytes()).hexdigest()
with (DEST/'catalogo.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
tr=''.join(f'<tr><td><a href="../../../{r["ruta"]}">{esc(r["ruta"].removeprefix("notebooks/"))}</a></td><td>{esc(r["proposito"])}</td><td>{esc(r["evidencia"])}</td></tr>' for r in rows)
page='<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Catálogo de la selección histórica</title><style>body{font:16px system-ui;max-width:1400px;margin:40px auto;padding:0 24px;color:#182c38;background:#f8fafb}p{line-height:1.5}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dde5e9}th{background:#e7f0f3}td:first-child{overflow-wrap:anywhere;min-width:220px}input{font:inherit;padding:12px;width:min(600px,90%)}a{color:#095c8a}</style><h1>Catálogo de la selección histórica</h1><p><a href="../../../notebooks/README.md">Guía de notebooks del proyecto</a></p><p>Los enlaces a cuadernos de archivo y Kaggle se abren en la copia local. Consulta el <a href="../../../reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json">manifiesto del archivo</a> y el <a href="../../../reports/kaggle/entregas_kaggle.csv">registro de entregas de Kaggle</a>.</p><p>54 históricos archivados y 5 copias retiradas con respaldo. Evidencia positiva y negativa, controles y campañas pendientes. Reserva local y Kaggle no son directamente comparables; los pilotos no prueban convergencia.</p><p><a href="../../notebooks/archivo.md">Archivo y recuperación</a> · <a href="catalogo.csv">CSV</a> · <a href="../../../reports/experimentos/sintesis_historicas/classification_results_20261117/resultados_completos.csv">Resultados completos</a> · <a href="../../../reports/archivo/organizacion/repository_cleanup_20261117/archivo_verificacion.json">Verificación</a></p><label for="search">Buscar notebook, idea o resultado</label><br><input id="search" type="search"><p id="count">'+str(len(rows))+' de '+str(len(rows))+' notebooks</p><table><thead><tr><th>Notebook</th><th>Qué contiene</th><th>Qué evidencia conserva</th></tr></thead><tbody>'+tr+'</tbody></table><script>const input=document.querySelector("#search"),rows=[...document.querySelectorAll("tbody tr")];input.addEventListener("input",()=>{let count=0;const q=input.value.toLocaleLowerCase();rows.forEach(r=>{r.hidden=!r.textContent.toLocaleLowerCase().includes(q);count+=!r.hidden;});document.querySelector("#count").textContent=count+" de "+rows.length+" notebooks";});</script></html>'
(DEST/'catalogo.html').write_text(page);(DEST/'revision_para_limpieza.html').write_text(page)
allrows=[]
for base,dirs,files in os.walk(ROOT,followlinks=False):
 dirs[:]=[d for d in dirs if d!='.git' and not d.startswith('.venv') and d not in ['__pycache__','.ipynb_checkpoints']]
 for name in files:
  if not name.endswith('.ipynb'):continue
  p=Path(base)/name
  if p.is_symlink():continue
  rel=str(p.relative_to(ROOT));origin=('Archivo histórico' if rel.startswith('notebooks/archivo/') else 'Consulta de experimentos por baseline' if rel.startswith('notebooks/experimentos/') else 'Trabajo' if rel.startswith('notebooks/') else 'Respaldo' if '/notebook_backups/' in rel else 'Recurso externo o revisión' if rel.startswith('recursos_concurso/') else 'Ejecución, despliegue o archivo' if rel.startswith('outputs/') else 'Investigación o copia pública')
  allrows.append({'ruta':rel,'tipo':origin,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
with (DEST/'inventario_todas_las_copias.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['ruta','tipo','sha256']);w.writeheader();w.writerows(sorted(allrows,key=lambda r:r['ruta']))
summary={'generado_utc':datetime.now(timezone.utc).isoformat(),'notebooks_de_trabajo':len(rows),'archivados':54,'copias_retiradas_con_respaldo':5,'por_grupo':dict(collections.Counter(r['grupo'] for r in rows)),'archivos_ipynb_fisicos_en_workspace':len(allrows),'archivos_ipynb_por_tipo':dict(collections.Counter(r['tipo'] for r in allrows)),'contenidos_ipynb_exactos_distintos':len(set(r['sha256'] for r in allrows)),'alcance':'Archivos de consulta, entrenamiento e inferencia, no ensayos independientes. Copias ZIP excluidas del censo físico.'}
baseline_manifest=Path('reports/archivo/organizacion/repository_cleanup_20261117/baseline_organization/manifest.json')
if baseline_manifest.exists():summary['cuadernos_resultados_por_baseline']=json.loads(baseline_manifest.read_text())['notebooks_created']
(DEST/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False))
