import csv,hashlib,html,json,os,collections
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
DEST=Path('docs/notebooks')
M=json.loads(Path('reports/repository_cleanup_20261117/archivo_manifest.json').read_text())
rows=M['retained'];esc=html.escape
ORG=json.loads(Path('reports/repository_cleanup_20261117/organization_manifest.json').read_text())
RELOCATIONS={r['original']:r['destino'] for r in ORG['moves']}
for r in rows:
 r['ruta']=RELOCATIONS.get(r['ruta'],r['ruta'])
 if '/analisis/' in r['ruta']:r['grupo']='Análisis y auditorías'
 elif '/baselines/' in r['ruta']:r['grupo']='Baselines'

notes={
'comparacion_todos_los_experimentos':'Resultados y protocolos históricos; completar con la tabla del 17 de noviembre enlazada arriba.',
'auditoria_epocas_y_parada':'Presupuesto, épocas y parada; distingue pilotos limitados de convergencia.',
'auditoria_validacion_original':'Hashes, originales y separación por prompt: evidencia sobre la validez de las comparaciones.',
'eda':'Distribución por autor, longitud, estilo y grupos; contexto de los datos, no una mejora de clasificación.',
'indice':'Solo Markdown: navegación a comparaciones, resultados y archivo.',
'piloto_focal_gram':'Piloto completo. Focal y Gram no alcanzan +1 pp en desarrollo para ampliar; no es un descarte universal.',
'piloto_qwen_multicapa_pooling':'Reserva: media8 39,44%, atención8 36,30%. Desarrollo 38,89%/38,66%. 300 pasos, sin convergencia; intervalo de diferencia incluye cero.',
'piloto_referencia_local':'Reserva: PCA 36,30%, +sorpresa 36,85%. +0,56 pp con intervalo que incluye cero; mejora no demostrada.',
'piloto_ultimos_bloques':'Reserva: últimos4 33,70%, full 30,00%. Desarrollo empatado 34,72%; intervalo de diferencia incluye cero.',
'qwen_augmentation_controlado':'Reserva: control 39,44%, natural 35,37%, equilibrado 35,74%. No hay mejora demostrada con los 7.322 sintéticos y 300 pasos.',
'qwen_augmentation_sin_glm':'Pausada en paso75; reserva sin evaluar y equilibrado sin iniciar. Sin conclusión final.',
'qwen_generativo_por_autor':'18 adaptadores generativos y clasificación por log-probabilidad. En curso al organizar; consultar estado vivo, sin resultado final atribuido.',
'qwen_diagnostico_metricas':'Métricas por autor, confusiones e intervalos de pooling/CNN/R-Drop; no valida los gradientes integrados históricos con NaN.',
'qwen_pca_angulos_fc':'LoRA limpio y comparación de capas, PCA y cabezas FC; referencia de representaciones y controles.',
'benchmark':'Baseline y prueba con 50 textos experimentales de Astra; no generalizar a todos los autores.',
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
intro='# Notebooks conservados\n\n**23 notebooks fuente seleccionados**, **54 archivados** y **5 copias retiradas con respaldo**. Conservamos comparaciones favorables y desfavorables, controles y campañas pendientes. Algunos archivos son auditorías, navegación o inferencia: no son 23 ensayos independientes.\n\n[Todos los experimentos por baseline](../../notebooks/experimentos/README.md) · [Catálogo de fuentes con búsqueda](catalogo.html) · [CSV](catalogo.csv) · [Archivo y recuperación](archivo.md) · [Registro de experimentos](../../reports/indice.html) · [Resultados completos del 17 de noviembre](../../reports/classification_results_20261117/tabla_completa.html)\n\nReserva local y Kaggle son evaluaciones distintas. Los pilotos cortos no prueban convergencia; una diferencia observada no implica mejora demostrada. Los estados corresponden a la revisión del 17 de noviembre: consultar estados vivos antes de ejecutar. Resultados, predicciones y checkpoints permanecen en outputs/ y reports/.\n\n'
md=intro
for group in sorted(set(r['grupo'] for r in rows)):
 md+='## '+group+'\n\n| Notebook | Qué contiene | Qué evidencia conserva |\n|---|---|---|\n'
 for r in rows:
  if r['grupo']==group:md+=f"| [{r['ruta'].removeprefix('notebooks/')}](../../{r['ruta']}) | {r['proposito']} | {r['evidencia']} |\n"
 md+='\n'
(DEST/'README.md').write_text(md)
index=Path('notebooks/indice.ipynb');d=json.loads(index.read_text());assert all(c['cell_type']=='markdown' for c in d['cells'])
s=md.replace('(catalogo.html)','(../docs/notebooks/catalogo.html)').replace('(catalogo.csv)','(../docs/notebooks/catalogo.csv)').replace('(archivo.md)','(../docs/notebooks/archivo.md)').replace('(../../reports/','(../reports/').replace('(../../notebooks/','(')
d['cells']=[{'cell_type':'markdown','id':'catalogo-conservado','metadata':{},'source':s}]
index.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
for r in rows:r['sha256']=hashlib.sha256(Path(r['ruta']).read_bytes()).hexdigest()
with (DEST/'catalogo.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
tr=''.join(f'<tr><td><a href="../../{r["ruta"]}">{esc(r["ruta"].removeprefix("notebooks/"))}</a></td><td>{esc(r["proposito"])}</td><td>{esc(r["evidencia"])}</td></tr>' for r in rows)
page='<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>23 notebooks conservados</title><style>body{font:16px system-ui;max-width:1400px;margin:40px auto;padding:0 24px;color:#182c38;background:#f8fafb}p{line-height:1.5}table{border-collapse:collapse;width:100%;background:white}td,th{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dde5e9}th{background:#e7f0f3}td:first-child{overflow-wrap:anywhere;min-width:220px}input{font:inherit;padding:12px;width:min(600px,90%)}a{color:#095c8a}</style><h1>23 notebooks conservados</h1><p>54 históricos archivados y 5 copias retiradas con respaldo. Evidencia positiva y negativa, controles y campañas pendientes. Reserva local y Kaggle no son directamente comparables; los pilotos no prueban convergencia.</p><p><a href="archivo.md">Archivo y recuperación</a> · <a href="catalogo.csv">CSV</a> · <a href="../../reports/classification_results_20261117/tabla_completa.html">Resultados completos</a> · <a href="../../reports/repository_cleanup_20261117/archivo_verificacion.json">Verificación</a></p><label for="search">Buscar notebook, idea o resultado</label><br><input id="search" type="search"><p id="count">23 de 23 notebooks</p><table><thead><tr><th>Notebook</th><th>Qué contiene</th><th>Qué evidencia conserva</th></tr></thead><tbody>'+tr+'</tbody></table><script>const input=document.querySelector("#search"),rows=[...document.querySelectorAll("tbody tr")];input.addEventListener("input",()=>{let count=0;const q=input.value.toLocaleLowerCase();rows.forEach(r=>{r.hidden=!r.textContent.toLocaleLowerCase().includes(q);count+=!r.hidden;});document.querySelector("#count").textContent=count+" de "+rows.length+" notebooks";});</script></html>'
(DEST/'catalogo.html').write_text(page);(DEST/'revision_para_limpieza.html').write_text(page)
archive='# Archivo de notebooks — 17 de noviembre\n\n54 notebooks íntegros en notebooks/archivo/20261117/. La carpeta notebooks/archivo/ está excluida de Git; sigue en el disco local. Archivar separa fuentes históricas de entradas de uso actual: no significa que una idea no funcione. Predicciones, checkpoints e informes permanecen en outputs/ y reports/.\n\n[Manifiesto y hashes](../../reports/repository_cleanup_20261117/archivo_manifest.json) · [Verificación](../../reports/repository_cleanup_20261117/archivo_verificacion.json) · [Catálogo anterior de 82](../../reports/repository_cleanup_20261117/catalogo_antes_archivo.csv) · [Respaldo de cinco copias y documentación anterior](../../notebooks/archivo/20261117/copias_y_documentacion_antes.zip)\n\n## Recuperación\n\nPara usar un lanzador histórico que compruebe la ruta y el hash, copiar el notebook desde Archivo a Ruta original, creando las carpetas necesarias sin sobrescribir archivos existentes. Restaurar también los metadatos Kaggle indicados en el manifiesto cuando se necesiten. Las fuentes congeladas no se han reescrito. Restaurar no autoriza reanudar campañas pausadas. Los notebooks archivados se pueden consultar, pero su ruta nueva no garantiza ejecución directa.\n\n## Los 54 archivados\n\n| Ruta original | Archivo | Propósito |\n|---|---|---|\n'
for r in M['archived']:archive+=f"| {r['original']} | [Abrir](../../{r['archivo']}) | {r['proposito']} |\n"
archive+='\n## Cinco copias retiradas con respaldo\n\nTres tenían código y salidas idénticos a su versión Kaggle; dos eran presentaciones AAPI de campañas conservadas. Los bytes completos, incluido el Markdown propio, están en el ZIP.\n\n| Copia retirada | Versión conservada |\n|---|---|\n'
paths={r['original']:r['archivo'] for r in M['archived']};paths.update(RELOCATIONS)
for r in M['removed_with_backup']:
 target=paths.get(r['copia_canonica'],r['copia_canonica']);archive+=f"| {r['ruta']} | [{target}](../../{target}) |\n"
(DEST/'archivo.md').write_text(archive)
Path('notebooks/README.md').write_text('# Notebooks del proyecto\n\n**23 notebooks fuente seleccionados**, 54 históricos archivados y 5 copias retiradas con respaldo. Los cuadernos de resultados de experimentos/ se contabilizan por separado. Se conservan comparaciones favorables y desfavorables, controles y campañas pendientes.\n\n- [Todos los experimentos realizados, por baseline](experimentos/README.md).\n- [Qué contiene cada notebook y qué evidencia aporta](../docs/notebooks/README.md).\n- [Catálogo con búsqueda](../docs/notebooks/catalogo.html).\n- [Índice Jupyter](indice.ipynb).\n- [Archivo y recuperación](../docs/notebooks/archivo.md).\n- [Resultados completos](../reports/classification_results_20261117/tabla_completa.html).\n\nLa raíz contiene el índice; analisis/ contiene 4 cuadernos y baselines/, otros 4. convergencia/ conserva 9 cuadernos de campañas con rutas congeladas. kaggle/ conserva 5 notebooks. archivo/ y kaggle/ están excluidos en .gitignore. experimentos/ reúne toda la evidencia histórica y actual, agrupada por baseline, mediante cuadernos de consulta que enlazan las implementaciones originales.\n\nLos artefactos están en ../outputs/notebook_artifacts/; artifacts/ es un enlace de compatibilidad. Archivo y artefactos no cuentan entre los 23 de trabajo. Ejecutar los cuadernos de entrenamiento puede iniciar trabajo; el índice solo contiene Markdown.\n')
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
baseline_manifest=Path('reports/repository_cleanup_20261117/baseline_organization/manifest.json')
if baseline_manifest.exists():summary['cuadernos_resultados_por_baseline']=json.loads(baseline_manifest.read_text())['notebooks_created']
(DEST/'resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False))
