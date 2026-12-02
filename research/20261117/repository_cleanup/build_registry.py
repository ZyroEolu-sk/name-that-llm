"""Rebuild the navigation registry from recorded evidence; never train or infer."""
import collections,csv,hashlib,json,os,re,unicodedata
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)

def local_notebook(path):
    return path.startswith(("notebooks/archivo/", "notebooks/kaggle/", "notebooks/experimentos/kaggle/", "outputs/"))


def render_index(csv_path):
    """Render the current CSV without rebuilding the historical evidence."""
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))

    def text(value):
        return " ".join(value.splitlines()).replace("|", r"\|").replace("[", r"\[").replace("]", r"\]")

    lines = [
        "# Registro de experimentos y comparaciones",
        "",
        "Cada campaña enlaza su evidencia. La evaluación distingue desarrollo, reserva y Kaggle.",
        "El [registro CSV](indice.csv) conserva las rutas de reproducción y los archivos que requieren la copia local.",
        "",
        "| Campaña y evidencia | Cuaderno | Estado | Evaluación | Conclusión | Comparaciones |",
        "|---|---|---|---|---|---|",
    ]
    for entry in entries:
        report = os.path.relpath(entry["informe"], csv_path.parent)
        notebook = entry["notebook"]
        if local_notebook(notebook):
            notebook_link = "Cuaderno en la copia local"
        elif notebook:
            relative = os.path.relpath(notebook, csv_path.parent)
            notebook_link = f"[Abrir cuaderno]({relative})"
        else:
            notebook_link = "Implementación en Python"
        cells = [f"[{text(entry['idea'])}]({report})", notebook_link]
        cells.extend(text(entry[key]) for key in ("estado", "datos_particion", "conclusion", "comparaciones"))
        lines.append("| " + " | ".join(cells) + " |")
    csv_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


index_csv = Path("reports/indice.csv")
if index_csv.exists():
    render_index(index_csv)
    raise SystemExit

# The initial historical build also creates the CSV and the evidence sheets.
BASE=Path('reports/experimentos/sintesis_historicas/classification_results_20261117')
comparisons=list(csv.DictReader((BASE/'comparaciones_completas.csv').open(encoding='utf-8-sig')))
groups=collections.defaultdict(list)
for r in comparisons:groups[r['campana']].append(r)
manifest=json.loads(Path('reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json').read_text())
org=json.loads(Path('reports/archivo/organizacion/repository_cleanup_20261117/organization_manifest.json').read_text())
paths={x['original']:x['destino'] for x in org['moves']}
paths.update({
 'notebooks/eda.ipynb': 'notebooks/analisis/eda_datos_oficiales.ipynb',
 'notebooks/benchmark.ipynb': 'notebooks/baselines/benchmark_ampliacion_datos.ipynb',
})
for archived_analysis in Path('notebooks/archivo/analisis').glob('*.ipynb'):
 paths['notebooks/' + archived_analysis.name] = str(archived_analysis)
with Path('reports/experimentos/por_baseline/rutas_de_implementacion.csv').open(newline='') as stream:
 paths.update({r['ruta_anterior']: r['cuaderno'] for r in csv.DictReader(stream)})
notebooks=[paths.get(r['ruta'],r['ruta']) for r in manifest['retained'] if r['ruta'] != 'notebooks/indice.ipynb']+[r['archivo'] for r in manifest['archived']]
slug=lambda s:re.sub(r'[^a-z0-9]+','_',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()).strip('_')
names={
'TF-IDF tuning':'tfidf_tuning','ModernBERT-large':'modernbert_large','ModernBERT: Originales':'validacion_ideas_modernbert',
'ModernBERT: Augmentation 2.837 (25%)':'validacion_ideas_augmentation','Perturbaciones de palabras':'comparacion_permutacion_omision',
'PCA ModernBERT':'pca_angulos_fc','PCA Qwen':'qwen_pca_angulos_fc','Qwen capas y RepE':'qwen_capas_contrastes_interpretacion',
'Seis ideas ModernBERT':'seis_ideas_ensemble_qwen','Qwen LoRA nuevo':'qwen_lora_interpretacion','Boosting cabezas':'boosting_neuronal_secuencial',
'Boosting LLM':'boosting_llm_lora','Complementariedad Qwen':'qwen_diagnostico_metricas','Umbrales':'qwen_diagnostico_metricas',
'Sintaxis profunda':'sintaxis_jerarquica_cabeza_profunda','Alcance CNN+sintaxis':'piloto_ultimos_bloques','Focal / Gram':'piloto_focal_gram',
'Clasificadores clásicos':'comparacion_todos_los_experimentos','Sorpresa local':'piloto_referencia_local','Qwen multicapa':'piloto_qwen_multicapa_pooling',
'Augmentation controlado':'qwen_augmentation_controlado','Mezclas: presupuesto emparejado':'experimento_mezclas_originales',
'Fusión':'fusion','Qwen congelado + ramas':'transformer_style_memory','TF-IDF + generaciones':'benchmark_ampliacion_datos'}
conclusions={
'TF-IDF tuning':'No mejoró los folds de confirmación; no promover la receta.',
'Augmentation controlado':'No hay mejora demostrada con este snapshot; natural y equilibrado rinden menos que el control.',
'Qwen multicapa':'Atención8 no mejora a media8 en este piloto de 300 pasos; no alcanzó convergencia.',
'Focal / Gram':'Focal y Gram no alcanzan +1 pp en desarrollo para ampliar.',
'Alcance CNN+sintaxis':'Últimos4 empata en desarrollo con full; intervalo de diferencia en reserva incluye cero.',
'Sorpresa local':'Añadir sorpresa aporta +0,56 pp en reserva, con intervalo que incluye cero.',
'Sintaxis profunda':'No hay mejora sintáctica demostrada frente a los controles.',
'Qwen LoRA nuevo':'Comparaciones de clasificación conservadas; gradientes integrados históricos inválidos por NaN.',
'Ensemble: datos y Kimi':'Más datos: inconcluso; Kimi ×2 empeora frente al mismo pool sin sobrepeso. No promover ×2.'}
def rel_link(p,base):
 return os.path.relpath(p,base)
def notebook_for(name):
 stem=names.get(name)
 found=[p for p in paths.values() if p.startswith('notebooks/experimentos/') and Path(p).stem==stem] or [p for p in notebooks if Path(p).stem==stem]
 return found[0] if found else paths.get('notebooks/comparacion_todos_los_experimentos.ipynb','notebooks/comparacion_todos_los_experimentos.ipynb')
def roots_for(sources):
 out=[]
 for s in sources:
  p=Path(s)
  if str(p).startswith('outputs/'):root=Path(*p.parts[:2])
  elif str(p).startswith('notebooks/artifacts/'):root=Path(*p.parts[:4])
  else:root=p.parent
  if root.exists() and str(root) not in out:out.append(str(root))
 return out
def metric_range(a,key):
 values=[float(r[key]) for r in a if r.get(key)]
 if not values:return ''
 return f'{values[0]:.4f}' if len(values)==1 else f'{min(values):.4f} a {max(values):.4f}; ver detalle por variante'
rows=[]
for name,a in groups.items():
 sources=list(dict.fromkeys(r['fuente'] for r in a));roots=roots_for(sources)
 ident=slug(name)
 if len(roots)==1 and roots[0].startswith('outputs/'):
  ident=Path(roots[0]).name
  if sum(roots_for(list(dict.fromkeys(x['fuente'] for x in g)))==roots for g in groups.values())>1:ident+='_'+slug(name)
 dest=Path('reports/experimentos')/ident
 dest.mkdir(parents=True,exist_ok=True)
 with (dest/'comparaciones.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
 config=[];predictions=[]
 for root in roots:
  p=Path(root)
  for filename in ['protocol.json','recipe.json','frozen.json','plan.json']:
   q=p/filename
   if q.exists():config.append(str(q))
  for pattern in ['*predictions*.npz','*predictions*.csv','heldout.npz','oof.csv']:
   predictions.extend(str(q) for q in p.glob(pattern) if q.is_file())
 conclusion=conclusions.get(name,'Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.')
 row=dict(id=ident,idea=name,control='; '.join(dict.fromkeys(r['control'] for r in a)),estado='Resultados registrados',datos_particion='; '.join(dict.fromkeys(r['contexto'] for r in a)),resultado_pct=metric_range(a,'resultado_pct'),diferencia_pp=metric_range(a,'diferencia_pp'),conclusion=conclusion,notebook=notebook_for(name),configuracion='; '.join(config),informe=str(dest/'README.md'),predicciones='; '.join(dict.fromkeys(predictions)),artefactos='; '.join(roots),fuentes='; '.join(sources),comparaciones=len(a))
 rows.append(row)
 md=f'# {name}\n\n{conclusion}\n\nEstado: resultados registrados. Las {len(a)} filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.\n\n'
 label = "Notebook en la copia local" if local_notebook(row['notebook']) else "Notebook"
 md+=f"[{label}]({rel_link(row['notebook'],dest)}) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)\n\n"
 md+='| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |\n|---|---|---|---|---|---|\n'
 for r in a:md+=f"| {r['idea']} | {r['control']} | {r['resultado_pct']} | {r['diferencia_pp']} | {r['ic95_bajo_pp']} / {r['ic95_alto_pp']} | {r['contexto']} |\n"
 md+='\n## Evidencia original\n\n'
 for s in sources:md+=f'- [{s}]({rel_link(s,dest)}).\n'
 md+='\nLos campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.\n'
 (dest/'README.md').write_text(md)
def add_followup(ident,name,state,conclusion,notebook,source,artifact,partition='',result=''):
 dest=Path('reports/experimentos')/ident;dest.mkdir(parents=True,exist_ok=True)
 row=dict(id=ident,idea=name,control='',estado=state,datos_particion=partition,resultado_pct=result,diferencia_pp='',conclusion=conclusion,notebook=notebook,configuracion='',informe=str(dest/'README.md'),predicciones='',artefactos=artifact,fuentes=source,comparaciones=0)
 rows.append(row)
 md=f'# {name}\n\n{conclusion}\n\nEstado registrado al actualizar el índice: {state}. Consultar los archivos vivos para cambios posteriores.\n\n[Evidencia]({rel_link(source,dest)}) · [Registro general](../../indice.md)\n'
 if notebook:
  label = "Notebook en la copia local" if local_notebook(notebook) else "Notebook"
  md+=f'\n[{label}]({rel_link(notebook,dest)}).\n'
 if artifact and Path(artifact).exists():md+=f'\n[Artefactos y estado]({rel_link(artifact,dest)}).\n'
 (dest/'README.md').write_text(md)
gen=Path('outputs/generative_authors_v1')
state=json.loads((gen/'orchestrator_state.json').read_text())
pid=state.get('pid')
alive=bool(pid and Path(f'/proc/{pid}/cmdline').exists() and b'execute_staged.py' in Path(f'/proc/{pid}/cmdline').read_bytes())
add_followup('generative_authors_v1','Generativos por autor (18 adaptadores)','En curso' if alive else 'Consultar estado; controlador no observado','Sin conclusión final de clasificación en este índice. Comparar solo tras la selección y evaluación previstas.','notebooks/experimentos/qwen/qwen3_8b_generativo/generativos_por_autor/qwen_generativo_por_autor.ipynb','reports/experimentos/generative_authors_v1/generative_authors_plan_20261117.json',str(gen),'1727 FIT / 432 DEV / 540 reserva, agrupados por prompt')
add_followup('augmentation_no_glm_v1','Augmentation sin GLM','Pausado' if Path('outputs/augmentation_no_glm_v1/USER_PAUSED.json').exists() else 'Consultar estado','Reserva sin evaluar al organizar; no atribuir una mejora ni reanudar automáticamente.','notebooks/experimentos/qwen/qwen3_14b_lora_limpio/augmentation_sin_glm/qwen_augmentation_sin_glm.ipynb','reports/experimentos/augmentation_no_glm_v1/augmentation_no_glm_pause_20261117.json','outputs/augmentation_no_glm_v1','Originales y sintéticos FIT sin GLM; evaluación conserva 18 clases')
for tag,report,nb in [
 ('public_notebook_0687','reports/kaggle/public_notebook_submission_20261115.json','research/20261115/public_notebook_submission/upstream/0-687-it-actually-works.ipynb'),
 ('public_notebook_0702','reports/kaggle/public_notebook_submission_0702_20261117.json','outputs/public_notebook_submission_0702_20261117/kernel/name-that-llm-0-702-all-public-what-failed.ipynb')]:
 d=json.loads(Path(report).read_text());sub=d.get('submission_status',{});score=sub.get('publicScore','')
 actual_nb=nb if Path(nb).exists() else ''
 conclusion=('Score público registrado: '+str(score)+'. No equivale a validación local independiente.') if score!='' else 'Envío aceptado; sin puntuación registrada todavía. El título 0,702 no acredita el resultado.'
 add_followup(tag,'Kaggle: reproducción '+('0,687' if '0687' in tag else '0,702'),str(sub.get('status','Consultar informe')),conclusion,actual_nb,report,'','Kaggle público',str(float(score)*100) if score!='' else '')
assert len(rows)==42,len(rows)
assert len({r['id'] for r in rows})==len(rows)
with Path('reports/indice.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
render_index(index_csv)
Path('reports/archivo/organizacion/indice_manifest.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'familias_comparaciones':len(groups),'comparaciones':len(comparisons),'seguimientos':4,'filas_indice':len(rows),'fuente':str(BASE/'comparaciones_completas.csv'),'fuente_sha256':hashlib.sha256((BASE/'comparaciones_completas.csv').read_bytes()).hexdigest(),'scope':'Índice de navegación; no reevalúa modelos ni convierte comparaciones en ensayos independientes.'},ensure_ascii=False,indent=2)+'\n')
print('Registry:',len(rows),'entries;',len(comparisons),'source comparisons preserved.')
