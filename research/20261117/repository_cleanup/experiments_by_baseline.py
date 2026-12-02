"""Materialize the complete recorded classification evidence, grouped by baseline.
Reads existing evidence only; never runs training, inference or submission.
"""
import collections,csv,hashlib,json,os,re,unicodedata,zipfile
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT)
DEST=Path('notebooks/experimentos')
REPORTS=Path('reports/experimentos/por_baseline')
AUDIT=Path('reports/archivo/organizacion/repository_cleanup_20261117/baseline_organization')
AUDIT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slug(s):return re.sub(r'[^a-z0-9]+','_',unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()).strip('_')
def readcsv(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def writecsv(p,rows):
 if not rows:return
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def link(target,base,label=None):return '['+(label or str(target))+']('+os.path.relpath(target,base)+')'
def cell(s,n):return dict(cell_type='markdown',id='section-'+str(n),metadata={},source=s)
def notebook(p,sections,baseline,family):
 obj={'cells':[cell(s,i) for i,s in enumerate(sections)],'metadata':{'language_info':{'name':'python'},'ntl_evidence':{'baseline':baseline,'family':family,'kind':'recorded_results','generated_by':str(Path(__file__).relative_to(ROOT))}},'nbformat':4,'nbformat_minor':5}
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def table(rows,fields):
 escape=lambda v:str(v).replace('|','&#124;').replace('\n',' ')
 return '| '+' | '.join(fields)+' |\n|'+ '|'.join('---' for _ in fields)+'|\n'+''.join('| '+' | '.join(escape(r.get(k,'')) for k in fields)+' |\n' for r in rows)
BASE=Path('reports/experimentos/sintesis_historicas/classification_results_20261117')
inputs={name:BASE/name for name in ['resultados_completos.csv','comparaciones_completas.csv','detalle_ajustes_y_desarrollo.csv']}
R=readcsv(inputs['resultados_completos.csv']);C=readcsv(inputs['comparaciones_completas.csv']);D=readcsv(inputs['detalle_ajustes_y_desarrollo.csv'])
assert (len(R),len(C),len(D))==(432,232,470)
LABELS={
'tfidf_svm':'TF-IDF + SVM','tfidf_mlp':'TF-IDF reducido + encoder MLP (CE)',
'bert_mini':'BERT Mini: google/bert_uncased_L-4_H-256_A-4',
'roberta_base_congelado':'RoBERTa-base congelado + cabeza lineal',
'modernbert_base':'ModernBERT-base: controles propios de cada protocolo',
'modernbert_large':'ModernBERT-large y control TF-IDF',
'qwen3_14b_embeddings_estaticos':'Qwen3-14B: solo tabla de embeddings congelada',
'qwen3_14b_lora_historico':'Qwen3-14B LoRA histórico (27 bloques)',
'qwen3_14b_lora_limpio':'Qwen3-14B LoRA limpio / representaciones fit-only (27 bloques)',
'qwen3_14b_ensemble_historico':'Pareja histórica Qwen v005 como control de ensemble',
'qwen3_8b_generativo':'Qwen3-8B Base + adaptadores generativos por autor',
'kaggle':'Entregas Kaggle; baseline identificado por entrega',
'referencias_externas':'Predicciones públicas auditadas; no entrenamiento propio',
'encoders_alternativos':'Alternativas de encoder: intentos sin resultado final',
'por_revisar':'Baseline sin determinar en la evidencia disponible',
'kaggle/tfidf_svm':'Kaggle: TF-IDF + SVM',
'kaggle/bert_mini':'Kaggle: BERT Mini',
'kaggle/modernbert_large':'Kaggle: ModernBERT-large + TF-IDF',
'kaggle/qwen_linguistico':'Kaggle: Qwen14B LoRA + rama lingüística',
'kaggle/ensamble_modernbert_roberta':'Kaggle: ModernBERT + RoBERTa + TF-IDF/estilo',
'kaggle/target60':'Kaggle: ensemble Target60',
'kaggle/reliable':'Kaggle: ensemble Reliable (v1/v2)',
'kaggle/ensemble_publico':'Kaggle: reproducciones de ensembles públicos',
'kaggle/otros':'Kaggle: baseline sin identificar'}
NOTES={
'qwen3_14b_embeddings_estaticos':'No se ejecutan los bloques de Qwen. CNN/atención trabajan sobre embeddings estáticos; no agrupar con LoRA contextual.',
'qwen3_14b_lora_historico':'Distinguir entrenamiento sobre el fit exterior histórico de los controles limpios posteriores. El desarrollo interno de algunas cabezas ya fue visto por Qwen.',
'qwen3_14b_lora_limpio':'La familia de backbone es común, pero el baseline exacto cambia: media final, media8, PCA/logística, pooling o boosting. La columna modelo_base/control conserva la referencia de cada comparación.',
'modernbert_base':'Comparar solo dentro del protocolo correspondiente. Se conservan controles de texto, CNN+sintaxis, CE, cabezas PCA y ensembles uniformes por separado.',
'kaggle':'Mantener separadas las entregas de los ensayos locales. Esta carpeta también está ignorada por Git. Reenvíos no cuentan como entrenamientos nuevos.',
'referencias_externas':'Auditoría de logits de terceros: verifica alineación y folds, no reproduce su entrenamiento.',
'encoders_alternativos':'Intento de descarga/preparación, no experimento entrenado ni resultado negativo del modelo.'}
def classify(r):
 fam=r.get('familia','');src=r.get('fuente','');control=r.get('modelo_base',r.get('control',''));text=(fam+' '+src+' '+control).lower()
 if fam.startswith('Kaggle:') or 'public_notebook_submission' in src or 'kaggle_submissions' in src:
  note=r.get('nota','').lower()
  if 'public_notebook_submission' in src:return 'kaggle/ensemble_publico'
  if 'reliable' in note:return 'kaggle/reliable'
  if 'target60' in note:return 'kaggle/target60'
  if 'linguistic-memory' in note:return 'kaggle/qwen_linguistico'
  if 'roberta-large' in note:return 'kaggle/ensamble_modernbert_roberta'
  if 'modernbert-large' in note:return 'kaggle/modernbert_large'
  if 'bert mini' in note:return 'kaggle/bert_mini'
  if 'tf-idf' in note:return 'kaggle/tfidf_svm'
  return 'kaggle/otros'
 if 'public_oof_review' in src or fam=='Referencia pública auditada':return 'referencias_externas'
 if 'encoder_alternatives' in src:return 'encoders_alternativos'
 if 'generative_authors' in src:return 'qwen3_8b_generativo'
 if ('mezcla Qwen' in fam or 'historical_qwen_pair' in control or 'Qwen histórico solo' in control):return 'qwen3_14b_ensemble_historico'
 if any(s in src for s in ['outputs/cnn_embeddings/','outputs/conv_transformer/']):return 'qwen3_14b_embeddings_estaticos'
 if 'outputs/siamese_hard_negatives/' in src:return 'tfidf_mlp'
 if any(s in src for s in ['outputs/style_memory/','outputs/prompt_subspace/']):return 'roberta_base_congelado'
 if '/bert_lora/' in src or fam=='Baselines neuronales':return 'bert_mini'
 if '/artifacts/modernbert/' in src or '/notebook_artifacts/modernbert/' in src or fam=='ModernBERT-large' or 'full_finetune_ensemble' in src:return 'modernbert_large'
 if any(s in src for s in ['outputs/stylometry_tfidf/','outputs/astra_augmentation/','outputs/benchmark/','outputs/baseline/','_v002_augmentation/','/tfidf_tuning/','/distortion/','/stability/','/domain_artifacts/','/reference/reliable_ensemble/base/svc/']):return 'tfidf_svm'
 if any(s in src for s in ['outputs/augmentation_v003/','outputs/augmentation_v004/','outputs/augmentation_v005_low/','outputs/style_adapter_memory_20261108/','/research_20261108/fusion/']):return 'qwen3_14b_lora_historico'
 if any(s in src for s in ['outputs/pca_qwen_lora_v1/','outputs/qwen_','outputs/llm_boosting_v1/','outputs/screening_qwen_combo_v1/','outputs/screening_local_reference_v1/','outputs/remaining_classical_v1/','outputs/augmentation_effect_v1/','outputs/augmentation_no_glm']):return 'qwen3_14b_lora_limpio'
 if any(s in src for s in ['outputs/ideas_modernbert_v1/','outputs/ideas_convergence_v1/','outputs/pca_geometry_v1/','outputs/neural_boosting_v1/','outputs/priority_word_perturbations_v1/','outputs/syntax_','outputs/pos_labels_v1/','outputs/ideas_qwen_complement_v1/','outputs/screening_focal_gram_v1/','outputs/screening_v1/','outputs/remaining_focal_gram_v1/','outputs/experiments/splice_originals_v001/']) or fam.startswith('Convergencia'):return 'modernbert_base'
 if 'convergencia_por_semilla.csv' in src:return 'modernbert_base'
 return 'por_revisar'
groups={}
def group(b,f):
 key=(b,f)
 if key not in groups:groups[key]={'baseline':b,'family':f,'results':[],'comparisons':[],'details':[],'markers':[],'extra':[]}
 return groups[key]
for i,r in enumerate(R,1):
 b=classify(r);assert b!='por_revisar',r
 group(b,r['familia'])['results'].append({'registro_id':f'R{i:04}',**r})
# Exact source + declared control disambiguates historical experiments sharing names.
for i,c in enumerate(C,1):
 candidates=[g for g in groups.values() if any(r['fuente']==c['fuente'] for r in g['results'])]
 preferred=[g for g in candidates if g['baseline']==classify(c)]
 if preferred:candidates=preferred
 exact=[g for g in candidates if any(r['variante']==c['idea'] for r in g['results'])]
 if exact:candidates=exact
 if not candidates:
  # A comparison may read a combined result while metrics read individual complete.json.
  b=classify(c);assert b!='por_revisar',c
  family_map={'Focal / Gram':'ModernBERT: focal / Gram','Alcance CNN+sintaxis':'ModernBERT: alcance de ajuste','Qwen multicapa':'Qwen: piloto multicapa 300 pasos','Augmentation controlado':'Qwen: augmentation controlado 7.322','Sintaxis profunda':'ModernBERT: sintaxis profunda','Convergencia all_splices':'Convergencia: all_splices','Convergencia augmentation_5512':'Convergencia: augmentation_5512','Convergencia matched_repeated_originals':'Convergencia: matched_repeated_originals','Convergencia originals':'Convergencia: originals','Mezclas: presupuesto emparejado':'Mezclas: presupuesto emparejado'}
  candidates=[group(b,family_map.get(c['campana'],'Comparación: '+c['campana']))]
 # Each comparison gets one primary location; other families remain linked by source.
 chosen=sorted(candidates,key=lambda g:('mezcla Qwen' in g['family'],g['family']=='Variantes secundarias históricas',g['family']))[0]
 chosen['comparisons'].append({'registro_id':f'C{i:04}',**c})
# Keep all fine-grained development/fit records; do not count records as independent fits.
for i,d in enumerate(D,1):
 b=classify(d)
 candidates=[g for g in groups.values() if any(r['fuente']==d['fuente'] for r in g['results'])]
 same=[g for g in candidates if g['baseline']==b]
 if same:candidates=same
 if not candidates:
  ranked=[]
  for g in groups.values():
   if g['baseline']!=b or not g['results']:continue
   score=max(len(os.path.commonprefix([Path(d['fuente']).parts,Path(part.strip()).parts])) for r in g['results'] for part in r['fuente'].split(';'))
   if score>=2:ranked.append((score,g))
  if ranked:
   best=max(score for score,g in ranked);best_groups=[g for score,g in ranked if score==best]
   if len(best_groups)==1:candidates=best_groups
 chosen=sorted(candidates,key=lambda g:('mezcla Qwen' in g['family'],g['family']))[0] if candidates else group(b,'Detalle de ajustes y desarrollo')
 chosen['details'].append({'registro_id':f'D{i:04}',**d})
# Current or interrupted work is visible, explicitly separated from completed results.
extras=[
('qwen3_8b_generativo','Generativos por autor','outputs/generative_authors_v1','reports/experimentos/generative_authors_v1/generative_authors_plan_20261117.json','notebooks/experimentos/qwen/qwen3_8b_generativo/generativos_por_autor/qwen_generativo_por_autor.ipynb'),
('qwen3_14b_lora_limpio','Augmentation sin GLM','outputs/augmentation_no_glm_v1','reports/experimentos/augmentation_no_glm_v1/augmentation_no_glm_pause_20261117.json','notebooks/experimentos/qwen/qwen3_14b_lora_limpio/augmentation_sin_glm/qwen_augmentation_sin_glm.ipynb'),
('qwen3_14b_lora_limpio','Diagnóstico de gradientes sin GLM','outputs/augmentation_no_glm_diagnostic_v1','outputs/augmentation_no_glm_diagnostic_v1/result.json',''),
('modernbert_base','POS interrumpido','outputs/pos_labels_v1','outputs/pos_labels_v1/state.json','notebooks/archivo/20261117/convergencia/texto_y_etiquetas_pos.ipynb'),
('encoders_alternativos','Ettin: descarga interrumpida','outputs/encoder_alternatives_v1','outputs/encoder_alternatives_v1/error.json',''),
('modernbert_large','Ensemble de fine-tuning: seguimiento remoto','outputs/full_finetune_ensemble_20261109','reports/experimentos/full_finetune_ensemble/full_finetune_ensemble_execution_20261109.json','notebooks/archivo/20261117/kaggle/full_finetune_ensemble_train/train.ipynb'),
('kaggle/ensemble_publico','Reproducción 0,702: estado','outputs/public_notebook_submission_0702_20261117','reports/kaggle/public_notebook_submission_0702_20261117.json','')]
for b,f,folder,report,nb in extras:
 g=group(b,f);g['extra']=[{'folder':folder,'report':report,'notebook':nb}]
# Index every completion marker without interpreting snapshots/copies as new training runs.
for p in sorted(Path('outputs').rglob('complete.json')):
 if 'shared' in p.parts:continue
 b=classify({'fuente':str(p)})
 group(b,'Registro de ejecuciones y checkpoints')['markers'].append({'ruta':str(p),'tipo':'Marcador complete.json; puede ser copia/control reutilizado','sha256':sha(p)})
# Original implementations; keep frozen source paths and distinguish pre-ModernBERT recipes.
arch=json.loads(Path('reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json').read_text())
org=json.loads(Path('reports/archivo/organizacion/repository_cleanup_20261117/organization_manifest.json').read_text())
relocations={r['original']:r['destino'] for r in org['moves']}
relocations.update({
 'notebooks/eda.ipynb': 'notebooks/analisis/eda_datos_oficiales.ipynb',
 'notebooks/benchmark.ipynb': 'notebooks/baselines/benchmark_ampliacion_datos.ipynb',
})
with (REPORTS/'rutas_de_implementacion.csv').open(newline='') as stream:
 relocations.update({r['ruta_anterior']: r['cuaderno'] for r in csv.DictReader(stream)})
canonical=[relocations.get(r['ruta'],r['ruta']) for r in arch['retained'] if r['ruta'] != 'notebooks/indice.ipynb']+[r['archivo'] for r in arch['archived']]
stem_map={
'TF-IDF inicial':'baseline','TF-IDF tuning':'tfidf_tuning','TF-IDF + generaciones':'benchmark_ampliacion_datos','Baselines neuronales':'bert_lora','ModernBERT-large':'modernbert_large',
'distortion':'distortion','stability':'stability','Diagnóstico externo 9 clases':'distortion','Fusión Qwen + TF-IDF':'fusion',
'Qwen congelado + ramas':'transformer_style_memory','PCA ModernBERT':'pca_angulos_fc','PCA Qwen':'qwen_pca_angulos_fc',
'Qwen: capas / RepE':'qwen_capas_contrastes_interpretacion','Qwen: LoRA nuevo':'qwen_lora_interpretacion','Qwen: umbrales por autor':'qwen_diagnostico_metricas',
'Qwen: complementariedad':'qwen_diagnostico_metricas','Qwen: piloto multicapa 300 pasos':'piloto_qwen_multicapa_pooling',
'Qwen: augmentation controlado 7.322':'qwen_augmentation_controlado','ModernBERT: focal / Gram':'piloto_focal_gram',
'ModernBERT: alcance de ajuste':'piloto_ultimos_bloques','Referencia local: sorpresa':'piloto_referencia_local',
'ModernBERT: sintaxis profunda':'sintaxis_jerarquica_cabeza_profunda','ModernBERT: CNN + sintaxis':'cnn_atencion_sintaxis',
'ModernBERT: seis ideas':'seis_ideas_ensemble_qwen','Boosting LLM':'boosting_llm_lora','Boosting cabezas ModernBERT':'boosting_neuronal_secuencial',
'ModernBERT: Originales':'validacion_ideas_modernbert','ModernBERT: Augmentation 2.837 (25%)':'validacion_ideas_augmentation',
'Mezclas: presupuesto emparejado':'experimento_mezclas_originales','Perturbaciones de palabras':'comparacion_permutacion_omision'}
historical={'Ideas históricas: cnn':'cnn_embeddings','Ideas históricas: conv':'conv_transformer','Ideas históricas: triplet':'siamese_hard_negatives','Ideas históricas: style':'stylometry_tfidf','Ideas históricas: memory':'style_memory','Ideas históricas: subspace':'prompt_subspace'}
oldzip=Path('outputs/notebook_backups/ideas_before_common_modernbert_20261109.zip')
def sources_for(g):
 f=g['family'];found=[]
 if f in historical:
  return [str(oldzip)],'Implementación histórica dentro del ZIP: notebooks/'+historical[f]+'.ipynb. La versión archivada posterior con el mismo nombre usa ModernBERT y no corresponde a esta ejecución.'
 if f.startswith('Convergencia:'):stem='modelo_base'
 else:stem=stem_map.get(f.removesuffix(' · mezcla Qwen 80/20').removesuffix(' · mezcla Qwen'))
 if stem:
  found=[p for p in relocations.values() if p.startswith('notebooks/experimentos/') and Path(p).stem==stem][:1] or [p for p in canonical if Path(p).stem==stem][:1]
 extra_sources={
 'Etiquetas POS: ModernBERT':['notebooks/archivo/20261117/convergencia/texto_y_etiquetas_pos.ipynb'],
 'Ensemble: datos y Kimi':['research/20261109/augmentation_kimi/core.py'],
 'ModernBERT: Más datos + Kimi ×2':['research/20261109/augmentation_kimi/core.py'],
 'ModernBERT: Augmentation 5.512 (50%)':['research/20261109/augmentation_kimi/core.py'],
 'Ensemble ModernBERT sin augmentation':['notebooks/archivo/20261117/validacion_ideas_augmentation.ipynb'],
 'Ensemble ModernBERT con augmentation':['notebooks/archivo/20261117/validacion_ideas_augmentation.ipynb'],
 'Variantes secundarias históricas':[str(oldzip)],
 'Qwen congelado + PCA: clasificadores':['research/20261115/remaining_ideas/classical.py'],
 'Qwen local':['tools/run_qwen_augmentation.py'],
 'Qwen QLoRA v004':['notebooks/kaggle/augmentation_v004/run_experiment.py'],
 'Qwen QLoRA v005 low':['notebooks/kaggle/augmentation_v005_low/run_experiment.py'],
 'SVC de dominio':['outputs/reliable_augmentation_v1/domain_reference/name-that-llm-private-domain-svc.ipynb'],
 'Target60':['research/20261109/reliable_splice/reference_target60_features.py'],
 'Kaggle: reproducción pública':['research/20261115/public_notebook_submission/upstream/0-687-it-actually-works.ipynb']}
 if f in extra_sources:found.extend(extra_sources[f])
 if f=='Kaggle: historial registrado':
  candidates={'kaggle/tfidf_svm':'notebooks/kaggle/baseline.ipynb','kaggle/bert_mini':'notebooks/kaggle/bert/bert_submission.ipynb','kaggle/modernbert_large':'notebooks/kaggle/modernbert/modernbert_submission.ipynb','kaggle/qwen_linguistico':'notebooks/kaggle/style_adapter_memory_inference/inference.py','kaggle/reliable':'outputs/reliable_augmentation_v1/reference_source/name-that-llm-reliable-private-ensemble.ipynb'}
  if g['baseline'] in candidates:found.append(candidates[g['baseline']])
 for e in g['extra']:
  if e['notebook'] and Path(e['notebook']).exists():found.append(e['notebook'])
 note='Las implementaciones o scripts de referencia mantienen sus rutas originales. Para una entrega histórica, comprobar además la versión exacta en su informe; el enlace no afirma identidad con todas las revisiones. El cuaderno resultados.ipynb solo presenta evidencia guardada.' if found else 'No se ha localizado en esta ficha una implementación exacta independiente; se enlazan las fuentes verificables del resultado. No se inventa una receta ni se atribuye un entrenamiento propio a una auditoría externa.'
 return list(dict.fromkeys(found)),note
# Snapshot existing sources before generating anything.
preexisting={str(p):sha(p) for p in Path('notebooks').rglob('*.ipynb') if 'artifacts' not in p.parts and 'experimentos' not in p.parts}
before_files=['README.md','AGENTS.md','docs/estructura.md','notebooks/README.md','reports/experimentos/por_baseline/README.md','.gitignore','research/20261117/repository_cleanup/refresh_catalog.py']
backup=AUDIT/'before.zip'
if not backup.exists():
 with zipfile.ZipFile(backup,'x',zipfile.ZIP_DEFLATED) as z:
  for f in before_files:z.write(f,f)
generated=[];catalog=[];mapping=[];state_snapshots={}
for (b,f),g in sorted(groups.items()):
 # Keep the evidence tables keyed by baseline and group the notebooks by model family.
 if b.startswith('qwen3_'):
  parent=DEST/'qwen'
 elif b in ('tfidf_mlp','tfidf_svm'):
  parent=DEST/'tfidf'
 elif b in ('bert_mini','modernbert_base','modernbert_large','roberta_base_congelado'):
  parent=DEST/'bert'
 else:
  parent=DEST
 folder=parent/b/slug(f);folder.mkdir(parents=True,exist_ok=True)
 evidence=REPORTS/b/slug(f);evidence.mkdir(parents=True,exist_ok=True)
 for key,filename in [('results','resultados.csv'),('comparisons','comparaciones.csv'),('details','ajustes.csv'),('markers','ejecuciones.csv')]:
  if g[key]:writecsv(evidence/filename,g[key]);generated.append(str(evidence/filename))
 controls=list(dict.fromkeys(r.get('modelo_base','') for r in g['results'] if r.get('modelo_base')))
 controls+=list(dict.fromkeys(r['control'] for r in g['comparisons'] if r['control'] not in controls))
 status='Resultados registrados' if g['results'] or g['comparisons'] else 'Detalle de ejecución; no implica resultado final'
 intro=f'# {f}\n\n**Baseline:** {LABELS[b]}.\n\n{NOTES.get(b,"El baseline exacto se conserva en las columnas modelo_base/control. No mezclar evaluaciones de protocolos diferentes.")}\n\n'
 if controls:intro+='**Controles registrados:** '+ '; '.join(controls)+'.\n\n'
 intro+='Este cuaderno reúne evidencia existente: no entrena, no evalúa modelos y no envía a Kaggle. Una fila de resultado, una comparación y un checkpoint no equivalen a tres experimentos independientes. Se conservan también resultados negativos y controles.\n\n'
 intro+=link(REPORTS/'README.md',folder,'Todos los experimentos por baseline')+' · '+link(BASE/'resultados_completos.csv',folder,'Tabla histórica completa')+'\n'
 sections=[intro]
 for e in g['extra']:
  status='Seguimiento; consultar estado vivo'
  txt='## Estado de la campaña\n\n'+link(e['report'],folder,'Informe original')+' · '+link(e['folder'],folder,'Archivos de ejecución')+'\n\n'
  for name in ['USER_PAUSED.json','state.json','orchestrator_state.json','development_metrics.json','holdout_metrics.json','independent_audit.json','submission_status.json','result.json','results.json']:
   p=Path(e['folder'])/name
   if not p.exists():continue
   data=json.loads(p.read_text())
   safe={k:v for k,v in data.items() if k in ['status','phase','stage','utc','split','author_number','authors','rows','total_rows','best_development_ba','checkpoint_step','selected_step','heldout_evaluated','accuracy','balanced_accuracy','macro_f1','correct','passed','publicScore','ref']}
   if safe:
    txt+='**'+name+'**\n\n'+json.dumps(safe,ensure_ascii=False,indent=2).join(['\x60\x60\x60json\n','\n\x60\x60\x60\n\n'])
    state_snapshots[str(p)]=sha(p)
   if name=='USER_PAUSED.json':status='Pausado / interrumpido'
  if b=='encoders_alternativos':status='Sin entrenamiento: descarga fallida'
  if f=='POS interrumpido':status='Interrumpido; reserva sin evaluar'
  if b=='qwen3_8b_generativo':txt+='Las métricas DEV se usan para selección; no presentarlas como reserva ni como score Kaggle. El estado puede avanzar después de generar esta ficha.\n'
  sections.append(txt)
 if g['results']:sections.append('## Todos los resultados registrados\n\n'+table(g['results'],['registro_id','variante','tipo','modelo_base','BA_pct','base_BA_pct','aumento_pp','desarrollo_BA_pct','semilla','pasos','paso_elegido','evaluacion','nota']))
 if g['comparisons']:sections.append('## Comparaciones con su control\n\n'+table(g['comparisons'],['registro_id','idea','control','base_pct','resultado_pct','diferencia_pp','ic95_bajo_pp','ic95_alto_pp','contexto','nota']))
 if g['details']:sections.append('## Detalle de ajustes y desarrollo\n\nEstas métricas incluyen selección de checkpoint y pueden proceder del mismo ajuste. No sumarlas como experimentos nuevos.\n\n'+table(g['details'],['registro_id','fuente','campo','BA_pct','semilla','paso_elegido','estado','contexto']))
 if g['markers']:sections.append('## Ejecuciones y checkpoints\n\nInventario de todos los marcadores complete.json encontrados para este baseline. Incluye copias históricas, controles reutilizados y snapshots: el número de archivos no es un recuento de entrenamientos independientes.\n\n'+table(g['markers'],['ruta','tipo']))
 sourcepaths=list(dict.fromkeys(part.strip() for key in ['results','comparisons','details'] for r in g[key] for part in r['fuente'].split(';') if part.strip()))
 impl,implnote=sources_for(g)
 links='## Implementación y evidencia\n\n'+implnote+'\n\n'
 for p in impl+sourcepaths:
  assert Path(p).exists(),p
  links+='- '+link(p,folder)+'.\n'
 for key,filename in [('results','resultados.csv'),('comparisons','comparaciones.csv'),('details','ajustes.csv'),('markers','ejecuciones.csv')]:
  if g[key]:links+='\n'+link(evidence/filename,folder,filename)+'.\n'
 sections.append(links)
 notebook(folder/'resultados.ipynb',sections,b,f);generated.append(str(folder/'resultados.ipynb'))
 meta={'baseline':b,'baseline_label':LABELS[b],'family':f,'status':status,'controls':controls,'results':len(g['results']),'comparisons':len(g['comparisons']),'details':len(g['details']),'completion_markers':len(g['markers']),'original_implementations':impl,'implementation_note':implnote,'sources':sourcepaths}
 (evidence/'experimento.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n');generated.append(str(evidence/'experimento.json'))
 catalog.append({'baseline':b,'baseline_descripcion':LABELS[b],'campana':f,'estado':status,'notebook':str(folder/'resultados.ipynb'),'resultados':len(g['results']),'comparaciones':len(g['comparisons']),'detalle_ajustes':len(g['details']),'marcadores_complete':len(g['markers']),'controles':'; '.join(controls)})
 for key in ['results','comparisons','details']:
  for r in g[key]:mapping.append({'registro_id':r['registro_id'],'baseline':b,'campana':f,'notebook':str(folder/'resultados.ipynb'),'fuente':r['fuente']})
writecsv(REPORTS/'catalogo.csv',catalog);writecsv(REPORTS/'cobertura.csv',mapping)
for b in sorted(set(r['baseline'] for r in catalog)):
 a=[r for r in catalog if r['baseline']==b]
 md='# '+LABELS[b]+'\n\n'+NOTES.get(b,'Cada ficha conserva su control y protocolo específicos.')+'\n\n| Campaña | Resultados | Comparaciones | Estado |\n|---|---|---|---|\n'
 for r in a:md+='| '+link(r['notebook'],REPORTS/b,r['campana'])+f" | {r['resultados']} | {r['comparaciones']} | {r['estado']} |\n"
 (REPORTS/b/'README.md').write_text(md);generated.append(str(REPORTS/b/'README.md'))
md='# Todos los experimentos, por baseline\n\nAquí están las 432 filas de resultados, las 232 comparaciones y los 470 registros de ajustes/desarrollo del histórico, más las campañas en curso/interrumpidas y el inventario de checkpoints. Las variantes y semillas se muestran dentro de cada campaña, sin filtrar resultados negativos. Estas cantidades se solapan y no deben sumarse como entrenamientos independientes.\n\nConsultamos los cuadernos en `notebooks/experimentos/`. En este informe conservamos las tablas por campaña, el control de cada comparación y las rutas a sus fuentes. Los cuadernos ejecutables congelados conservan sus rutas. Los intentos sin entrenamiento y las auditorías externas están identificados como tales.\n\n[CSV de campañas](catalogo.csv) · [Cobertura de cada registro](cobertura.csv)\n\n| Baseline | Fichas | Resultados | Comparaciones |\n|---|---|---|---|\n'
for b in sorted(set(r['baseline'] for r in catalog)):
 a=[r for r in catalog if r['baseline']==b]
 label = LABELS[b] + (" (copia local)" if b.startswith("kaggle/") else "")
 md+=f"| [{label}]({b}/README.md) | {len(a)} | {sum(r['resultados'] for r in a)} | {sum(r['comparaciones'] for r in a)} |\n"
md+='\nLos experimentos históricos con CNN sobre embeddings Qwen estáticos, tripletas sobre TF-IDF reducido y RoBERTa congelado se separan de sus reimplementaciones ModernBERT. Los originales antiguos siguen íntegros en el ZIP enlazado; no atribuirles la receta posterior.\n\nLas fichas y cuadernos de Kaggle requieren la copia local. Para consultar las puntuaciones está disponible el [registro de entregas](../sintesis_combinaciones_20261121/entregas_kaggle.csv). Las fichas son instantáneas de evidencia guardada; los estados vivos pueden cambiar. Una cifra DEV o una reserva histórica no equivale a una puntuación del concurso.\n'
campanas = []
with (REPORTS/'rutas_de_implementacion.csv').open(newline='') as stream:
 for row in csv.DictReader(stream):
  book=Path(row['cuaderno'])
  campanas.append(f"| {row['campana']} | [{book.stem}]({os.path.relpath(book,REPORTS)}) |")
md += '\n## Cuadernos de campaña\n\nLos cuadernos que antes estaban en `notebooks/convergencia/` se abren junto a la ficha de su campaña. El diagnóstico de Qwen reúne mediciones de varias pruebas. Para ejecutar las copias con referencias internas antiguas, usamos `tools/con_datos_historicos.sh --cuadernos-actuales jupyter lab` desde la raíz. [Rutas anteriores y huellas](rutas_de_implementacion.csv)\n\n| Campaña | Cuaderno |\n|---|---|\n' + '\n'.join(campanas) + '\n'
(REPORTS/'README.md').write_text(md)
# Kaggle has nested baseline groups and keeps its own local navigation.
kaggle_groups=sorted({r['baseline'] for r in catalog if r['baseline'].startswith('kaggle/')})
if kaggle_groups:
 text='# Kaggle, por baseline\n\nEntregas y reproducciones, separadas de la evaluación local. Toda esta carpeta está ignorada por Git.\n\n'
 for b in kaggle_groups:text+='- '+link(REPORTS/b/'README.md',REPORTS/'kaggle',LABELS[b])+'.\n'
 (REPORTS/'kaggle'/'README.md').write_text(text)
 generated.append(str(REPORTS/'kaggle'/'README.md'))
# Completeness is checked against stable source row IDs, including repeated evaluations.
for prefix,total in [('R',432),('C',232),('D',470)]:
 ids=[r['registro_id'] for r in mapping if r['registro_id'].startswith(prefix)]
 assert len(ids)==len(set(ids))==total,(prefix,len(ids))
 assert set(ids)=={f'{prefix}{i:04}' for i in range(1,total+1)}
for p,h in preexisting.items():assert sha(p)==h,p
manifest={'utc':datetime.now(timezone.utc).isoformat(),'source_sha256':{str(p):sha(p) for p in inputs.values()},'source_rows':{'results':432,'comparisons':232,'development_records':470},'notebooks_created':len(catalog),'baseline_groups':dict(collections.Counter(r['baseline'] for r in catalog)),'completion_markers':sum(r['marcadores_complete'] for r in catalog),'preexisting_notebooks_sha256':preexisting,'generated_files':generated,'state_snapshots_sha256':state_snapshots,'unresolved_baseline_records':[r for r in mapping if r['baseline']=='por_revisar'],'coverage_exact_once':True,'executed_experiments':False,'original_notebooks_unchanged':True}
(AUDIT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k in ['notebooks_created','baseline_groups','completion_markers','unresolved_baseline_records','coverage_exact_once']},ensure_ascii=False))
