# %% Configuración
from pathlib import Path
import json,hashlib,re,datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Markdown
from sklearn.metrics import balanced_accuracy_score
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
OUT=ROOT/'reports/comparison_all_20261110';OUT.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads((ROOT/p).read_text())
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
rows=[];contrasts=[];sources=set()
def add(family,name,ba,source,protocol,accuracy=None,aggregation='resultado',note=''):
 sources.add(source);rows.append(dict(familia=family,prueba=name,balanced_accuracy=ba,accuracy=accuracy,protocolo=protocol,agregacion=aggregation,nota=note,fuente=source))
def contrast(family,name,base,value,source,protocol,ci=None,base_acc=None,acc=None,note=''):
 sources.add(source);contrasts.append(dict(familia=family,idea=name,base_ba=base,idea_ba=value,delta_ba_pp=100*(value-base),
  base_accuracy=base_acc,idea_accuracy=acc,delta_accuracy_pp=None if acc is None or base_acc is None else 100*(acc-base_acc),
  ci_low_pp=None if ci is None else 100*ci[0],ci_high_pp=None if ci is None else 100*ci[1],protocolo=protocol,nota=note,fuente=source))
def visible_effects(frame):
 criterion=frame['delta_accuracy_pp'].where(frame['delta_accuracy_pp'].notna(),frame['delta_ba_pp'])
 selected=frame.loc[criterion.ge(-1e-10)].copy()
 selected['lectura']=np.where(selected.ci_low_pp.isna(),'Sin intervalo disponible',np.where(selected.ci_low_pp.gt(0),'Mejora observada; confirmar','Inconcluso'))
 return selected

def visible_runs(frame,condition_col='condition',arm_col='arm',seed_col=None):
 keys=[condition_col]+([seed_col] if seed_col else [])
 base=frame[frame[arm_col].eq('control')][keys+['accuracy']].rename(columns={'accuracy':'accuracy_base'})
 merged=frame.merge(base,on=keys,how='left',validate='many_to_one')
 return merged.loc[merged[arm_col].eq('control')|merged.accuracy.ge(merged.accuracy_base-1e-10)].copy()

def table(frame,cols=None):
 if cols:frame=frame[cols]
 formats={c:'{:.2%}' for c in frame if c.endswith('accuracy') or c.endswith('_ba') or c in ['balanced_accuracy','accuracy_base']}
 formats.update({c:'{:+.2f}' for c in frame if c.endswith('_pp')})
 display(frame.style.format(formats,na_rep='No disponible').hide(axis='index'))
original=pd.read_csv(ROOT/'data/train.csv',dtype=str)
# %% Las seis ideas: todas las condiciones de presupuesto fijo
BASE='outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1'
OLD='outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1'
MORE='outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1'
NAMES={'control':'Modelo base','style':'Rama estilométrica','memory':'Estilometría + memoria','triplet':'Pérdida triplet','cnn':'CNN sobre embeddings','conv_transformer':'CNN + atención','subspace':'Subespacio de prompt'}
DIRS={'Originales':BASE,'Augmentation 2.837 (25%)':OLD,'Augmentation 5.512 (50%)':MORE+'/more_data','Más datos + Kimi ×2':MORE+'/more_data_kimi2'}
modern=[];seed_rows=[];prediction_cache={}
for condition,directory in DIRS.items():
 probabilities={};metrics={}
 for arm,label in NAMES.items():
  ba=[];acc=[];arrays=[]
  for seed in [42,43,44]:
   source=f'{directory}/{arm}_seed{seed}/complete.json';record=read(source)
   p=np.load(ROOT/directory/f'{arm}_seed{seed}/heldout.npz',allow_pickle=False)
   assert len(p['targets'])==540 and np.all(np.bincount(p['targets'],minlength=18)==30)
   a=float((p['probabilities'].argmax(1)==p['targets']).mean());b=float(balanced_accuracy_score(p['targets'],p['probabilities'].argmax(1)))
   assert np.isclose(b,record['balanced_accuracy'])
   if arrays:assert np.array_equal(reference_ids,p['ids'])
   else:reference_ids=p['ids'].copy();targets=p['targets'].copy()
   arrays.append(p['probabilities']);ba.append(b);acc.append(a)
   seed_rows.append(dict(condicion=condition,brazo=arm,modelo=label,semilla=seed,accuracy=a,balanced_accuracy=b,fuente=source))
   sources.add(source)
  probabilities[arm]=np.stack(arrays);metrics[arm]=(float(np.mean(ba)),float(np.mean(acc)))
  add('ModernBERT: '+condition,label,metrics[arm][0],f'{directory}/{arm}_seed42/complete.json','540 originales; mismos prompts; 300 pasos; 3 semillas',metrics[arm][1],'media de 3 semillas')
  ensemble=probabilities[arm].mean(0).argmax(1)
  add('ModernBERT: '+condition,label+' — ensemble de semillas',float(balanced_accuracy_score(targets,ensemble)),f'{directory}/{arm}_seed42/complete.json','540 originales; 300 pasos; 3 semillas',float((targets==ensemble).mean()),'ensemble de probabilidades')
  modern.append(dict(condicion=condition,brazo=arm,modelo=label,accuracy=metrics[arm][1],balanced_accuracy=metrics[arm][0]))
 groups=original.set_index('id').loc[reference_ids,'prompt_id'].to_numpy();unique=np.unique(groups)
 # Each reserved prompt has all 18 classes, so BA equals accuracy, including a prompt bootstrap.
 assert all(np.all(np.bincount(targets[groups==g],minlength=18)==1) for g in unique)
 rng=np.random.default_rng(20261110);resamples=rng.integers(0,len(unique),size=(5000,len(unique)))
 for arm in list(NAMES)[1:]:
  difference=(probabilities[arm].argmax(2)==targets).astype(float)-(probabilities['control'].argmax(2)==targets).astype(float)
  per_prompt=np.array([difference[:,groups==g].mean() for g in unique]);ci=np.quantile(per_prompt[resamples].mean(1),[.025,.975])
  contrast('ModernBERT: '+condition,NAMES[arm],metrics['control'][0],metrics[arm][0],directory+'/control_seed42/complete.json','540 originales; 300 pasos; media de 3 semillas',ci,metrics['control'][1],metrics[arm][1],note='IC recalculado por prompts; condicional a estas semillas, sin corrección por seleccionar la mejor idea')
 prediction_cache[condition]=(reference_ids,targets,probabilities)
modern=pd.DataFrame(modern);seeds=pd.DataFrame(seed_rows)
modern.to_csv(OUT/'modernbert_medias.csv',index=False);seeds.to_csv(OUT/'modernbert_84_ajustes.csv',index=False)
display(Markdown('## Modelo base y variantes sin empeoramiento observado\n\n**Vista filtrada por petición del usuario.** Se muestra el control y las variantes cuyo accuracy iguala o supera al control de la misma condición. Accuracy = BA en los 540 originales equilibrados. Son medias de tres semillas, no ensembles. El filtrado es descriptivo y no demuestra significación estadística.'))
shown_modern=visible_runs(modern,condition_col='condicion',arm_col='brazo')
shown_modern['cambio_pp']=100*(shown_modern.accuracy-shown_modern.accuracy_base)
shown_modern.to_csv(OUT/'modernbert_sin_empeoramientos.csv',index=False)
table(shown_modern,['condicion','modelo','accuracy_base','accuracy','cambio_pp'])
current=visible_effects(pd.DataFrame(contrasts))
table(current[current.familia.eq('ModernBERT: Originales')],['idea','base_accuracy','idea_accuracy','delta_accuracy_pp','ci_low_pp','ci_high_pp','lectura'])
# %% Pruebas prioritarias de permutación y omisión
for condition,label in [('word_permutation','Permutación parcial de palabras'),('word_omission','Omisión parcial de palabras'),('sentence_permutation','Permutación de frases completas')]:
 p=f'outputs/priority_word_perturbations_v1/{condition}/comparison.json'
 if not (ROOT/p).exists():continue
 x=read(p);protocol='540 originales intactos; semilla 44; ModernBERT hasta meseta; control reutilizado comparable'
 add('Perturbaciones de palabras',label+' — base',x['control_balanced_accuracy'],p,protocol,x['control_accuracy'],'una semilla')
 add('Perturbaciones de palabras',label,x['variant_balanced_accuracy'],p,protocol,x['variant_accuracy'],'una semilla')
 contrast('Perturbaciones de palabras',label,x['control_balanced_accuracy'],x['variant_balanced_accuracy'],p,protocol,
          np.asarray(x['paired_prompt_95_interval_pp'])/100,x['control_accuracy'],x['variant_accuracy'],
          note='Perturbación de la misma mitad del ajuste; reserva histórica exploratoria; no añadir semillas por debajo de +1 pp')
# %% Texto original + etiquetas POS: piloto del 13 de noviembre
# New independent POS pilot: pending is never treated as a measured result.
pos_family='Etiquetas POS: ModernBERT'
pos_protocol='540 originales; semilla 44; parada por desarrollo; control local histórico verificado'
pos_control='outputs/ideas_convergence_v1/originals/control_seed44/complete.json'
pos_base=read(pos_control)
add(pos_family,'Texto original — control',pos_base['balanced_accuracy'],pos_control,pos_protocol,pos_base['accuracy'],'una semilla')
pos_status=[]
for arm,label in [('text_pos','Texto + embeddings POS sumados'),('pos_only','Embeddings POS sin léxico de las palabras')]:
 p=f'outputs/pos_labels_v1/pos_labels/{arm}_seed44/comparison.json'
 if not (ROOT/p).exists():
  pos_status.append(dict(variante=label,estado='Detenido por el usuario, sin reserva' if arm=='text_pos' else 'Cancelado sin iniciar'))
  continue
 x=read(p)
 add(pos_family,label,x['variant_balanced_accuracy'],p,pos_protocol,x['variant_accuracy'],'una semilla',note='Exploratorio; POS solo conserva segmentación y tokens no etiquetados')
 contrast(pos_family,label,x['control_balanced_accuracy'],x['variant_balanced_accuracy'],p,pos_protocol,
          np.asarray(x['paired_prompt_95_interval_pp'])/100,x['control_accuracy'],x['variant_accuracy'],
          note='POS predicho por NLTK, sumado a embeddings; parámetros adicionales; IC por prompts; no confirmación independiente')
 pos_status.append(dict(variante=label,estado='Completo: '+x['stop_reason']))
display(Markdown('Control textual reutilizado: **'+format(pos_base['accuracy'],'.2%')+'**. Las variantes sin resultado final no se suman a los ensayos completos.'))
display(pd.DataFrame(pos_status))

# %% Sintaxis jerárquica: comparación adicional frente a POS
# Current syntax experiment: manual execution, deeper head, matched controls.
p='outputs/syntax_deep_v2/results.json'
if not (ROOT/p).exists():
 display(Markdown('**Sintaxis con cabeza profunda: lista para ejecución manual.** Cabeza 768→384→192→96→18; dropout 0,25. Los árboles ya están extraídos. El ensayo POS anterior se detuvo sin evaluar reserva.'))
else:
 x=read(p);protocol='Cabeza profunda; 540 originales; seed44; parada por desarrollo'
 for r in x['summary']:
  add('Sintaxis y cabeza profunda',r['arm'],r['balanced_accuracy'],p,protocol,r['accuracy'],'una semilla')
 for r in x['matched_comparisons']:
  contrast('Sintaxis y cabeza profunda',r['comparison'],r['control_balanced_accuracy'],r['variant_balanced_accuracy'],p,protocol,np.asarray(r['paired_prompt_95_interval_pp'])/100,r['control_accuracy'],r['variant_accuracy'],note='Controles con la misma cabeza; reserva histórica exploratoria')
 for r in x['historical_comparisons']:
  contrast('Cambio completo de receta y cabeza',r['comparison'],r['control_balanced_accuracy'],r['variant_balanced_accuracy'],p,'Cabezas distintas; efecto total de receta',np.asarray(r['paired_prompt_95_interval_pp'])/100,r['control_accuracy'],r['variant_accuracy'],note='No atribuir la diferencia solo a POS o sintaxis')

# %% Historial completo: baselines, generaciones y primeras arquitecturas
p='outputs/baseline/metrics.json';x=read(p);pred=pd.read_csv(ROOT/'outputs/baseline/oof.csv');add('TF-IDF inicial','Baseline',x['balanced_accuracy'],p,'5 folds agrupados; 2.699 originales',float((pred.model==pred.prediction).mean()),'OOF')
for name in ['astra','codex_v002','claude_code_v002','combined_v002','improved_classes_v002']:
 p=f'outputs/{name}_augmentation/metrics.json';x=read(p)
 add('TF-IDF + generaciones',name,x['augmented']['balanced_accuracy'],p,'5 folds agrupados; 2.699 originales',aggregation='OOF',note='Lote histórico; no representa los datos activos actuales')
 contrast('TF-IDF + generaciones',name,x['baseline']['balanced_accuracy'],x['augmented']['balanced_accuracy'],p,'5 folds agrupados; OOF',x['paired_prompt_bootstrap']['delta_95_percentile_interval'],note='Selección de clases posterior en improved_classes; evidencia exploratoria')
p='notebooks/artifacts/tfidf_tuning/run/metrics.json';x=read(p)
add('TF-IDF tuning','C=16, peso palabras=0,5',x['candidate_oof_balanced_accuracy'],p,'5 folds; fold 0 selecciona; 1–4 confirman',aggregation='OOF',note='No promovido; delta medio en folds de confirmación −0,046 pp')
contrast('TF-IDF tuning','Ajustar C y peso de palabras',x['baseline_oof_balanced_accuracy'],x['candidate_oof_balanced_accuracy'],p,'OOF incluye fold de selección; no confirmación independiente')
p='notebooks/artifacts/bert_lora/full/metrics.json';x=read(p);add('Baselines neuronales','BERT Mini full fine-tuning',x['balanced_accuracy'],p,'539 originales; mismo fold usado para elegir época',aggregation='desarrollo',note='Nombre del notebook bert_lora; modo real full')
p='notebooks/artifacts/modernbert/run_retry_v1/comparison.csv';d=pd.read_csv(ROOT/p)
for r in d.itertuples():add('ModernBERT-large',r.candidate,r.mean_balanced_accuracy,p,'2 folds agrupados: selección y confirmación',aggregation='media de 2 folds')
contrast('ModernBERT-large','Mezclar 75% neural + 25% TF-IDF',float(d.set_index('candidate').loc['modernbert','mean_balanced_accuracy']),float(d.set_index('candidate').loc['blend','mean_balanced_accuracy']),p,'Media de selección y confirmación; no equiparar a reserva común')
p='reports/stylometry_research_20261107/project_evidence.json'
for x in read(p)['comparisons']:
 protocol='540 originales; arquitectura histórica' if x['protocol']=='holdout540' else '2.699 originales; 5 folds anidados'
 for name,key in [(x['control'],'control_ba'),(x['variant'],'variant_ba')]:add('Ideas históricas: '+x['key'],name,x[key],x['comparison_path'],protocol,aggregation='media de 3 semillas' if x['seeds']==3 else 'OOF' if x['seeds'] is None else 'una semilla')
 contrast('Ideas históricas',x['label'],x['control_ba'],x['variant_ba'],x['comparison_path'],protocol,x['interval'])
for p,col in [('outputs/style_memory/20261107T203556921818Z/scores.csv','pooled_oof_balanced_accuracy'),('outputs/stylometry_tfidf/20261107T171128139203Z/scores.csv','balanced_accuracy')]:
 for _,r in pd.read_csv(ROOT/p).iterrows():add('Variantes secundarias históricas',r['model'],float(r[col]),p,'5 folds anidados' if 'style_memory/' in p else '540 originales',aggregation='OOF' if 'style_memory/' in p else 'una semilla')
# %% Qwen, distorsión, estabilidad y fusiones
for version,directory in [('v004','outputs/augmentation_v004/kaggle_v3_results'),('v005 low','outputs/augmentation_v005_low/kaggle_results')]:
 p=directory+'/comparison.json';x=read(p)
 for key in ['baseline','augmented']:add('Qwen QLoRA '+version,key,x[key],p,'540 originales; un ajuste por condición',x[key],note='Componente Qwen, no ensemble Reliable')
 contrast('Qwen augmentation',version,x['baseline'],x['augmented'],p,'540 originales; una semilla',x['paired_prompt_bootstrap_95_interval'],x['baseline'],x['augmented'])
p='outputs/augmentation_v004/qwen14b_paired/baseline/complete.json';x=read(p);add('Qwen local','Control usado en fusión',x['balanced_accuracy'],p,'540 originales; una semilla',x['balanced_accuracy'])
for method in ['distortion','stability']:
 p=f'outputs/research_20261108/{method}/comparison.json';x=read(p);accuracies=[]
 for seed in [20261108,20261109]:
  f=pd.read_csv(ROOT/f'outputs/research_20261108/{method}/oof_seed{seed}.csv');assert len(f)==2699
  accuracies.append([(f.model==f.control).mean(),(f.model==f.variant).mean()])
 a,b=np.mean(accuracies,axis=0)
 add(method,'Control',x['control_mean_oof_ba'],p,'2 particiones × 5 folds anidados; 2.699 originales',float(a),'media de 2 BA OOF')
 add(method,'Variante',x['variant_mean_oof_ba'],p,'2 particiones × 5 folds anidados; 2.699 originales',float(b),'media de 2 BA OOF')
 contrast('Representaciones',method,x['control_mean_oof_ba'],x['variant_mean_oof_ba'],p,'2 particiones × 5 folds anidados',x['paired_prompt_95_interval'],float(a),float(b))
 p=f'outputs/research_20261108/{method}/external_comparison.json';x=read(p)
 add('Diagnóstico externo 9 clases',method+' control',x['control_ba_9_classes'],p,'2.160 respuestas generadas; 9 clases presentes de 18 candidatas')
 add('Diagnóstico externo 9 clases',method+' variante',x['variant_ba_9_classes'],p,'2.160 respuestas generadas; 9 clases presentes de 18 candidatas')
p='outputs/research_20261108/fusion/comparison.json';x=read(p)
for key in ['qwen_ba','qwen_plus_raw_ba','qwen_plus_selected_ba']:add('Fusión Qwen + TF-IDF',key,x[key],p,'540 originales; control Qwen local',x[key])
contrast('Fusión','Qwen + TF-IDF distorsionado',x['qwen_ba'],x['qwen_plus_selected_ba'],p,'540 originales',x['paired_prompt_interval_vs_qwen'],x['qwen_ba'],x['qwen_plus_selected_ba'],note='No mejora respecto a la fusión con TF-IDF sin distorsión')
p='outputs/style_adapter_memory_20261108/training_results/comparison.json';x=read(p)
add('Qwen congelado + ramas','Qwen congelado',x['frozen_qwen_ba'],p,'540 originales',x['frozen_qwen_ba'])
for name,a in x['arms'].items():
 add('Qwen congelado + ramas',name,a['mean_seed_ba'],p,'540 originales; desarrollo interno ya visto por Qwen',a['mean_seed_ba'],'media de 3 semillas de cabeza')
 add('Qwen congelado + ramas',name+' ensemble',a['ensemble_ba'],p,'540 originales; desarrollo interno ya visto por Qwen',a['ensemble_ba'],'ensemble de 3 semillas de cabeza')
 if name!='control':contrast('Qwen congelado + ramas',name,x['arms']['control']['mean_seed_ba'],a['mean_seed_ba'],p,'540 originales; desarrollo interno no independiente',a['paired_prompt_bootstrap_95'],x['arms']['control']['mean_seed_ba'],a['mean_seed_ba'])
p='outputs/research_20261108/public_oof_review/audit.json';x=read(p);add('Referencia pública auditada','LoRA24 público',x['base_ba'],p,'2.699 filas OOF públicas; alineación y folds verificados',aggregation='OOF',note='No entrenado por nosotros en este experimento')
# %% Ensembles y adaptación de dominio
for mode in ['sin','con']:
 p=OLD+f'/ensemble_{mode}_augmentation_results.json';x=read(p)
 for name,a in x.items():
  add('Ensemble ModernBERT '+mode+' augmentation',name,a['balanced_accuracy'],p,'540 originales; pesos definidos con desarrollo',a['accuracy'],'ensemble de 7 brazos × 3 semillas')
  if name!='uniform':contrast('Ponderación ensemble '+mode,name,x['uniform']['balanced_accuracy'],a['balanced_accuracy'],p,'540 originales',a['paired_prompt_95_interval_vs_uniform'],x['uniform']['accuracy'],a['accuracy'])
p=MORE+'/results.json';x=read(p)
for name,a in x['scores'].items():
 add('Ensemble: datos y Kimi',name,a['balanced_accuracy'],p,'540 originales; 7 brazos × 3 semillas',a['balanced_accuracy'],'ensemble ponderado')
 add('Ensemble: datos y Kimi',name+' uniforme',a['uniform_balanced_accuracy'],p,'540 originales; 7 brazos × 3 semillas',a['uniform_balanced_accuracy'],'ensemble uniforme')
for name,a in x['comparisons'].items():
 variant,control=name.split('_minus_');contrast('Ensemble: datos y Kimi',name,x['scores'][control]['balanced_accuracy'],x['scores'][variant]['balanced_accuracy'],p,'540 originales',a['paired_prompt_ci95'],x['scores'][control]['balanced_accuracy'],x['scores'][variant]['balanced_accuracy'])
p='outputs/reliable_augmentation_v1/domain_artifacts/domain_svc/experiment_report.json';x=read(p)
for name,a in x['comparison'].items():
 add('SVC de dominio',name,a['mean_balanced_accuracy'],p,'3 particiones de selección solapadas; pool externo filtrado',aggregation='media de 3 splits',note='Filtrado por coseno no garantiza independencia de prompts externos')
 if name!='baseline':contrast('SVC de dominio',name,x['comparison']['baseline']['mean_balanced_accuracy'],a['mean_balanced_accuracy'],p,'3 particiones usadas para elegir candidato',a['paired_prompt_bootstrap']['ci95'],note='IC condicionado a candidato seleccionado')
p='outputs/reliable_augmentation_v1/reference/reliable_ensemble/base/svc/svc_report.json';x=read(p)['svc_component_validation'];add('Target60','SVC solamente',x['balanced_accuracy'],p,'540 originales; corpus externo filtrado',x['accuracy'],note='No es validación del ensemble completo')
# %% Mezclas y batería nueva: resultados reales disponibles, sin rellenar pendientes
p='outputs/experiments/splice_originals_v001'
for condition in ['all_splices','repeated_originals']:
 if (ROOT/p/condition/'complete.json').exists():
  source=p+'/'+condition+'/complete.json';a=read(source);add('Mezclas: presupuesto emparejado',condition,a['balanced_accuracy'],source,'540 originales; 5.179 pasos por condición; semilla 42',a['accuracy'])
if (ROOT/p/'comparison.json').exists():
 sources.add(p+'/comparison.json')
 a=read(p+'/all_splices/complete.json');b=read(p+'/repeated_originals/complete.json')
 contrast('Mezclas: presupuesto emparejado','163.970 recombinaciones',b['balanced_accuracy'],a['balanced_accuracy'],p+'/comparison.json','540 originales; una semilla; 5.179 pasos',base_acc=b['accuracy'],acc=a['accuracy'],note='Intervalo completo en comparison.json')
new=[]
for path in sorted((ROOT/'outputs/ideas_convergence_v1').glob('*/*/complete.json')):
 a=json.loads(path.read_text());new.append(a);add('Convergencia: '+a['condition'],a['arm']+f" seed{a['seed']}",a['balanced_accuracy'],str(path.relative_to(ROOT)),'540 originales; parada por desarrollo',a['accuracy'],'una semilla',a['stop_reason'])
if new:
 converged=pd.DataFrame(new);table(visible_runs(converged,seed_col='seed'),['condition','arm','seed','accuracy','balanced_accuracy','selected_step','optimizer_steps','stop_reason'])
 converged.to_csv(OUT/'convergencia_por_semilla.csv',index=False)
 for condition,part in converged.groupby('condition'):
  summaries=part.groupby('arm').agg(seeds=('seed','nunique'),accuracy=('accuracy','mean'),balanced_accuracy=('balanced_accuracy','mean')).reset_index()
  full=summaries[summaries.seeds.eq(3)]
  if not full.arm.eq('control').any():continue
  control=full.set_index('arm').loc['control']
  ids=None;preds={};folder=ROOT/'outputs/ideas_convergence_v1'/condition
  for arm in full.arm:
   arrays=[]
   for seed in [42,43,44]:
    arr=np.load(folder/f'{arm}_seed{seed}'/'heldout.npz',allow_pickle=False)
    if ids is None:ids=arr['ids'].copy();targets=arr['targets'].copy()
    assert np.array_equal(ids,arr['ids']) and np.array_equal(targets,arr['targets'])
    arrays.append(arr['probabilities'])
   preds[arm]=np.stack(arrays)
  groups=original.set_index('id').loc[ids,'prompt_id'].to_numpy();unique=np.unique(groups)
  rng=np.random.default_rng(20261110);samples=rng.integers(0,len(unique),size=(5000,len(unique)))
  for row in full.itertuples():
   add('Convergencia: '+condition,NAMES[row.arm],row.balanced_accuracy,str((folder/f'{row.arm}_seed42/complete.json').relative_to(ROOT)),'540 originales; regla común de meseta; 3 semillas',row.accuracy,'media de 3 semillas',note='Consultar motivos de parada: límite alcanzado no demuestra meseta')
   if row.arm=='control':continue
   difference=(preds[row.arm].argmax(2)==targets).astype(float)-(preds['control'].argmax(2)==targets).astype(float)
   by_prompt=np.array([difference[:,groups==g].mean() for g in unique]);ci=np.quantile(by_prompt[samples].mean(1),[.025,.975])
   contrast('Convergencia: '+condition,NAMES[row.arm],control.balanced_accuracy,row.balanced_accuracy,str((folder/f'{row.arm}_seed42/complete.json').relative_to(ROOT)),'540 originales; 3 semillas; meseta de desarrollo',ci,control.accuracy,row.accuracy,note='IC condicional; no máximo global garantizado')
  if len(full)==7:
   dev_parts=[];hold_parts=[]
   for arm in NAMES:
    dp=[np.load(folder/f'{arm}_seed{seed}'/'development.npz',allow_pickle=False) for seed in [42,43,44]]
    dev_parts.append(np.mean([a['probabilities'] for a in dp],axis=0));hold_parts.append(preds[arm].mean(0))
   dev_y=dp[0]['targets'];weights=np.array([balanced_accuracy_score(dev_y,a.argmax(1)) for a in dev_parts]);weights/=weights.sum()
   uniform=np.mean(hold_parts,axis=0);weighted=np.einsum('m,mnc->nc',weights,np.stack(hold_parts))
   for name,pred in [('Uniforme',uniform),('Ponderado por BA de desarrollo',weighted)]:
    add('Convergencia: ensembles '+condition,name,float(balanced_accuracy_score(targets,pred.argmax(1))),str((folder/'control_seed42/complete.json').relative_to(ROOT)),'540 originales; pesos fijados por desarrollo',float((targets==pred.argmax(1)).mean()),'ensemble 7 brazos × 3 semillas')
   (OUT/f'convergencia_ensemble_pesos_{condition}.json').write_text(json.dumps(dict(zip(NAMES,weights.tolist())),indent=2)+'\n')

else:display(Markdown('**Batería hasta meseta:** todavía no hay ajustes terminados. La ausencia de resultados no equivale a accuracy cero.'))
# %% Kaggle: conjunto distinto y todos los envíos registrados
p='reports/comparison_all_20261109/kaggle_submissions.json';saved=read(p);kaggle=[]
for x in saved['submissions']:
 value=float(x['publicScore']) if x.get('publicScore') not in [None,''] else None
 kaggle.append(dict(entrega=x['ref'],fecha=x['date'],balanced_accuracy=value,descripcion=x['description'],estado=x['status']))
 add('Kaggle público',str(x['ref']),value,p,'Test oculto público; no comparable directamente con reserva local',aggregation='score público',note=x['description'])
kaggle=pd.DataFrame(kaggle);kaggle.to_csv(OUT/'kaggle_entregas.csv',index=False)
display(Markdown('## Mejor resultado público registrado en Kaggle\n\nConsulta guardada: '+saved['queried_utc']+'. Se muestra el mejor score disponible; es un conjunto distinto de la reserva local.'))
table(kaggle.loc[kaggle.balanced_accuracy.eq(kaggle.balanced_accuracy.max())])
# %% Exportación y conclusiones condicionadas al protocolo
results=pd.DataFrame(rows);effects=pd.DataFrame(contrasts)
results.to_csv(OUT/'todos_los_resultados.csv',index=False);effects.to_csv(OUT/'ideas_base_vs_variante.csv',index=False)
display(Markdown('## Comparaciones base → idea sin empeoramiento observado\n\nFiltro: accuracy cuando está disponible en ambos brazos; BA en los demás casos. Las diferencias se interpretan **dentro de cada fila**. No ordenar métricas de diferentes conjuntos como si fueran un único ranking. Los intervalos no corrigen la selección entre muchas ideas y algunos protocolos comparten datos históricos.'))
shown_effects=visible_effects(effects)
shown_effects.to_csv(OUT/'ideas_sin_empeoramientos.csv',index=False)
table(shown_effects,['familia','idea','base_accuracy','idea_accuracy','delta_accuracy_pp','base_ba','idea_ba','delta_ba_pp','ci_low_pp','ci_high_pp','lectura','protocolo'])
fixed=shown_effects[shown_effects.familia.eq('ModernBERT: Originales')].copy()
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
for i,r in enumerate(fixed.itertuples()):
 color='#b91c1c' if r.ci_high_pp<0 else '#15803d' if r.ci_low_pp>0 else '#64748b'
 ax.plot([r.ci_low_pp,r.ci_high_pp],[i,i],color=color,lw=2);ax.scatter(r.delta_accuracy_pp,i,color=color)
ax.axvline(0,color='black',ls='--');ax.set_yticks(range(len(fixed)),fixed.idea);ax.invert_yaxis();ax.set(xlabel='Cambio de accuracy (puntos porcentuales)',title='Ideas sin empeoramiento frente a ModernBERT — presupuesto fijo, 3 semillas')
fig.savefig(OUT/'ideas_accuracy.pdf');fig.savefig(OUT/'ideas_accuracy.png',dpi=180);plt.show()
display(Markdown('**Lectura actual:** la distorsión mejora el TF-IDF en su evaluación anidada. En ModernBERT con originales, memoria presenta la mayor mejora media entre las seis ideas, pero su intervalo incluye cero. Se muestran únicamente resultados sin empeoramiento frente a su propio control. El 63,2 % de Reliable v2 corresponde al leaderboard, no mide la aportación aislada de una idea. Las mezclas requieren su control y la batería de convergencia requiere los ajustes completos.'))
# %% Auditoría exhaustiva de artefactos: no confundir copias, rejillas y resultados finales
inventory=[];numeric=[];csvs=[]
pattern=re.compile(r'(accuracy|(?:^|_)ba(?:_|$)|delta|gain|score|interval|ci95)',re.I)
def walk(value,path='',inherited=False):
 if isinstance(value,dict):
  for k,v in value.items():
   if any(t in k for t in ['classification_report','confusion','per_class','_ids','sha256']):continue
   yield from walk(v,path+'/'+k,pattern.search(k) is not None)
 elif isinstance(value,list):
  for i,v in enumerate(value):yield from walk(v,path+'/'+str(i),inherited)
 elif isinstance(value,(int,float)) and not isinstance(value,bool) and inherited:yield path,value
for directory in ['outputs','notebooks/artifacts','reports']:
 for path in sorted((ROOT/directory).rglob('*.json')):
  rel=str(path.relative_to(ROOT))
  if 'comparison_all_' in rel or 'remote_downloads/' in rel:continue
  if path.stat().st_size>15_000_000:continue
  try:
   content=json.loads(path.read_text());metrics=list(walk(content))
  except (ValueError,UnicodeError):continue
  if not metrics:continue
  sha=digest(path);inventory.append(dict(fuente=rel,sha256=sha,bytes=path.stat().st_size,metricas=len(metrics),tabla_principal=rel in sources))
  numeric.extend(dict(fuente=rel,campo=k,valor=v) for k,v in metrics)
 for path in sorted((ROOT/directory).rglob('*.csv')):
  rel=str(path.relative_to(ROOT))
  if 'comparison_all_' in rel or path.stat().st_size>15_000_000:continue
  try:
   d=pd.read_csv(path)
   fields=[c for c in d if pattern.search(c)]
   if fields:csvs.append(dict(fuente=rel,filas=len(d),campos_metricos=' | '.join(fields),sha256=digest(path)))
  except (ValueError,UnicodeError,pd.errors.ParserError):continue
inventory=pd.DataFrame(inventory);inventory['copia_exacta']=inventory.duplicated('sha256',keep=False)
inventory.to_csv(OUT/'inventario_metricas_json.csv',index=False);pd.DataFrame(numeric).to_csv(OUT/'metricas_detalladas_json.csv',index=False);pd.DataFrame(csvs).to_csv(OUT/'inventario_tablas_csv.csv',index=False)
# Focal loss and domain bridge remain hypotheses, not completed experimental scores.
pending=[dict(trabajo='Convergencia: '+str(read('reports/convergence_execution_20261110.json')['total'])+' ajustes',estado='Consultar outputs/ideas_convergence_v1/queue_state.json y remote_state.json'),dict(trabajo='Reliable 0,632 + mezclas',estado='Borrador; no entrenado ni evaluado'),dict(trabajo='Full fine-tuning remoto anterior',estado=read('reports/full_finetune_ensemble_execution_20261109.json').get('remote_status','Consultar estado remoto')),dict(trabajo='Focal Categorical Cross Entropy',estado='Idea registrada; no implementada'),dict(trabajo='Transferencia secuencial / puente de dominio',estado='Idea registrada; no confundir con ponderación del SVC de dominio')]
if not (ROOT/'outputs/experiments/splice_originals_v001/repeated_originals/complete.json').exists():pending.append(dict(trabajo='Mezclas: control con 5.179 pasos',estado='Entrenamiento pendiente de terminar'))
pd.DataFrame(pending).to_csv(OUT/'pendientes.csv',index=False);display(pd.DataFrame(pending))
manifest=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),result_rows=len(results),paired_contrasts=len(effects),visible_contrasts=len(shown_effects),display_filter='accuracy delta >=0 when available; BA delta >=0 otherwise; controls retained; training queue unchanged',historical_modernbert_fits=len(seeds),convergence_completed=len(new),json_artifacts=len(inventory),csv_artifacts=len(csvs),kaggle_submissions=len(kaggle),sources={p:digest(ROOT/p) for p in sorted(sources)},limitations=['Inventory covers accessible workspace artifacts, not unavailable past runs.','Raw appendix includes selection grids, epochs, technical checks and duplicate copies; these are not independent trials.','Historical styledistance/TF-IDF scores occur both in primary contrasts and secondary tables; provenance preserves that overlap.','Missing accuracy is left unknown when only BA is retained.','New convergence output is partial until three seeds finish.','Kaggle submissions are a saved account query, not a fresh leaderboard scrape.'])
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
print('Informe guardado en',OUT)
print({k:v for k,v in manifest.items() if k not in ['sources','limitations']})
