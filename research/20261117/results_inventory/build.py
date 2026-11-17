"""Read-only consolidation of saved results; never trains or reevaluates models."""
import csv, json, math, hashlib, html, statistics, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/classification_results_20261117'
SOURCES={}
def read(p):
    p=ROOT/p
    SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    if p.suffix=='.csv':
        return list(csv.DictReader(p.open(encoding='utf-8-sig')))
    return json.loads(p.read_text())
def num(x):
    try:
        x=float(x)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None
def pct(x):
    n=num(x); return None if n is None else 100*n
def dump_csv(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def classify(family,name,aggregation=''):
    t=(family+' '+name+' '+aggregation).lower()
    if 'referencia pública' in t or 'diagnóstico externo' in t: return 'Referencia / diagnóstico externo'
    if any(x in t for x in ['ensemble','fusión','boost_selected','independent_selected','historical_qwen_pair','pool_rdrop','clean_boosting']): return 'Ensemble / combinación'
    if 'media de' in t or 'media emparejada' in t: return 'Media de modelos individuales'
    return 'Modelo / configuración individual'
rows=[]
def add(family,name,ba,source,*,dev=None,kind='Modelo / configuración individual',
        evaluation='Reserva histórica · 540 textos',note='',seed='',steps='',selected='',metrics=None,pointer=''):
    metrics=metrics or {}
    rows.append(dict(familia=family,variante=name,tipo=kind,evaluacion=evaluation,
        BA_pct=pct(ba),desarrollo_BA_pct=pct(dev),
        macro_F1_pct=pct(metrics.get('macro_f1')),log_loss=num(metrics.get('log_loss',metrics.get('cross_entropy'))),
        semilla=seed,pasos=steps,paso_elegido=selected,nota=note,fuente=source,campo=pointer))
# Previous curated inventory contains early baselines and otherwise undocumented historical variants.
legacy='reports/comparison_all_20261110/todos_los_resultados.csv'
for r in read(legacy):
    if r['familia'].startswith('Convergencia:') or r['familia']=='Kaggle público':continue
    evaluation=r['protocolo']
    kind=classify(r['familia'],r['prueba'],r['agregacion'])
    if r['familia']=='ModernBERT-large' and r['prueba']=='blend':kind='Ensemble / combinación'
    if r['familia']=='Fusión Qwen + TF-IDF' and r['prueba']=='qwen_ba':kind='Modelo / configuración individual'
    add(r['familia'],r['prueba'],r['balanced_accuracy'],r['fuente'],kind=kind,evaluation=evaluation,
        note='; '.join(v for v in [r['agregacion'],r['nota']] if v),pointer='Inventario histórico: '+legacy)
# Current convergence results: every completed individual, with full current seed sets.
convergence=[]
for p in sorted((ROOT/'outputs/ideas_convergence_v1').glob('*/*/complete.json')):
    d=read(str(p.relative_to(ROOT)))
    if 'balanced_accuracy' not in d:continue
    convergence.append((p,d))
    add('Convergencia: '+d.get('condition',p.parent.parent.name),
        d.get('arm',p.parent.name)+' · semilla '+str(d.get('seed','')),d['balanced_accuracy'],str(p.relative_to(ROOT)),
        dev=d.get('best_development_ba'),seed=d.get('seed',''),steps=d.get('optimizer_steps',''),
        selected=d.get('selected_step',''),note=d.get('stop_reason',''))
groups={}
for p,d in convergence:
    groups.setdefault((d.get('condition',p.parent.parent.name),d.get('arm',p.parent.name)),[]).append((p,d))
for (condition,arm),members in sorted(groups.items()):
    add('Convergencia: '+condition,arm+' · media de semillas',
        statistics.mean(d['balanced_accuracy'] for _,d in members),
        '; '.join(str(p.relative_to(ROOT)) for p,_ in members),
        kind='Media de modelos individuales',
        note='Media de '+str(len(members))+' modelos; semillas '+','.join(str(d.get('seed')) for _,d in members)+'. No es ensemble.')
# PCA families selected only on development, and separately their historical fixed blends.
for family,path in [('PCA ModernBERT','outputs/pca_geometry_v1/results.json'),('PCA Qwen','outputs/pca_qwen_lora_v1/results.json')]:
    d=read(path)
    for name,r in d['families'].items():
        h=r['holdout']; dev=r.get('development',r.get('dev',{}))
        add(family,name,h['balanced_accuracy'],path,dev=dev.get('balanced_accuracy'),
            note=r.get('stop_reason','')+'; candidato elegido: '+r.get('selected_trial',name),metrics=h,pointer='families/'+name+'/holdout')
        e=r.get('ensemble',{})
        if e:
            # The holdout has 30 rows per class; accuracy and BA coincide here.
            add(family+' · mezcla Qwen 80/20',name,e.get('balanced_accuracy',e.get('accuracy')),path,
                kind='Ensemble / combinación',metrics=e,note='Qwen histórico 80%; candidato 20%; pesos fijos. No es Reliable.',
                pointer='families/'+name+'/ensemble')
path='outputs/qwen_followup_v1/cpu/results.json'
for name,r in read(path)['trials'].items():
    add('Qwen: capas / RepE',name,r['holdout']['balanced_accuracy'],path,dev=r['dev']['balanced_accuracy'],
        note=r.get('stop_reason',''),metrics=r['holdout'],pointer='trials/'+name)
path='outputs/ideas_qwen_complement_v1/summary.csv'
for r in read(path):
    add('ModernBERT: seis ideas',r['idea'],r['BA'],path,note='Control CNN+atención+POS/sintaxis')
    add('ModernBERT: seis ideas · mezcla Qwen',r['idea'],r['ensemble'],path,kind='Ensemble / combinación',note='Qwen 80%; candidato 20%; pesos fijos.')
# New Qwen individual heads.
for arm in ['attention_pool','cnn_attention','rdrop']:
    path=f'outputs/qwen_followup_gpu_v1/{arm}/results.json';r=read(path)
    e=r.get('encoder',{})
    add('Qwen: LoRA nuevo',arm,r['holdout']['balanced_accuracy'],path,dev=e.get('best_development_ba'),
        metrics=r['holdout'],steps=e.get('optimizer_steps',600),selected=r.get('selected_step',e.get('selected_step','')),
        note=e.get('stop_reason','max_budget_not_converged'))
# Boosting, independent averages and respective controls.
for family,path in [('Boosting cabezas ModernBERT','outputs/neural_boosting_v1/results.json'),('Boosting LLM','outputs/llm_boosting_v1/results.json')]:
    r=read(path)
    for name,m in r['holdout'].items():
        if not isinstance(m,dict) or 'balanced_accuracy' not in m:continue
        kind='Modelo / configuración individual' if name in ['base','base_qwen14'] else 'Ensemble / combinación'
        add(family,name,m['balanced_accuracy'],path,kind=kind,metrics=m,pointer='holdout/'+name)
path='outputs/qwen_ensemble_complement_v1/results.json';r=read(path)
for name,m in r['metrics'].items():
    add('Qwen: complementariedad',name,m['balanced_accuracy'],path,kind=classify('',name),metrics=m,
        note='Pesos prefijados; reserva reutilizada; no selección de mezcla por reserva.',pointer='metrics/'+name)
path='outputs/qwen_thresholds_v1/results.json'
for r in read(path)['summary']:
    add('Qwen: umbrales por autor',r['model'],r['after_ba'],path,kind=classify('',r['model']),
        note='Umbrales elegidos por folds de desarrollo; BA antes: '+str(round(100*r['before_ba'],2))+'%.',
        metrics=r,pointer='summary/'+r['model'])
# Completed deep syntax and adjustment-scope models.
for base,family in [('outputs/syntax_deep_v2','ModernBERT: sintaxis profunda'),
                    ('outputs/syntax_cnn_v1','ModernBERT: CNN + sintaxis'),
                    ('outputs/syntax_cnn_finetune_v1','ModernBERT: alcance de ajuste'),
                    ('outputs/screening_focal_gram_v1','ModernBERT: focal / Gram')]:
    for p in sorted((ROOT/base).glob('*/*/complete.json')):
        r=read(str(p.relative_to(ROOT)))
        if 'balanced_accuracy' not in r:continue
        add(family,r.get('arm',p.parent.name),r['balanced_accuracy'],str(p.relative_to(ROOT)),
            dev=r.get('best_development_ba'),seed=r.get('seed',44),steps=r.get('optimizer_steps',''),
            selected=r.get('selected_step',''),note=r.get('stop_reason','Piloto; selección fijada antes de reserva'))
for family,path in [('Qwen congelado + PCA: clasificadores','outputs/remaining_classical_v1/results.json'),
                    ('Referencia local: sorpresa','outputs/screening_local_reference_v1/results.json')]:
    for r in read(path)['summary']:
        kind='Combinación de clasificadores' if r['model']=='specialists' else 'Modelo / configuración individual'
        add(family,r['model'],r['balanced_accuracy'],path,metrics=r,kind=kind,pointer='summary/'+r['model'],
            note='No genera continuaciones' if 'Referencia' in family else 'Representación Qwen congelada; PCA ajustado solo con fit.')
for arm in ['many8_mean','many8_pool']:
    path=f'outputs/screening_qwen_combo_v1/{arm}/results.json';r=read(path);e=r['encoder']
    add('Qwen: piloto multicapa 300 pasos',arm,r['holdout']['balanced_accuracy'],path,
        dev=e['best_development_ba'],steps=e['optimizer_steps'],selected=e['selected_step'],seed=44,metrics=r['holdout'],note=e['stop_reason'])
path='outputs/augmentation_effect_v1/results.json'
for name,r in read(path)['arms'].items():
    e=r['encoder']
    add('Qwen: augmentation controlado 7.322',name,r['holdout']['balanced_accuracy'],path,
        dev=e['best_development_ba'],steps=e['optimizer_steps'],selected=e['selected_step'],seed=44,metrics=r['holdout'],
        note='Control many8_mean 39,44%; 8 originales + 8 sintéticos/paso; '+e['stop_reason'],pointer='arms/'+name)
# Recorded Kaggle scores are a separate evaluation type and default hidden in HTML.
path='reports/comparison_all_20261109/kaggle_submissions.json'
for r in read(path)['submissions']:
    add('Kaggle: historial registrado',str(r['ref']),r.get('publicScore'),path,
        kind='Entrega Kaggle',evaluation='Kaggle público',note=r['description']+'; '+r.get('errorDescription',''),pointer='submissions/'+str(r['ref']))
path='reports/public_notebook_submission_20261115.json';r=read(path);s=r.get('submission_status',{})
add('Kaggle: reproducción pública',str(s.get('ref',r.get('submission_ref'))),s.get('publicScore'),path,
    kind='Entrega Kaggle',evaluation='Kaggle público',note='Reproducción de pengyipeng1; score de nuestra entrega registrado. Sin validación local independiente de la receta.',pointer='submission_status/publicScore')
# Detailed per-run and development-only metrics, including trials not selected for holdout.
details=[]
excluded=('shared','notebook_backups','preparation_failed_memory_guard','preparation_nondeterministic_backward','preparation_resume_diagnostic')
for p in sorted((ROOT/'outputs').rglob('complete.json')):
    if any(x in p.parts for x in excluded) or any('smoke' in x or 'preflight' in x for x in p.parts):continue
    path=str(p.relative_to(ROOT));d=read(path)
    if not isinstance(d,dict):continue
    def walk(obj,keys=()):
        if isinstance(obj,dict):
            # Extract whole metric blocks, never confuse epoch/training accuracy with final holdout.
            ba=obj.get('balanced_accuracy',obj.get('BA'))
            if num(ba) is not None:
                details.append(dict(fuente=path,campo='/'.join(keys) or '/',BA_pct=pct(ba),
                    contexto='Ver campo y fuente: desarrollo o reserva según artefacto',
                    precision_pct=pct(obj.get('accuracy')),macro_F1_pct=pct(obj.get('macro_f1')),
                    log_loss=num(obj.get('log_loss',obj.get('cross_entropy'))),
                    semilla=d.get('seed',''),paso_elegido=d.get('selected_step',''),estado=d.get('stop_reason',d.get('status',''))))
            for k,v in obj.items():
                if isinstance(v,dict):walk(v,keys+(k,))
        # Exclude histories/lists: these are optimization points, not independent fitted candidates.
    walk(d)
    if num(d.get('best_development_ba')) is not None:
        details.append(dict(fuente=path,campo='best_development_ba',BA_pct=pct(d['best_development_ba']),
            contexto='Desarrollo: selección de checkpoint; no reserva',semilla=d.get('seed',''),paso_elegido=d.get('selected_step',''),estado=d.get('stop_reason','')))
path='outputs/remaining_classical_v1/selection.json'
for r in read(path)['candidates']:
    details.append(dict(fuente=path,campo='candidates/'+r['name']+'/development',BA_pct=pct(r['development']['balanced_accuracy']),
        contexto='Desarrollo: configuración candidata; no reserva',estado='complete'))
# Existing comparisons are preserved, including negatives; append subsequent comparisons separately.
comparisons=read('reports/classification_overview_20261115/aportaciones_completas.csv')
def comparison(family,name,control,a,b,ci,path,note=''):
    comparisons.append(dict(campana=family,idea=name,control=control,base_pct=pct(a),resultado_pct=pct(b),
        diferencia_pp=100*(b-a),ic95_bajo_pp=ci[0] if ci else '',ic95_alto_pp=ci[1] if ci else '',
        contexto='Reserva histórica 540; exploratoria',nota=note,fuente=path))
path='outputs/syntax_deep_v2/results.json';r=read(path)
for section in ['matched_comparisons','historical_comparisons']:
    for c in r[section]:
        comparison('Sintaxis profunda',c['comparison'],c['control_result'],c['control_balanced_accuracy'],c['variant_balanced_accuracy'],c['paired_prompt_95_interval_pp'],path,c['scope'])
path='outputs/screening_v1/scope_comparison.json';c=read(path)
comparison('Alcance CNN+sintaxis','last4','full',c['control_balanced_accuracy'],c['variant_balanced_accuracy'],c['paired_prompt_95_interval_pp'],path)
path='outputs/screening_focal_gram_v1/results.json';r=read(path);vals={x['arm']:x['balanced_accuracy'] for x in r['summary']}
for c in r['comparisons']:
    comparison('Focal / Gram',c['arm'],c['control'],vals[c['control']],vals[c['arm']],c['ci95_pp'],path)
for path,family in [('outputs/remaining_classical_v1/results.json','Clasificadores clásicos'),('outputs/screening_local_reference_v1/results.json','Sorpresa local')]:
    for c in read(path)['summary']:
        ci=c.get('ci95_pp',[c.get('ci_low_pp'),c.get('ci_high_pp')])
        comparison(family,c['model'],'Qwen congelado PCA + logística',c['balanced_accuracy']-c['delta_ba_pp']/100,c['balanced_accuracy'],ci,path)
path='outputs/screening_qwen_combo_v1/results.json';r=read(path)['arms']['many8_pool'];c=r['matched_many8_mean_comparison']
comparison('Qwen multicapa','many8_pool','many8_mean',r['holdout']['balanced_accuracy']-c['delta_ba_pp']/100,r['holdout']['balanced_accuracy'],c['paired_prompt_ci95_pp'],path)
path='outputs/augmentation_effect_v1/results.json';r=read(path)
for name,a in r['arms'].items():
    comparison('Augmentation controlado',name,'many8_mean originales',r['control']['balanced_accuracy'],a['holdout']['balanced_accuracy'],a['comparison']['paired_prompt_ci95_pp'],path)

# Explicit controls within each campaign, never a global best-score baseline.
def setbase(row,control,value):
    value=num(value)
    if value is None or row['BA_pct'] is None:return
    row['modelo_base']=control;row['base_BA_pct']=value;row['aumento_pp']=row['BA_pct']-value
for row in rows:
    row.update(modelo_base='',base_BA_pct=None,aumento_pp=None)
byfamily={}
for row in rows:byfamily.setdefault(row['familia'],[]).append(row)
def family_base(row,name):
    found=[r for r in byfamily[row['familia']] if r['variante']==name]
    if len(found)==1:setbase(row,name,found[0]['BA_pct'])
# Early campaigns and their explicitly matched historical controls.
for row in rows:
    f,n=row['familia'],row['variante']
    if f.startswith('ModernBERT: ') and f in ['ModernBERT: Originales','ModernBERT: Augmentation 2.837 (25%)','ModernBERT: Augmentation 5.512 (50%)','ModernBERT: Más datos + Kimi ×2']:
        family_base(row,'Modelo base — ensemble de semillas' if 'ensemble de semillas' in n else 'Modelo base')
    elif f in ['TF-IDF inicial','TF-IDF + generaciones','TF-IDF tuning']:
        setbase(row,'TF-IDF inicial · mismo OOF histórico',30.705940840169027)
    elif f=='ModernBERT-large':
        family_base(row,'modernbert' if n=='blend' else 'tfidf')
    elif f.startswith('Ideas históricas:'):
        names={'cnn':'Promedio de tokens','style':'TF-IDF','triplet':'CE','conv':'CNN alineada','memory':'RoBERTa + lineal','subspace':'RoBERTa + lineal'}
        family_base(row,names[f.split(': ')[1]])
    elif f in ['Qwen QLoRA v004','Qwen QLoRA v005 low']:family_base(row,'baseline')
    elif f in ['distortion','stability']:family_base(row,'Control')
    elif f=='Diagnóstico externo 9 clases':family_base(row,n.split(' ')[0]+' control')
    elif f=='Variantes secundarias históricas':
        family_base(row,'tfidf' if n in ['tfidf','style_only','tfidf_style'] else 'roberta_linear')
    elif f=='Qwen congelado + ramas':
        family_base(row,'control ensemble' if 'ensemble' in n else 'control')
    elif f=='Fusión Qwen + TF-IDF':family_base(row,'qwen_ba')
    elif f in ['Ensemble ModernBERT sin augmentation','Ensemble ModernBERT con augmentation']:family_base(row,'uniform')
    elif f=='SVC de dominio':family_base(row,'baseline')
    elif f=='Mezclas: presupuesto emparejado':family_base(row,'repeated_originals')
    elif f=='Perturbaciones de palabras':
        family_base(row,n if n.endswith(' — base') else n+' — base')
    elif f=='Ensemble: datos y Kimi':
        family_base(row,'previous_augmentation uniforme' if 'uniforme' in n else 'previous_augmentation')
    elif f.startswith('Convergencia:'):
        condition=f.split(': ',1)[1]
        if row['tipo']=='Media de modelos individuales':
            arm=n.split(' · ')[0];members=groups[(condition,arm)]
            seeds={d.get('seed') for _,d in members}
            controls=[d['balanced_accuracy'] for _,d in groups.get((condition,'control'),[]) if d.get('seed') in seeds]
            if len(controls)==len(seeds):
                setbase(row,'control · media de las mismas semillas '+','.join(map(str,sorted(seeds))),100*statistics.mean(controls))
        else:
            seedno=str(row['semilla']);family_base(row,'control · semilla '+seedno)
    elif f in ['PCA ModernBERT','PCA Qwen']:
        path='outputs/pca_geometry_v1/results.json' if f=='PCA ModernBERT' else 'outputs/pca_qwen_lora_v1/results.json'
        d=read(path)['families'][n]
        setbase(row,d['control'],row['BA_pct']-d['comparison']['delta_ba_pp'])
    elif f.endswith('· mezcla Qwen 80/20'):
        setbase(row,'Qwen histórico solo · pareja v005',50.)
    elif f=='Qwen: capas / RepE':
        d=read('outputs/qwen_followup_v1/cpu/results.json')['trials'][n]
        setbase(row,d['control'],row['BA_pct']-d['comparison']['delta_ba_pp'])
    elif f=='ModernBERT: seis ideas':
        src=read('outputs/ideas_qwen_complement_v1/summary.csv')
        d=next(r for r in src if r['idea']==n)
        setbase(row,'CNN+atención+POS/sintaxis',row['BA_pct']-float(d['delta_individual_pp']))
    elif f=='ModernBERT: seis ideas · mezcla Qwen':
        setbase(row,'Qwen histórico solo · pareja v005',50.)
    elif f=='Qwen: LoRA nuevo':
        setbase(row,'Qwen LoRA limpio · media final',190/540*100)
    elif f in ['Boosting cabezas ModernBERT','Boosting LLM']:
        family_base(row,'base' if f=='Boosting cabezas ModernBERT' else 'base_qwen14')
    elif f=='Qwen: complementariedad':
        if n.startswith('historical_qwen_pair'):family_base(row,'historical_qwen_pair')
        elif n.startswith('clean_boosting'):family_base(row,'clean_boosting')
        elif n=='pool_rdrop_50_50':family_base(row,'attention_pool')
        else:family_base(row,'clean_base')
    elif f=='Qwen: umbrales por autor':
        d=next(x for x in read('outputs/qwen_thresholds_v1/results.json')['summary'] if x['model']==n)
        setbase(row,n+' sin umbrales',100*d['before_ba'])
    elif f=='ModernBERT: sintaxis profunda':family_base(row,'text_control')
    elif f=='ModernBERT: CNN + sintaxis':
        d=read('outputs/syntax_deep_v2/deep_head/syntax_seed44/complete.json')
        setbase(row,'Sintaxis profunda sin CNN',100*d['balanced_accuracy'])
    elif f=='ModernBERT: alcance de ajuste':
        d=read('outputs/syntax_cnn_v1/hybrid_head/syntax_seed44/complete.json')
        setbase(row,'CNN+sintaxis · ajuste completo',100*d['balanced_accuracy'])
    elif f=='ModernBERT: focal / Gram':
        family_base(row,'ce' if n in ['ce','focal2'] else 'ce_smooth')
    elif f=='Qwen congelado + PCA: clasificadores':family_base(row,'logistic')
    elif f=='Referencia local: sorpresa':family_base(row,'qwen_pca')
    elif f=='Qwen: piloto multicapa 300 pasos':family_base(row,'many8_mean')
    elif f=='Qwen: augmentation controlado 7.322':
        setbase(row,'Qwen many8_mean · originales · 300 pasos',100*read('outputs/augmentation_effect_v1/results.json')['control']['balanced_accuracy'])
rows.sort(key=lambda r:(r['BA_pct'] is None,-(r['BA_pct'] if r['BA_pct'] is not None else 0),r['familia'],r['variante']))
for row in rows:
    if row['aumento_pp'] is not None:assert abs(row['BA_pct']-row['base_BA_pct']-row['aumento_pp'])<1e-9

# All nonempty metrics must retain valid scales; a row is a reported result, not an independent experiment.
for r in rows:
    for k in ['BA_pct','desarrollo_BA_pct','macro_F1_pct']:
        assert r[k] is None or 0<=r[k]<=100,(r,k)
assert any(r['familia']=='Qwen: augmentation controlado 7.322' and r['variante']=='natural' for r in rows)
assert any(r['familia']=='ModernBERT-large' and r['variante']=='modernbert' and abs(r['BA_pct']-35.09259259)<1e-5 for r in rows)
assert len(read('outputs/pca_qwen_lora_v1/results.json')['families'])==41
assert len(read('outputs/pca_geometry_v1/results.json')['families'])==24
rows=[{k:r[k] for k in ['familia','variante','tipo','evaluacion','BA_pct','modelo_base','base_BA_pct','aumento_pp','desarrollo_BA_pct','macro_F1_pct','log_loss','semilla','pasos','paso_elegido','nota','fuente','campo']} for r in rows]
dump_csv('resultados_completos.csv',rows)
dump_csv('comparaciones_completas.csv',comparisons)
dump_csv('detalle_ajustes_y_desarrollo.csv',details)
catalog=read('reports/classification_overview_20261115/catalogo_ideas.csv')
updates={
'6':('Probada parcialmente','Referencia local Qwen3-8B: sorpresa + PCA 36,85% frente a PCA 36,30%; no DNA-GPT completo.'),
'7':('Probada','Especialistas binarios: 35,19% frente al control logístico 36,30%.'),
'27':('Probada','Piloto focal gamma2 completado; ver tabla actual de focal / Gram.'),
'28':('Probada en piloto','Gram32 y control de capacidad32 completados; no ampliación automática.'),
'30':('Probada','Sintaxis profunda: 28,70%; POS28,52%; texto28,15%; sintaxis desordenada30,74%.'),
'33':('Reproducida en Kaggle','Nuestra entrega58395433 registra0,687; no validación local independiente de esa receta.'),
'34':('Probada','11 configuraciones clásicas y especialistas; familias elegidas por desarrollo.'),
'E14':('Probada parcialmente','CNN+sintaxis full30,00%; last4 33,70%; otros brazos aplazados.'),
}
for r in catalog:
    if r['id'] in updates:r['estado'],r['aportacion']=updates[r['id']]
catalog.extend([
dict(id='N1',idea='Qwen multicapa: pooling',estado='Probada',aportacion='Media39,44%; pooling36,30%; ambos300 pasos.',fuente='outputs/screening_qwen_combo_v1/results.json'),
dict(id='N2',idea='Qwen augmentation controlado',estado='Probada',aportacion='Control39,44%; natural35,37%; equilibrado35,74%.',fuente='outputs/augmentation_effect_v1/results.json'),
dict(id='N3',idea='Ettin Encoder 1B / DeBERTa-v3-large',estado='Preparación inicial; sin ejecutar',aportacion='Solo exploración y carpeta de trabajo; ningún modelo descargado ni ajuste lanzado.',fuente='research/20261117/encoder_alternatives'),
])
dump_csv('catalogo_y_pendientes.csv',catalog)
def table(data,fields):
    out=['<table><thead><tr>']+['<th>'+html.escape(k)+'</th>' for k in fields]+['</tr></thead><tbody>']
    for r in data:
        out.append('<tr>')
        for k in fields:
            v=r.get(k,'')
            if isinstance(v,float):v=(f'{v:+.2f}' if k=='aumento_pp' else f'{v:.2f}') if math.isfinite(v) else ''
            if v is None:v=''
            if k=='fuente' and str(v) and '; ' not in str(v):
                out.append('<td><a href="../../'+html.escape(str(v),quote=True)+'">'+html.escape(str(v))+'</a></td>')
            else:out.append('<td>'+html.escape(str(v))+'</td>')
        out.append('</tr>')
    out.append('</tbody></table>');return ''.join(out)
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
counts={}
for r in rows:counts[r['tipo']]=counts.get(r['tipo'],0)+1
intro=f"""<!doctype html><html lang="es"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Todos los resultados · Name That LLM</title>
<style>
body{{font:15px/1.5 system-ui;margin:24px;color:#14243a;background:#f5f7fa}}h1{{margin-bottom:4px}}
p{{max-width:1150px}}.bar{{display:flex;gap:12px;flex-wrap:wrap;position:sticky;top:0;background:#f5f7fa;padding:12px 0;z-index:2}}
input,select{{font:inherit;padding:8px;border:1px solid #b7c7da;border-radius:6px}}input{{min-width:280px}}
table{{border-collapse:collapse;background:white;width:100%;font-size:13px}}th,td{{padding:8px;border:1px solid #d8e0e9;text-align:left;vertical-align:top}}
th{{background:#e6eef8;cursor:pointer}}tbody tr:nth-child(even){{background:#f6f9fc}}a{{color:#125b9f}}
.scroll{{overflow:auto;max-height:75vh}}details{{margin:24px 0}}summary{{font-weight:650;cursor:pointer}}.note{{padding:12px;background:#fff3cf;border-radius:8px}}
</style><h1>Todos los resultados de clasificación</h1>
<p>Actualizado: {stamp}. <b>{len(rows)} filas de resultados</b>, {len(comparisons)} comparaciones y {len(details)} registros de métricas por ajuste/desarrollo.
Las filas incluyen controles reutilizados y agregaciones: <b>no son ensayos independientes</b>.</p>
<p class="note">Orden inicial: BA de mayor a menor. Aumento = BA del resultado − BA de su modelo base, en puntos porcentuales; positivo mejora, negativo empeora. Cada fila identifica su control comparable; vacío significa que no se ha asignado uno. BA = balanced accuracy. La media de semillas no es un ensemble. Desarrollo selecciona modelos; reserva los evalúa.
La reserva histórica ya se ha consultado muchas veces. OOF, dos folds, reserva, diagnóstico externo y Kaggle son evaluaciones distintas.
La tabla conserva resultados negativos. Los pilotos con tope de pasos no acreditan convergencia.</p>
<p>Descargas: <a href="resultados_completos.csv">Resultados CSV</a> · <a href="comparaciones_completas.csv">Comparaciones e intervalos CSV</a> ·
<a href="detalle_ajustes_y_desarrollo.csv">Detalle por ajuste/desarrollo CSV</a> · <a href="catalogo_y_pendientes.csv">Ideas y pendientes CSV</a>.</p>
<div class="bar"><input id="search" placeholder="Buscar modelo, campaña, variante…"><select id="kind"><option value="">Todos los tipos</option>"""
intro+=''.join('<option>'+html.escape(k)+'</option>' for k in sorted(counts))
intro+='</select><select id="eval"><option value="local">Validación y diagnósticos (sin Kaggle)</option><option value="all">Todas las evaluaciones</option><option value="kaggle">Solo Kaggle</option></select><span id="count"></span></div>'
main=table(rows,['familia','variante','tipo','evaluacion','BA_pct','modelo_base','base_BA_pct','aumento_pp','desarrollo_BA_pct','macro_F1_pct','log_loss','semilla','pasos','paso_elegido','nota','fuente'])
doc=intro+'<div class="scroll" id="main">'+main+'</div>'
doc+='<details><summary>Comparaciones completas: controles, diferencias e intervalos</summary><div class="scroll">'+table(comparisons,['campana','idea','control','base_pct','resultado_pct','diferencia_pp','ic95_bajo_pp','ic95_alto_pp','contexto','nota','fuente'])+'</div></details>'
doc+='<details><summary>Detalle por ajuste, semilla y configuración de desarrollo</summary><p>El campo del artefacto distingue desarrollo y reserva. Una configuración no seleccionada puede tener solo desarrollo.</p><div class="scroll">'+table(details,['fuente','campo','BA_pct','contexto','semilla','paso_elegido','estado'])+'</div></details>'
doc+='<details><summary>Catálogo: probado, parcial o pendiente</summary><div class="scroll">'+table(catalog,['id','idea','estado','aportacion','fuente'])+'</div></details>'
doc+=r"""<script>
const q=document.getElementById('search'),k=document.getElementById('kind'),e=document.getElementById('eval'),trs=[...document.querySelectorAll('#main tbody tr')];
function filter(){let n=0;for(const r of trs){const c=r.cells,isK=c[3].textContent==='Kaggle público';const ok=r.textContent.toLowerCase().includes(q.value.toLowerCase())&&(!k.value||c[2].textContent===k.value)&&(e.value==='all'||(e.value==='kaggle'?isK:!isK));r.hidden=!ok;if(ok)n++;}document.getElementById('count').textContent=n+' filas visibles';}
[q,k,e].forEach(x=>x.addEventListener('input',filter));filter();
document.querySelectorAll('#main th').forEach((th,i)=>{let asc=true;th.onclick=()=>{trs.sort((a,b)=>{const x=a.cells[i].textContent,y=b.cells[i].textContent;let cmp;if(x!==''&&y!==''&&!isNaN(Number(x))&&!isNaN(Number(y)))cmp=Number(x)-Number(y);else cmp=x.localeCompare(y,'es',{numeric:true});return asc?cmp:-cmp;});const body=document.querySelector('#main tbody');trs.forEach(r=>body.appendChild(r));asc=!asc;};});
</script></html>"""
(OUT/'tabla_completa.html').write_text(doc)
manifest=dict(updated_utc=stamp,rows=len(rows),comparisons=len(comparisons),detailed_metric_records=len(details),catalog_entries=len(catalog),
              type_counts=counts,sources_sha256=SOURCES,training_or_inference_performed=False,
              limitation='Consolidación de artefactos guardados; no recálculo de predicciones. Controles y agregaciones pueden repetir modelos.',
              files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k not in ['sources_sha256','files']},ensure_ascii=False,indent=2))

