from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parents[3]
intro='''# Auditoría de épocas, parada y ahorro de cómputo

Este notebook **no entrena**. Consulta los historiales de los 84 ajustes de presupuesto fijo, la regla de parada nueva y las iteraciones de los SVC ya ajustados. Su objetivo es separar falta de presupuesto, estancamiento en desarrollo y fallos técnicos.

Un máximo en la última época sugiere que el presupuesto puede ser insuficiente, pero no garantiza mejora futura. Un máximo anterior tampoco demuestra convergencia con solo cinco observaciones. La meseta de desarrollo es un criterio operativo; no es un certificado de máximo global de accuracy ni de mínimo matemático de la pérdida.

Los 90 ajustes nuevos cubren las seis ideas neuronales con ModernBERT y su control, cuatro escenarios de datos, tres semillas, más mezclas/control con tres semillas. Distorsión y estabilidad TF-IDF tienen otra familia de modelos y se revisan aparte; no se presentan como parte de esa comparación neuronal homogénea.
'''
setup='''from pathlib import Path
import json,collections,datetime
import numpy as np
import pandas as pd
from IPython.display import display,Markdown
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
OUT=ROOT/'reports/convergence_audit_20261110';OUT.mkdir(exist_ok=True)
roots={'Originales':'outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1','Augmentation 2.837':'outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1','Augmentation 5.512':'outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/more_data','Más datos + Kimi ×2':'outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/more_data_kimi2'}
records=[]
for condition,root in roots.items():
    for p in sorted((ROOT/root).glob('*/history.json')):
        h=json.loads(p.read_text());best=max(h,key=lambda r:(r['dev_ba'],-r['dev_ce'],-r['epoch']))
        records.append(dict(condition=condition,fit=p.parent.name,epochs=len(h),selected_epoch=best['epoch'],
            selected_last=best['epoch']==h[-1]['epoch'],new_best_ba_last=h[-1]['dev_ba']>max(r['dev_ba'] for r in h[:-1])+1e-12,
            source=str(p.relative_to(ROOT))))
records=pd.DataFrame(records);assert len(records)==84
summary=records.groupby('condition',sort=False).agg(ajustes=('fit','size'),mejor_checkpoint_en_ultima=('selected_last','sum'),mejora_BA_estricta_en_ultima=('new_best_ba_last','sum'))
records.to_csv(OUT/'epochs_per_fit.csv',index=False);summary.to_csv(OUT/'epochs_summary.csv');display(summary)
print('Mejor checkpoint en la última época:',int(records.selected_last.sum()),'de',len(records))
print('Mejora estricta de BA en la última época:',int(records.new_best_ba_last.sum()),'de',len(records))
'''
source=(ROOT/'research/20261108/methods.py').read_text()
solver='''# Cargar únicamente los artefactos propios de estos experimentos, ya conocidos.
solver_rows=[]
for method in ['distortion','stability']:
    for p in sorted((ROOT/'outputs/research_20261108'/method).glob('seed*_fold*.joblib')):
        bundle=joblib.load(p)
        for arm in ['control','variant']:
            model=bundle[arm]['classifier'];iterations=int(np.max(np.asarray(model.n_iter_)))
            solver_rows.append(dict(method=method,file=p.name,arm=arm,iterations=iterations,max_iter=model.max_iter,
                tolerance=model.tol,stopped_before_iteration_cap=iterations<model.max_iter))
        del bundle
solver_table=pd.DataFrame(solver_rows);assert len(solver_table)==40
solver_table.to_csv(OUT/'svc_iteration_audit.csv',index=False)
display(solver_table.groupby(['method','arm']).agg(ajustes=('file','size'),max_iteraciones_usadas=('iterations','max'),tope=('max_iter','max'),todos_antes_del_tope=('stopped_before_iteration_cap','all')))
print('Parar antes de max_iter es evidencia del criterio interno del solver; no prueba un máximo de generalización.')
'''
status='''import datetime as audit_dt
for rel in ['outputs/experiments/splice_originals_v001/state.json','outputs/ideas_convergence_v1/queue_state.json','outputs/ideas_convergence_v1/state.json','outputs/ideas_convergence_v1/remote_state.json']:
    p=ROOT/rel
    if p.exists():
        display(Markdown('### '+rel));print(p.read_text())
completed=[]
for p in (ROOT/'outputs/ideas_convergence_v1').glob('*/*/complete.json'):
    r=json.loads(p.read_text());completed.append({k:r[k] for k in ['condition','arm','seed','stop_reason','optimizer_steps','selected_step']})
display(pd.DataFrame(completed)) if completed else print('Sin ajustes nuevos completados; ninguno ha acreditado todavía la meseta configurada.')
report=dict(created_utc=audit_dt.datetime.now(audit_dt.timezone.utc).isoformat(),fixed_budget_fits=len(records),best_checkpoint_last_epoch=int(records.selected_last.sum()),strict_ba_gain_last_epoch=int(records.new_best_ba_last.sum()),svc_fits=len(solver_table),svc_before_iteration_cap=int(solver_table.stopped_before_iteration_cap.sum()),convergence_completed=completed,
 stop_policy='Every 60 steps; min 600, or 5179 in splice; patience 8 and min_delta .002; three LR halvings and one further plateau cause stop; checkpoint max development BA, tie CE.',
 no_retraining='Completed convergence jobs are skipped; no SVC refit requested by this audit.',
 technical_failure='Kaggle kernelspec error occurred before training; unrelated to epoch count.')
(OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\\n')
'''
cells=[nb.v4.new_markdown_cell(intro),nb.v4.new_markdown_cell('## ¿Faltó entrenamiento en el presupuesto fijo?'),nb.v4.new_code_cell(setup),nb.v4.new_markdown_cell('## Distorsión y estabilidad: revisar el solver sin volver a entrenar\n\nLas definiciones siguientes permiten cargar nuestros objetos guardados. Ninguna función de entrenamiento se invoca.'),nb.v4.new_code_cell(source),nb.v4.new_code_cell(solver),nb.v4.new_markdown_cell('## Estado y regla automática de parada\n\nLa rutina sale del bucle al cumplir la meseta. La cola omite ajustes completos. Alcanzar el tope sin meseta se registra como `max_budget_not_converged`, nunca como convergencia. El control de mezclas anterior conserva su presupuesto emparejado de 5.179 pasos; una curva que empeora no se reetiqueta retrospectivamente como una prueba de parada temprana.'),nb.v4.new_code_cell(status)]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'ml','display_name':'ML','language':'python'}})
nb.write(book,ROOT/'notebooks/auditoria_epocas_y_parada.ipynb')
