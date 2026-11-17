"""Refresh the honest coverage register: queued is not tested; partial is not complete."""
import datetime as dt
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/remaining_ideas_20261115'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    if (OUT/'superseded_by_screening.json').exists():
        print(json.dumps(dict(status='superseded_by_screening',active_plan='outputs/screening_v1/plan.json',active_state=read(ROOT/'outputs/screening_v1/state.json')),ensure_ascii=False))
        return
    catalog=pd.read_csv(ROOT/'reports/classification_overview_20261115/catalogo_ideas.csv',dtype=str)
    plan=read(OUT/'plan.json');states={j['id']:read(OUT/(j['id']+'_state.json')).get('status','queued') for j in plan['jobs']}
    updates={
        '6':('queued_local_reference','local_reference','Sorpresa sin generación con dos referencias locales; continuaciones aún pendientes.'),
        '7':('partial_completed','classical','Especialistas binarios sobre Qwen PCA:190 frente a196 del control. Extensión con continuaciones pendiente.'),
        '19':('in_progress','syntax_deep','Controles texto/POS/sintaxis en la campaña de cabeza profunda; no se relanza POS-only cancelado.'),
        '27':('queued','focal_gram','CE suave/dura y focal gamma1/2; selección en desarrollo.'),
        '28':('queued','focal_gram','Gram/covarianza/diagonal/capacidad de media, proyecciones entrenables32/64.'),
        '29':('superseded_by_matched_controls','syntax_deep','La antigua campaña detenida se conserva; se prueba POS mediante controles nuevos ya preparados.'),
        '30':('in_progress','syntax_deep','Se reanuda desde checkpoint1260 con optimizador/RNG verificados.'),
        '33':('submitted_pending_score','kaggle','Notebook público idéntico, versión1 privada; envío58395433. No atribuir score0.687 a esta versión.'),
        '34':('completed','classical','AdaBoost/CatBoost/LightGBM/XGBoost sobre Qwen PCA128: ninguno supera al control logístico; auditoría pasó.'),
        'E14':('queued','syntax_cnn','CNN+sintaxis y last4/head_only/full; ver estados separados.'),
        'E20':('deferred_by_user','interpretation','Explicabilidad sigue aplazada; IG no reparado.'),
    }
    rows=[]
    for r in catalog.to_dict('records'):
        status,job,note=updates.get(r['id'],('previous_evidence' if r['estado'].startswith('Probada') else 'methodology' if r['estado']=='Metodología' else 'pending_preparation',None,r['aportacion']))
        if job in states:status=states[job]
        rows.append(dict(id=r['id'],idea=r['idea'],status=status,job=job,note=note,source=r['fuente']))
    rows.append(dict(id='NEW_COMBO',idea='Qwen multicapa + pooling + R-Drop entrenados conjuntamente',status=states['qwen_combo'],job='qwen_combo',note='Tres LoRA nuevos, control propio y máximo1200; no confundir con ensemble de predicciones previo.',source='notebooks/convergencia/qwen_multicapa_pooling_rdrop.ipynb'))
    pd.DataFrame(rows).to_csv(OUT/'coverage.csv',index=False,encoding='utf-8-sig')
    status=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),authorization=plan['authorization'],jobs=states,
                neural_fits=26,classical=read(ROOT/'outputs/remaining_classical_v1/state.json'),
                kaggle=read(ROOT/'reports/public_notebook_submission_20261115.json'),
                not_all_ideas_tested=True,not_all_ideas_implemented=True,
                pending_preparation=['continuations/DNA-GPT and informative cuts','generative adapter per author','prefix-style interventions and counterexamples','compatibility vector and distillation','prefix/continuer disentanglement and 480 real-generator pilot','external -> bridge -> official transfer','Reliable + splices extension'],
                implementation_checks='6 CPU tests pass; actual GPU preflights run automatically before each new campaign; source hashes fixed per job')
    (ROOT/'reports/remaining_ideas_execution_20261115.json').write_text(json.dumps(status,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(jobs=states,neural_fits=26,not_all_ideas_tested=True),ensure_ascii=False))


if __name__=='__main__':main()
