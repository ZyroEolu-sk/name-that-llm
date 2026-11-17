"""Create reduced pilots in new paths; preserve every earlier protocol and source."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
OLD=ROOT/'research/20261115/remaining_ideas'
OUT=ROOT/'outputs/screening_v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def notebook(name,source,intro,tail,sourcefile):
    assert not sourcefile.exists(),'Do not rebuild frozen screening sources'
    sourcefile.write_text(source)
    cells=[dict(cell_type='markdown',id='design',metadata={},source=intro.splitlines(True))]
    lines=source.splitlines(True)
    starts=sorted(set([0]+[min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1 for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]))
    for i,(a,b) in enumerate(zip(starts,starts[1:]+[len(lines)])):
        cells.append(dict(cell_type='code',id=f'definition-{i:03d}',metadata={},source=lines[a:b],outputs=[],execution_count=None))
    cells.append(dict(cell_type='code',id='execute',metadata={},source=tail.splitlines(True),outputs=[],execution_count=None))
    p=ROOT/f'notebooks/convergencia/{name}.ipynb'
    p.write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='ml',display_name='ml (venv)',language='python'),name_that_llm=dict(source_sha256=sha(sourcefile)))),indent=1,ensure_ascii=False)+'\n')
    return p


jobs=[]
source=(OLD/'focal_gram_core.py').read_text()+'''
# New fixed screening policy; all arms start fresh under the same budget.
CAMPAIGN_ID='screening_focal_gram_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
ARMS=['ce_smooth','ce','focal2','capacity32','gram32']
POLICY.update(max_steps=1200,minimum_steps=300,patience_checks=4,lr_reductions_before_stop=1)
SUITE_SPEC=dict(SUITE_SPEC,arms=ARMS,projection_widths=[32],screening=True,
    limitation='Short-budget screen; absence of improvement does not rule out the idea at convergence')
ENGINE_SHA256=sha_file(ROOT/'research/20261115/screening/focal_gram.py')
SUITE_EXTENSION_SHA256=ENGINE_SHA256
'''
tail='''LOCKS=[]
try:
    for path in [CAMPAIGN/'training.lock',ROOT/'outputs/ideas_convergence_v1/training.lock']:
        h=path.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);LOCKS.append(h)
    ctx=setup_suite()
    preflight_suite(ctx)
    run_suite(ctx)
finally:
    for h in LOCKS:h.close()
'''
p=notebook('piloto_focal_gram',source,'# Piloto reducido: focal y Gram\nCinco ajustes: CE suave, CE dura, focal gamma2, capacidad de media32 y Gram32.\nSemilla44; mínimo300/máximo1200, eval60, paciencia4, una reducción de LR.\nControles nuevos con el mismo presupuesto. No confirma convergencia ni descarta ideas por un resultado negativo.\nSelecciones selladas antes de reserva. Variantes adicionales aplazadas.\n',tail,HERE/'focal_gram.py')
jobs.append(dict(id='focal_gram',notebook=str(p.relative_to(ROOT)),notebook_sha256=sha(p),output='outputs/screening_focal_gram_v1',fits=5,python='/home/sheng/venvs/ml/bin/python'))

# The full CNN/syntax fit already in progress provides the full-finetuning control.
book=json.loads((ROOT/'notebooks/convergencia/cnn_sintaxis_comparacion_capas.ipynb').read_text())
source=''.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code' and c['id'] not in ['preflight','train','results'])
tail=''.join(next(c['source'] for c in book['cells'] if c['id']=='preflight'))+'''
try:
    ctx['mode']='syntax'
    train_to_plateau(ctx,'last4',44)
    control=ROOT/'outputs/syntax_cnn_v1/hybrid_head/syntax_seed44'
    variant=CAMPAIGN/'finetune_scope/last4_seed44'
    assert (control/'complete.json').exists()
    # Verify that the reused full control has the same partitions, data and training policy.
    a=json.loads((control.parent/'protocol.json').read_text())
    b=json.loads((variant.parent/'protocol.json').read_text())
    for key in ['partitions','labels','policy','source_hashes']:assert a[key]==b[key],key
    result=pair_comparison(ctx,variant,control,'last4_vs_reused_full_syntax_cnn')
    save_json(ROOT/'outputs/screening_v1/scope_comparison.json',result)
finally:
    for h in LOCKS:h.close()
'''
p=notebook('piloto_ultimos_bloques',source,'# Un ajuste: últimos cuatro bloques\nSe reutiliza el ajuste completo CNN+sintaxis que ya estaba en marcha.\nMisma arquitectura, datos y política de parada; no se vuelve a entrenar el control.\nHead-only se aplaza. El protocolo original conserva las otras variantes como no ejecutadas.\n',tail,HERE/'scope.py')
jobs.append(dict(id='scope_last4',notebook=str(p.relative_to(ROOT)),notebook_sha256=sha(p),output='outputs/syntax_cnn_finetune_v1',fits=1,python='/home/sheng/venvs/ml/bin/python',gate='cnn_development_plus_1pp'))

source=(OLD/'qwen_combo_core.py').read_text()+'''
FOLLOWUP=ROOT/'outputs/screening_qwen_combo_v1'
FOLLOW_SOURCE=ROOT/'research/20261115/screening/qwen_combo.py'
FOLLOW_SPEC=dict(FOLLOW_SPEC,gpu_arms=['many8_mean','many8_pool'],screening=True,
    interpretation='deferred',scope='Matched short-budget pilots; R-Drop combination deferred; no convergence claim')
LORA_SPEC=dict(LORA_SPEC,max_steps=300,minimum_steps=180)
'''
p=notebook('piloto_qwen_multicapa_pooling',source,'# Piloto Qwen multicapa + pooling\nDos LoRA nuevos: media8capas y atención8capas. Máximo300 pasos en ambos; mínimo180, eval60.\nR-Drop combinado y ampliación a1200 se aplazan. Mismos datos e inicialización; sin afirmación de convergencia.\n', 'run_combo()\n',HERE/'qwen_combo.py')
jobs.append(dict(id='qwen_combo',notebook=str(p.relative_to(ROOT)),notebook_sha256=sha(p),output='outputs/screening_qwen_combo_v1',fits=2,python='/home/sheng/venvs/ml/bin/python',audit_type='qwen_combo'))

source=(OLD/'local_reference.py').read_text()
source=source.replace("ROOT=Path(__file__).resolve().parents[3]","ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())")
source=source.replace('remaining_local_reference_v1','screening_local_reference_v1')
source=source.replace("sha(Path(__file__))","sha(ROOT/'research/20261115/screening/local_reference.py')")
needle="spec=json.loads((ROOT/'outputs/llm_boosting_v1/protocol.json').read_text())"
assert source.count(needle)==1
source=source.replace(needle,needle+"\n    spec['models']={'qwen3_8b':spec['models']['qwen3_8b']}")
source=source.replace('Unadapted full Qwen3-8B Base and Qwen2.5-7B Instruct NF4','Unadapted full Qwen3-8B Base NF4')
source=source.replace('not access to any of the 18 true generators','not access to any of the 18 true generators; second reference deferred')
source=source.replace("if __name__=='__main__':main()",'')
p=notebook('piloto_referencia_local',source,'# Piloto con una referencia local\nQwen3-8B Base completo: sorpresa por token. Segunda referencia aplazada.\nControl QwenPCA128, sorpresa sola y combinación; clasificación CPU con selección en desarrollo.\n', 'main()\n',HERE/'local_reference.py')
jobs.append(dict(id='local_reference',notebook=str(p.relative_to(ROOT)),notebook_sha256=sha(p),output='outputs/screening_local_reference_v1',fits=3,python='/home/sheng/venvs/ml/bin/python',audit_type='local_reference'))

runner=(OLD/'run_notebook.py').read_text().replace("OUT = ROOT/'outputs/remaining_ideas_20261115'","OUT = ROOT/'outputs/screening_v1'")
(HERE/'run_notebook.py').write_text(runner)
plan=dict(authorization='User requested representative pilots before expanding favorable ideas',jobs=jobs,
    current_arm='Complete syntax_cnn syntax arm only; durable outputs retained',fresh_neural_fits_maximum=8,
    promotion=dict(metric='development balanced accuracy',minimum_delta_pp=1.,holdout_not_used_for_promotion=True,
       automatic_expansion=False,note='Only mark eligible; finish the short screen before choosing further work'),
    deferred=['other CNN controls','head_only','focal gamma1','Gram64','diagonal/covariance variants','combined R-Drop','Qwen1200','second local reference'],
    warning='A short-budget negative is inconclusive, not proof that an idea cannot work')
(OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(jobs=len(jobs),fresh_neural_fits_maximum=8)))
