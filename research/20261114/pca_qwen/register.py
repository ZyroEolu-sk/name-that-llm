"""Register the authorized running campaign without touching its immutable definitions."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/pca_qwen_lora_v1'
state=json.loads((OUT/'state.json').read_text());protocol=json.loads((OUT/'protocol.json').read_text())
report=dict(status='launched',status_at_write=state,live_state='outputs/pca_qwen_lora_v1/state.json',
 notebook='notebooks/convergencia/qwen_pca_angulos_fc.ipynb',campaign='outputs/pca_qwen_lora_v1',
 authorization='User explicitly selected a new clean-split LoRA, then requested eight layers and clarified Qwen only.',
 launch=json.loads((OUT/'launch.json').read_text()),base_model='Qwen3-14B-Base, first 27 of 40 blocks, NF4/BF16',
 old_adapters_used=False,partitions=dict(fit=1727,development=432,holdout=540),
 layer_groups=protocol['spec']['layer_groups'],families=41,trials=101,head_fits=38,neighbor_configurations=63,
 lora=protocol['lora_spec'],code_sha256=protocol['code_sha256'],automatic_extra_seeds=False,
 checks={name:json.loads((OUT/(name+'.json')).read_text()) for name in ['implementation_checks','pipeline_checks','qwen_cpu_checks','lora_preflight','extraction_preflight_untrained']},
 interpretation=['No final metrics yet; training loss is not development or holdout accuracy.',
 'Many8 ends at block 24 while last/last4 include block 27; selection and number of layers both differ.',
 'Same PCA32/128 dimension and linear output head enable matched head-capacity comparisons across layer groups.',
 'Qwen vs ModernBERT changes encoder, tokenizer and fitting; use each own control.',
 'Prior preflight attempts were archived before any production training; deterministic GPU settings resolved restart differences.'])
(ROOT/'reports/pca_qwen_execution_20261114.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
p=ROOT/'notebooks/indice.ipynb';b=json.loads(p.read_text())
for c in b['cells']:
 s=''.join(c['source'])
 if '## Experimentos recientes' in s and 'qwen_pca_angulos_fc.ipynb' not in s:
  s=s.replace('|---|---|\n','|---|---|\n| [Qwen: LoRA limpio, PCA y muchas capas](convergencia/qwen_pca_angulos_fc.ipynb) | LoRA nuevo sobre ajuste; 41 familias, incluidas ocho capas normalizadas con cabeza lineal, con/sin PCA. |\n',1)
  c['source']=s.splitlines(True)
p.write_text(json.dumps(b,ensure_ascii=False,indent=1)+'\n')
p=ROOT/'AGENTS.md';s=p.read_text();title='## Qwen, LoRA limpio y ocho capas — 14 de noviembre'
entry='''## Qwen, LoRA limpio y ocho capas — 14 de noviembre

El usuario autorizó repetir PCA/ángulos/FC con Qwen y eligió explícitamente **LoRA nuevo
con partición limpia**. Después pidió más capas y una cabeza lineal; aclaró que se refiere
**solo a Qwen**, no a otros tres modelos. Notebook autosuficiente:
notebooks/convergencia/qwen_pca_angulos_fc.ipynb, kernel ml. Fuente, constructores y
pruebas en research/20261114/pca_qwen/. Campaña outputs/pca_qwen_lora_v1/.
Consultar state.json, execution.log, launch.json, execution.lock, training.lock,
encoder/history.json, encoder/resume.pt y procesos. Comparte el lock global de convergencia.
No duplicar, reconstruir ni modificar core.py/protocol.json durante la campaña.

Proceso lanzado en segundo plano: LoRA → congelar checkpoint seleccionado → extracción
→ PCA/FC/lineal/vecinos → reserva y comparaciones entre grupos de capas.
El lanzador ejecuta solo código del notebook. Su PID está en launch.json (11516 al lanzar).
Base local: Qwen3-14B-Base truncado a 27 de 40 bloques, NF4/BF16, 5.120 dimensiones;
pesos/revisión verificadas. Nunca reutiliza los adaptadores v005: habían visto también
los 432 textos de desarrollo. LoRA r16, alpha32, dropout0,05, todos los q/k/v/o/gate/up/down;
base y embedding congelados, embedding en CPU. Cabeza de ajuste media de capa27→128→64→18.
Solo 1.727 IDs de ajuste, desarrollo432 y reserva540, separados por prompt.

Seed44, PagedAdamW8bit, LR adaptador5e-5/cabeza5e-4, warmup20, microbatch2×8=16.
Evalúa desarrollo cada60 pasos, mínimo180, paciencia4 evaluaciones sin mejora >0,2pp,
tope600 etiquetado max_budget_not_converged si no hay meseta. Guarda checkpoint cada15,
optimizador/RNG/exposición por ID; el mejor se selecciona por BA y CE. No semillas extra.
GPU determinista y CUBLAS_WORKSPACE_CONFIG=:4096:8: la prueba de restauración reprodujo
pesos, gradientes y pérdida exactamente. Los intentos previos de preflight quedaron
archivados sin entrenamiento de producción; el primer umbral7GiB era excesivo para WSL.
Preflight real con backward/actualización descartada: pico5,42GiB; ejecución observada~5,74GiB.
Las dependencias peft0.18.0, bitsandbytes0.49.2 y accelerate1.12.0 se añadieron a ml con uv.

Grupos: last=[27], last4=[24,25,26,27], many8=[2,4,6,8,12,16,20,24]. Se cachean las once
capas necesarias en una pasada, con RMSNorm final aplicada una vez por token y capa.
Qwen es causal; máximo384 tokens, sin EOS/BOS añadidos y excluyendo padding/especiales.
**many8 termina en24**: cambia selección y cantidad; no atribuir automáticamente a cantidad.
41 familias / 101 configuraciones: 38 cabezas (MLP o lineal) y63 configuraciones de vecinos.
Incluye las24 familias anteriores, las mismas familias para many8, y controles lineales
para los tres grupos. La petición literal: media de tokens → LayerNorm sin parámetros
por capa (eps1e-5) → concatenar → Linear(18); comparar con PCA32/128 + Linear(18).
PCA local exacto FP32; PCA compartido exacto mediante Gram de muestras FP64 (equivalente
a SVD, sin aproximación aleatoria). Bases y escaladores solo con ajuste; vecinos de ajuste
excluyen todo el prompt. FC/lineales CPU, máximo200 épocas, mínimo30, paciencia20.

Después de todas las selecciones de desarrollo se evalúa reserva. La cabeza original
del LoRA limpio se conserva como referencia distinta. Se mantiene además la mezcla fija
80% Qwen histórico +20% candidato, sin usar su desarrollo ni ajustar pesos; no confundir
con Qwen limpio ni ensemble final. Reportar controles propios y comparaciones de capas.
No extrapolar a ModernBERT: cambia encoder, tokenización y entrenamiento. Una semilla y
reserva histórica, muchas comparaciones, desarrollo reutilizado: evidencia exploratoria.
Resultados completos results.json/summary_all.csv, presentación summary_nonnegative.csv;
comparaciones específicas de capas layer_comparisons.json. Informe de lanzamiento:
reports/pca_qwen_execution_20261114.json. No inventar métricas pendientes.

'''
if title not in s:
 i=s.index('\n')+1;p.write_text(s[:i]+'\n'+entry+s[i:])
# Preserve all existing outputs while adding a reader that cannot start training.
p=ROOT/'notebooks/comparacion_todos_los_experimentos.ipynb';b=json.loads(p.read_text())
reader='''qwen_pca_source = "outputs/pca_qwen_lora_v1/results.json"
if not (ROOT/qwen_pca_source).exists():
    state_path=ROOT/"outputs/pca_qwen_lora_v1/state.json"
    display(Markdown("Qwen LoRA limpio + PCA: sin evaluación final de reserva."))
    if state_path.exists(): display(json.loads(state_path.read_text()))
else:
    result=read(qwen_pca_source)
    note="LoRA nuevo solo ajuste; controles propios; reserva histórica; una semilla; selección por desarrollo."
    protocol_name="Qwen PCA v1; 1727/432/540 por prompt; 41 familias y ocho capas"
    for name,item in result["families"].items():
        base=result["families"][item["control"]]
        add("Qwen limpio: PCA y capas",name,item["holdout"]["balanced_accuracy"],qwen_pca_source,
            protocol_name,item["holdout"]["accuracy"],"una semilla",note)
        contrast("Qwen limpio: PCA y capas",name,base["holdout"]["balanced_accuracy"],
            item["holdout"]["balanced_accuracy"],qwen_pca_source,protocol_name,
            np.array(item["comparison"]["paired_prompt_ci95_pp"])/100,
            base["holdout"]["accuracy"],item["holdout"]["accuracy"],note)
    display(pd.read_csv(ROOT/"outputs/pca_qwen_lora_v1/summary_nonnegative.csv"))
    layer_path="outputs/pca_qwen_lora_v1/layer_comparisons.json"
    if (ROOT/layer_path).exists():
        layer_data=read(layer_path)
        display(pd.DataFrame([dict(comparison=k,**v) for k,v in layer_data["comparisons"].items()
                             if v["delta_accuracy_pp"]>=-1e-10]))
'''
if not any(c.get('id')=='qwen-pca-results' for c in b['cells']):
 i=next(i for i,c in enumerate(b['cells']) if '## Exportación y conclusiones' in ''.join(c['source']))
 b['cells'][i:i]=[dict(cell_type='markdown',id='qwen-pca-title',metadata={},source=['## Qwen: LoRA limpio, muchas capas, PCA y cabezas lineales\n']),
  dict(cell_type='code',id='qwen-pca-results',metadata={},execution_count=None,outputs=[],source=reader.splitlines(True))]
 p.write_text(json.dumps(b,ensure_ascii=False,indent=1)+'\n')
print('Registered Qwen campaign, index, comparison reader and continuation instructions.')
