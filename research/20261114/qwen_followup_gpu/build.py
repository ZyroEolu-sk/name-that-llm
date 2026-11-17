import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
source=(HERE/'core.py').read_text();lines=source.splitlines(True)
starts=sorted(set([0]+[min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1 for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]))
cells=[]
def cell(kind,text,identity,**metadata):
 item=dict(cell_type=kind,id=identity,metadata=metadata,source=text.splitlines(True))
 if kind=='code':item.update(execution_count=None,outputs=[])
 cells.append(item)
cell('markdown','''# Qwen: capas, PCA contrastivo, nuevos LoRA e interpretación

## Preguntas y protocolo
Continuación autorizada: estudiar las ocho capas y trasladar pooling aprendido, CNN + atención
 y R-Drop a Qwen. Después, explicar las decisiones mediante mapas por token/capa e Integrated Gradients.
Kernel **ml (venv)**. Fuente auditada embebida completa; salidas GPU separadas `outputs/qwen_followup_gpu_v1`; CPU ya completa en `outputs/qwen_followup_v1/cpu`.
La parte CPU se lee de la campaña completada, sin repetirla. IG conserva BF16 en la entrada del encoder.\nLa primera parte contiene definiciones históricas reutilizadas; las definiciones de continuación
las especializan antes de ejecutar. No se ejecuta de nuevo la campaña histórica.

Qwen3-14B-Base local: **27 de 40 bloques**, NF4/BF16. Misma partición por prompt:
1.727 ajuste / 432 desarrollo / 540 reserva, seed44. Se reutilizan el LoRA limpio y su caché
para la parte CPU; los tres nuevos LoRA parten de la base preentrenada, nunca del adaptador seleccionado.
El boosting pausado permanece separado y no se reanuda con este notebook.

## Cabezas CPU: 27 configuraciones
Control exacto: media por token → LayerNorm sin parámetros por capa → concatenar ocho capas → lineal.
Se verifica que reproduce las predicciones anteriores, antes de interpretar comparaciones.
- Ocho capas individuales y ocho eliminaciones de una capa: también cambia capacidad.
- Mezcla global aprendida mediante softmax de ocho pesos; no equivale a importancia causal.
- Dropout por capa 0,25 y cuello de botella supervisado 128/GELU/dropout/18.
- PCA separado por capa (4 u 16 componentes) frente a PCA conjunto con idéntico total (32/128).
- PCA conjunto144 como control de dimensión para las proyecciones contrastivas.
- Adaptación RepE: por clase y capa, restar a cada respuesta la media de OTROS generadores del
mismo prompt de ajuste; PC1 de diferencias con signos ± equilibrados. Control: dirección media de
esas diferencias. Las 18×8 proyecciones se pasan a una cabeza lineal. Al inferir solo se necesita
el texto consultado. Es una adaptación supervisada por el emparejamiento, no autoría universal.
Todos los escaladores/direcciones/PCA se ajustan solo con ajuste. Cabezas: máximo200 épocas,
mínimo30, paciencia20, AdamW y misma política de selección histórica. Selecciones bloqueadas
antes de reserva; negativos conservados en `summary_all.csv`.

## Tres nuevos LoRA
Pooling aprendido reemplaza la media por una combinación de tokens con pesos aprendidos.
CNN + atención añade una rama residual de logits de peso0,25: proyección128, kernels2/3/4/5,
32 canales cada uno y dos bloques de atención. Su salida se inicializa a cero.
R-Drop conserva la arquitectura original: media de las dos CE + KL simétrica (coeficiente1).
Dos pasadas por microbatch: mismo presupuesto de ejemplos/pasos, **más cómputo**.
Los tres mantienen el protocolo histórico: microbatch2×8, max600 pasos, mínimo180,
evaluación60, paciencia4, checkpoint15 con optimizador/RNG, selección por BA y CE.
Control histórico: LoRA limpio con cabeza media original, no el clasificador congelado de ocho capas.
Los preflights reales descartan actualizaciones y verifican backward, padding y reanudación exacta.
Se fijan los tres checkpoints antes de evaluar cualquiera de sus reservas. No semillas extra.

## Interpretación al final
Se explica el clasificador histórico **lineal de ocho capas** (41,85 %), no se cambia el modelo
explicado en función de los nuevos resultados. Selección descriptiva de desarrollo: primer ID de
cada clase real (18 casos); primeros cuatro para IG y retirada de tokens.
- CAM firmado: contribuciones por token y capa con denominador LayerNorm observado fijo.
Su suma reconstruye el margen entre clase predicha y segunda, descontando el sesgo.
- Activación×gradiente en las ramas de lectura independientes: atribución local de la cabeza.
No se presenta como gradiente total del encoder ni como Grad-CAM convolucional literal.
- IG sobre embeddings de entrada: referencia cero con posiciones/máscara conservadas,
16/32/64 intervalos trapezoidales; se publica el residual de completitud y la dependencia de referencia.
- Retirar el 10 % de tokens más favorables frente a cinco retiradas aleatorias del mismo tamaño.
La eliminación cambia contexto/posiciones; es diagnóstico descriptivo, no prueba causal lingüística.
HTML local `interpretation/attributions.html`, colores con signo y capas desplegables.

## Límites y recursos
Reserva histórica, muchas comparaciones y desarrollo reutilizado: resultados exploratorios.
No se suman mejoras ni se supone que se transfieren de ModernBERT. Tope sin meseta:
`max_budget_not_converged`. Los contrastes por prompt no corrigen selección múltiple.
CPU usa dos hilos y caché; GPU espera Solar y lock global del proyecto. No duplicar los lanzadores.

## Referencias
- Zou et al., *Representation Engineering*: https://arxiv.org/abs/2310.01405
- Sundararajan et al., *Integrated Gradients*: https://proceedings.mlr.press/v70/sundararajan17a.html
- Selvaraju et al., *Grad-CAM*: https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html
''','design')
for i,(a,b) in enumerate(zip(starts,starts[1:]+[len(lines)])):
 chunk=''.join(lines[a:b]);nodes=ast.parse(chunk).body
 name=next((n.name for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef))),'Configuración')
 cell('markdown',f'### {name}\n','note-'+str(i))
 cell('code',chunk,'definition-'+str(i),followup_definition=True)
cell('markdown','## Leer cabezas CPU completadas\nNo repite los 27 ajustes; verifica su auditoría.\n','cpu-title')
cell('code','cpu_results = run_cpu_followup()\n','train-cpu')
cell('markdown','## Ejecutar LoRA e interpretación GPU\nEspera las prioridades y locks vigentes.\n','gpu-title')
cell('code','run_gpu_followup()\n','train-gpu')
cell('markdown','## Consultar resultados\nLa presentación filtra empeoramientos; el archivo completo conserva todos.\n','results-title')
cell('code',"from IPython.display import display\np=CPU_FOLLOWUP/'summary_nonnegative.csv'\nif p.exists(): display(pd.read_csv(p))\nfor stage in ['cpu','gpu']:\n    p=FOLLOWUP/f'{stage}_state.json'\n    if p.exists(): print(json.loads(p.read_text()))\n",'results')
book=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='ml (venv)',language='python',name='ml'),language_info=dict(name='python',version='3.12'),name_that_llm=dict(campaign='qwen_followup_gpu_v1',core_sha256=hashlib.sha256(source.encode()).hexdigest())))
path=ROOT/'notebooks/convergencia/qwen_lora_interpretacion.ipynb'
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
print(path)
