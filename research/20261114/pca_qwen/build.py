"""Embed every Qwen training and PCA definition, split into readable notebook cells."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
source = (HERE / "core.py").read_text()
protocol = ROOT / "outputs/pca_qwen_lora_v1/protocol.json"
if protocol.exists():
    assert (
        json.loads(protocol.read_text())["code_sha256"]
        == hashlib.sha256(source.encode()).hexdigest()
    ), "Changed protocol"
lines = source.splitlines(True)
tree = ast.parse(source)
starts = sorted(
    set(
        [0]
        + [
            min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) - 1
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]
    )
)
chunks = ["".join(lines[a:b]) for a, b in zip(starts, starts[1:] + [len(lines)])]
assert "".join(chunks) == source
cells = []


def cell(kind, text, identity, **meta):
    item = dict(
        cell_type=kind, id=identity, metadata=meta, source=text.splitlines(True)
    )
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    cells.append(item)


cell(
    "markdown",
    """# Qwen: LoRA limpio, PCA, ángulos y FC

## Diseño y procedencia
El usuario autorizó repetir la campaña PCA con **un LoRA nuevo y partición limpia**.
Qwen3-14B-Base, tronco local de **27 de sus 40 bloques**, cuantizado NF4 con cómputo BF16.
No se utilizan adaptadores de tareas anteriores. Los adaptadores históricos v005 vieron
los 2.159 textos que incluyen nuestro desarrollo y por eso no sirven para seleccionar aquí.
Kernel **ml (venv)**. Pesos públicos locales verificados por SHA256 y revisión de origen.

## Primera fase: adaptar el encoder
Solo 1.727 originales de ajuste. Desarrollo: 432 textos de otros prompts, utilizados únicamente
para selección y parada. Reserva: 540 textos, utilizada después de cerrar las selecciones.
LoRA r=16, alpha=32, dropout 0,05 en q/k/v/o/gate/up/down de los 27 bloques. La base queda congelada;
el embedding reside en CPU y su salida se transfiere sin modificarla a GPU.
Cabeza del ajuste: media de tokens válidos de la capa 27 → FC 128→64→18, GELU/LayerNorm/dropout 0,25.
CE ponderada por frecuencia de ajuste, PagedAdamW8bit, LR LoRA 5e-5 y cabeza 5e-4, warmup 20 pasos.
Microbatch 2 × acumulación 8 = 16 textos/paso; seed44; orden de filas determinista por época.
Evaluación cada 60 pasos, mínimo 180, paciencia cuatro evaluaciones sin mejora >0,2 pp, máximo 600.
El mejor checkpoint se selecciona por BA y CE para desempatar. Llegar al tope sin meseta se etiqueta
**max_budget_not_converged**; no se garantiza convergencia ni accuracy máxima. Sin semillas extra.
Checkpoints reanudables con optimizador, RNG y exposición por ID; los IDs de desarrollo/reserva
no se muestrean nunca para ajuste. El preflight usa solo textos de ajuste y descarta su actualización.

## Segunda fase: congelar Qwen y repetir las 41 familias
Último bloque disponible (27) y últimos cuatro disponibles (24/25/26/27). Cada bloque se normaliza
con la RMSNorm final congelada; hooks capturan la salida previa a esa norma para evitar aplicarla
dos veces a la última capa. Qwen es causal y tiene 5.120 dimensiones. Máximo 384 tokens por texto,
sin añadir EOS/BOS; padding y especiales se excluyen. El tokenizer es distinto del de ModernBERT.

Las 24 familias originales más la variante de ocho capas y sus controles lineales: 41 familias, 101 configuraciones (38 cabezas FC/lineales y 63 vecinos) de la campaña ModernBERT:
- Media → FC; coseno de media sin centrar y centrada.
- PCA compartido de medias (32/128) → FC o vecinos; residuo descartado → FC.
- PCA por texto: espectro, geometría proyectada, media+geometría → FC.
- Subespacios entre textos (rangos 1/4/8, vecinos 1/5/15 por clase).
- Similitudes por clase/rango/capa → FC, excluyendo todos los vecinos del mismo prompt en ajuste.
- Ángulos entre capas 24–25, 25–26, 26–27, 24–27 → FC, solos y fusionados.

El PCA por texto diagonaliza exactamente el Gram centrado de tokens en FP32.
El PCA compartido usa el Gram de muestras en FP64, matemáticamente equivalente a la SVD exacta,
para evitar una SVD gigante de 20.480 columnas. No usa aproximación aleatoria ni whitening.
Todas sus bases y escaladores se ajustan solo con las 1.727 filas de ajuste.
Para bases de r ejes U_A y U_B, afinidad = ||U_A U_Bᵀ||²_F/r = media de cos² de ángulos principales.
Se utilizan proyectores y covarianzas en una base común de 16 ejes para evitar signos arbitrarios.
Espectro: ocho fracciones de varianza, masa restante, entropía, rango efectivo/estable y log-varianza.
Las FC concatenan capas; los vecinos locales promedian afinidades. Las FC repiten el protocolo
anterior: d→128→64→18, máximo 200 épocas, mínimo 30, paciencia 20, solo desarrollo para elegir.

## Ampliación solicitada: ocho capas y cabeza lineal
Se extraen también 2, 4, 6, 8, 12, 16, 20 y 24. Se promedian sus tokens,
se aplica LayerNorm sin parámetros aprendidos (eps 1e-5) a cada vector de 5.120 valores
antes de concatenar, y una capa lineal produce las 18 puntuaciones.
Se compara con PCA compartido de 32/128 dimensiones y la misma cabeza lineal, para
los grupos última/últimas cuatro/ocho capas. En cada grupo también se ejecutan las
familias PCA/FC/vecinos anteriores; se conserva la trayectoria de las últimas cuatro.
Las PCA de 32/128 tienen la misma capacidad de cabeza entre grupos. La cabeza lineal
sin PCA tiene más parámetros al concatenar más capas. El grupo de ocho termina en 24,
no en 27: cambia selección y número de capas; no atribuir todo efecto solo a la cantidad.
Las once capas necesarias se extraen en una única pasada por texto.

## Controles y límites
Cada variante tiene un control calculado con **el mismo Qwen limpio**. El resultado ModernBERT
es una comparación entre recetas: cambian arquitectura, tokenización, capacidad y ajuste del encoder.
El desarrollo se reutiliza para seleccionar LoRA y cabezas: la evidencia final sigue siendo la
reserva histórica, no una confirmación independiente. Una semilla y múltiples comparaciones.
Se guarda también la evaluación de la cabeza original del LoRA limpio como referencia descriptiva.

Se mantiene la mezcla externa fija 80% referencia Qwen histórica + 20% candidato para continuidad,
sin ajustar pesos ni usar sus predicciones de desarrollo (la referencia sí vio ese desarrollo).
No confundirla con Qwen limpio solo, ni con el ensemble final del concurso. No se reentrena esa referencia.
Accuracy, BA e IC95 por prompt. Se preservan negativos; solo la presentación filtra empeoramientos.
+1 pp permite considerar otra semilla, no la lanza automáticamente.

## Ejecución y reanudación
Ejecutar todo usa el lock global del proyecto, preflight GPU, LoRA, extracción, comparaciones y FC.
No duplica procesos. Salidas separadas en outputs/pca_qwen_lora_v1/; consultar state.json,
execution.log y encoder/history.json. Caché por texto y pruebas completadas se reutilizan verificadas.
Cambiar el protocolo requiere otra campaña. El notebook contiene todas las definiciones de entrenamiento.
""",
    "design",
)
for i, chunk in enumerate(chunks):
    nodes = ast.parse(chunk).body
    name = next(
        (n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))),
        "Configuración",
    )
    cell(
        "markdown",
        f"### {name}\nDefinición por responsabilidad; la ejecución está al final.\n",
        f"note-{i}",
    )
    cell("code", chunk, f"definition-{i}", pca_definition=True)
cell(
    "markdown",
    "## Ejecutar la campaña\nPreflight, LoRA nuevo y todas las pruebas PCA.\n",
    "train-title",
)
cell(
    "code",
    'table=run_campaign(preflight_only=globals().get("PREFLIGHT_ONLY",False))\n',
    "train",
)
cell(
    "markdown", "## Resultados\nNo se rellenan métricas pendientes.\n", "results-title"
)
cell(
    "code",
    """from IPython.display import display
p=OUT/'summary_nonnegative.csv'
if p.exists():
    display(pd.read_csv(p))
else:
    print(json.loads((OUT/'state.json').read_text()) if (OUT/'state.json').exists() else 'Sin iniciar')
""",
    "results",
)
book = dict(
    nbformat=4,
    nbformat_minor=5,
    cells=cells,
    metadata=dict(
        kernelspec=dict(display_name="ml (venv)", language="python", name="ml"),
        language_info=dict(name="python", version="3.12"),
        name_that_llm=dict(
            campaign="pca_qwen_lora_v1",
            core_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ),
    ),
)
target = ROOT / "notebooks/convergencia/qwen_pca_angulos_fc.ipynb"
target.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")
print(target)
