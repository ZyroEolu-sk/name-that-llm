"""Build a self-contained notebook, splitting definitions by responsibility."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
OUT = ROOT / "outputs/pca_geometry_v1"
if (OUT / "protocol.json").exists():
    old = json.loads((OUT / "protocol.json").read_text())
    assert (
        old["code_sha256"]
        == hashlib.sha256((HERE / "core.py").read_bytes()).hexdigest()
    ), "Do not rebuild active protocol."
source = (HERE / "core.py").read_text()
tree = ast.parse(source)
lines = source.splitlines(True)
starts = [0] + [
    min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) - 1
    for n in tree.body
    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
]
starts = sorted(set(starts))
chunks = ["".join(lines[a:b]) for a, b in zip(starts, starts[1:] + [len(lines)])]
assert "".join(chunks) == source
cells = []


def cell(kind, content, identity, **meta):
    result = dict(
        cell_type=kind, id=identity, metadata=meta, source=content.splitlines(True)
    )
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    cells.append(result)


cell(
    "markdown",
    """# PCA, ángulos y cabezas FC para identificar el LLM

## Pregunta
¿La geometría de los embeddings de los tokens aporta información de autoría más allá de su promedio?
Se reutiliza un **encoder ModernBERT de texto solo**, control seed44 ya entrenado, congelado.
No es el checkpoint CNN/sintaxis. Todas las pruebas comparten encoder, datos originales y particiones
históricas: 1.727 ajuste, 432 desarrollo, 540 reserva, separadas por prompt. Kernel **ml (venv)**.

## Variantes
Para última capa (22) y últimas cuatro (19–22):
1. FC del promedio: control supervisado.
2. Vecinos por coseno del promedio, sin centrar y centrado con la media de ajuste.
3. PCA compartido de los promedios → FC; 32/128 dimensiones, elegido en desarrollo.
4. PCA compartido → vecinos por ángulo/coseno; control centrado para aislar la reducción.
5. Residuo descartado por ese PCA → FC (mismas dimensiones que el control).
6. Espectro del PCA por texto → FC: ocho fracciones de varianza, masa restante,
   entropía espectral, rango efectivo, rango estable y log-varianza total.
7. Geometría por texto → FC: proyector y covarianza truncada expresados en una base común
   de 16 ejes aprendida solo con promedios de ajuste, más el espectro.
8. Promedio + geometría → FC.
9. Vecinos por subespacios PCA por texto; rangos 1/4/8 y 1/5/15 vecinos por clase.
10. Similitudes angulares por clase → FC: media de los cinco vecinos por clase/rango/capa.
Además, últimas cuatro capas: ángulos entre subespacios de capas → FC, solos y añadidos a promedio+geometría.
Se entrenan **24 familias**, con selección interna por desarrollo; la tabla completa conserva negativos.

## Definiciones y precauciones
Una respuesta produce H de T×768 tras excluir padding y tokens especiales. Se centra por token:
Hc = H − media(H). Se diagonaliza exactamente Hc Hcᵀ/(T−1), recuperando los ocho ejes U en R⁷⁶⁸.
La tolerancia de rango se comprueba; no se rellenan ejes nulos para simular dimensiones válidas.
Se usan estados tras bloques 19–22, aplicando la final_norm congelada a cada uno.
No se confunden con las capas 16/18/20/22 de la campaña anterior.

Para dos bases ortonormales de r ejes, las singularidades de U_A U_Bᵀ son cos(θ_j).
La afinidad s = suma_j cos²(θ_j)/r se calcula sin SVD por pareja, usando la norma de Frobenius.
Con r=1 equivale al coseno al cuadrado, independiente del signo. Ejes de un mismo PCA son ortogonales;
sus ángulos internos no son una característica informativa. Los cambios entre capas sí se calculan
con SVD y arccos para las parejas 19–20, 20–21, 21–22 y 19–22, en rangos 1/4/8.

Q es la base común de 16 direcciones, ajustada solo con medias de textos de entrenamiento.
Las características por texto incluyen el triángulo superior de Q Uᵀ U Qᵀ / 8
y de Q Uᵀ diag(fracciones de varianza) U Qᵀ, además del espectro.
Son invariantes al signo; el proyector también lo es a rotaciones internas del subespacio.
La covarianza ponderada conserva esa invariancia en bloques de autovalores iguales.
Son representaciones parciales de la geometría, no la matriz completa 768×768.

Las FC concatenan capas; los vecinos locales promedian afinidades por capa.
Los vecinos del promedio/PCA global usan el vector concatenado. La FC es d→128→64→18,
LayerNorm/GELU/dropout 0,25, AdamW, CE ponderada por frecuencias de ajuste, seed44.
Cada prueba conserva la misma inicialización de la cola 128→64→18.
Escalado de embeddings por una única RMS de ajuste; PCA sin whitening.
Los bloques geométricos se estandarizan por característica. Las fusiones conservan
exactamente el escalado de sus controles; toda transformación se ajusta solo en entrenamiento.

## Selección, evaluación y límites
Máximo 200 épocas, mínimo 30, paciencia 20; mejor BA de desarrollo y CE para desempatar.
Un tope se etiqueta max_budget_not_converged. Se guardan estados de optimizador/RNG para reanudar.
Los clasificadores por vecinos usan medias top-k por clase y softmax con temperatura fija 0,1.
Para características de ajuste se excluye **todo el prompt** de los vecinos, evitando autorreferencia.
La referencia de evaluación usa todo ajuste; esa pequeña diferencia de cobertura queda documentada.

El encoder ya se ajustó con las etiquetas de entrenamiento y se seleccionó con este desarrollo.
No se presenta el desarrollo reutilizado como evidencia independiente. Toda selección se guarda antes
de calcular métricas de reserva. Accuracy, BA e IC95 pareados por prompts; muchas comparaciones,
una semilla y reserva histórica: resultados exploratorios, sin corrección por multiplicidad.
No hay semillas extra automáticas; +1 pp solo indica elegibilidad para considerar repetir.
Capacidades y dimensiones distintas impiden atribuir todo efecto exclusivamente a información adicional.

Se evalúa también la mezcla fija 80% referencia Qwen + 20% candidato, si la referencia existente está
disponible y alineada por ID/clase. Los pesos no se ajustan y esa referencia no es el ensemble final.
Su precisión puede depender de la calibración, especialmente para vecinos.

## Ejecución y artefactos
Ejecutar todo adquiere el lock global del proyecto. Extracción GPU BF16, PCA exacto FP32,
cabezas FC en CPU (dos hilos); no modifica el checkpoint base ni las campañas anteriores.
Caché por respuesta reanudable, protocolo y hashes en outputs/pca_geometry_v1/.
summary_all.csv conserva todo; summary_nonnegative.csv filtra solo la presentación.
Reejecutar omite extracciones y pruebas terminadas verificadas.

Referencias: [PCA, scikit-learn](https://scikit-learn.org/stable/modules/decomposition.html),
[ángulos principales, SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.subspace_angles.html).
""",
    "design",
)
for i, chunk in enumerate(chunks):
    nodes = ast.parse(chunk).body
    name = next(
        (n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))),
        "Configuración e imports",
    )
    cell(
        "markdown",
        f"### {name}\nBloque independiente de definición; la ejecución está al final.\n",
        f"note-{i}",
    )
    cell("code", chunk, f"definition-{i}", pca_definition=True)
cell(
    "markdown",
    "## Ejecutar\nIncluye pruebas CPU, preflight GPU, extracción, ajuste y evaluación. Reanudable.\n",
    "train-title",
)
cell(
    "code",
    'table = run_campaign(preflight_only=globals().get("PREFLIGHT_ONLY", False))\n',
    "train",
)
cell(
    "markdown",
    "## Resultados\nPresentación sin empeoramientos; auditoría completa en summary_all.csv y results.json.\n",
    "results-title",
)
cell(
    "code",
    """from IPython.display import display
path = OUT / "summary_nonnegative.csv"
if path.exists():
    display(pd.read_csv(path))
else:
    print("Aún no hay evaluación completa de reserva.")
""",
    "results",
)

# Attach a readable snapshot only after the campaign has finished; definitions stay byte-identical.
result_path = OUT / "results.json"
if result_path.exists():
    result = json.loads(result_path.read_text())
    assert result["status"] == "complete"
    observed = [
        ("last_pca_fc", "PCA compartido + FC", "Última"),
        ("last4_geometry_fc", "Geometría PCA por texto + FC", "Últimas cuatro"),
        ("last4_pca_neighbors", "PCA compartido + vecinos", "Últimas cuatro"),
    ]
    summary = (
        "## Resultados observados — 14 de noviembre de 2026\n\n"
        "Completadas 24 familias y 62 configuraciones; los 20 ajustes FC pararon por meseta. "
        "Accuracy y BA coinciden en los 540 textos de reserva equilibrada.\n\n"
        "| Variante | Capas | Accuracy | Control propio | Diferencia | IC95 por prompt |\n"
        "|---|---|---:|---:|---:|---|\n"
    )
    for key, label, layers in observed:
        item = result["families"][key]
        base = result["families"][item["control"]]
        lo, hi = item["comparison"]["paired_prompt_ci95_pp"]
        summary += (
            f"| {label} | {layers} | {item['holdout']['accuracy']:.2%} | "
            f"{base['holdout']['accuracy']:.2%} | "
            f"{item['comparison']['delta_accuracy_pp']:+.2f} pp | [{lo:+.2f}, {hi:+.2f}] pp |\n"
        )
    summary += (
        "\nSon observaciones exploratorias: los intervalos incluyen cero. "
        "La mejora de geometría de cuatro capas supera +1 pp frente a su propio control, "
        "sin confirmación independiente. No se ejecutaron semillas adicionales.\n\n"
        "Ninguna mezcla supera el 50,00% de la referencia Qwen sola. "
        "Las mejoras frente a una mezcla control no implican superar Qwen.\n\n"
        "El diagnóstico de desarrollo encuentra mayor afinidad para el mismo LLM entre prompts distintos "
        "(rango 1, última capa: 0,381 frente a 0,166; afinidad = coseno al cuadrado). "
        "El encoder ya fue entrenado para identificar clases: esto no demuestra una propiedad universal "
        "de los modelos ni garantiza beneficio adicional frente al promedio.\n\n"
        "Auditoría completa: outputs/pca_geometry_v1/final_audit.json. "
        "Los resultados negativos se conservan en summary_all.csv y results.json.\n"
    )
    cell("markdown", summary, "observed-results")


book = dict(
    nbformat=4,
    nbformat_minor=5,
    cells=cells,
    metadata=dict(
        kernelspec=dict(display_name="ml (venv)", language="python", name="ml"),
        language_info=dict(name="python", version="3.12"),
        name_that_llm=dict(
            campaign="pca_geometry_v1",
            core_sha256=hashlib.sha256(source.encode()).hexdigest(),
        ),
    ),
)
target = ROOT / "notebooks/convergencia/pca_angulos_fc.ipynb"
target.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")
print(target)
