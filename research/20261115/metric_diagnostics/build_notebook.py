"""Build a separate, read-only analysis notebook; no campaign notebook is edited."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[3]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md("""# Diagnóstico de Qwen: métricas, autores y complementariedad

Este notebook **solo lee resultados** de `outputs/qwen_metric_diagnostics_v1/`.
Ejecutar todo actualiza las tablas y figuras con los archivos disponibles; no entrena,
no ejecuta inferencia y no modifica la selección de checkpoints.

La evaluación auxiliar se calcula en `research/20261115/metric_diagnostics/evaluate.py`.
Un observador independiente añade reserva cuando termina la auditoría de la campaña.
Las salidas guardadas aquí son una instantánea: consultar la fecha de la siguiente celda.

## Pregunta y protocolo

¿Mejora cada variante la identificación de autores y aporta errores complementarios al control?
El control es la cabeza media del **Qwen LoRA limpio**, no el clasificador de ocho capas.
El entrenamiento conserva sus criterios originales: balanced accuracy de desarrollo y
entropía cruzada para desempatar. Las nuevas métricas son diagnósticas.

- **Balanced accuracy:** media del recall de los 18 autores; mayor es mejor.
- **Macro-F1:** media del F1 por autor; equilibra precisión y recall; mayor es mejor.
- **Log-loss:** media de −log(probabilidad del autor verdadero); menor es mejor.
- **Precisión por autor:** fracción correcta entre las predicciones de ese autor.
- **Recall por autor:** fracción reconocida de sus textos reales.
- **Confusión:** filas = autor real, columnas = predicho. La versión normalizada suma 1 por fila.

Se utiliza cero si una clase no recibe ninguna predicción. Estas particiones están
equilibradas, por lo que accuracy y balanced accuracy coinciden.

Las mezclas usan **50 % base + 50 % variante**, fijado antes de evaluar la reserva nueva.
No se buscan pesos ni se elige una mezcla final a partir de este informe.
Desarrollo ya seleccionó checkpoints; sus cifras son descriptivas. La reserva histórica
también es exploratoria, no una prueba confirmatoria ni el test oculto del concurso.
""")
code('''from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data/train.csv").exists())
OUT = ROOT / "outputs/qwen_metric_diagnostics_v1"
state = json.loads((OUT / "state.json").read_text())
display(pd.Series(state, name="Estado del informe"))''')
md("""## Comparación global

`summary_all.csv` conserva todos los resultados, incluidos negativos.
La presentación abre con variantes de diferencia BA no negativa; la tabla completa
queda disponible para diagnóstico. Las diferencias se expresan en puntos porcentuales.
""")
code('''SPLIT = "holdout" if state["holdout_evaluated"] else "dev"
folder = OUT / SPLIT
result = json.loads((folder / "results.json").read_text())
table = pd.read_csv(folder / "summary_all.csv")
print(f"Partición: {SPLIT}; {result['rows']} textos, {result['prompts']} prompts")
print(result["limitation"])
display(table[table.delta_ba_pp >= -1e-10].round(4))
# Para revisar también los negativos:
display(table.round(4))''')
md("""## Qué autores se reconocen y cuáles se confunden

Cambiar `MODEL` para consultar cualquier fila de la tabla anterior. Los colores
representan recall por fila: un error frecuente en una clase minoritaria no queda oculto
por el tamaño de otra. Los CSV guardan también los recuentos absolutos.
""")
code('''MODEL = "attention_pool"
authors = pd.read_csv(folder / f"{MODEL}_authors.csv")
baseline = pd.read_csv(folder / "base_authors.csv").set_index("author")
authors["delta_recall_pp"] = 100 * (authors.recall - authors.author.map(baseline.recall))
display(authors.round(4))

cm = pd.read_csv(folder / f"{MODEL}_confusion_recall.csv", index_col=0)
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(cm.to_numpy(), vmin=0, vmax=1, cmap="Blues")
ax.set_xticks(range(len(cm)), cm.columns, rotation=90)
ax.set_yticks(range(len(cm)), cm.index)
ax.set(xlabel="Autor predicho", ylabel="Autor real", title=f"{MODEL} · {SPLIT} · confusión normalizada por fila")
fig.colorbar(im, ax=ax, label="Fracción de textos del autor real")
fig.tight_layout()
plt.show()''')
md("""## Evolución del desarrollo

Se leen las evaluaciones ya guardadas, incluido el ajuste activo. Las pérdidas de
entrenamiento de R-Drop y los otros brazos no son directamente comparables porque
R-Drop añade una penalización KL. Por ello se representa la **log-loss de desarrollo**.
Los puntos usan las evaluaciones originales; no son nuevas mediciones.
""")
code('''fig, axes = plt.subplots(1, 2, figsize=(13, 4))
folders = {"base": ROOT / "outputs/pca_qwen_lora_v1"}
folders.update({name: ROOT / "outputs/qwen_followup_gpu_v1" / name
                for name in ("attention_pool", "cnn_attention", "rdrop")})
for name, path in folders.items():
    history_path = path / "encoder/history.json"
    if not history_path.exists():
        continue
    history = pd.DataFrame(json.loads(history_path.read_text()))
    axes[0].plot(history.step, 100 * history.balanced_accuracy, marker=".", label=name)
    axes[1].plot(history.step, history.cross_entropy, marker=".", label=name)
axes[0].set(ylabel="Balanced accuracy (%)", xlabel="Paso", title="Desarrollo: mayor es mejor")
axes[1].set(ylabel="Log-loss", xlabel="Paso", title="Desarrollo: menor es mejor")
for ax in axes:
    ax.legend()
    ax.grid(alpha=.2)
fig.tight_layout()
plt.show()''')
md("""## Complementariedad e incertidumbre

`corrected` cuenta errores del base corregidos y `introduced` aciertos del base perdidos.
Discrepar no garantiza mejorar: la fila de la mezcla fija mide su efecto real.

En reserva se remuestrean **prompts completos**, con los mismos 3.000 remuestreos para
todos los modelos. Se calculan intervalos percentiles del 95 % de la diferencia frente
al base, para BA, macro-F1 y log-loss. BA/F1 positivas favorecen la variante;
log-loss negativa la favorece. No hay corrección por comparaciones múltiples.
Los intervalos no eliminan el sesgo de reutilizar desarrollo/reserva.
""")
code('''comparisons = result["comparisons_to_base"]
display(pd.DataFrame([{ "model": name, **{k: value[k] for k in
    ("corrected", "introduced", "both_wrong", "disagreement")}}
    for name, value in comparisons.items()]))

rows = []
for name, comparison in comparisons.items():
    for metric in ("balanced_accuracy", "macro_f1", "log_loss"):
        factor = 1 if metric == "log_loss" else 100
        interval = comparison.get("paired_prompt_ci95", {}).get(metric)
        rows.append(dict(model=name, metric=metric,
                         unit="nats" if factor == 1 else "pp",
                         difference=factor * comparison["delta"][metric],
                         ci95_low=None if interval is None else factor * interval[0],
                         ci95_high=None if interval is None else factor * interval[1]))
display(pd.DataFrame(rows).round(4))
if SPLIT == "dev":
    print("Intervalos pendientes: se publicarán para reserva tras la auditoría final.")''')
md("""## Evidencia y reproducibilidad

El JSON de cada partición registra hashes de predicciones y checkpoints, IDs verificados,
paso seleccionado y motivo de parada. `policy.json` fija las métricas, mezcla y bootstrap.
Las pruebas contrastan los cálculos con scikit-learn, comprueban remuestreo pareado,
reordenación de IDs/clases y rechazo de predicciones corruptas.
""")
code('''display(pd.DataFrame(result["evidence"]).T)
print("Política:", OUT / "policy.json")
print("Resultados completos:", folder / "results.json")''')
book = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "ml (venv)", "language": "python", "name": "ml"},
    "language_info": {"name": "python", "version": "3.12"},
})
path = ROOT / "notebooks/convergencia/qwen_diagnostico_metricas.ipynb"
nbf.write(book, path)
print(path)
