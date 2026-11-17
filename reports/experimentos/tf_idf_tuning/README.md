# TF-IDF tuning

No mejoró los folds de confirmación; no promover la receta.

Estado: resultados registrados. Las 1 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/baselines/tfidf_tuning.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.html)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| Ajustar C y peso de palabras | Control propio de la fuente | 31.00372856077554 | 0.2977877206065127 |  /  | OOF incluye fold de selección; no confirmación independiente |

## Evidencia original

- [notebooks/artifacts/tfidf_tuning/run/metrics.json](../../../notebooks/artifacts/tfidf_tuning/run/metrics.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
