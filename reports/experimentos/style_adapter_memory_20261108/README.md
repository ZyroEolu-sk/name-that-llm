# Qwen congelado + ramas

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 2 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/research_20261108/transformer_style_memory.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| linguistic | Control propio de la fuente | 46.60493827160494 | -0.3086419753086322 | -1.112654320987654 / 0.4938271604938274 | 540 originales; desarrollo interno no independiente |
| memory | Control propio de la fuente | 46.11111111111111 | -0.8024691358024638 | -1.7283950617283952 / 0.1234567901234569 | 540 originales; desarrollo interno no independiente |

## Evidencia original

- [outputs/style_adapter_memory_20261108/training_results/comparison.json](../../../outputs/style_adapter_memory_20261108/training_results/comparison.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
