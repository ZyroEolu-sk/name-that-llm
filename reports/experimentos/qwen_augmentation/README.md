# Qwen augmentation

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 2 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| v004 | Control propio de la fuente | 44.99999999999999 | -1.1111111111111185 | -4.814814814814815 / 2.592592592592593 | 540 originales; una semilla |
| v005 low | Control propio de la fuente | 47.592592592592595 | 1.2962962962962898 | -2.037037037037037 / 4.62962962962963 | 540 originales; una semilla |

## Evidencia original

- [outputs/augmentation_v004/kaggle_v3_results/comparison.json](../../../outputs/augmentation_v004/kaggle_v3_results/comparison.json).
- [outputs/augmentation_v005_low/kaggle_results/comparison.json](../../../outputs/augmentation_v005_low/kaggle_results/comparison.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
