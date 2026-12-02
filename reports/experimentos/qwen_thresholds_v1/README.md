# Umbrales

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 4 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/diagnostico_de_metricas/qwen_diagnostico_metricas.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| base + umbrales | base | 35.18518518518518 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| attention_pool + umbrales | attention_pool | 39.25925925925926 | 0.5555555555555591 | -0.92592592592593 / 2.2222222222222197 | Reserva histórica540, exploratoria |
| rdrop + umbrales | rdrop | 37.77777777777778 | 1.481481481481478 | -0.18518518518518268 / 3.1481481481481497 | Reserva histórica540, exploratoria |
| pool_rdrop_50_50 + umbrales | pool_rdrop_50_50 | 40.0 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/qwen_thresholds_v1/results.json](../../../outputs/qwen_thresholds_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
