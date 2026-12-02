# Boosting LLM

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 2 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/boosting_llm_lora.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| boost_selected | base_qwen14 | 37.592592592592595 | 2.4074074074074083 |  /  | Reserva histórica540, exploratoria |
| independent_selected | base_qwen14 | 36.85185185185185 | 1.6666666666666607 |  /  | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/llm_boosting_v1/results.json](../../../outputs/llm_boosting_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
