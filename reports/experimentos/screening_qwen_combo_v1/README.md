# Qwen multicapa

Atención8 no mejora a media8 en este piloto de 300 pasos; no alcanzó convergencia.

Estado: resultados registrados. Las 1 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/qwen_piloto_multicapa_300_pasos/piloto_qwen_multicapa_pooling.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| many8_pool | many8_mean | 36.29629629629629 | -3.1481481481481444 | -7.222222222222221 / 0.925925925925926 | Reserva histórica 540; exploratoria |

## Evidencia original

- [outputs/screening_qwen_combo_v1/results.json](../../../outputs/screening_qwen_combo_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
