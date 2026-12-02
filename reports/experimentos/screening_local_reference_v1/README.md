# Sorpresa local

Añadir sorpresa aporta +0,56 pp en reserva, con intervalo que incluye cero.

Estado: resultados registrados. Las 3 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/referencia_local_sorpresa/piloto_referencia_local.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| qwen_pca | Qwen congelado PCA + logística | 36.29629629629629 | 0.0 | 0.0 / 0.0 | Reserva histórica 540; exploratoria |
| surprise | Qwen congelado PCA + logística | 18.333333333333336 | -17.96296296296296 | -22.777777777777775 / -12.777777777777782 | Reserva histórica 540; exploratoria |
| qwen_pca_surprise | Qwen congelado PCA + logística | 36.851851851851855 | 0.5555555555555591 | -1.481481481481478 / 2.7777777777777732 | Reserva histórica 540; exploratoria |

## Evidencia original

- [outputs/screening_local_reference_v1/results.json](../../../outputs/screening_local_reference_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
