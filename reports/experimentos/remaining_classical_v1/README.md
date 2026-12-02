# Clasificadores clásicos

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 6 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| adaboost | Qwen congelado PCA + logística | 19.259259259259256 | -17.037037037037038 | -21.296296296296294 / -12.777777777777777 | Reserva histórica 540; exploratoria |
| catboost | Qwen congelado PCA + logística | 32.03703703703703 | -4.259259259259263 | -7.962962962962955 / -0.3703703703703709 | Reserva histórica 540; exploratoria |
| lightgbm | Qwen congelado PCA + logística | 31.11111111111111 | -5.185185185185182 | -8.888888888888886 / -1.2962962962962954 | Reserva histórica 540; exploratoria |
| logistic | Qwen congelado PCA + logística | 36.29629629629629 | 0.0 | 0.0 / 0.0 | Reserva histórica 540; exploratoria |
| xgboost | Qwen congelado PCA + logística | 29.074074074074076 | -7.222222222222219 | -11.111111111111116 / -2.962962962962956 | Reserva histórica 540; exploratoria |
| pair_specialists | Qwen congelado PCA + logística | 35.18518518518518 | -1.1111111111111072 | -2.4074074074074083 / 0.18518518518518268 | Reserva histórica 540; exploratoria |

## Evidencia original

- [outputs/remaining_classical_v1/results.json](../../../outputs/remaining_classical_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
