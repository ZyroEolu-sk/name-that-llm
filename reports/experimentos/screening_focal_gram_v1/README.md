# Focal / Gram

Focal y Gram no alcanzan +1 pp en desarrollo para ampliar.

Estado: resultados registrados. Las 5 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/bert/modernbert_base/modernbert_focal_gram/piloto_focal_gram.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| ce_smooth | ce_smooth | 25.925925925925924 | 0.0 | 0.0 / 0.0 | Reserva histórica 540; exploratoria |
| ce | ce_smooth | 23.703703703703706 | -2.2222222222222197 | -7.037037037037037 / 2.5925925925925926 | Reserva histórica 540; exploratoria |
| focal2 | ce | 26.851851851851848 | 3.1481481481481444 | -0.7407407407407406 / 7.222222222222223 | Reserva histórica 540; exploratoria |
| capacity32 | ce_smooth | 25.740740740740737 | -0.18518518518518823 | -3.888888888888889 / 3.5185185185185186 | Reserva histórica 540; exploratoria |
| gram32 | ce_smooth | 26.111111111111107 | 0.18518518518518268 | -3.518518518518518 / 3.703703703703704 | Reserva histórica 540; exploratoria |

## Evidencia original

- [outputs/screening_focal_gram_v1/results.json](../../../outputs/screening_focal_gram_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
