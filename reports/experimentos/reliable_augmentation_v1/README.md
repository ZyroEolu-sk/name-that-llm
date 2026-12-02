# SVC de dominio

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 3 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| official4 | Control propio de la fuente | 47.11366538952746 | 0.6811409110259736 | -0.062442476476731 / 1.4370064718451745 | 3 particiones usadas para elegir candidato |
| official12 | Control propio de la fuente | 47.36270753512133 | 0.9301830566198432 | 0.0718678813889551 / 1.7255579064255016 | 3 particiones usadas para elegir candidato |
| official4_domain | Control propio de la fuente | 46.868880374627494 | 0.4363558961260172 | -0.3154642763902185 / 1.1855960760506037 | 3 particiones usadas para elegir candidato |

## Evidencia original

- [outputs/reliable_augmentation_v1/domain_artifacts/domain_svc/experiment_report.json](../../../outputs/reliable_augmentation_v1/domain_artifacts/domain_svc/experiment_report.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
