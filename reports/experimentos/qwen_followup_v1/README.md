# Qwen capas y RepE

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 27 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/qwen_capas_contrastes_interpretacion.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| control_eight_linear | control_eight_linear | 41.85185185185185 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| layer_2_linear | control_eight_linear | 35.925925925925924 | -5.925925925925924 | -10.000000000000002 / -1.8518518518518514 | Reserva histórica540, exploratoria |
| without_2_linear | control_eight_linear | 39.62962962962963 | -2.2222222222222197 | -5.555555555555556 / 1.2962962962962958 | Reserva histórica540, exploratoria |
| layer_4_linear | control_eight_linear | 37.22222222222222 | -4.629629629629628 | -7.777777777777778 / -1.4814814814814814 | Reserva histórica540, exploratoria |
| without_4_linear | control_eight_linear | 38.14814814814815 | -3.7037037037037033 | -7.226851851851851 / -0.1851851851851847 | Reserva histórica540, exploratoria |
| layer_6_linear | control_eight_linear | 36.85185185185185 | -4.999999999999999 | -9.074074074074073 / -0.7407407407407413 | Reserva histórica540, exploratoria |
| without_6_linear | control_eight_linear | 40.0 | -1.851851851851849 | -4.814814814814815 / 1.1111111111111107 | Reserva histórica540, exploratoria |
| layer_8_linear | control_eight_linear | 34.444444444444436 | -7.4074074074074066 | -11.111111111111109 / -3.888888888888889 | Reserva histórica540, exploratoria |
| without_8_linear | control_eight_linear | 38.148148148148145 | -3.7037037037037033 | -6.481481481481481 / -0.9212962962962791 | Reserva histórica540, exploratoria |
| layer_12_linear | control_eight_linear | 36.851851851851855 | -4.999999999999999 | -7.962962962962962 / -2.037037037037037 | Reserva histórica540, exploratoria |
| without_12_linear | control_eight_linear | 38.888888888888886 | -2.962962962962962 | -6.111111111111112 / 0.18518518518518517 | Reserva histórica540, exploratoria |
| layer_16_linear | control_eight_linear | 36.11111111111111 | -5.7407407407407405 | -8.893518518518517 / -2.5925925925925926 | Reserva histórica540, exploratoria |
| without_16_linear | control_eight_linear | 39.629629629629626 | -2.2222222222222197 | -5.0 / 0.5555555555555556 | Reserva histórica540, exploratoria |
| layer_20_linear | control_eight_linear | 40.555555555555564 | -1.2962962962962954 | -3.888888888888889 / 1.296296296296296 | Reserva histórica540, exploratoria |
| without_20_linear | control_eight_linear | 42.03703703703703 | 0.18518518518518823 | -2.7777777777777777 / 3.148148148148148 | Reserva histórica540, exploratoria |
| layer_24_linear | control_eight_linear | 36.481481481481474 | -5.37037037037037 | -9.074074074074073 / -2.037037037037037 | Reserva histórica540, exploratoria |
| without_24_linear | control_eight_linear | 36.29629629629629 | -5.555555555555553 | -8.518518518518519 / -2.5925925925925926 | Reserva histórica540, exploratoria |
| learned_layer_mix | control_eight_linear | 40.0 | -1.851851851851849 | -4.814814814814816 / 1.4814814814814814 | Reserva histórica540, exploratoria |
| layer_dropout | control_eight_linear | 37.592592592592595 | -4.259259259259257 | -7.777777777777778 / -0.925925925925926 | Reserva histórica540, exploratoria |
| supervised_bottleneck | control_eight_linear | 34.81481481481482 | -7.037037037037036 | -10.37037037037037 / -3.8888888888888884 | Reserva histórica540, exploratoria |
| shared_pca_32_linear | control_eight_linear | 27.22222222222222 | -14.629629629629632 | -18.33333333333333 / -11.296296296296296 | Reserva histórica540, exploratoria |
| shared_pca_128_linear | control_eight_linear | 37.77777777777778 | -4.074074074074074 | -7.407407407407404 / -0.925925925925926 | Reserva histórica540, exploratoria |
| shared_pca_144_linear | control_eight_linear | 37.03703703703704 | -4.814814814814817 | -7.962962962962962 / -1.6666666666666667 | Reserva histórica540, exploratoria |
| separate_pca_32_linear | shared_pca_32_linear | 19.814814814814813 | -7.407407407407404 | -11.296296296296294 / -3.703703703703704 | Reserva histórica540, exploratoria |
| separate_pca_128_linear | shared_pca_128_linear | 28.518518518518515 | -9.259259259259256 | -12.77777777777778 / -5.740740740740742 | Reserva histórica540, exploratoria |
| repe_contrast_pca_linear | contrast_mean_linear | 31.11111111111111 | -0.3703703703703709 | -3.888888888888889 / 3.148148148148148 | Reserva histórica540, exploratoria |
| contrast_mean_linear | control_eight_linear | 31.48148148148148 | -10.370370370370368 | -14.259259259259258 / -6.666666666666667 | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/qwen_followup_v1/cpu/results.json](../../../outputs/qwen_followup_v1/cpu/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
