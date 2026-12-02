# PCA Qwen

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 41 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/pca_qwen/qwen_pca_angulos_fc.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| last_mean_fc | last_mean_fc | 38.33333333333333 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last_spectrum_fc | last_mean_fc | 10.555555555555555 | -27.77777777777778 | -31.851851851851855 / -23.703703703703706 | Reserva histórica540, exploratoria |
| last_geometry_fc | last_mean_fc | 28.14814814814815 | -10.185185185185187 | -13.888888888888888 / -6.481481481481483 | Reserva histórica540, exploratoria |
| last_fused_fc | last_mean_fc | 38.888888888888886 | 0.5555555555555536 | -1.851851851851852 / 2.9629629629629632 | Reserva histórica540, exploratoria |
| last_angular_fc | last_mean_fc | 31.296296296296294 | -7.037037037037042 | -10.370370370370368 / -3.703703703703703 | Reserva histórica540, exploratoria |
| last_mean_neighbors | last_mean_neighbors | 33.14814814814815 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last_centered_neighbors | last_mean_neighbors | 33.333333333333336 | 0.18518518518518268 | -2.2222222222222223 / 2.407407407407408 | Reserva histórica540, exploratoria |
| last_local_neighbors | last_mean_neighbors | 30.185185185185187 | -2.962962962962962 | -7.407407407407408 / 1.296296296296296 | Reserva histórica540, exploratoria |
| last_linear_normalized_mean | last_linear_normalized_mean | 37.222222222222214 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last_linear_normalized_pca | last_linear_normalized_mean | 38.148148148148145 | 0.9259259259259245 | -2.407407407407408 / 4.074074074074074 | Reserva histórica540, exploratoria |
| last_pca_fc | last_mean_fc | 36.851851851851855 | -1.4814814814814836 | -4.2592592592592595 / 1.2962962962962958 | Reserva histórica540, exploratoria |
| last_residual_fc | last_mean_fc | 24.629629629629633 | -13.703703703703706 | -17.777777777777775 / -10.185185185185182 | Reserva histórica540, exploratoria |
| last_pca_neighbors | last_centered_neighbors | 33.518518518518526 | 0.18518518518518823 | -0.925925925925926 / 1.296296296296296 | Reserva histórica540, exploratoria |
| last4_mean_fc | last4_mean_fc | 39.25925925925926 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last4_spectrum_fc | last4_mean_fc | 16.48148148148148 | -22.77777777777778 | -27.59722222222223 / -18.14814814814815 | Reserva histórica540, exploratoria |
| last4_geometry_fc | last4_mean_fc | 28.703703703703702 | -10.555555555555557 | -15.0 / -6.481481481481483 | Reserva histórica540, exploratoria |
| last4_fused_fc | last4_mean_fc | 37.96296296296296 | -1.2962962962962954 | -3.703703703703704 / 1.1111111111111112 | Reserva histórica540, exploratoria |
| last4_angular_fc | last4_mean_fc | 27.4074074074074 | -11.851851851851853 | -16.666666666666664 / -7.037037037037037 | Reserva histórica540, exploratoria |
| last4_mean_neighbors | last4_mean_neighbors | 35.0 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last4_centered_neighbors | last4_mean_neighbors | 31.851851851851855 | -3.1481481481481444 | -5.555555555555556 / -0.7407407407407408 | Reserva histórica540, exploratoria |
| last4_local_neighbors | last4_mean_neighbors | 30.370370370370363 | -4.629629629629628 | -7.222222222222221 / -1.851851851851852 | Reserva histórica540, exploratoria |
| last4_linear_normalized_mean | last4_linear_normalized_mean | 36.29629629629629 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last4_linear_normalized_pca | last4_linear_normalized_mean | 37.222222222222214 | 0.9259259259259245 | -1.851851851851851 / 3.703703703703704 | Reserva histórica540, exploratoria |
| last4_pca_fc | last4_mean_fc | 37.962962962962955 | -1.2962962962962954 | -4.2592592592592595 / 1.6666666666666667 | Reserva histórica540, exploratoria |
| last4_residual_fc | last4_mean_fc | 23.7037037037037 | -15.555555555555555 | -20.925925925925927 / -10.185185185185183 | Reserva histórica540, exploratoria |
| last4_pca_neighbors | last4_centered_neighbors | 32.77777777777778 | 0.9259259259259245 | -0.18518518518518517 / 2.037037037037037 | Reserva histórica540, exploratoria |
| last4_trajectory_fc | last4_mean_fc | 15.37037037037037 | -23.88888888888889 | -29.444444444444436 / -18.703703703703702 | Reserva histórica540, exploratoria |
| last4_fused_trajectory_fc | last4_fused_fc | 38.7037037037037 | 0.7407407407407363 | -1.1111111111111112 / 2.592592592592593 | Reserva histórica540, exploratoria |
| many8_mean_fc | many8_mean_fc | 41.85185185185185 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| many8_spectrum_fc | many8_mean_fc | 14.074074074074073 | -27.77777777777778 | -32.59259259259259 / -22.96296296296296 | Reserva histórica540, exploratoria |
| many8_geometry_fc | many8_mean_fc | 25.555555555555554 | -16.296296296296298 | -20.18518518518518 / -12.407407407407407 | Reserva histórica540, exploratoria |
| many8_fused_fc | many8_mean_fc | 42.03703703703703 | 0.18518518518518823 | -4.074074074074074 / 4.2592592592592595 | Reserva histórica540, exploratoria |
| many8_angular_fc | many8_mean_fc | 25.370370370370377 | -16.48148148148148 | -20.925925925925927 / -12.222222222222221 | Reserva histórica540, exploratoria |
| many8_mean_neighbors | many8_mean_neighbors | 24.444444444444446 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| many8_centered_neighbors | many8_mean_neighbors | 21.666666666666668 | -2.7777777777777763 | -5.740740740740741 / 0.3703703703703701 | Reserva histórica540, exploratoria |
| many8_local_neighbors | many8_mean_neighbors | 26.481481481481485 | 2.03703703703704 | -1.6666666666666663 / 5.740740740740741 | Reserva histórica540, exploratoria |
| many8_linear_normalized_mean | many8_linear_normalized_mean | 41.85185185185185 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| many8_linear_normalized_pca | many8_linear_normalized_mean | 37.77777777777778 | -4.074074074074074 | -7.407407407407404 / -0.925925925925926 | Reserva histórica540, exploratoria |
| many8_pca_fc | many8_mean_fc | 36.48148148148148 | -5.37037037037037 | -9.444444444444446 / -1.2962962962962958 | Reserva histórica540, exploratoria |
| many8_residual_fc | many8_mean_fc | 30.925925925925917 | -10.925925925925927 | -14.814814814814811 / -7.037037037037037 | Reserva histórica540, exploratoria |
| many8_pca_neighbors | many8_centered_neighbors | 25.370370370370377 | 3.7037037037037033 | 0.925925925925926 / 6.666666666666667 | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/pca_qwen_lora_v1/results.json](../../../outputs/pca_qwen_lora_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
