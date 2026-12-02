# PCA ModernBERT

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 24 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/pca_angulos_fc.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| last_mean_fc | last_mean_fc | 27.777777777777775 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last_spectrum_fc | last_mean_fc | 16.11111111111111 | -11.666666666666666 | -15.185185185185185 / -8.148148148148145 | Reserva histórica540, exploratoria |
| last_geometry_fc | last_mean_fc | 27.22222222222222 | -0.5555555555555591 | -1.851851851851852 / 0.7407407407407407 | Reserva histórica540, exploratoria |
| last_fused_fc | last_mean_fc | 27.59259259259259 | -0.18518518518518823 | -1.4814814814814814 / 0.925925925925926 | Reserva histórica540, exploratoria |
| last_angular_fc | last_mean_fc | 27.592592592592595 | -0.18518518518518823 | -1.851851851851852 / 1.4814814814814814 | Reserva histórica540, exploratoria |
| last_mean_neighbors | last_mean_neighbors | 27.222222222222225 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last_centered_neighbors | last_mean_neighbors | 27.407407407407412 | 0.18518518518518823 | -0.37037037037037035 / 0.925925925925926 | Reserva histórica540, exploratoria |
| last_local_neighbors | last_mean_neighbors | 27.59259259259259 | 0.3703703703703709 | -0.5555555555555555 / 1.4814814814814814 | Reserva histórica540, exploratoria |
| last_pca_fc | last_mean_fc | 28.14814814814815 | 0.3703703703703709 | -0.5555555555555555 / 1.2962962962962965 | Reserva histórica540, exploratoria |
| last_residual_fc | last_mean_fc | 24.25925925925926 | -3.518518518518521 | -6.296296296296296 / -0.925925925925926 | Reserva histórica540, exploratoria |
| last_pca_neighbors | last_centered_neighbors | 27.592592592592595 | 0.18518518518518268 | 0.0 / 0.5555555555555555 | Reserva histórica540, exploratoria |
| last4_mean_fc | last4_mean_fc | 26.666666666666668 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last4_spectrum_fc | last4_mean_fc | 25.0 | -1.6666666666666663 | -4.814814814814816 / 1.6666666666666667 | Reserva histórica540, exploratoria |
| last4_geometry_fc | last4_mean_fc | 27.962962962962962 | 1.2962962962962954 | 0.0 / 2.592592592592593 | Reserva histórica540, exploratoria |
| last4_fused_fc | last4_mean_fc | 27.22222222222222 | 0.5555555555555536 | -0.925925925925926 / 2.037037037037037 | Reserva histórica540, exploratoria |
| last4_angular_fc | last4_mean_fc | 27.59259259259259 | 0.9259259259259245 | -0.925925925925926 / 2.9629629629629624 | Reserva histórica540, exploratoria |
| last4_mean_neighbors | last4_mean_neighbors | 27.777777777777786 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last4_centered_neighbors | last4_mean_neighbors | 27.777777777777786 | 0.0 | 0.0 / 0.0 | Reserva histórica540, exploratoria |
| last4_local_neighbors | last4_mean_neighbors | 28.148148148148145 | 0.3703703703703709 | -0.5555555555555556 / 1.2962962962962965 | Reserva histórica540, exploratoria |
| last4_pca_fc | last4_mean_fc | 27.222222222222225 | 0.5555555555555536 | -0.37037037037037035 / 1.6666666666666667 | Reserva histórica540, exploratoria |
| last4_residual_fc | last4_mean_fc | 23.888888888888886 | -2.7777777777777763 | -5.0 / -0.5555555555555556 | Reserva histórica540, exploratoria |
| last4_pca_neighbors | last4_centered_neighbors | 28.33333333333334 | 0.5555555555555536 | 0.0 / 1.1111111111111112 | Reserva histórica540, exploratoria |
| last4_trajectory_fc | last4_mean_fc | 23.703703703703706 | -2.962962962962962 | -6.111111111111111 / 0.3703703703703704 | Reserva histórica540, exploratoria |
| last4_fused_trajectory_fc | last4_fused_fc | 27.4074074074074 | 0.18518518518518823 | -1.2962962962962965 / 1.6666666666666667 | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/pca_geometry_v1/results.json](../../../outputs/pca_geometry_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
