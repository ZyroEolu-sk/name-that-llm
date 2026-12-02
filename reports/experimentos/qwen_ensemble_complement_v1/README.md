# Complementariedad Qwen

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 19 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/diagnostico_de_metricas/qwen_diagnostico_metricas.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| historical_qwen_pair_plus_clean_base | historical_qwen_pair | 48.14814814814816 | -1.8518518518518545 | -3.5185185185185155 / -0.3703703703703709 | Reserva histórica540, exploratoria |
| historical_qwen_pair_plus_attention_pool | historical_qwen_pair | 50.18518518518519 | 0.18518518518517713 | -1.6666666666666663 / 2.037037037037037 | Reserva histórica540, exploratoria |
| historical_qwen_pair_plus_rdrop | historical_qwen_pair | 48.51851851851852 | -1.4814814814814947 | -3.1481481481481444 / -0.18518518518518268 | Reserva histórica540, exploratoria |
| historical_qwen_pair_plus_pool_and_rdrop | historical_qwen_pair | 49.25925925925927 | -0.7407407407407474 | -2.4074074074074137 / 0.7407407407407474 | Reserva histórica540, exploratoria |
| historical_qwen_pair_plus_attention_pool | historical_qwen_pair_plus_clean_base | 50.18518518518519 | 2.037037037037032 | 0.5555555555555425 / 3.703703703703709 | Reserva histórica540, exploratoria |
| historical_qwen_pair_plus_rdrop | historical_qwen_pair_plus_clean_base | 48.51851851851852 | 0.3703703703703598 | -1.1111111111110963 / 1.8518518518518545 | Reserva histórica540, exploratoria |
| historical_qwen_pair_plus_pool_and_rdrop | historical_qwen_pair_plus_clean_base | 49.25925925925927 | 1.1111111111111072 | -0.37037037037036535 / 2.592592592592596 | Reserva histórica540, exploratoria |
| attention_pool | historical_qwen_pair | 38.7037037037037 | -11.29629629629631 | -14.814814814814808 / -7.777777777777772 | Reserva histórica540, exploratoria |
| rdrop | historical_qwen_pair | 36.2962962962963 | -13.703703703703713 | -17.962962962962965 / -9.444444444444445 | Reserva histórica540, exploratoria |
| clean_boosting_plus_clean_base | clean_boosting | 37.22222222222222 | -0.3703703703703709 | -1.2962962962962954 / 0.5555555555555536 | Reserva histórica540, exploratoria |
| clean_boosting_plus_attention_pool | clean_boosting | 38.51851851851851 | 0.9259259259259189 | -0.9259259259259189 / 2.7777777777777732 | Reserva histórica540, exploratoria |
| clean_boosting_plus_rdrop | clean_boosting | 37.77777777777778 | 0.18518518518518268 | -1.1111111111111127 / 1.4814814814814836 | Reserva histórica540, exploratoria |
| clean_boosting_plus_pool_and_rdrop | clean_boosting | 38.88888888888889 | 1.2962962962962954 | -5.551115123125783e-15 / 2.7777777777777732 | Reserva histórica540, exploratoria |
| clean_boosting_plus_attention_pool | clean_boosting_plus_clean_base | 38.51851851851851 | 1.2962962962962898 | -0.7407407407407418 / 3.333333333333327 | Reserva histórica540, exploratoria |
| clean_boosting_plus_rdrop | clean_boosting_plus_clean_base | 37.77777777777778 | 0.5555555555555536 | -0.7407407407407363 / 1.8518518518518545 | Reserva histórica540, exploratoria |
| clean_boosting_plus_pool_and_rdrop | clean_boosting_plus_clean_base | 38.88888888888889 | 1.6666666666666663 | 0.0 / 3.3333333333333326 | Reserva histórica540, exploratoria |
| attention_pool | clean_boosting | 38.7037037037037 | 1.1111111111111072 | -2.962962962962962 / 5.185185185185187 | Reserva histórica540, exploratoria |
| rdrop | clean_boosting | 36.2962962962963 | -1.2962962962962954 | -4.07407407407408 / 1.6666666666666663 | Reserva histórica540, exploratoria |
| pool_rdrop_50_50 | attention_pool | 40.0 | 1.296296296296301 | -0.7407407407407418 / 3.1481481481481497 | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/qwen_ensemble_complement_v1/results.json](../../../outputs/qwen_ensemble_complement_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
