# TF-IDF + generaciones

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 5 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/baselines/benchmark_ampliacion_datos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| astra | Control propio de la fuente | 30.33557046979865 | -0.3703703703703709 | -1.037037037037037 / 0.2592592592592589 | 5 folds agrupados; OOF |
| codex_v002 | Control propio de la fuente | 30.29803629132488 | -0.4079045488441457 | -1.3703703703703705 / 0.4814814814814815 | 5 folds agrupados; OOF |
| claude_code_v002 | Control propio de la fuente | 30.669400944568732 | -0.036539895600296 | -0.8888888888888888 / 0.8518518518518519 | 5 folds agrupados; OOF |
| combined_v002 | Control propio de la fuente | 30.96569724086502 | 0.2597564006959985 | -0.8143238876460355 / 1.3353288742790177 | 5 folds agrupados; OOF |
| improved_classes_v002 | Control propio de la fuente | 30.742232165050957 | 0.0362913248819318 | -0.8518518518518517 / 0.8888888888888887 | 5 folds agrupados; OOF |

## Evidencia original

- [outputs/astra_augmentation/metrics.json](../../../outputs/astra_augmentation/metrics.json).
- [outputs/codex_v002_augmentation/metrics.json](../../../outputs/codex_v002_augmentation/metrics.json).
- [outputs/claude_code_v002_augmentation/metrics.json](../../../outputs/claude_code_v002_augmentation/metrics.json).
- [outputs/combined_v002_augmentation/metrics.json](../../../outputs/combined_v002_augmentation/metrics.json).
- [outputs/improved_classes_v002_augmentation/metrics.json](../../../outputs/improved_classes_v002_augmentation/metrics.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
