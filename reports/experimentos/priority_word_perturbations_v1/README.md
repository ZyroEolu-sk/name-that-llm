# Perturbaciones de palabras

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 3 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/comparacion_permutacion_omision.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| Permutación parcial de palabras | Control propio de la fuente | 27.77777777777778 | 1.8518518518518543 | -2.037037037037037 / 5.740740740740741 | 540 originales intactos; semilla 44; ModernBERT hasta meseta; control reutilizado comparable |
| Omisión parcial de palabras | Control propio de la fuente | 24.81481481481481 | -1.1111111111111098 | -4.444444444444445 / 2.2222222222222223 | 540 originales intactos; semilla 44; ModernBERT hasta meseta; control reutilizado comparable |
| Permutación de frases completas | Control propio de la fuente | 27.40740740740741 | 1.4814814814814892 | -2.037037037037037 / 4.814814814814816 | 540 originales intactos; semilla 44; ModernBERT hasta meseta; control reutilizado comparable |

## Evidencia original

- [outputs/priority_word_perturbations_v1/word_permutation/comparison.json](../../../outputs/priority_word_perturbations_v1/word_permutation/comparison.json).
- [outputs/priority_word_perturbations_v1/word_omission/comparison.json](../../../outputs/priority_word_perturbations_v1/word_omission/comparison.json).
- [outputs/priority_word_perturbations_v1/sentence_permutation/comparison.json](../../../outputs/priority_word_perturbations_v1/sentence_permutation/comparison.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
