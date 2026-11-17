# Qwen3-14B LoRA limpio / representaciones fit-only (27 bloques)

La familia de backbone es común, pero el baseline exacto cambia: media final, media8, PCA/logística, pooling o boosting. La columna modelo_base/control conserva la referencia de cada comparación.

| Campaña | Resultados | Comparaciones | Estado |
|---|---|---|---|
| [Augmentation sin GLM](augmentation_sin_glm/resultados.ipynb) | 0 | 0 | Pausado / interrumpido |
| [Boosting LLM](boosting_llm/resultados.ipynb) | 4 | 2 | Resultados registrados |
| [Diagnóstico de gradientes sin GLM](diagnostico_de_gradientes_sin_glm/resultados.ipynb) | 0 | 0 | Seguimiento; consultar estado vivo |
| [PCA Qwen](pca_qwen/resultados.ipynb) | 41 | 41 | Resultados registrados |
| [Qwen congelado + PCA: clasificadores](qwen_congelado_pca_clasificadores/resultados.ipynb) | 6 | 6 | Resultados registrados |
| [Qwen: LoRA nuevo](qwen_lora_nuevo/resultados.ipynb) | 3 | 3 | Resultados registrados |
| [Qwen: augmentation controlado 7.322](qwen_augmentation_controlado_7_322/resultados.ipynb) | 2 | 2 | Resultados registrados |
| [Qwen: capas / RepE](qwen_capas_repe/resultados.ipynb) | 27 | 27 | Resultados registrados |
| [Qwen: complementariedad](qwen_complementariedad/resultados.ipynb) | 9 | 10 | Resultados registrados |
| [Qwen: piloto multicapa 300 pasos](qwen_piloto_multicapa_300_pasos/resultados.ipynb) | 2 | 1 | Resultados registrados |
| [Qwen: umbrales por autor](qwen_umbrales_por_autor/resultados.ipynb) | 4 | 4 | Resultados registrados |
| [Referencia local: sorpresa](referencia_local_sorpresa/resultados.ipynb) | 3 | 3 | Resultados registrados |
| [Registro de ejecuciones y checkpoints](registro_de_ejecuciones_y_checkpoints/resultados.ipynb) | 0 | 0 | Detalle de ejecución; no implica resultado final |
