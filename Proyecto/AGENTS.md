# Name That LLM · Contexto para Codex

Este proyecto estudia cómo identificar qué modelo de lenguaje escribió un párrafo en inglés. El equipo ha combinado clasificadores en *ensembles* para competir en Kaggle y ha desarrollado un clasificador propio que combina un lector Qwen con señales de estilo. El trabajo más reciente se centra en continuar el entrenamiento del lector Qwen3-32B con un corpus equilibrado. Estado documentado al **3 de diciembre de 2026**. [Competición Name That LLM](https://www.kaggle.com/competitions/name-that-llm)

## Notebook general del proyecto

Usa exclusivamente celdas Markdown en `proyecto_general.ipynb`, el notebook de la raíz. Presenta las explicaciones, los cálculos y los resultados como texto, fórmulas o tablas dentro de esas celdas.

## Cómo usar este contexto en un workspace vacío

- En el nuevo workspace puedes copiar este archivo como `AGENTS.md` en la raíz para que Codex lo lea como instrucciones del proyecto. Si conservas el nombre `AGENTS2.md`, puedes empezar la sesión con «Lee AGENTS2.md y úsalo como contexto».
- Las rutas de esta guía son relativas al proyecto de origen y sirven para reconocer materiales a medida que lleguen. El último commit revisado, `7b37fb9` del 7 de noviembre, precede a varios de los trabajos descritos aquí. Entre ellos están los paquetes remotos de la raíz, los informes de resultados y el modelo final. Un clon de ese commit solo recupera una parte del proyecto.
- Empieza por los archivos que haya y por la tarea que pida el usuario. Al recibir un lote, identifica su experimento por el README o LEEME, el manifiesto, las columnas, los IDs y, cuando existan, las huellas SHA-256. Si falta un material necesario, indica cuál y para qué hace falta. Los informes y predicciones permiten analizar muchos resultados en CPU antes de disponer de pesos o GPU.

## Qué se predice y cómo se mide

Cada texto tiene un autor entre 18 modelos de las familias Claude, Gemini, GLM, GPT, Kimi y Qwen. El entrenamiento oficial contiene **2.699 respuestas a 150 prompts**. Hay 150 respuestas por modelo salvo `claude-fable-5`, que tiene 149. El CSV oficial tiene `id,prompt_id,text,model`. El test visible de Kaggle trae tres ejemplos con `id,text`. En la evaluación, Kaggle los sustituye por el test oculto. El notebook debe funcionar sin Internet y escribir `/kaggle/working/submission.parquet`, con las columnas `id,model` y una fila por ID del test recibido.

La métrica principal es **balanced accuracy** (BA), la media del *recall* de las 18 clases. Como varios modelos contestan al mismo prompt y los prompts del test son nuevos, la validación agrupa por pregunta. Ajusta vocabulario, proyecciones y parámetros de selección en la parte que corresponda a cada experimento. Conserva el texto original, incluida su puntuación. Usa el ID para alinear datos, predicciones y votos, y comprueba el orden de las 18 etiquetas antes de combinar matrices.

| Si el material menciona… | Qué partición o evidencia representa |
| --- | --- |
| OOF del baseline | Predicciones sobre los 2.699 oficiales, cada una obtenida fuera de su pliegue de entrenamiento. Cinco pliegues agrupados por prompt. |
| `Proyecto/data/splits/` y `remoto` a `remoto6` | Reparto por prompt con semilla 42. Hay 2.159 textos de entrenamiento y 540 de validación. |
| Reserva histórica de Target60, del experto de bytes y del modelo final | 540 oficiales de 30 prompts, con semilla 20261023. Solo 108 IDs coinciden con la validación de 540 de `Proyecto/`. Bytes y el modelo final dividen los otros 2.159 oficiales en 1.727 FIT (ajuste) y 432 DEV (desarrollo). |
| `dev.csv` de la raíz o de `remoto8/` | Son los mismos 432 IDs de DEV del modelo final. `remoto8` los usa como test de su propio protocolo. |
| Puntuación pública de Kaggle | Resultado de una versión concreta enviada al leaderboard. La ejecución sobre tres filas comprueba el funcionamiento. Para citar un score, identifica la versión y su registro. |

Al informar un resultado incluye partición, tamaño y, si el método usa contexto, cuántas respuestas por prompt estaban disponibles. Varias reservas históricas se han consultado repetidamente. Algunos checkpoints públicos vieron todo el entrenamiento oficial, lo que limita las conclusiones de una validación local de esos ensembles.

## Datos y primeros clasificadores

1. **Baseline y estilo.** Se empezó con TF-IDF de palabras y caracteres más SVM lineal. Obtuvo **30,706 % BA OOF** y **0,302 público** en Kaggle. Después se ensayaron NB-SVM, rasgos de estilo y puntuación, DeBERTa con LoRA, DoRA o ajuste del encoder, y combinaciones de clasificadores. Las entradas son `tools/`, `notebooks/benchmark.ipynb`, `notebooks/attribution_model.ipynb` y `notebooks/attribution_transformer.ipynb`.
2. **Registro de aumentos.** Se planificaron 901 respuestas para llegar a 200 por autor. El registro estricto documentó cero nuevas aceptadas en esa etapa. Por separado se generaron 50 respuestas con un agente configurado como Astra, con etiqueta experimental. El catálogo histórico `data/all_data.csv` reúne 2.699 oficiales y esas 50 respuestas con su procedencia. Añadirlas solo al ajuste elevó el *recall* de Astra del 46,67 % al 64,67 %, pero la BA global pasó del 30,706 % al 30,336 %. Se conservó el baseline. El catálogo se reconstruye con `tools/build_dataset.py`. Los recuentos y la comparación están en `reports/registry/` y `reports/augmentation/`.
3. **Entrega sintética v005_low.** Incluye 812 respuestas activas de 17 modelos, 56 prompts, procedencia por respuesta y 504 generaciones nuevas de Claude y GPT con razonamiento bajo solicitado. `evaluation_samples.csv` contiene 800 de las 812 filas de `active_samples.csv`. Elige uno de los dos CSV según el ensayo. Se excluyeron los sustitutos de GPT-5.5. Al reservar los 540 oficiales, usa `source_prompt_group` para excluir variantes de sus preguntas incluso si tienen otro `prompt_id`. Quedan 654 sintéticas para ajuste con la selección de evaluación, o 665 con la activa. El ensayo anterior, v004, dio 46,11 % en el control y 45,00 % con aumento. Para valorar v005 hace falta el informe de esa versión. [README de v005_low](data/augmentation/releases/v005_low/README.md)

## Ensembles de Kaggle y especialistas

| Hito | Resultado y alcance |
| --- | --- |
| ModernBERT + RoBERTa + TF-IDF/estilo + StyleDistance | **44,26 %** en la reserva histórica reutilizada (239/540) y **0,416 público**. [Registro del envío](reports/submissions/best-ensemble-result.json) |
| Target60 v5 | SVC de cuatro vistas con datos oficiales y públicos, combinado con Qwen3-14B, Qwen2.5-14B, DeBERTa, ModernBERT y Desklib. El SVC obtuvo **47,22 %** sobre 540 oficiales. El ensemble obtuvo **0,626 público**, envío `57571546`. [Registro de Target60](reports/submissions/target60-result.json) |
| Reliable Ensemble v1 y v2 | V1 añadió ATLAS en casos inciertos. V2 mezcló al 50 % el SVC original con el SVC `official12`, que pondera por 12 las muestras oficiales. En tres particiones, el SVC pasó de 46,43 % a 47,36 % de BA media. La v2 archivada obtuvo **0,632 público**, envío `57711301`. El registro final actualiza el estado preliminar pendiente. [Registro del envío evaluado](submissions/reliable_ensemble_v2/reports/submission.json) |

`notebooks/kaggle/` contiene los entrenamientos duales con LoRA, extensiones de estilo, auditorías de calibración, pruebas de coste de verosimilitud y constructores de notebooks sin conexión. `submissions/reliable_ensemble_v2/` conserva la copia exacta enviada en `archive/`, las fuentes editables, los adjuntos requeridos y los créditos. La puntuación de 0,632 corresponde a la copia archivada. [Guía de Reliable v2](submissions/reliable_ensemble_v2/README.md)

Se investigaron especialmente los errores **entre modelos de la misma familia**. La reproducción del ensemble público de Alex Chilton obtuvo **0,702 público** (envío `58480871`, según el LEEME del experto). Sobre esa línea se entrenó un especialista ByT5-base que lee bytes, con 16.701 textos externos y ejemplos oficiales de FIT, para intervenir en duelos Claude, GPT o Gemini. Con una respuesta disponible por pregunta, la BA del control local en la reserva pasó del **46,85 % al 48,52 %**. El intervalo del 95 % del cambio fue de −0,19 a +3,70 puntos y en DEV el cambio fue de −0,69 puntos. La comparación emparejada está en `experto_resultados.zip`, dentro de `experto_bytes_0702/resultados/comparacion.csv`. El notebook ejecutado es `01_resultado.ipynb`. [Descripción del experto](experto_bytes_0702/LEEME.md)

Otra variante, `notebooks/kaggle/sibling_typography/`, explora cómo decidir entre candidatos hermanos mediante verosimilitud y reglas sobre rayas y apóstrofos. Sus notas describen referencias de 0,716 y una reproducción V3 de 0,719. La puntuación de la variante tipográfica concreta queda por confirmar con su propio registro de envío.

## Del entrenamiento local a los paquetes remotos

En `Proyecto/`, el notebook 01 creó el reparto 2.159/540 y comparó Random Forest, SVM RBF y una red en PyTorch. Los notebooks 02 y 03 entrenaron Qwen2.5 con LoRA y obtuvieron **34,07 %** con 0.5B y **35,74 %** con 3B. Dentro de `Proyecto/remoto/` y `Proyecto/remoto2/` se preparó otra vía con Unsloth y ajuste directo de los dos últimos bloques de Qwen3.8-27B para generar la etiqueta de autor.

Los paquetes `remoto*` de la raíz del proyecto de origen experimentaron con Qwen2.5. Los tres informes disponibles en este workspace están en [experimentos/](experimentos/). Los resultados de la tabla son BA sobre los 540 textos de [validación](data/splits/val.csv).

| Paquete | Qué se probó | Resultado guardado |
| --- | --- | --- |
| `remoto/` | 32B con LoRA y el último token de la última capa | 213/540 (39,44 %), época 7. [Informe](experimentos/Qwen_last_layer_last_token/informe.ipynb) |
| `remoto2/` y `remoto3/` | 14B con ajuste directo de los últimos 2 y 8 bloques, respectivamente | Para 8 bloques, 159/540 (29,44 %) en la exportación de época 50. [Informe](experimentos/Qwen_fine_tuning/informe.ipynb) |
| `remoto5/` | 32B con LoRA y concatenación de ocho capas completas | 209/540 (38,70 %), época 50. [Informe](experimentos/Qwen_last_8_layers_last_token/informe.ipynb) |
| `remoto6/` | 32B con LoRA y una proyección PCA fija por cada una de las ocho capas | 221/540 (40,93 %), F1 macro 0,4110 |

Los informes de `resultados/remoto*/` reúnen métricas, predicciones, matrices de confusión y figuras. `resultados/explicaciones_validacion.html` permite explorar cómo cambia el margen entre autores al retirar fragmentos de una respuesta. Se puede consultar directamente al recibir el HTML.

`remoto8/` preparó la variante PCA para el **`train.csv` de la raíz, de 298.053 textos**. Se excluyeron 226 relacionados con preguntas de `dev.csv` y se separaron 238.228 para ajuste y 59.599 para validación interna. El paquete documenta una pérdida ponderada por clase y el protocolo para evaluar después los 432 de `dev.csv`. Su `data/manifest.json` identifica los CSV por hash. Esa preparación, el entrenamiento oficial de 2.699 y el CSV equilibrado siguiente tienen usos distintos.

## Modelo propio Qwen3-32B y punto de continuación

La implementación está en `modelo_final/entrenamiento_32b_tres_corpus/`. El lector usa Qwen3-32B con LoRA y hasta 384 tokens. Toma el último token válido de ocho capas y, con los PCA calibrados en los 1.727 FIT oficiales, reduce cada vector de 5.120 a 32 componentes. Las 256 coordenadas resultantes alimentan una cabeza individual de autor. Cuando el agrupador temático identifica respuestas relacionadas, la fusión añade contexto del grupo, rasgos de estilo y etiquetas gramaticales (POS). La decisión incorpora votos de un experto GLM y otro generativo de 8B, evidencia gaussiana para grupos y vetos tipográficos. Se evalúa con 1, 2, 3 o 18 respuestas disponibles por pregunta. [Diagrama de arquitectura](modelo_final/arquitectura_modelo.svg)

| Etapa | Datos, estado y resultado |
| --- | --- |
| Primeras 10 épocas | **44.447 pasajes por época**. Se usaron 1.727 oficiales de FIT y 42.720 externos seleccionados de Open Pool (Carrot), el corpus de Dahal y el suplemento GLM/Kimi de Miranda. `datos/procedencia.csv` recoge fuente, licencia y huella de los textos. El checkpoint incluido llega al **paso 444.470**. La BA en DEV fue **53,01 / 51,62 / 49,31 / 52,08 %** para 1 / 2 / 3 / 18 respuestas disponibles. |
| Otra ejecución histórica | `modelo_final/resultados2/` llegó al **paso 577.811**, equivalente a 13 épocas del corpus de 44.447. Sus BA en los mismos escenarios fueron **52,55 / 52,78 / 50,46 / 51,62 %**. |
| Continuación preparada | El nuevo `datos/train_ampliado.csv` contiene **64.908 pasajes, 3.606 por cada uno de los 18 autores**. Se filtraron longitudes y coincidencias con preguntas reservadas, y se equilibraron las clases con semilla 44. Las revisiones están en `modelo_final/revision_longitudes_train.csv` y `revision_balance_train.csv`. La receta parte del paso 444.470 y prevé terminar la época 11 en el **509.378**, con dropout LoRA de 0,2. Quedan por acreditar la ejecución sobre este CSV y la evaluación del test interno de 540. |

Para continuar esa línea, toma **la carpeta actualizada** junto con su `datos/` y `resultados/progreso.pt`. El ZIP histórico `entrenamiento_32b_tres_corpus.zip` es anterior al nuevo CSV y carece del checkpoint de continuación. `progreso.pt` guarda el estado para reanudar, `lecturas.pt` los vectores y `modelo_final.pt` los componentes para evaluar. Los pesos base requieren su revisión fijada de Qwen y una GPU NVIDIA con BF16. El manual estima 75–80 GB de disco libres al partir de una caché vacía. [Manual de entrenamiento y evaluación](modelo_final/entrenamiento_32b_tres_corpus/LEEME.md)

Desde esa carpeta, `python entrenar.py --epocas 11` y el notebook `13_entrenar_modelo_final.ipynb` son dos entradas al mismo entrenamiento. Una vez disponible el modelo que se quiera medir, `python evaluar_test.py` carga `datos/test.parquet` y las señales precalculadas para esos 540 IDs. El resultado que permite cerrar esa evaluación es `resultados/test/metricas_test.csv`, acompañado por las predicciones y el desglose por autor.
