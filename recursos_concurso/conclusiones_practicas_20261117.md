# Conclusiones prácticas para Name That LLM

Notas del 17 de noviembre de 2026. La prioridad es mejorar la clasificación con comparaciones que separen el efecto de los datos, el entrenamiento y la inferencia. Los corpus guardados son candidatos; conservarlos no los incorpora al entrenamiento.

## Entrenar con más textos no garantiza mejorar

Nuestro piloto Qwen de 300 pasos obtuvo 39,44 % de balanced accuracy en la reserva con el control, 35,37 % con augmentation natural y 35,74 % con augmentation equilibrado. Los intervalos de las diferencias incluyen cero y los ajustes alcanzaron el límite de pasos sin demostrar convergencia. No hubo mejora demostrada en este piloto; tampoco demuestra que cualquier augmentation sea inútil. Desarrollo ya daba resultados inferiores al control, por lo que la reserva no debe usarse para elegir una nueva receta.

Fuente: [resultados propios](../reports/experimentos/augmentation_effect_v1/augmentation_effect_results_20261116.json).

## La alternativa de entrenar en dos etapas

Nishant Dahal propone aprender primero con textos externos y ajustar después solo con los originales. Comunica que Qwen3-14B pasó de 56,9 % a 61,1 % en validación por prompt al cambiar el corpus externo, manteniendo la receta. Su ensemble pasó de 0,592 a 0,620 en Kaggle, pero también cambió miembros y corrigió el tokenizador; ese salto no mide únicamente el efecto de las dos etapas.

Su notebook documenta que mezclar externos durante la segunda etapa, añadir más épocas, promediar semillas y usar un combinador entrenado no le ayudó. Son resultados de su configuración, no prohibiciones generales. El notebook publicado ejecuta inferencia y explica el entrenamiento; no debe confundirse con un entrenador completo.

Una comparación futura útil sería control con originales frente a mezcla y frente a externos primero/originales después, con el mismo backbone, partición, inicialización y presupuesto predefinido. Registrar tanto pasos como tokens y exposición a originales: igualar pasos no iguala todas esas cantidades. Elegir la receta en desarrollo y conservar una evaluación final separada. Esta propuesta no inicia una campaña nueva.

Fuente: [Two-stage LoRA, part two](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two), [copia consultada](../research/20261117/resource_review/two_stage_part_two/two-stage-lora-part-two.ipynb).

## La procedencia importa tanto como la etiqueta

OpenRouter Harvest documenta que Kimi con razonamiento alto se parece más al Kimi del concurso según su clasificador de estilo. Esto apoya revisar configuración, proveedor y versión; no garantiza una mejora al entrenar. Un nombre de modelo coincidente no prueba que la ruta o snapshot sean los mismos.

En NTL tells v4 hay respuestas GLM-Flash obtenidas con pesos cuantizados locales. Conservar la marca de procedencia y compararlas por separado antes de tratarlas como equivalentes a la API. Mantener también los descartes: un clasificador que no reconoce un texto no demuestra que su etiqueta esté equivocada.

Fuentes: [Harvest](04_openrouter_harvest/README.md), [tells v4](08_tells_v4/README.md).

## Filtrar sin contaminar la evaluación

Open Pool incluye match_weight y otras puntuaciones calculadas usando el entrenamiento oficial completo. Para evaluar en nuestra partición, los filtros y pesos que aprendan de ejemplos oficiales deben ajustarse solo con FIT. La anotación del autor de que no hay respuestas a prompts oficiales no sustituye nuestra auditoría de semejanza y procedencia.

El subconjunto limpio de prvsiyan conserva 252 respuestas a prompts reconstruidos del concurso. Hay que agrupar sus derivados por source_prompt_id junto a los originales, no solo por el prompt_id del dataset externo. Las versiones all, filtered y pass de tells v4 son subconjuntos sucesivos: no se suman. Su filtro final deja 4.834 textos de solo 11 modelos; cambia sustancialmente la cobertura.

Fuentes: [Open Pool](07_open_pool/recurso.json), [prvsiyan](06_prvsiyan_extended/recurso.json), [tells v4](08_tells_v4/recurso.json).

## Evitar duplicar ejemplos y gastar en señales redundantes

Open Pool reúne 65 fuentes y 226.191 filas verificadas. El recurso02 selecciona parte de ese corpus; Harvest, Vertex y otros recursos también pueden solaparse con él. Deduplicar por texto normalizado y conservar todas las procedencias antes de calcular cuántos ejemplos distintos tenemos. El total de carpetas o la suma de sus filas no mide crecimiento real del entrenamiento.

Un nuevo modelo debe aportar errores diferentes, además de una buena precisión individual. En el estudio de dos etapas, Qwen2.5 y Qwen3 coincidían en aproximadamente el 77 % de las predicciones, y el autor asignó poco peso al nuevo miembro. Para nosotros, medir complementariedad sobre predicciones obtenidas sin entrenar con esas filas; los pesos públicos ajustados con todo el train oficial no sirven para una evaluación limpia sobre nuestra reserva tomada de ese train.

## Comprobar que local y Kaggle hacen lo mismo

Dahal encontró que su tokenizer de entrenamiento añadía el token 151643 y la copia de Kaggle añadía 151645. Esa diferencia cambió aproximadamente el 14 % de las predicciones. Guardar el token de final usado en entrenamiento y comprobar igualdad de tokenización e inferencia sobre ejemplos fijos antes de enviar.

También relata que un manejador de errores omitía silenciosamente un miembro al quedarse sin memoria. Una reproducción debe confirmar qué miembros aportaron predicciones y detenerse ante una pérdida inesperada, en vez de terminar con una mezcla distinta.

## Interpretar los resultados públicos con cuidado

Alex Chilton registra puntuaciones de 0,682 a 0,694 con el mismo código de una versión. Esa variabilidad no demuestra que el conjunto de test cambie: puede proceder de la ejecución. Un pequeño incremento aislado no basta para atribuir una mejora a un cambio. Sus trucos de asignación de una etiqueta por autor dentro de grupos de tema empeoraron varios envíos; no asumir que el test contiene grupos completos de 18 autores.

Su cuenta alcanzó 0,702 en el leaderboard consultado; la atribución a su versión 30 procede de su explicación. Nuestra reproducción 0,702 está preparada pero no enviada: sigue sin aclararse la licencia del adaptador activo ntl-q14-lora-v4. La reproducción anterior sí obtuvo 0,687. La autorización para enviar la nueva permanece registrada; no hay monitor ni envío automático en marcha.

Fuentes: [20 comparaciones de Chilton](05_all_public_what_failed/experimentos_del_autor.csv), [revisión y evidencia](05_all_public_what_failed/revision.json), [estado de la reproducción](../reports/kaggle/public_notebook_submission_0702_20261117.json).

## Criterio para conservar y usar recursos

El usuario excluye materiales incompatibles con cobrar y conservar el premio. Conservar atribuciones y revisar las condiciones aplicables antes de integrar los candidatos pendientes. Una etiqueta Other o unknown no prueba incompatibilidad, pero tampoco aclara el permiso. Las licencias declaradas de un recopilatorio no reemplazan las condiciones de cada componente. Ver [criterio registrado](criterio_licencias.json).

Prioridad práctica: auditar y deduplicar los corpus; comparar protocolos de generación; preparar una comparación controlada de dos etapas; verificar paridad local/Kaggle. Más descargas o más miembros, por sí solos, no constituyen una mejora.
