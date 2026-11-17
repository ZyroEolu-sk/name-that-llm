# Name That LLM

Proyecto inicial para https://www.kaggle.com/competitions/name-that-llm.
Datos y páginas oficiales consultados el 15 de octubre de 2026.

## Data augmentation para compartir

La publicación autónoma está en
[data/augmentation/releases/v005_low/](data/augmentation/releases/v005_low/README.md).
Contiene las 812 muestras sintéticas activas, la copia de 800 muestras del ensayo
v005, prompts, procedencia mínima por respuesta y un cargador con controles de
integridad y separación por grupos. Su AGENTS.md explica cómo debe consumirlo
otro agente. Los originales oficiales y los rollouts completos quedan separados.

La ampliación en curso del 7 de noviembre está en
[pilot_v006_six_areas](data/augmentation/pilot_v006_six_areas/README.md), con
240 instrucciones nuevas por modelo: diez subtemas en cada una de las seis
áreas y cuatro longitudes. Las vías alternativas de Poe se documentan en
[pilot_v006_poe](data/augmentation/pilot_v006_poe/README.md); reutilizan las
mismas celdas y no se suman como prompts nuevos. El estado, incidencias y
recuentos aceptados se actualizan en
[reports/augmentation_v006_status.json](reports/augmentation_v006_status.json).
La copia evaluada de v005 permanece fija; esta ampliación todavía no tiene una
evaluación de mejora. Para reconstruir el resumen: `python -B -m tools.summarize_expansion_status`.

Los [reintentos persistentes](data/augmentation/RETRIES_V006.md) tienen estado
propio en `reports/augmentation_v006_retry_state.json`. Las
[alternativas públicas](data/external/augmentation_v006_alternatives/README.md)
se mantienen separadas de las llamadas propias y de las evaluaciones realizadas.

## Estructura del proyecto

```text
tools/                  Código Python: baseline, registro y evaluación
notebooks/
  eda.ipynb            Análisis exploratorio de los textos oficiales
  prompt_reconstruction.ipynb  Estado del arte, hipótesis y piloto de reconstrucción
  benchmark.ipynb      Benchmark local: baseline frente a ampliación con Astra
  bert_lora.ipynb      BERT preentrenado, opción LoRA, validación y entrega de test
  modernbert_large.ipynb  Fine-tuning completo en GPU y comparación con TF-IDF
  tfidf_tuning.ipynb   Ajuste de regularización y pesos del baseline; ejecutado
  cnn_embeddings.ipynb  CNN propia sobre embeddings congelados; control por promedio
  stylometry_tfidf.ipynb  Rasgos de estilo y TF-IDF; validación, comparación y entrega
  siamese_hard_negatives.ipynb  Encoder compartido, negativos por prompt y comparación de tres semillas
  conv_transformer.ipynb  Filtros CNN como secuencia de entrada a un Transformer; tres semillas pareadas
  style_memory.ipynb   RoBERTa frente a StyleDistance congelado; memoria por autor y validación agrupada anidada
  prompt_subspace.ipynb  Atenuación de efectos de prompt aprendidos por mínimos cuadrados y SVD; control sin proyección
  artifacts/bert_lora/ Pesos, métricas y entregas generadas por BERT (locales)
  requirements.txt     Dependencias adicionales de Jupyter y gráficos
  kaggle/              Notebook autónomo y metadatos de Kaggle
config/                Temas de los prompts de ampliación (v1 y v2) y configuración de lotes
tests/                 Pruebas del registro de datos
data/                  Catálogo conjunto, datos originales, augmentation/ y generated/<lote>/
reports/
  registry/            Recuentos, historial y solicitudes de generación
  augmentation/        Resúmenes del lote de Astra y su evaluación
  submissions/         Resultados históricos de los envíos a Kaggle
outputs/
  baseline/            Predicciones y métricas originales del baseline
  astra_augmentation/  Resultados históricos de la comparación
  benchmark/           Resultados generados al ejecutar el nuevo notebook
```

Los cinco archivos publicados del lote experimental conservan sus rutas en
`data/augmentation/`. El `.gitignore` permite esos cinco archivos y el catálogo
`data/all_data.csv`; excluye las copias originales separadas del concurso,
las colecciones pendientes, las salidas y las cachés.
Los informes históricos conservan los hashes y las rutas de código de la fecha
original de ejecución; la nueva ejecución registra las rutas actuales.

## Catálogo conjunto de datos

`data/all_data.csv` reúne todas las muestras etiquetadas: los 2.699 ejemplos
originales y las 50 respuestas experimentales de Astra, **2.749 filas en total**.
Las columnas `id`, `prompt_id`, `text` y `model` conservan los datos de cada muestra;
`source`, `batch_id`, `label_status` y `source_file` permiten identificar su origen
y distinguir las etiquetas originales de las experimentales o no verificadas.
Los ejemplos oficiales de test no tienen etiqueta y permanecen separados.

Reconstruir el catálogo desde la raíz del proyecto:

```bash
python -m tools.build_dataset
```

La herramienta admite la ubicación actual de los originales (`data/train.csv`)
y la propuesta (`data/original/train.csv`), pero requiere que exista solo una.
También recoge los registros enriquecidos de Astra y las respuestas aceptadas
del registro actual en `data/augmentation/`.

Para incorporar otro lote, guardar sus muestras en
`data/generated/<nombre_del_lote>/train.csv`, con las cuatro columnas obligatorias
`id,prompt_id,text,model`, y volver a ejecutar el comando. Cada muestra nueva debe
tener un ID único. Se puede añadir `label_status` como columna o declararlo en el
`manifest.json` del lote; cuando falta se registra como `unverified`.
Cada carpeta de lote en `data/generated/` debe contener su `train.csv` canónico.

El catálogo se reconstruye completo: los mismos IDs con exactamente el mismo
contenido se incluyen una sola vez, y los IDs con contenido contradictorio
provocan un error antes de reemplazar el CSV anterior. Se conservan los textos
con IDs distintos, aunque coincidan. Los archivos originales y los lotes son la
fuente de datos; `all_data.csv` es un derivado que no se edita manualmente.

Este catálogo incluye todas las clases sin exigir equilibrio. Cada evaluación
elige qué lotes utiliza; añadir datos aquí no cambia automáticamente el baseline.
El CSV conjunto se versiona en GitHub y contiene los ejemplos originales de
entrenamiento junto a los lotes adicionales, con su procedencia indicada por fila.

## Análisis exploratorio de datos

[notebooks/eda.ipynb](notebooks/eda.ipynb) analiza la calidad, cobertura, longitud y
contenido compartido de los textos oficiales, y permite inspeccionar las respuestas.
Guarda cinco gráficos y las tablas descriptivas en `outputs/eda/`.

El diagnóstico de identificación de grupos deja una familia de modelos fuera cada vez:
su puntuación mide identificación de un `prompt_id` ya representado, no recuperación
del texto original ni atribución del modelo.

## Reconstrucción de prompts

[notebooks/prompt_reconstruction.ipynb](notebooks/prompt_reconstruction.ipynb) contiene
la revisión de seis métodos de inversión, con fuentes primarias consultadas el
21 de octubre de 2026, y distingue recuperación literal, semántica y funcional.
Incluye cinco hipótesis exploratorias, entradas para un piloto de 20 grupos y un
control con los 50 pares respuesta/instrucción conocidos de la ampliación de Astra.
Sus salidas se guardan en `outputs/prompt_reconstruction/`.

Ambos notebooks se ejecutan de forma independiente en CPU con las dependencias de
`notebooks/requirements.txt`, sin APIs ni descargas. Los inversores neuronales se
describen, pero no se ejecutan. Las hipótesis y los paquetes no se incorporan al
entrenamiento del clasificador.

## Benchmark en notebook

Abrir [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) y ejecutar las celdas
por orden. Compara el baseline con el mismo modelo entrenado con los 50 textos
experimentales adicionales, muestra métricas globales, por partición y por clase,
y genera gráficos y un intervalo bootstrap emparejado por prompts.

Desde la raíz del proyecto, con el entorno virtual activado:

```bash
python -m pip install -r notebooks/requirements.txt
python -m jupyterlab notebooks/benchmark.ipynb
```

Se requieren `data/train.csv` y `data/test.csv`, descargados de la competición,
y `data/augmentation/train_extra_astra_experimental.csv`. La celda de configuración
indica las rutas. Cada ejecución entrena los dos modelos en los cinco folds;
las 50 filas adicionales se usan únicamente en entrenamiento. Las salidas se
guardan en `outputs/benchmark/` y no sobrescriben los resultados históricos.

El notebook de Kaggle permanece en `notebooks/kaggle/baseline.ipynb`, junto a
`kernel-metadata.json`; funciona sin importar el paquete local del proyecto.

Para comprobar el registro de datos:

```bash
python -m unittest discover -s tests -v
```

## Experimento BERT / LoRA

[notebooks/bert_lora.ipynb](notebooks/bert_lora.ipynb) contiene todo el código para
ajustar BERT Mini con `data/train.csv`, reservar un fold por `prompt_id`, elegir
la época por balanced accuracy y reentrenar desde los pesos preentrenados con
todo el entrenamiento. No utiliza los datos de ampliación. La puntuación de esa
reserva se usa para seleccionar la época y no es una estimación OOF de cinco folds.

El notebook exige CUDA por defecto (`REQUIRE_CUDA = True`). Para ejecutar en
CPU hay que cambiar ese valor a `False`. Las salidas guardadas están identificadas
como una ejecución anterior en CPU: esta sesión no tenía acceso a la GPU.
`MODE = "full"` ajusta todo BERT; `MODE = "lora"` entrena adaptadores y la cabeza
de clasificación. Incluye las instrucciones de instalación de dependencias.
Las entregas se guardan en `notebooks/artifacts/bert_lora/<modo>/submission.parquet`
y `submission.csv`, junto a las métricas, las curvas y el modelo final.

Para reutilizar el modelo exportado, activar `INFERENCE_ONLY` y, si se mueve a
otro entorno, indicar `SAVED_MODEL_PATH`. En Kaggle escribe también
`/kaggle/working/submission.parquet`. El test local tiene tres ejemplos; generar
su archivo no supone enviarlo a evaluación.

La versión autónoma de inferencia para Kaggle está en
[notebooks/kaggle/bert/bert_submission.ipynb](notebooks/kaggle/bert/bert_submission.ipynb),
junto a sus metadatos. Usa los pesos finales como dataset privado y funciona sin
Internet ni reentrenamiento. El registro del envío BERT está en
[reports/submissions/bert-mini-result.json](reports/submissions/bert-mini-result.json).

Envío BERT `57519867`, versión 1 de
[Name That LLM BERT Mini](https://www.kaggle.com/code/shengkaizhu/name-that-llm-bert-mini),
evaluado el 22 de octubre de 2026: **0,269 de puntuación pública**. El baseline
TF-IDF anterior obtuvo 0,302; BERT Mini queda 3,3 puntos porcentuales por debajo.

## Experimento ModernBERT-large

[notebooks/modernbert_large.ipynb](notebooks/modernbert_large.ipynb) ajusta todos
los pesos de `answerdotai/ModernBERT-large` con los datos oficiales. Exige CUDA;
la ejecución remota usa las GPU de Kaggle. El fold 0 agrupado por `prompt_id`
selecciona época y peso de una combinación de puntuaciones con TF-IDF. El fold 1
comprueba esas decisiones fijadas. Solo se promueve un candidato que supere
al baseline en el segundo fold y por al menos 0,5 puntos porcentuales en la
media de ambos. Se registra explícitamente si la receta final usa la red ajustada.

El notebook entrena la receta elegida con todo el train y exporta la entrega,
las métricas y los componentes necesarios para inferencia. El entrenamiento
requiere Internet para descargar los pesos públicos; la inferencia con los pesos
exportados puede ejecutarse sin Internet. Esta comparación no equivale a una
validación OOF de cinco folds ni a un test final independiente.

La ejecución de Kaggle del 22 de octubre de 2026 completó el **fine-tuning de
todos los 395.849.746 parámetros en una Tesla T4**. Seleccionó cinco épocas y
una combinación de 75 % ModernBERT + 25 % TF-IDF, aplicada a puntuaciones
normalizadas por fila. El modelo final se entrenó con las 2.699 filas oficiales.

| Candidato | Fold 0 | Fold 1 | Media de balanced accuracy |
| --- | ---: | ---: | ---: |
| TF-IDF del control | 29,26 % | 29,81 % | 29,54 % |
| ModernBERT-large | 33,33 % | 36,85 % | 35,09 % |
| Combinación elegida | 37,59 % | 41,30 % | **39,44 %** |

Son resultados de desarrollo, no del leaderboard. Kaggle utilizó scikit-learn
1.6.1; esa versión reproduce exactamente las particiones exportadas. Las versiones
locales posteriores pueden crear otros folds con la misma semilla. La comparación
de esta tabla usa las mismas particiones para los tres candidatos, pero sus folds
no coinciden con los del baseline histórico ejecutado localmente.

Los pesos, métricas, historiales y entregas están en
`notebooks/artifacts/modernbert/run_retry_v1/`. El notebook principal contiene una
tabla de los resultados remotos, identificada como tal. La inferencia autónoma
sin Internet está en
[notebooks/kaggle/modernbert/modernbert_submission.ipynb](notebooks/kaggle/modernbert/modernbert_submission.ipynb).

**Envío registrado:** `57536261`, realizado el 22 de octubre de 2026 a las 19:32 UTC,
versión 1 de
[ModernBERT Weights Inference](https://www.kaggle.com/code/shengkaizhu/name-that-llm-modernbert-weights-inference).
Estado: pendiente de evaluación. La inferencia usa el dataset privado
`shengkaizhu/name-that-llm-modernbert-weights`, versión 1, en GPU y sin Internet.
La ejecución guardada reprodujo exactamente las tres predicciones de ejemplo y
el hash del Parquet del entrenamiento. El registro está en
[reports/submissions/modernbert-result.json](reports/submissions/modernbert-result.json).

El control complementario [notebooks/tfidf_tuning.ipynb](notebooks/tfidf_tuning.ipynb)
probó doce configuraciones de TF-IDF + SVM en el fold 0 y comprobó la elegida en
los otros cuatro. `C=16` y peso de palabras `0,5` obtuvo 0,3100 sobre los cinco
folds, frente a 0,3071 del control, pero perdió 0,046 puntos porcentuales en la
media de los folds de comprobación. **No se promovió ni se envió a Kaggle**:
el modelo final de ese notebook conserva el baseline original. Este experimento
se ejecutó en CPU y no es fine-tuning de un modelo de lenguaje; sus resultados
están en `notebooks/artifacts/tfidf_tuning/run/`.

## Concurso

- Atribuir cada párrafo a uno de 18 modelos de lenguaje.
- Entrenamiento: 2.699 textos de 150 prompts. No hay textos duplicados ni valores nulos.
- Métrica: balanced accuracy, media del recall de las 18 clases.
- Test público de ejemplo: 3 filas. Kaggle lo sustituye por unos 4.000 textos al evaluar.
- Los prompts del test no aparecen en entrenamiento. Validamos agrupando por `prompt_id`.
- Envío mediante notebook, sin Internet, hasta 9 horas CPU o GPU.
- Resultado: `submission.parquet`, columnas `id` y `model`.
- Máximo 5 envíos al día y 2 seleccionados para la evaluación final; equipos de hasta 5.
- Premios: 5.000 USD para cada uno de los 10 primeros puestos.
- Fecha por confirmar: la API devuelve 2027-01-14 23:59 UTC, pero Timeline indica
  2027-01-13 23:59 UTC. Usar el 13 de enero como límite conservador.

Fuentes: [datos](https://www.kaggle.com/competitions/name-that-llm/data),
[evaluación](https://www.kaggle.com/competitions/name-that-llm/overview/evaluation),
[reglas](https://www.kaggle.com/competitions/name-that-llm/rules),
[calendario](https://www.kaggle.com/competitions/name-that-llm/overview/timeline),
[requisitos de código](https://www.kaggle.com/competitions/name-that-llm/overview/code-requirements).

## Ejecutar localmente

El entorno existente `/home/sheng/venvs/ml/bin/python` tiene las dependencias.

```bash
cd /home/sheng/proyectos/name-that-llm
/home/sheng/venvs/ml/bin/python -m tools.baseline
```

Alternativamente, instalar `requirements.txt` en un entorno virtual propio.
El baseline combina TF-IDF de palabras y caracteres con un SVM lineal.
Usa 5 particiones agrupadas por prompt y ajusta el vocabulario exclusivamente
con el entrenamiento de cada partición. No utiliza IDs como variables.

Primera ejecución: **0,3071 de balanced accuracy OOF**; resultados por partición:
0,2890 / 0,3148 / 0,3093 / 0,2944 / 0,3278. Referencia de azar: 0,0556.
Estos resultados son de validación local, no del leaderboard.

Resultados locales en `outputs/baseline/metrics.json`, predicciones de validación en
`outputs/baseline/oof.csv` y predicciones de las tres filas de ejemplo en
`outputs/baseline/submission.parquet`. Este archivo local no constituye un envío evaluado.

## Ejecutar en Kaggle

Importar `notebooks/kaggle/baseline.ipynb` a un notebook de la competición, adjuntar sus datos,
desactivar Internet y guardar una versión ejecutada. El notebook es autónomo:
entrena con `train.csv` y predice todas las filas del `test.csv` que recibe.
Seleccionar `submission.parquet` para enviar esa versión a evaluación.

## Siguientes experimentos

1. Examinar la confusión entre modelos y familias usando las predicciones OOF.
2. Comparar rasgos de puntuación, vocabulario funcional y estructura de frases.
3. Comparar representaciones de modelos públicos y ajuste supervisado, manteniendo
   la misma separación por prompts y revisando sus licencias y disponibilidad.
4. Combinar únicamente modelos que mejoren la validación agrupada.

El baseline es un punto de partida; su validación local no garantiza un resultado
en el leaderboard.

## Primer envío

- Notebook privado: https://www.kaggle.com/code/shengkaizhu/name-that-llm-tfidf-baseline
- Versión 1, ejecutada correctamente en Kaggle con CPU y sin Internet.
- Envío `57226819`, registrado el 15 de octubre de 2026 a las 10:35 UTC.
- Archivo: `submission.parquet`.
- Estado: completado. **Puntuación pública: 0,302 (30,2 % balanced accuracy)**.
- Validación local OOF: 0,3071; diferencia con el público: -0,51 puntos porcentuales.

Reenvío solicitado el 15 de octubre de 2026 a las 10:45 UTC: envío `57227136`,
misma versión 1 y datos originales, completado con **0,302** de puntuación pública.
Tras este reenvío, Kaggle indicó 3 envíos disponibles ese día.

## Ampliación de datos y registro de clases

Objetivo del primer lote: **200 textos por modelo, 3.600 en total**. Se necesitan
50 nuevos de cada modelo, excepto `claude-fable-5`, que necesita 51: **901 nuevos**.
Registro estricto de proveedores: 0 respuestas nuevas aceptadas y 0 añadidas al
entrenamiento del baseline. Existe además un lote experimental de **50 respuestas
nuevas**, generado mediante un agente configurado como `gpt-6-astra`; véase abajo.
No hay claves de proveedores de generación configuradas en las variables de entorno
comprobadas. El script del registro no realiza llamadas a APIs.

`config/prompt_topics.json` contiene 51 instrucciones nuevas. Los primeros 50 prompts
se comparten entre los 18 modelos; el último compensa la fila que falta a Fable.
Se piden párrafos en inglés con longitudes variadas, dentro del intervalo de
40–250 palabras, sobre física, biología, matemáticas, informática, filosofía,
ciencias de la Tierra y prosa creativa. Es una aproximación al formato descrito
por el concurso; no conocemos sus instrucciones originales ni sus parámetros de generación.

Archivos del registro:

- `reports/registry/class_counts.csv`: originales, nuevos aceptados, registros rechazados,
  nuevos seleccionados, pendientes de equilibrio, total de entrenamiento y objetivo por modelo.
- `reports/registry/count_history.jsonl`: historial fechado de los cambios, con hashes
  del entrenamiento original y de la colección externa.
- `reports/registry/generation_jobs.csv`: las 901 solicitudes previstas y su estado.
- `data/augmentation/prompts.csv`: prompts completos y longitud objetivo.
- `data/augmentation/accepted.jsonl`: respuestas recibidas con procedencia.
- `data/augmentation/train_extra.csv`: solamente las filas adicionales que pueden
  incorporarse sin ampliar el desequilibrio entre las clases.

Actualizar el recuento:

```bash
/home/sheng/venvs/ml/bin/python -m tools.data_registry
```

Importar respuestas reales de un recolector en formato JSONL:

```bash
/home/sheng/venvs/ml/bin/python -m tools.data_registry --ingest /ruta/respuestas.jsonl
```

Cada registro debe incluir `id`, `model`, `response_model`, `provider`,
`response_id`, `generated_at` (con zona horaria), `generation_parameters`,
`prompt_id`, `prompt` y `text`. El nombre devuelto por el proveedor debe coincidir
con la etiqueta; las equivalencias entre alias/versiones requieren revisión antes
de admitirlas. Los metadatos del recolector se conservan, pero este script no
autentica por sí mismo que una respuesta proceda del proveedor declarado.
Se rechazan duplicados de texto normalizado, IDs o pares modelo/prompt,
prompts distintos de los previstos y longitudes fuera del intervalo.

Los textos de la conversación no se atribuyen automáticamente a `gpt-6-astra`:
el nombre declarado en el chat no certifica la versión exacta usada para generar
las etiquetas del concurso. Tampoco se atribuye una paráfrasis al modelo original.

Las muestras pueden recogerse por separado, pero el exportador solo las libera
cuando permite igualar el total de todas las clases, conservando todos los
originales. Si solo llegan respuestas de Astra, quedan contabilizadas y en espera.
La inclusión en entrenamiento requerirá comparar con el baseline usando los
mismos folds originales; los ejemplos externos no se usarán como validación.
El notebook enviado y su puntuación de 0,302 permanecen como referencia.

### Lote verificado de Claude mediante Claude Code (`claude_code_v002`)

El 23 y 24 de octubre de 2026 se generaron **251 respuestas** con la sesión
autenticada de Claude Code: 50 para cada uno de `claude-opus-4-6`,
`claude-opus-4-8`, `claude-opus-5` y `claude-sonnet-5`, y 51 para `claude-fable-5`.
Se usó un plan de prompts nuevo y versionado, `aug_v2` (`config/prompt_topics_v2.json`,
`data/augmentation/prompts_v2.csv`), con seis temáticas (física, biología,
matemáticas, informática, filosofía y escritura creativa) y sin ciencias de la
Tierra. Los prompts y respuestas históricos de `aug_v1` no se modifican.

Cada respuesta procede de un proceso `claude -p` independiente con el identificador
exacto en `--model`, un system prompt mínimo, sin herramientas, sin archivos de
configuración, sin persistencia de sesión y sin ningún ejemplo del dataset ni
respuesta de otro modelo en contexto. La identidad se confirma únicamente con los
metadatos de la API (`message.model`, `modelUsage`, `canonicalModel`, proveedor
`firstParty`); el texto no se usa como evidencia. Las 251 superaron la validación
de identidad, longitud (40–250 palabras), párrafo único, duplicados frente a los
originales, al test, a Astra y al registro, y la comprobación `check_record`.

- `data/generated/claude_code_v002/train.csv`: 251 filas verificadas, `label_status=provider_metadata_verified`.
- `data/generated/claude_code_v002/verified.jsonl`: procedencia completa (ID de mensaje, fechas, parámetros, uso, coste).
- `data/generated/claude_code_v002/quarantine.jsonl`: muestras rechazadas (vacío en este lote).
- `data/generated/claude_code_v002/raw/<modelo>/`: salida `stream-json` sin modificar de cada llamada.
- `data/generated/claude_code_v002/manifest.json` y `reports/augmentation/claude_code_v002_batch.json`: resumen.

Generar o revalidar: `/home/sheng/venvs/ml/bin/python -m tools.generate_claude_batch`
(`--validate-only` revalida sin llamar al CLI). El lote **no** se ha ingerido en
`accepted.jsonl`, no se ha reconstruido `all_data.csv`, no se ha entrenado nada ni
se ha enviado a Kaggle. El registro admite ahora varios planes de prompts
(`PROMPT_PLANS` en `tools/data_registry.py`), por lo que `--ingest` acepta
`aug_v1` y `aug_v2`.

### Lote de OpenAI mediante Codex CLI (`codex_v002`)

El 24 de octubre de 2026 se generaron **200 respuestas** con la sesión ChatGPT
autenticada de Codex CLI 0.164.0: 50 para cada uno de `gpt-5.6-luna`, `gpt-5.6-sol`,
`gpt-5.6-terra` y `gpt-6-astra`, con los mismos 50 prompts compartidos de `aug_v2`.
`gpt-5.5` no está disponible: Codex devuelve "model not supported when using
Codex with a ChatGPT account".

Cada respuesta es un proceso `codex exec` independiente con el identificador exacto
en `-m`, las instrucciones base de Codex sustituidas por el mismo system prompt
mínimo del lote de Claude, sandbox de solo lectura y sin ejemplos del dataset.
Codex sigue inyectando algunos mensajes propios (skills, permisos, multiagente,
contexto del entorno); se conservan en la copia del rollout de cada llamada.

La evidencia de identidad es **más débil** que en el lote de Claude: el rollout de
Codex registra el modelo configurado y los identificadores de servidor del mensaje
(`msg_...`) y del razonamiento (`rs_...`), pero no un nombre de modelo devuelto por
el servidor. Por ello las filas llevan `label_status=experimental_configured_model`,
como el lote histórico de Astra, y se mantienen separadas de las verificadas.

- `data/generated/codex_v002/train.csv`: 200 filas aceptadas (longitud, párrafo único, sin duplicados).
- `data/generated/codex_v002/verified.jsonl`, `quarantine.jsonl` (vacío), `manifest.json`.
- `data/generated/codex_v002/raw/<modelo>/`: eventos JSON del CLI y rollout copiado por llamada.
- `reports/augmentation/codex_v002_batch.json`: resumen.

Generar o revalidar: `/home/sheng/venvs/ml/bin/python -m tools.generate_codex_batch`.

### Evaluación de los lotes `claude_code_v002` y `codex_v002`

Mismo protocolo que la evaluación de Astra (`tools.evaluate_augmentation`): cinco
particiones agrupadas por `prompt_id`, filas externas solo en entrenamiento,
validación únicamente sobre los 2.699 originales. Ejecutado el 24 de octubre de 2026.

| Filas añadidas al entrenamiento | Baseline | Aumentado | Diferencia | IC 95 % bootstrap por prompts |
| --- | ---: | ---: | ---: | --- |
| Claude, 251 filas verificadas | 30,706 % | 30,669 % | −0,04 pp | [−0,89; +0,85] |
| OpenAI, 200 filas (modelo configurado) | 30,706 % | 30,298 % | −0,41 pp | [−1,37; +0,48] |
| Ambos, 451 filas | 30,706 % | 30,966 % | **+0,26 pp** | [−0,81; +1,34] |

Ninguna variante mejora de forma significativa: los tres intervalos incluyen el
cero y las particiones se reparten entre mejoras y empeoramientos. Las clases
aumentadas ganan recall de forma irregular (claude-opus-5 hasta +8 pp,
claude-sonnet-5 +4 pp, gpt-6-astra +6,7 pp en su lote) mientras claude-opus-4-6
pierde entre 3 y 5 pp en todas las variantes, y las clases no aumentadas ceden
ligeramente. **Se mantiene el baseline original**; no se ha hecho ningún envío a
Kaggle con estos datos. Resultados completos en `outputs/claude_code_v002_augmentation/`,
`outputs/codex_v002_augmentation/` y `outputs/combined_v002_augmentation/`.

### Lote experimental de Astra mediante agente

El 15 de octubre de 2026 se generaron 50 respuestas originales a los prompts
`aug_v1_001`–`aug_v1_050` mediante `collaboration.spawn_agent`, con selección
explícita de `model="gpt-6-astra"` y `fork_turns="none"`. La tarea registrada es
`/root/astra_augmentation`. El agente no recibió el historial de esta conversación
ni utilizó los textos originales como ejemplos.

Las 50 respuestas tienen entre 47 y 206 palabras y un único párrafo. Se comprobó
la cobertura de los prompts y la ausencia de textos normalizados duplicados dentro
del lote y frente al entrenamiento original, test de ejemplo y registro aceptado.

- `data/augmentation/astra_agent_raw.jsonl`: salida original del agente.
- `data/augmentation/astra_agent_experimental.jsonl`: textos, prompts, etiqueta
  provisional, tarea de origen, fecha de recogida y hashes.
- `data/augmentation/train_extra_astra_experimental.csv`: las 50 filas en formato
  de entrenamiento, con `model=gpt-6-astra` basado en la configuración del agente.
- `data/augmentation/astra_agent_manifest.json`: configuración e instrucción de
  generación, limitaciones de procedencia y resultado de las comprobaciones.
- `reports/augmentation/astra_agent_batch.json`: resumen del lote.

Son respuestas reales del agente configurado con Astra, pero no se dispone del
identificador de modelo o snapshot devuelto por el proveedor. Las 50 se generaron
en un mismo contexto de agente, bajo instrucciones de Codex; no representan 50
sesiones aisladas ni una reproducción conocida de las condiciones del concurso.
La etiqueta se marca como `experimental_configured_model`. Este lote se conserva
separado del registro estricto y no se incorpora automáticamente al baseline ni
al archivo equilibrado `train_extra.csv`. Su utilidad debe evaluarse manteniendo
la validación sobre los mismos prompts originales y añadiendo los textos externos
solo a la parte de entrenamiento de cada partición.

### Evaluación del lote de 50 textos de Astra

Se compararon el baseline y el mismo modelo con las 50 filas experimentales
añadidas al entrenamiento de cada una de las cinco particiones originales.
Los textos externos no se usaron como validación. El control volvió a producir
exactamente las 2.699 predicciones OOF guardadas del baseline.

| Métrica sobre los originales | Baseline | Con 50 textos de Astra |
| --- | ---: | ---: |
| Balanced accuracy OOF | 30,706 % | 30,336 % |
| Recall de Astra | 46,667 % | 64,667 % |
| Precisión de la etiqueta Astra | 35,000 % | 23,206 % |

La diferencia global es **−0,370 puntos porcentuales**: se corrigen 42 errores
del control, pero se pierden 52 aciertos. Hay tres particiones peores, una
igual y una mejor. El recall aumenta para Astra mientras cae especialmente para
Luna y Terra. La ponderación `class_weight="balanced"` se conserva y se recalcula
sobre el conjunto de entrenamiento real de cada modelo.

Un bootstrap emparejado de 5.000 remuestreos de prompts da un intervalo percentil
del 95 % para la diferencia de **[−1,037; +0,259] puntos porcentuales**. Este
intervalo describe estas predicciones OOF; no incluye variación por reentrenamiento
ni cambios entre las distribuciones de validación y test. No hay evidencia de
mejora con este lote y configuración; tampoco se concluye una pérdida definitiva.
Se mantiene el baseline original. No se hizo un nuevo envío a Kaggle.

Reproducir:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /home/sheng/venvs/ml/bin/python -m tools.evaluate_augmentation \
  --extra data/augmentation/train_extra_astra_experimental.csv
```

Resultados completos en `outputs/astra_augmentation/metrics.json`, con hashes
de entradas y código, versiones de librerías, métricas por partición y por clase.
Las predicciones emparejadas están en `outputs/astra_augmentation/oof.csv`.

## Prueba de acceso a Gemini mediante AI Studio (5 de noviembre de 2026)

La CLI de Antigravity de esta cuenta rechaza `gemini-3.1-pro-preview`.
AI Studio sí permite seleccionarlo con la suscripción Pro, sin API key seleccionada.
La automatización usa la interfaz visible mediante Playwright, sin reutilizar
tokens OAuth ni llamar a endpoints privados. La cuota diaria de la suscripción
es distinta de los límites del panel de la API; no se ha determinado una cifra
de peticiones disponible para esta cuenta.

`tools/probe_aistudio_browser.cjs` ejecuta dos prompts breves de prueba en
conversaciones nuevas y guarda sus respuestas en `outputs/aistudio_access_pilot/`.
Usa temperatura 1, pensamiento High y herramientas desactivadas. Espera a los
controles de respuesta final y a seis segundos de texto estable. Si encuentra
un registro de petición pendiente sin resultado, se detiene para revisión en
lugar de reenviarlo silenciosamente. Una captura inicial incompleta se conserva
marcada como rechazada. Estas pruebas no son datos de entrenamiento.

Requisitos locales: Playwright instalado en
`/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright` (se puede
cambiar con `PLAYWRIGHT_MODULE`), Chromium visible con depuración en
`127.0.0.1:9227`, perfil dedicado e inicio de sesión del usuario en AI Studio.
Las credenciales del perfil no se guardan en el proyecto.

```bash
/home/sheng/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome --user-data-dir=/home/sheng/.local/share/gemini-browser-pilot/profile --remote-debugging-address=127.0.0.1 --remote-debugging-port=9227 --no-first-run 'https://aistudio.google.com/prompts/new_chat?model=gemini-3.1-pro-preview'
node tools/probe_aistudio_browser.cjs
```

La identidad se registra como `experimental_ui_selected_model`: selección visible
en la UI, sin verificación independiente mediante metadatos del servidor.
La automatización depende de la estructura de AI Studio y puede requerir ajustes.

Las continuaciones siguen siendo una estrategia candidata, no el método elegido.
`tools/prepare_gemini_continuations.py` prepara 20 originales de Gemini Pro,
cuatro por quintil de longitud, y dos peticiones por original. Solo selecciona
prompts presentes en todas las clases y conserva `prompt_id` y `parent_id`.
No ha enviado esas 40 peticiones. Para mantener equilibrio multiclase al ampliar,
retener solo combinaciones prompt/variante completadas para todas las clases
incluidas en el experimento, y excluir de cada fold los derivados de sus prompts
de validación.

## Prueba de acceso a Qwen3.8-Max por navegador

`tools/probe_qwen_browser.cjs` usa el mismo Chromium dedicado en
`127.0.0.1:9227` y Playwright que la prueba de AI Studio. Requiere que el usuario
complete la confirmación de edad en la interfaz de Qwen; el script no introduce
datos personales ni crea cuentas.

```bash
node tools/probe_qwen_browser.cjs
```

La web restablece Qwen3.7-Plus al abrir una conversación nueva. Por eso el script
selecciona Qwen3.8-Max en cada chat y comprueba su selección antes del envío y
antes de guardar. Extrae exclusivamente `.phase-answer`, espera al botón de
copia, al fin de la generación y a seis segundos de texto estable. Conserva
peticiones y respuestas en `outputs/qwen_access_pilot/`; una petición pendiente
impide repetirla automáticamente. No añade estas pruebas al entrenamiento.

El acceso como invitado ha respondido en una prueba inicial. La cuota de invitado
no se ha medido. La identidad es `experimental_ui_selected_model`; los parámetros
de la web no equivalen necesariamente a los del corpus original. Se debe mantener
la separación de procedencias y el equilibrio por clase en cualquier ampliación.

## Prueba de GLM-5.3 en Z.ai

El inicio de sesión del usuario habilita GLM-5.3 en el selector de Z.ai.
`tools/probe_zai_browser.cjs` verifica la selección exacta, crea un chat nuevo
y espera controles de respuesta terminada y seis segundos de texto estable.
Guarda las pruebas en `outputs/zai_access_pilot/`, fuera del entrenamiento.
El script utiliza el Chromium dedicado y la instalación de Playwright del piloto
de Gemini. Para ejecutar la segunda prueba: `node tools/probe_zai_browser.cjs`.
Si ya existe una petición pendiente, exige revisión antes de reenviarla.

La primera respuesta de 60 palabras se capturó correctamente. La identidad
sigue siendo `experimental_ui_selected_model`; no se ha medido la cuota ni
se han confirmado parámetros equivalentes a los del dataset original.

## Generación unificada por navegador

`tools/generate_browser_batch.cjs` comparte la cola de prompts `aug_v2`
entre Gemini 3.1 Pro Preview, Gemini 3.6 y 3.8 Flash, Qwen3.8-Max, GLM-5.3 y
GLM-5.3-Flash. Usa el Chromium dedicado y Playwright descritos en las pruebas de
acceso. Cada petición abre un chat sin historial y comprueba el modelo antes
del envío y tras la respuesta. No intenta versiones sustitutas.

Por defecto solo muestra el plan; `--run` envía las peticiones. `--limit` es
el número de prompts por modelo (1–50); el valor predeterminado es uno.

```bash
node tools/generate_browser_batch.cjs
node tools/generate_browser_batch.cjs --run --limit 1
node tools/generate_browser_batch.cjs --status
```

Para elegir modelos o ampliar el tamaño, utilizar otro directorio de lote:

```bash
node tools/generate_browser_batch.cjs --models gemini-3.6-flash,qwen3.8-max --limit 50 --out data/generated/browser_v004
```

Añadir `--run` a ese comando para generar las 100 respuestas. Un lote existente
exige conservar exactamente sus modelos, prompts y parámetros del plan. La ruta
de Playwright se puede cambiar con `PLAYWRIGHT_MODULE` y la dirección CDP con
`BROWSER_CDP_URL` (predeterminada: `http://127.0.0.1:9227`).

El lote guarda `plan.json`, las peticiones en `requests/`, las capturas sin
validar en `raw/` y los resultados aceptados o rechazados en `responses/`.
`manifest.json` resume el progreso; `train.csv` exporta únicamente los prompts
con una respuesta aceptada de cada modelo seleccionado. Los resultados parciales
permanecen disponibles aunque todavía no completen una celda común.

La validación exige un único párrafo de 40–250 palabras y descarta listas y textos
duplicados frente a los originales, el test de ejemplo, Astra y los lotes generados.
Las respuestas rechazadas se conservan con sus motivos. La identidad se registra
como `experimental_ui_selected_model`; la selección visible no constituye
verificación independiente del modelo del servidor. AI Studio desactiva herramientas
y fija temperatura 1 cuando está disponible; los niveles de pensamiento y los
controles de Qwen y Z.ai se registran tal como aparecen.

La reanudación omite los resultados guardados y se detiene ante peticiones sin
resultado, sin reenviarlas. Revisar la conversación pendiente antes de actuar:
un timeout no demuestra que la petición haya fallado. Con el chat original abierto,
`--capture-pending ID` comprueba el prompt y el modelo y captura su respuesta o error
explícito sin reenviar nada. Después se puede volver a ejecutar el lote con `--run`.
Los errores explícitos de AI Studio se conservan como resultados rechazados. Un bloqueo
`.runner.lock` evita dos ejecuciones simultáneas sobre el mismo lote; tras una
interrupción forzosa, comprobar que su proceso ya terminó antes de retirarlo.

No se reconstruye `all_data.csv` ni se entrena o envía nada a Kaggle. Las
pruebas de acceso anteriores siguen separadas del lote. Comprobar el runner con:

```bash
node --test tests/test_browser_augmentation.cjs
```

## Revisión de acceso del 6 de noviembre de 2026

Se hicieron comprobaciones individuales para resolver los bloqueos del navegador,
sin iniciar nuevos lotes de ampliación:

| Modelo | Resultado |
| --- | --- |
| Gemini 3.1 Pro Preview | Una respuesta válida de 60 palabras; el permiso denegado anterior no se reprodujo. |
| Gemini 3.6 Flash | Una respuesta válida de 61 palabras; el permiso denegado anterior no se reprodujo. |
| GLM-5.3-Flash | Extractor corregido y respuesta existente de 50 palabras recuperada sin otra petición. |
| GLM-5.3 | Una prueba devolvió servicio sin capacidad. |
| Kimi-K3 | Sesión internacional iniciada y K3 High seleccionado; el reintento siguió bloqueado por saturación. |
| Gemini 3.7 Flash | Google Cloud exige verificación en dos pasos; aplazado por el usuario. |
| GPT-5.5 | Aplazado por el usuario. |

`tools/recheck_browser_access.cjs` reutiliza los adaptadores del generador y
realiza una sola prueba por modelo. Guarda los resultados en
`outputs/browser_access_recheck_v001/`, omite los ya comprobados y se detiene
ante una petición pendiente. No exporta ejemplos de entrenamiento. Las pruebas
de Kimi están en `outputs/kimi_access_pilot/`.

El extractor de Z.ai excluye el contenedor de pensamiento de la interfaz y
conserva los bloques de la respuesta final, incluidos sus límites de párrafo.
Se verificó sobre la conversación real de GLM-5.3-Flash y con una prueba de
regresión; las 14 pruebas del generador pasan.

El estado de los 18 modelos está en
`reports/access/model_access_20261106.csv`. No se activó facturación ni se
contrataron suscripciones durante estas comprobaciones.

Actualización posterior de Gemini 3.7: la verificación en dos pasos ya desbloquea
Google Cloud y se habilitó aiplatform.googleapis.com en el proyecto existente.
Agent Studio muestra el modelo exacto, pero el proyecto no tiene cuenta de
facturación vinculada y el envío permanece deshabilitado. No se activó facturación
ni se envió una petición. Evidencia: outputs/cloud_access_pilot/gemini37_setup_01.json.

Alternativa comprobada para Gemini 3.7: el bot oficial de Google en Poe respondió
con los puntos gratuitos al desactivar Web Search y fijar Thinking Level en Low.
La primera solicitud se rechazó por pedir 974 puntos frente a 300 disponibles;
el reintento breve consumió 36 puntos y dejó 264. Se guardó solo la respuesta
final, sin el rótulo Thinking. La identidad se marca como
experimental_platform_selected_bot; no hay verificación independiente del modelo
subyacente. Evidencia: outputs/poe_access_pilot/gemini37_02.json.

Genspark también superó una comprobación de acceso a Gemini 3.7 Flash con una
cuenta gratuita y Search Web desactivado. Respondió con un único párrafo de 55
palabras. El saldo visible pasó de 100 a 98 créditos; la variación observada fue de 2
créditos y no sustituye al detalle de uso porque el contador puede redondearse
o actualizarse con retraso.
La selección del modelo se registra como experimental_platform_selected_model.
No se contrató ningún plan ni se incorporó la prueba al entrenamiento.
Evidencia: outputs/genspark_access_pilot/gemini37_01.json.

En el último reintento individual, GLM-5.3 respondió correctamente con 63 palabras;
la saturación anterior se había liberado. Kimi-K3 siguió mostrando el aviso de
servicio ocupado, con la sesión iniciada y K3 High seleccionado. Se hicieron
una petición por modelo y se guardaron en outputs/remaining_access_retry_v001/.
Por preferencia expresa del usuario, Genspark queda reservado para Gemini 3.7
Flash; las pruebas de Kimi y GLM usan sus webs originales.

## Ampliación separada con temas del concurso

El lote solicitado el 6 de noviembre está en `data/augmentation/pilot_v004/`.
`data/train.csv`, `data/test.csv` y los lotes históricos conservan sus contenidos.
El plan se amplió de 10 a 50 respuestas por clase y después a 56, incluyendo
un prompt adicional por cada una de las seis áreas oficiales: física, biología,
matemáticas, informática, filosofía y prosa creativa. Los planes anteriores están en `plan_history/`.

- `samples.csv`: respuestas nuevas aceptadas con su modelo de origen.
- `training_target`: clase propuesta para el experimento. En los sustitutos de
  GPT-5.5 difiere de `model`; su estado es `experimental_surrogate`.
- `counts.csv`: recuento por las 18 clases, separando respuestas directas y sustitutos.
- `requests/`, `raw/`, `responses/` y `blocked/`: peticiones, evidencia y fallos.
- `prompts.csv`: instrucciones compartidas. `source_prompt_group` conserva el
  grupo oficial que motivó cada variante temática.

Las cinco hipótesis concretas iniciales proceden de los textos oficiales de
entrenamiento, no de las instrucciones originales, que no están disponibles.
Las variantes no reciben respuestas oficiales como contexto. En cualquier
validación futura deben excluirse las variantes cuyo `source_prompt_group`
pertenezca a la reserva. No basta con separar sus nuevos `prompt_id`.

La generación por navegador usa el modelo seleccionado visiblemente; no verifica
su identidad mediante metadatos del servidor. Las peticiones de Gemini nuevas
usan Thinking Level Low cuando la interfaz lo permite. Genspark se usa solo
para Gemini 3.7 Flash, con Search Web desactivado. Una petición incierta queda
pendiente para inspección y no se reenvía automáticamente.

```bash
/home/sheng/venvs/ml/bin/python -m tools.augmentation_pilot cli --out data/augmentation/pilot_v004 --competition-topics --per-model 56
node tools/collect_augmentation_pilot.cjs
/home/sheng/venvs/ml/bin/python -m tools.augmentation_pilot export --out data/augmentation/pilot_v004
```

El piloto previo de temas generales conserva 50 respuestas separadas en
`data/augmentation/pilot_v003/`; no se suma al lote temático para aparentar que
una clase tiene más cobertura. La generación actual no ejecuta entrenamiento
ni realiza envíos al concurso. La última entrega se recuperó para identificar
su receta de Qwen con LoRA en
`outputs/augmentation_v003/reference_submission/`.

La idea «Transferencia secuencial y puente de dominio» está guardada en Ideas y
en `ideas-name-that-llm.html`: sintéticos → puente temático → ajuste con oficiales,
comparado con entrenamiento solo oficial y mezcla directa.

Actualización de cuotas y reanudación del mismo lote:

Genspark queda autorizado también para Kimi-K3 y GLM-5.3 después de completar
Gemini 3.7 Flash; la preferencia está en `config/augmentation_routes.json`.
El saldo gratuito se agotó: su historial muestra el regalo diario de 100 créditos
consumido. La guía oficial indica 100 créditos diarios hasta alcanzar el límite
acumulado de la cuenta, sin una hora diaria concreta confirmada aquí. Los puntos
gratuitos de Poe se renuevan cada 24 horas y no se acumulan.
Fuentes y nuevas pruebas en las webs originales:
`reports/access/free_quota_recheck_20261106.json`.

`balanced_50_available.csv` contiene exactamente 50 filas por clase que ya dispone
de ese mínimo; `manifest.json` enumera las clases excluidas por falta de muestras.
Las combinaciones de prompts completadas pueden diferir entre clases. El CSV
conserva `model`, `training_target`, las etiquetas provisionales y la procedencia;
no modifica las etiquetas del catálogo original ni inicia entrenamiento.

Después de verificar que la cuota se ha renovado, `--retry-quota` permite
reintentar fallos de cuota confirmados. `--retry-capacity` permite los de capacidad.
Los intentos anteriores se conservan en `attempt_history/`. Estas opciones no
reenvían respuestas aceptadas, comparaciones ambiguas ni peticiones de resultado
incierto. `--goal 50` detiene cada clase cuando alcanza el mínimo y `--max-new 1`
limita una comprobación a una solicitud nueva por modelo.

```bash
node tools/collect_augmentation_pilot.cjs --route genspark --serial --retry-quota --retry-capacity --goal 50 kimi-k3 glm-5.3
node tools/collect_augmentation_pilot.cjs --retry-quota --goal 50 qwen3.8-max
```

Las verificaciones humanas se completan manualmente en el navegador. El generador
conserva la petición pendiente; `tools/capture_qwen_pilot.cjs PROMPT_ID` la captura
sin reenviar. Una comparación de Qwen con dos candidatos se conserva en bruto y
se excluye del entrenamiento porque no permite establecer la autoría de ambos.

## Comparación Qwen con el lote temático v004

`tools/evaluate_qwen_augmentation.py` compara el componente Qwen3-14B con LoRA de
la última entrega con y sin nuestro lote. La última entrega completa obtuvo
0,632, pero sus adaptadores públicos ya vieron todos los textos oficiales. Esta
prueba parte del modelo base para mantener una reserva independiente: no es una
revalidación de ese ensemble ni reutiliza su preentrenamiento con el corpus público.

Se conserva la arquitectura de su miembro Qwen3: primeras 27 capas, lecturas en
2/4/6/9/13/17/22/27, LoRA rango 16 y alpha 32 sobre las siete proyecciones,
pooling medio sin el primer token, LayerNorm por profundidad y cabezas normal y
centrada. El token final se fija en 151643. Para la GPU local de 8 GB se usa
NF4 con cálculo BF16 y AdamW paginado de 8 bits. La copia cuantizada pública de
Unsloth se carga mediante Transformers estándar, sin código remoto; versión,
transformación y hashes quedan en `outputs/augmentation_v004/base_provenance.json`.

La partición agrupa los prompts oficiales con semilla 20261023: 2.159 textos de
entrenamiento y 540 de validación. De las 856 muestras nuevas se admiten 700;
156 variantes de p081 se excluyen porque su tema de origen está reservado. Las
46 muestras admitidas con objetivo GPT-5.5 conservan su generador GPT-5.6 y su
marca de sustitución experimental. Las 18 clases tienen alguna muestra admitida,
con los recuentos parciales reales de Kimi, GLM y Qwen.

Ambas ejecuciones usan la misma inicialización, 300 actualizaciones del
optimizador, seis microbatches de tres respuestas del mismo prompt por paso y
los mismos hiperparámetros. La predicción primaria usa la cabeza normal sobre
los 540 textos oficiales; no usa los grupos verdaderos para centrar la validación.
Se guardan predicciones, resultados por clase y un intervalo pareado obtenido
remuestreando prompts. Una sola partición y semilla solo permiten una conclusión
exploratoria sobre este componente, no sobre la puntuación del ensemble completo.

```bash
.venv-qwen-augmentation/bin/python tools/download_qwen_trunk.py
.venv-qwen-augmentation/bin/python tools/evaluate_qwen_augmentation.py prepare
.venv-qwen-augmentation/bin/python tools/run_qwen_augmentation.py
```

El descargador conserva sin cambios los bytes de los tensores seleccionados y
omite la cabeza de generación y las capas superiores que no usa el clasificador.
Valida los rangos HTTP y reconstruye el índice safetensors; permite reanudar sus
fragmentos. La ejecución guarda estado en
`outputs/augmentation_v004/qwen14b_paired/status.json`, logs por fase y checkpoints
cada 25 pasos. `comparison.json` solo se escribe tras completar ambos modelos;
no se ha realizado un nuevo envío al leaderboard.

La búsqueda adicional en Kaggle está registrada en
`reports/augmentation_v004_kaggle_research.json`. El Open Pool v13 de
crtproduction declara 212.623 respuestas para las 18 clases, con licencia
CC BY-SA 4.0, fuentes y rutas de generación. Sus tablas incluyen 9.731 Kimi-K3,
11.891 GLM-5.3 y 4.566 Qwen3.8-Max. Son datos públicos existentes y no se cuentan
como nuevas generaciones propias. Se mantienen fuera de esta comparación para
medir primero el efecto de nuestro lote. Las diferencias observadas por otros
autores no son resultados de nuestro modelo.

La comparación se trasladó a un notebook privado de Kaggle a petición del
usuario al terminar el control local. El control local alcanzó 0,474074 de
balanced accuracy en los 540 textos reservados; no se completó su variante
con aumento en el portátil. Se conservan sus pesos y checkpoint.

Notebook remoto:
https://www.kaggle.com/code/shengkaizhu/ntl-qwen14b-augmentation-v004-paired

La versión 3 pasó la prueba de entrenamiento y arrancó dos procesos, uno por
T4, para repetir ambos brazos con la misma precisión FP16 y 300 actualizaciones
válidas cada uno. Repite también el control para que el cambio de hardware y
precisión no se confunda con el efecto de los datos. Los reintentos de AMP no
cuentan como actualizaciones válidas. El proceso de Kaggle continúa de manera
independiente del portátil. `comparison.json` y `per_class.csv` se copian a la
raíz de Outputs al completar ambos brazos; los adaptadores y checkpoints quedan
en `ntl_augmentation_project/outputs/augmentation_v004/qwen14b_paired/`.

Código y metadatos de lanzamiento:
`notebooks/kaggle/augmentation_v004/`. Entrada privada:
`shengkaizhu/ntl-private-augmentation-v004-paired-inputs`.
Estado y datos del traslado:
`reports/augmentation_v004_kaggle_handoff.json`.

Para consultar el progreso en directo:

```bash
/home/sheng/venvs/ml/bin/kaggle kernels logs shengkaizhu/ntl-qwen14b-augmentation-v004-paired --follow
```

## Resultado verificado y revisión del lote, 7 de noviembre de 2026

La versión 3 de la comparación de Kaggle terminó correctamente. El control
obtuvo 0,461111 de balanced accuracy y la mezcla con aumento 0,450000:
diferencia de −1,11 puntos porcentuales. El intervalo bootstrap pareado del
95 % es [−4,81; +2,59] puntos. No se observa mejora en esta prueba; la
incertidumbre tampoco permite afirmar un empeoramiento concluyente.

Se recalcularon las métricas a partir de los logits guardados y se comprobaron
los 540 IDs de validación, los hashes de inicialización, código y base, la
precisión y las 300 actualizaciones por brazo. Son 249 frente a 243 aciertos:
48 errores corregidos y 54 aciertos perdidos. La comparación es del componente
Qwen recién entrenado, en una partición y semilla, no del ensemble ni del
leaderboard. No explica por sí sola la causa de la diferencia.

Los resultados están en outputs/augmentation_v004/kaggle_v3_results/.
samples_evaluated.csv conserva exactamente las 856 filas del lote evaluado,
con el hash del manifiesto remoto. Solo 700 entraron en entrenamiento;
156 derivados de p081 quedaron fuera por pertenecer a un grupo reservado.

El overview oficial enumera seis áreas: filosofía, física, matemáticas,
biología, informática y prosa creativa:
https://www.kaggle.com/competitions/name-that-llm/overview/abstract.
Los primeros 50 prompts del plan se concentran en cinco asuntos inferidos de
grupos del train (Nash, comunidad de ciencia de datos, pérdida de lenguas y
cosmos, sistema vestibular y muerte térmica). Los seis últimos son un prompt
por área oficial. No constituyen once áreas ni un diseño equilibrado entre
las seis áreas. AGENTS.md exige contrastar futuras ampliaciones con el overview
y revisar la cobertura por área y modelo antes de generar.

Los reintentos posteriores añadieron 12 muestras válidas: 4 de Gemini 3.1 Pro,
1 de Gemini 3.6 Flash, 4 de Gemini 3.8 Flash y 3 de GLM-5.3-Flash.
El lote actual tiene 868 aceptadas y ninguna petición incierta pendiente.
Kimi sigue en 3, GLM-5.3 en 9 y Qwen3.8-Max en 24 por capacidad o cuota;
15 clases alcanzan el mínimo de 50. Genspark tampoco dispone de cuota gratuita.
Las nuevas filas no participaron en la comparación terminada ni se ha lanzado
otro entrenamiento. Los fallos reintentados conservan su historial.

El detalle verificable está en reports/augmentation_v004_completed_review.json.

### Auditoría del nivel de razonamiento

La inspección de los rollouts originales confirma effort=high en las 230
respuestas GPT usadas como augmentation, incluidas las sustitutas de GPT-5.5.
La descripción medium en generation_parameters es una cadena fija errónea del
generador; no representa el valor observado. Los históricos se conservan y la
rectificación queda en reports/augmentation_v004_reasoning_audit.json.
En Gemini hay valores High, Medium y Low registrados, además de capturas
ambiguas del selector que incluyen las opciones del menú. No se confirmó un
nivel uniforme ni conocemos el nivel de generación del corpus oficial.
El razonamiento es una hipótesis por comprobar con una comparación controlada,
no una causa demostrada de la caída de puntuación.

## Sustitución de Claude y Codex por una tanda con low

El usuario pidió eliminar las generaciones CLI del lote activo y conservar los
mismos prompts para una nueva tanda con razonamiento distinto. Se eliminaron
560 filas de pilot_v004, con su evidencia de generación activa, incluidos los
sustitutos de GPT-5.5; permanecen 308 respuestas de otros proveedores. Los
artefactos del experimento terminado siguen siendo históricos. El inventario
con hashes de lo eliminado está en reports/augmentation_v005_deletion.json.

tools/regenerate_low_reasoning.py prepara y genera pilot_v005_low: los mismos
56 prompts para los cinco Claude y los cuatro GPT disponibles, sin sustitutos.
Cada llamada fija low. En Codex se contrasta con el rollout y se rechaza una
discordancia; en Claude se guarda el argumento solicitado y la identidad
devuelta, sin afirmar que se conoce su presupuesto interno. La cobertura por
área y modelo está en planned_coverage.csv y accepted_coverage.csv. Es una
comparación con prompts fijos elegida por el usuario, no un nuevo diseño
equilibrado de las seis áreas.

```bash
/home/sheng/venvs/ml/bin/python -B -m tools.regenerate_low_reasoning status
/home/sheng/venvs/ml/bin/python -B -m tools.prepare_low_reasoning_experiment
```

El preparador congela las nuevas muestras junto con las 296 respuestas de
navegador usadas en v004, antes de aplicar la misma exclusión por grupo de
origen. Compara entrenamiento oficial con la mezcla nueva, sobre los mismos
540 textos reservados y con 300 actualizaciones por brazo. La desaparición de
los sustitutos y las nuevas realizaciones de las respuestas también cambian:
una eventual diferencia no puede atribuirse solo al razonamiento.

El paquete local y el notebook privado se preparan en
outputs/augmentation_v005_low/kaggle_input/ y
notebooks/kaggle/augmentation_v005_low/. Una revisión automática rechazó la
subida sin autorización explícita para ese destino y payload; el estado de esa
autorización queda en reports/augmentation_v005_remote_approval.json. El modo
--prepare-only de tools.run_low_reasoning_campaign no sube ni ejecuta nada.

La tanda v005_low terminó con 504 respuestas aceptadas (56 por cada uno de
los nueve modelos), sin rechazos ni peticiones pendientes. Los 224 registros
Codex confirman effort=low; las 280 respuestas Claude conservan la solicitud
explícita low y la identidad validada por metadatos. El paquete de evaluación
preparado tiene 800 muestras nuevas/conservadas, de las que 654 se admiten y
146 se excluyen por grupo de origen. La reserva oficial sigue siendo de 540.
No se ha subido el paquete ni iniciado ese entrenamiento; está pendiente de
autorización explícita tras el rechazo automático. Resumen verificable:
reports/augmentation_v005_low_prepared.json.

El usuario autorizó expresamente la subida y ejecución privadas. El dataset
quedó disponible y la versión 2 del notebook con la entrada adjunta pasó a
RUNNING tras esperar la cola. URL canónica:
https://www.kaggle.com/code/shengkaizhu/ntl-qwen14b-augmentation-v005-low-reasoning
La entrada y el notebook son privados; no se ha enviado al leaderboard.

## Corpus públicos adicionales auditados el 7 de noviembre de 2026

Se indexaron 107 temas de Discussions, se leyeron 12 temas seleccionados y se
descargaron nueve corpus en data/external/research_20261107/. Las comprobaciones
cubren etiquetas declaradas, columnas de procedencia/razonamiento, longitud,
párrafos y duplicados exactos normalizados. Son 254.089 textos distintos entre
las fuentes; no se encontraron coincidencias exactas con el train oficial ni
autores contradictorios para un mismo texto normalizado. Esto no descarta
paráfrasis ni ascendencia compartida de prompts.

Open Pool ya contiene muchas filas de los otros corpus: no sumar sus tamaños.
El archivo passages_clean.csv de prvsiyan incluye 252 filas train_regen; 90
proceden de grupos reservados en nuestra validación y deben excluirse. Los
pesos match_weight de Open Pool usan el train oficial completo: recalcularlos
solo con los prompts de ajuste antes de usarlos en un ensayo con reserva.

Se preparó un candidato para revisión con 1.080 filas de prvsiyan, solo split
new y las seis áreas oficiales: 10 prompts por área, los 18 modelos en cada
prompt, 60 respuestas por modelo. Pasa los filtros de 40–250 palabras, párrafo
único y ausencia de duplicados exactos oficiales. Está en
data/external/research_20261107/review_candidate_prvsiyan_six_areas.csv.
No se ha añadido a la comparación low ni se afirma mejora con él.

Resumen y tablas: reports/external_data_20261107/review_summary.json, audit.json,
per_model_coverage.csv, cross_source_overlap.csv y review_candidate.json.

La ejecución v005_low superó el smoke test de dos actualizaciones y arrancó
los brazos baseline y augmented, uno por T4, con objetivo de 300 actualizaciones
válidas cada uno. El proceso tools.run_low_reasoning_campaign sigue el estado,
descarga las salidas y ejecuta tools.summarize_low_reasoning_results al terminar.
La fase actual y la URL canónica están en
reports/augmentation_v005_low_kaggle_handoff.json.


## Nuevas pruebas de representación de estilo · 7 de noviembre de 2026

Los dos notebooks son autónomos y están ejecutados. Usan originales, encoders
congelados y cinco folds exteriores agrupados por prompt. Cada entrenamiento
exterior reserva desarrollo interior para seleccionar hiperparámetros. Balanced
accuracy OOF sobre 2.699 filas; el intervalo remuestrea prompts completos.

| Notebook | Control | Variante | Diferencia e intervalo del 95%, en puntos |
| --- | --- | --- | --- |
| [style_memory](notebooks/style_memory.ipynb) | RoBERTa + lineal: 33.00% | StyleDistance + lineal: 30.23% | -2.78 [-4.52; -0.96] |
| [prompt_subspace](notebooks/prompt_subspace.ipynb) | Sin proyección: 33.00% | Proyección elegida en desarrollo: 32.82% | -0.19 [-1.08; +0.70] |

StyleDistance también compara una memoria de prototipos por autor: 15,45% frente
a 13,00% con RoBERTa, ambos por debajo de sus cabezas lineales. Los vectores y
prototipos pueden conservar contenido; sus coordenadas no son reglas de estilo.
La segunda prueba estima efectos conjuntos de autor y prompt por mínimos
cuadrados, calcula una SVD de los efectos de prompt y atenúa direcciones usando
solo parámetros de entrenamiento. No necesita agrupar las respuestas de test.

Los resultados no son comparables directamente con el holdout de 540 filas de
los notebooks anteriores. Los intervalos son condicionales a estas particiones
y no eliminan el sesgo de selección del historial del proyecto. Ambos ensayos
conservan las configuraciones, predicciones, recall por clase y modelos finales;
no modifican generaciones ni evaluaciones históricas y no enviaron al leaderboard.

Ejecuciones: `outputs/style_memory/20261107T203556921818Z/` y
`outputs/prompt_subspace/20261107T204109691238Z/`. Para otro equipo o Kaggle hay
que adjuntar los snapshots indicados en cada notebook; se validan por hash.
El test local tiene tres ejemplos. Las entregas son artefactos experimentales.

[reports/new_ideas_20261107.json](reports/new_ideas_20261107.json) separa estas
pruebas de las ideas pendientes: canal deslexicalizado, adversario de prompt,
RNN de caracteres con cabezas por autor y especialistas para confusiones. Cada
idea incluye control, riesgos y fuentes cuando procede. Son hipótesis, no
mejoras demostradas. Los notebooks contienen enlaces a las fuentes primarias.

En `prompt_subspace`, la regla final de moda y desempate eligió no proyectar;
ambas entregas finales coinciden. La evaluación OOF conserva las proyecciones
seleccionadas en cuatro de los cinco folds y no se recalculó tras esa exportación.


## Notebooks de nuestras ideas como informes científicos

La revisión se aplica únicamente a estos **seis experimentos**. Incluyen resumen,
hipótesis justificadas, notación, **28 ecuaciones numeradas**, protocolo,
explicación de los bloques, interpretación de resultados, limitaciones y referencias.
Se conservaron íntegramente sus **53 celdas de código** y sus salidas.

| Idea | Notebook |
| --- | --- |
| CNN sobre embeddings congelados | [cnn_embeddings](notebooks/cnn_embeddings.ipynb) |
| Estilometría explícita + TF-IDF | [stylometry_tfidf](notebooks/stylometry_tfidf.ipynb) |
| Encoder siamés y negativos difíciles | [siamese_hard_negatives](notebooks/siamese_hard_negatives.ipynb) |
| Activaciones CNN + Transformer | [conv_transformer](notebooks/conv_transformer.ipynb) |
| Encoder de estilo y prototipos por autor | [style_memory](notebooks/style_memory.ipynb) |
| Atenuación del subespacio de prompt | [prompt_subspace](notebooks/prompt_subspace.ipynb) |

Las ecuaciones se renderizaron sin errores y las tablas citan sus artefactos.
Se distinguen los controles y protocolos: los resultados de una reserva histórica
no se comparan directamente con cinco folds exteriores como si fueran la misma prueba.

La primera edición se extendió por error a otros catorce notebooks. EDA, baselines
anteriores, envíos y copias históricas se han restaurado exactamente a la versión
local previa. El [registro de revisión](reports/notebook_paper_revision_20261107.json)
conserva la corrección de alcance y la verificación de hashes. El
[archivo de originales](reports/notebook_paper_originals_20261107.zip) mantiene las
copias locales anteriores para trazabilidad.

## Dossier de investigación sobre estilometría

El [documento en PDF](reports/stylometry_research_20261107/estilometria.pdf)
reúne 27 páginas, 45 referencias anotadas y 22 ecuaciones. Incluye fundamentos,
rasgos clásicos, sintaxis, redes de palabras funcionales, representaciones de estilo,
interacción tardía, atribución de LLMs, los seis experimentos del proyecto y ocho
propuestas pendientes con sus controles. Distingue publicaciones, preprints,
resultados propios y derivaciones matemáticas.

También están disponibles el [HTML autónomo](reports/stylometry_research_20261107/estilometria.html),
la [bibliografía BibTeX](reports/stylometry_research_20261107/references.bib)
y el [inventario de evidencia](reports/stylometry_research_20261107/evidence.json).
El paquete incluye fuentes editables, scripts de regeneración y validaciones de
ecuaciones, enlaces y hashes. Esta investigación no modifica los seis notebooks
ni vuelve a entrenar sus modelos.
