# Data augmentation v005_low

Paquete autónomo de respuestas sintéticas para **Name That LLM**. Incluye datos,
procedencia por respuesta y un cargador que reproduce la reserva por prompt.
Leer también [AGENTS.md](AGENTS.md) antes de entrenar o comparar resultados.

## Qué contiene

| Archivo | Contenido | Uso |
| --- | --- | --- |
| `active_samples.csv` | 812 respuestas aceptadas de 17 modelos | Todo el aumento activo disponible |
| `evaluation_samples.csv` | 800 de esas mismas respuestas | Copia exacta de las muestras sintéticas del ensayo v005_low |
| `prompts.csv` | 56 instrucciones compartidas y su procedencia temática | Interpretar las respuestas y auditar el diseño |
| `provenance.jsonl` | 812 registros, uno por `id` | Revisar identidad, instrucción y razonamiento |
| `coverage.csv` | Recuento por modelo, lote y área | Comprobar qué clases y áreas tienen cobertura |
| `manifest.json` | Recuentos, receta de partición y hashes SHA-256 | Verificar la integridad del paquete |
| `load_data.py` | Carga, validación y partición sin fuga por grupo | Preparar entrenamiento y validación |
| `requirements.txt` | Dependencias del cargador | Instalar en otro equipo |

**Elegir un único CSV de muestras.** Los dos CSV se solapan: las 800 filas de
evaluación están incluidas en las 812 activas. No concatenarlos.

El paquete contiene solo respuestas sintéticas propias. Los textos oficiales de
`train.csv` y `test.csv`, los corpus públicos investigados, los pesos y los
rollouts completos de los CLI se obtienen o conservan por separado. El cargador
no necesita credenciales de los proveedores ni acceso a esos rollouts.

## Lotes y cobertura de modelos

| Lote original | Filas activas | Descripción |
| --- | ---: | --- |
| `pilot_v004` | 308 | Respuestas retenidas de Gemini, GLM, Kimi y Qwen obtenidas por navegador o plataformas |
| `pilot_v005_low` | 504 | 56 respuestas por cada uno de los cinco Claude y cuatro GPT disponibles; `low` solicitado explícitamente |

En v004 se eliminaron del lote activo las 560 generaciones antiguas de Claude y
Codex, incluidos los sustitutos de GPT-5.5. Este paquete no las reincorpora.

La tanda nueva cubre `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`,
`claude-opus-5`, `claude-sonnet-5`, `gpt-5.6-luna`, `gpt-5.6-sol`,
`gpt-5.6-terra` y `gpt-6-astra`: 56 filas por modelo.

Las otras clases tienen estos recuentos: Gemini 3.1 Pro 54; Gemini 3.6, 3.7 y
3.8 Flash 55 cada una; GLM-5.3-Flash 53; GLM-5.3 9; Qwen3.8-Max 24; Kimi-K3 3.

**No hay respuestas sintéticas de GPT-5.5.** El clasificador del concurso sigue
teniendo 18 clases: GPT-5.5 se aprende de sus ejemplos oficiales. No asignar
respuestas de otro GPT a esa clase para completar el recuento.

## Diccionario de columnas de los CSV de muestras

| Columna | Interpretación |
| --- | --- |
| `id` | Identificador único y estable de la respuesta sintética |
| `text` | Respuesta final que se puede usar como entrada del clasificador |
| `model` | Modelo generador declarado; etiqueta de clasificación |
| `training_target` | Etiqueta prevista en el experimento; en todo este paquete coincide con `model` |
| `prompt_id` | Identificador de la instrucción sintética, compartido entre modelos; enlaza con `prompts.csv` |
| `source_prompt_group` | Grupo del train oficial cuyas respuestas inspiraron el tema; fundamental para excluir derivados de la reserva |
| `topic` | Categoría histórica del plan; mezcla nombres de áreas y asuntos concretos. No usar como taxonomía oficial |
| `domain` | Área primaria normalizada: una de las seis áreas oficiales |
| `subtopic` | Asunto concreto normalizado de la instrucción |
| `target_words` | Longitud solicitada; no es la longitud exacta ni un límite de tokens |
| `requested_reasoning_effort` | `low` en la nueva tanda CLI; vacío en filas sin ese metadato. Vacío no significa razonamiento desactivado |
| `label_status` | Nivel de evidencia de identidad, explicado más abajo |
| `source_label_status` | Evidencia de identidad antes de cualquier mapeo de etiqueta; se conserva por procedencia |
| `text_sha256` | SHA-256 del texto tras compactar espacios, recortar y aplicar Unicode `casefold()` |
| `source_batch` | `pilot_v004` o `pilot_v005_low` |
| `provenance_id` | Clave para buscar el registro con el mismo `id` en `provenance.jsonl` |
| `evidence_file` | Archivo de evidencia exportada: `provenance.jsonl`, relativo a esta carpeta |
| `is_in_frozen_evaluation` | Indica si la fila forma parte de `evaluation_samples.csv` |

`domain` y `subtopic` son anotaciones de interpretación de las instrucciones,
no etiquetas de autor ni nuevos ejemplos. Por ejemplo, un texto poético sobre
la muerte térmica tiene área primaria `creative` y contenido de física.

## Qué sabemos de la identidad y el razonamiento

| `label_status` | Evidencia disponible | Límite |
| --- | --- | --- |
| `provider_metadata_verified` | Claude: identificadores del modelo en los metadatos devueltos por el proveedor | No establece igualdad de snapshot o parámetros con el corpus oficial |
| `experimental_configured_model` | GPT: ID configurado en Codex y valor observado en el rollout | Codex no devuelve un nombre de modelo del servidor independiente de la configuración |
| `experimental_ui_selected_model` | Modelo seleccionado en la interfaz del proveedor | La selección visible no verifica el backend |
| `experimental_platform_selected_model` | Modelo seleccionado en una plataforma, por ejemplo Genspark | La versión efectiva no se verifica de manera independiente |
| `experimental_platform_selected_bot` | Bot seleccionado en una plataforma, por ejemplo Poe | Identifica el bot, no garantiza una versión interna del modelo |

En las **224 respuestas nuevas de GPT**, los rollouts confirman `effort=low`.
En las **280 respuestas nuevas de Claude**, se envió `--effort low` y se validó
la identidad devuelta; el presupuesto efectivo interno no queda expuesto.
En las respuestas de navegador los niveles pueden variar o no estar medidos.

El ledger conserva `reasoning.observed_selector_text` tal como se capturó. Un
texto que incluya varias opciones del menú es ambiguo: no interpretarlo como
un valor efectivo. `effective_server_budget: null` significa desconocido.
No conocemos el razonamiento usado para generar el corpus oficial.

### Campos del ledger JSONL

Cada línea es un objeto independiente. `id`, `source_batch`, `model`,
`training_target`, `prompt_id`, `source_prompt_group`, `text_sha256`,
`label_status` y `source_label_status` tienen el mismo significado que en los CSV.

| Campo adicional | Interpretación |
| --- | --- |
| `prompt` | Instrucción de usuario exacta enviada para esa respuesta; coincide con la de `prompts.csv` |
| `generated_at` | Momento de captura o generación registrado por el colector; no fecha de entrenamiento del modelo |
| `interface` | Método de acceso registrado, por ejemplo `codex-cli`, `claude-code-cli` o un navegador; null si el registro antiguo no lo incluía |
| `route` | Ruta de acceso registrada; puede faltar en registros antiguos |
| `source_host` | Dominio de la interfaz web original, sin el identificador privado de conversación; null en los CLI |
| `provider` | Proveedor declarado por el colector cuando está disponible |
| `response_model` | ID de modelo de la respuesta del proveedor, cuando la ruta lo expone; null en Codex |
| `configured_models` | IDs que figuran en la configuración de ejecución de Codex; no son una confirmación independiente del servidor |
| `canonical_models`, `model_usage_models`, `usage_providers` | Identidad y proveedor registrados en los metadatos de uso de Claude; null cuando esa evidencia no existe |
| `selected_model` | Texto del modelo o bot seleccionado en la interfaz; no usar como prueba de versión interna |
| `reasoning.requested_effort` | Esfuerzo solicitado explícitamente al CLI; null cuando no consta una solicitud comparable |
| `reasoning.configured_efforts` | Valores observados en el contexto de ejecución de Codex; `['low']` en la nueva tanda |
| `reasoning.observed_selector_text` | Captura del selector de pensamiento del navegador; puede ser ambigua o estar ausente |
| `reasoning.effective_server_budget` | Siempre null: no se publica una medida independiente del presupuesto efectivo del servidor |
| `generation_settings` | Solo los ajustes capturados: temperatura, herramientas, búsqueda web, plan o modo. Un campo ausente significa que no se registró |
| `application_system_prompt` | Instrucción de sistema suministrada por nuestro generador CLI, cuando consta. No incluye instrucciones internas ocultas del proveedor |
| `identity_limitation` | Limitación de identidad conservada del registro original, si existía |
| `source_record_sha256` | Hash de bytes del registro de evidencia local antes de la exportación mínima; el registro completo no se distribuye aquí |

El ledger no copia el texto de respuesta: este se encuentra en el CSV y se
vincula mediante `id` y `text_sha256`. `null` significa desconocido o no
registrado; no convertirlo en una confirmación negativa de una opción.

Los textos son respuestas de los modelos indicados, no imitaciones de otros
autores. Se envió la misma instrucción compartida a cada modelo disponible,
en llamadas independientes. No se proporcionaron respuestas oficiales como
contexto para esas llamadas.

## Las seis áreas y la limitación temática del plan

El [overview oficial](https://www.kaggle.com/competitions/name-that-llm/overview/abstract)
enumera filosofía, física, matemáticas, biología, informática y prosa creativa.
El plan histórico contiene 50 variantes de cinco asuntos del train y después
un prompt por cada área. Las instrucciones originales del concurso no están
disponibles: esos temas se infirieron a partir de respuestas oficiales.

| Área primaria | Prompts distintos del plan |
| --- | ---: |
| `creative` | 21 |
| `mathematics` | 11 |
| `computing` | 11 |
| `biology` | 11 |
| `physics` | 1 |
| `philosophy` | 1 |

Son 56 prompts y seis áreas, con cobertura desigual. Los cinco asuntos iniciales
son Nash, comunidad de ciencia de datos, pérdida de lenguas y cosmos, sistema
vestibular y muerte térmica. No son cinco áreas oficiales adicionales. El
usuario eligió mantener las instrucciones para comparar el cambio de razonamiento.

## Validación y reproducción

Separar primero los ejemplos **oficiales** por su `prompt_id`, con
`GroupShuffleSplit(test_size=0.2, random_state=20261023)`. Excluir del aumento
las filas cuyo `source_prompt_group` caiga en los grupos oficiales reservados.
Separar solo los nuevos `prompt_id` sintéticos no evita la fuga temática.

Con los 2.699 ejemplos oficiales originales:

| Selección sintética | Filas totales | Admitidas para ajuste | Excluidas por origen reservado |
| --- | ---: | ---: | ---: |
| `evaluation` | 800 | 654 | 146 |
| `active` | 812 | 665 | 147 |

En ambos casos quedan 2.159 oficiales para ajuste y 540 para validación.
Las 12 filas adicionales de `active` se generaron después del primer ensayo de
v004; se mantuvieron fuera de la copia v005 para conservar fijo el resto del
aumento mientras se sustituía Claude/Codex.

Desde la raíz de esta carpeta, con los originales descargados por separado:

```bash
python -m pip install -r requirements.txt
python load_data.py --dataset evaluation --official-train /ruta/train.csv --out /tmp/ntl-prepared
```

Para validar el paquete sin preparar un entrenamiento:

```bash
python load_data.py --verify-only
```

El cargador comprueba hashes, IDs, etiquetas, procedencia y la separación por
grupo. Produce `fit_original.csv`, `validation.csv`, `extra_fit.csv`,
`excluded_by_source_group.csv`, `fit_augmented.csv` y `split_report.json`.
Esos archivos se generan localmente; no forman parte de esta publicación.

Ejemplo de lectura directa:

```python
from pathlib import Path
import json
import pandas as pd

root = Path('data/augmentation/releases/v005_low')  # ajustar a tu checkout
samples = pd.read_csv(root / 'evaluation_samples.csv')
evidence = {r['id']: r for r in map(json.loads, (root / 'provenance.jsonl').read_text().splitlines())}
assert samples['model'].eq(samples['training_target']).all()
first = samples.iloc[0]
print(evidence[first['provenance_id']]['reasoning'])
```

## Qué resultados se pueden afirmar

El ensayo v004 anterior obtuvo 46,11 % de balanced accuracy en el control y
45,00 % con aquel aumento. Esos resultados no corresponden a las nuevas
respuestas `low`. El resultado de v005 debe consultarse en su informe terminado,
sin inferirlo de que la generación haya pasado sus controles de calidad.

La receta v005 usa un clasificador Qwen3-14B-Base de 27 capas con QLoRA, las
mismas 540 respuestas oficiales reservadas, inicialización compartida y 300
actualizaciones válidas por brazo. No es una evaluación del ensemble completo
ni una nueva puntuación de leaderboard.

Respecto a v004 cambian las respuestas generadas, el razonamiento solicitado y
la eliminación de 46 sustitutos de GPT-5.5 del ajuste. Una diferencia no permite
atribuir causalidad solo al razonamiento. Los originales siguen la
[descripción oficial de los datos](https://www.kaggle.com/competitions/name-that-llm/data).
