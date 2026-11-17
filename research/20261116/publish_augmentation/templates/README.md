# Data augmentation v006 + v007

Publicación incremental de respuestas sintéticas aceptadas para Name That LLM.
Los recuentos y la fecha de corte están en `manifest.json`; cada commit conserva
una instantánea reproducible. Fija el SHA del commit cuando entrenes o compares.

## Contenido y carga

- `samples.csv`: una fila por respuesta aceptada, con modelo, texto, lote, área,
  subtema, longitud pedida y nivel de evidencia de identidad/razonamiento.
- `prompts.csv`: las 480 instrucciones exactas de los dos planes (240 por plan).
- `provenance.jsonl`: evidencia mínima por muestra; enlazar `id == provenance_id`.
- `coverage.csv`: recuentos por modelo, lote y área.
- `manifest.json`: fecha de corte, clases, recuentos, hashes y limitaciones.
- `load_data.py`: comprobador y cargador sin dependencias externas (Python 3.10+).

```bash
python load_data.py --verify-only
```

```python
from load_data import load_samples
rows = load_samples()  # excluye bots de Poe por defecto
all_published_rows = load_samples(include_platform_bots=True)
```

Los dos resultados se solapan: el segundo incluye el primero. `samples.csv`
contiene todo lo publicado, incluidos los bots marcados como experimentales.
`model` es la etiqueta y coincide con `training_target`; se mantienen las 18
clases en el manifiesto aunque algunas no tengan respuestas sintéticas.

## Planes, cobertura y evaluación

v006 incluye 240 prompts propios sobre diez subtemas de cada una de seis áreas,
con cuatro longitudes por subtema. Las rutas nativa y Poe comparten esos prompts:
no son dos planes ni se duplican pares modelo/prompt. v007 contiene otros 240
prompts y solo los nueve modelos CLI disponibles; no representa cobertura
uniforme de las 18 clases. Su columna `source_batch` conserva el lote original.

Las áreas son `philosophy`, `physics`, `mathematics`, `biology`, `computing` y
`creative`. El subtema es una anotación distinta del área. La cobertura realmente
aceptada puede estar desequilibrada aunque el plan tenga cuotas iguales.

Los prompts de estos dos planes son tareas nuevas del proyecto;
`source_prompt_group` vacío significa que no se les asignó un grupo oficial de
origen. No demuestra ausencia universal de solapamiento temático. Para validar,
agrupar por `prompt_id` y, si se busca independencia temática, por subtema.
Conservar todos los derivados de un prompt fuera del ajuste cuando ese prompt
sea reservado. Ajustar transformaciones y elegir modelos solo con ajuste/desarrollo.

Esta publicación no contiene los textos oficiales de train/test ni reproduce
la copia congelada de ningún experimento anterior. Tener más filas válidas no
prueba mejora de clasificación. Evaluar con controles comparables. No cambiar
una instantánea de entrenamiento mientras el experimento está ejecutándose.

El paquete v005_low anterior permanece separado. Estos nuevos lotes son una
ampliación de datos; no concatenar distintas revisiones de este mismo paquete,
porque las versiones nuevas incluyen las anteriores.

## Identidad, razonamiento y procedencia

- `provider_metadata_verified`: metadatos de Claude validados; no prueba que
  coincida el snapshot exacto con el corpus del concurso.
- `experimental_configured_model`: modelo configurado de Codex, validado junto
  con el esfuerzo observado en el rollout; no es identidad independiente del servidor.
- `experimental_ui_selected_model`: selector exacto en la interfaz del proveedor.
- `experimental_platform_selected_model`: selección en una plataforma como Genspark.
- `experimental_platform_selected_bot`: bot oficial seleccionado en Poe; no
  garantiza la versión efectiva del backend. Opt-in explícito en el cargador.

Se conserva `requested_reasoning_effort`, `observed_reasoning_effort` y
`reasoning_evidence_status`. Pedir low no demuestra que el servidor lo aplicara.
Los selectores que enumeran varias opciones son ambiguos y no se convierten en
un esfuerzo observado. El presupuesto efectivo no expuesto queda como null.
No se incluyen sustitutos de modelos faltantes ni respuestas pendientes/rechazadas.

La evidencia permite comprobar el prompt, el hash del texto y la configuración
registrada. Se exportan hashes de los registros privados originales para auditoría;
no se publican rollouts, credenciales, identificadores de sesión/respuesta ni URLs
privadas de conversaciones. `source_host` contiene únicamente el dominio del servicio.
Cuando una respuesta se recuperó mediante Copiar, se conserva el método y su hash:
es la misma generación, no una respuesta nueva. Los originales privados se archivan.

El hash normalizado del texto usa espacios compactados, strip y Unicode casefold.
Los hashes de archivos corresponden a sus bytes exactos. Un commit posterior puede
incorporar más muestras; el historial de Git conserva los cortes publicados.
