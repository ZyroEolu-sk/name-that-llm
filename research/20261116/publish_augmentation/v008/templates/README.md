# Data augmentation v008 — Claude y GPT disponibles

Publicación incremental independiente de v005_low y v006_v007. Incluye solo las
muestras nuevas aceptadas del lote pilot_v008_six_areas_low. Fijar el commit para
reproducibilidad; no concatenar revisiones de este mismo paquete.

El usuario autorizó el 16 de noviembre ampliar los modelos disponibles sin exigir
una distribución uniforme entre las 18 clases. Plan: hasta 240 respuestas por cada
uno de nueve modelos, 2.160 celdas en total. La cantidad real está en manifest.json.
Los modelos avanzan por separado; cuotas, acceso o resultados inciertos pueden
interrumpir una vía sin detener las demás. GPT-5.5 no tiene una vía disponible
verificada y no se reemplaza por otro modelo.

Modelos: claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5,
claude-sonnet-5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra.

## Archivos y carga

- samples.csv: texto, etiqueta, área, subtema, lote y evidencia de identidad/esfuerzo.
- prompts.csv: 240 instrucciones nuevas del proyecto, distintas de v006 y v007;
  60 subtemas, diez por área, con longitudes objetivo 60, 100, 150 y 200 palabras.
- provenance.jsonl: evidencia mínima por muestra, enlazada por id == provenance_id.
- coverage.csv: recuentos por modelo, lote y área.
- manifest.json: recuentos, 18 clases originales (también las ausentes), hashes y corte.
- load_data.py: verificador y cargador estándar Python 3.10+, sin dependencias.

```bash
python load_data.py --verify-only
```

```python
from load_data import load_samples
rows = load_samples()
```

Las seis áreas son philosophy, physics, mathematics, biology, computing y creative.
El subtema es distinto del área. Las cuotas iguales de área son una decisión del
plan, no un requisito de cobertura uniforme entre autores. No se eliminan respuestas
válidas para equilibrar clases. model coincide con training_target.

## Procedencia y límites

Claude: provider_metadata_verified indica metadatos de respuesta validados; no
prueba que coincida el snapshot exacto del corpus del concurso. GPT mediante Codex:
experimental_configured_model indica configuración y esfuerzo comprobados en el
rollout; no es una verificación independiente de la identidad del servidor.

Se solicita low en todas las llamadas. Se conserva el esfuerzo observado cuando
está expuesto; el presupuesto efectivo del servidor desconocido queda como null.
Una llamada por celda, sin reenviar resultados inciertos. No se incluyen respuestas
pendientes/rechazadas, sustitutos, rollouts, credenciales, identificadores de sesión,
URLs privadas de conversación ni textos oficiales de train/test. Los hashes de los
registros originales privados permiten enlazar la auditoría sin publicar esos registros.

source_prompt_group vacío indica que no se asignó un grupo oficial al prompt propio;
no demuestra independencia temática universal. Separar ajuste/desarrollo/reserva por
prompt y, para independencia temática, por subtema. Ajustar transformaciones y elegir
modelos solo con ajuste/desarrollo. No incorporar esta publicación viva a un
experimento iniciado. Más muestras no acreditan una mejora de clasificación.

Este paquete puede combinarse con un corte fijado de v006_v007: no contiene sus
filas y el exportador excluye textos normalizados ya publicados allí y en v005_low.
El hash normalizado usa espacios compactados, strip y Unicode casefold; los hashes
de archivos representan bytes exactos. No modificar etiquetas para equilibrar.
