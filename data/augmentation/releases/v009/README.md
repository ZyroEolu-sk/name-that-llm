# v009: generaciones con prompts reconstruidos del conjunto de ajuste

Este paquete contiene nuevas respuestas generadas por el proyecto usando las
reconstrucciones de **pjmathematician**, publicadas en
[Reconstructed train prompts for all 150 prompt_ids](https://www.kaggle.com/competitions/name-that-llm/discussion/749455)
y en [Name That LLM - Reconstructed Train Prompts](https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed).

Los prompts originales de esa fuente y las adaptaciones de prompts de este paquete
se distribuyen bajo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Cambios: selección de96 grupos del fit local y añadido de un sufijo que solicita
idioma inglés, un párrafo sin título/listas y una longitud aproximada. El campo
inferred_prompt conserva la reconstrucción íntegra; prompt contiene la petición
exacta enviada. El autor reconstruyó cada prompt con Claude Sonnet5 a partir de
las respuestas oficiales de ese grupo, retirando las etiquetas de modelo.
**Son estimaciones, no los prompts originales confirmados.** La confianza guardada
es una autoevaluación del modelo reconstructor, no una probabilidad calibrada.

No usamos la segunda reconstrucción global del protocolo ni sus ejemplos nuevos:
se basaron en los150 grupos juntos. No redistribuimos las respuestas oficiales.

## Cola y cobertura

96 grupos oficiales de ajuste ×12 longitudes ×9 modelos =10.368 celdas previstas.
Tres tandas consecutivas de384 instrucciones por modelo; no requiere intervención
entre tandas. Longitudes:60,100,150,200;45,85,130,180;70,115,165,220 palabras.
No se exige igualdad entre autores ni entre áreas. Las cuotas y los resultados
inciertos pueden detener un modelo; no se reenviarán automáticamente peticiones
inciertas. Rechazos y pendientes no aparecen en samples.csv. planned no significa
que todas las respuestas se hayan obtenido; consultar accepted_rows del manifiesto.

Modelos: claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5,
claude-sonnet-5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra y gpt-6-astra.
GPT5.5 no se sustituye. Las18 clases siguen enumeradas en manifest.json, también
las que no tienen muestras de este lote.

source_domain conserva la clasificación propuesta por el reconstructor, que tiene
más categorías que las seis oficiales. domain es una anotación del proyecto en
las seis áreas conocidas: philosophy,physics,mathematics,biology,computing,creative.
Las correspondencias aproximadas están explicadas en domain_justification; no son
etiquetas oficiales recuperadas. subtopic es el tema original de la reconstrucción.

## Prevención de contaminación y evaluación

Solo se generan derivados de los96 grupos de ajuste del protocolo local original;
los24 de desarrollo y30 de reserva quedan excluidos. Los conjuntos constan en
manifest.json. **Separar por source_prompt_group**, no por prompt_id: las doce
variantes de longitud comparten el mismo origen. Si cambia la partición, volver a
filtrar los derivados por ese origen. No basta con que el texto generado sea nuevo.

La aparición de temas parecidos en otros grupos sigue siendo posible. Este lote
no entra automáticamente en ningún entrenamiento ni modifica snapshots evaluados.
No demuestra mejora de clasificación o del leaderboard. Fijar commit para cualquier
experimento. La reserva histórica sigue siendo evidencia exploratoria.

## Contenido, identidad y carga

- samples.csv: una fila por respuesta aceptada, con texto, modelo, área y procedencia.
- prompts.csv: las1.152 instrucciones, origen oficial, reconstrucción, atribución,
  confianza, licencia, hash de fuente y número de tanda.
- provenance.jsonl: evidencia mínima por muestra; enlazar id == provenance_id.
- coverage.csv: cantidades por modelo, lote y área.
- manifest.json: corte, recuentos, hashes, particiones y limitaciones.
- load_data.py: verificador/cargador Python3.10+ sin dependencias externas.

```bash
python load_data.py --verify-only
```

```python
from load_data import load_samples
rows = load_samples()
```

provider_metadata_verified identifica metadatos Claude comprobados; no acredita
el mismo snapshot del concurso. experimental_configured_model conserva el modelo
y esfuerzo configurados de Codex; no es verificación independiente del servidor.
Se pide low; el presupuesto efectivo no expuesto permanece desconocido.

Sin rollouts, credenciales, IDs de sesión, URLs privadas ni sustitutos. La evidencia
incluye hashes de los originales privados para auditar sin redistribuirlos.

Es un paquete independiente de v005_low, v006_v007 y v008; no incluye sus muestras.
No concatenar distintas revisiones de este mismo paquete: las nuevas contienen las
anteriores. El hash de texto compacta espacios, strip y Unicode casefold; los hashes
de archivos corresponden a bytes exactos.
