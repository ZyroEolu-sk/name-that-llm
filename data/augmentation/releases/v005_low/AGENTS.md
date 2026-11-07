# Instrucciones para agentes que consuman este paquete

1. Leer README.md y manifest.json antes de entrenar. Este paquete contiene solo
   aumento sintético; descargar los originales oficiales por separado.
2. Elegir `evaluation_samples.csv` para reproducir v005 o `active_samples.csv`
   para usar todo lo disponible. No concatenarlos: se solapan.
3. Usar `model` como etiqueta. Comprobar que coincide con `training_target`.
   No crear sustitutos para GPT-5.5: sus únicos ejemplos en esta receta son los
   oficiales y la cabeza del clasificador debe conservar las 18 clases.
4. `prompt_id` identifica la instrucción sintética. `source_prompt_group`
   conserva su ascendencia temática oficial. Excluir siempre los derivados de
   grupos oficiales reservados antes de ajustar el modelo.
5. Usar `python load_data.py --verify-only` para comprobar la publicación y el
   cargador con `--official-train` para obtener la partición de referencia.
6. No asumir que todas las identidades están verificadas por servidor. Respetar
   `label_status` y leer la evidencia correspondiente en `provenance.jsonl`,
   enlazando por `provenance_id == id`.
7. En la tanda nueva GPT hay evidencia de configuración y `effort=low` observado.
   En Claude hay solicitud explícita low y modelo devuelto validado; su
   presupuesto interno efectivo no está establecido. Vacío o null no significa
   ausencia de razonamiento. Los selectores que incluyan todas las opciones son
   ambiguos. No inventar niveles de razonamiento para el corpus oficial.
8. Las áreas oficiales son seis: philosophy, physics, mathematics, biology,
   computing y creative. `topic` es una categoría histórica mixta; utilizar
   `domain` y `subtopic` para interpretar el plan, sin presentar su distribución
   como equilibrada ni sumar asuntos concretos como áreas nuevas.
9. No dar por mejorada la clasificación porque los textos sean válidos.
   Comparar control y aumento con la misma reserva, presupuesto de ajuste e
   inicialización; informar métricas por clase e incertidumbre.
10. No reproducir o compartir los rollouts originales ni buscar credenciales.
    La evidencia mínima necesaria ya está en el ledger exportado. Los scripts
    de generación del proyecto no son necesarios para consumir este paquete.
11. Los corpus públicos investigados están fuera de esta publicación y del
    ensayo v005. No mezclarlos automáticamente ni sumar poblaciones duplicadas.
