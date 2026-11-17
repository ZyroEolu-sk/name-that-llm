# Instrucciones para consumir v009

1. Leer README.md y manifest.json; ejecutar `python load_data.py --verify-only`.
2. Fijar el commit para reproducibilidad. No concatenar revisiones de este paquete.
3. Usar model como etiqueta, conservar las 18 clases y no introducir sustitutos.
4. Respetar label_status, source_batch y la evidencia de razonamiento. Los bots
   de Poe requieren inclusión explícita; no tratarlos como identidad de servidor.
5. Separar ajuste/desarrollo/reserva por prompt y conservar su procedencia.
   No incorporar los nuevos datos a un entrenamiento ya iniciado.
6. Esta instantánea no reproduce ninguna evaluación histórica ni acredita mejora.
7. No buscar ni compartir rollouts, credenciales o URLs privadas de conversaciones.
8. Conservar muestras ya publicadas. Si se detecta una corrección necesaria,
   documentarla en una revisión explícita, nunca cambiar etiquetas para equilibrar.
9. La publicación se actualiza desde el colector original. No editar aquí muestras
   manualmente ni sustituir documentación o trabajo ajeno en la raíz del repositorio.

10. Estos prompts derivan de grupos oficiales: separar por source_prompt_group, NUNCA solo por prompt_id. Las doce longitudes del mismo grupo deben permanecer juntas.
11. Conservar atribución a pjmathematician y licencia CC BY-SA 4.0 de los prompts adaptados. No afirmar que son los originales confirmados.
