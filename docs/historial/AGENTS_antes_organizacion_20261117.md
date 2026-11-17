# Instrucciones para trabajar en Name That LLM

## Generativos18 reanudados — 17 de noviembre, noche

Tras preguntar por seq2seq, el usuario dijo «perdona, continúa»: reanudación directa
SOLO de generative_authors_v1. La ablación augmentation_no_glm_v1 sigue pausada75.
El orden de cola antiguo queda superado para esta petición independiente; wait_and_run.py
NO se reactivó. USER_PAUSED/cola anteriores archivados en pause_history/.
Mismos18autores incluidosGLM, Qwen3-8B Base completo NF4, datos/receta/notebook intactos.
Preflight GPU PASSED, backward+optimizador y pérdida por bloques verificados, pico5,66GiB.
Primera carga después del preflight falló OOM antes de entrenar; evidencia conservada
incidents/initial_reload_oom/. Solución de ejecución: execute_staged.py usa UN proceso
CUDA nuevo por autor y por puntuación. Importa las definiciones congeladas verificando
identidad exacta con notebook; NO cambia hiperparámetros/modelo/pérdida/datos.

Controlador PID vigente en outputs/generative_authors_v1/launch.json; hijo GPU actual
en orchestrator_state.json. Monitor cada60s en minute_monitor_launch.json y
minute_status.json/jsonl, minute_progress.log. No duplicar. Para pausar, detener
controlador Y hijo indicado en orchestrator_state.json; detener solo el padre dejaría
el hijo vivo. No modificar fuentes congeladas o notebook mientras corre.
Arranque auditado start_verified.json: checkpoint primerautor paso40, pesos finitos,
optimizador/RNG, exposición propia FIT y hashes de fuentes/notebook comprobados.
Accuracy global disponible después de puntuar DEV con los18; antes reportar loss/NLL.
Informe reports/generative_authors_plan_20261117.json. Preserva la pausa del ensayo sinGLM,
los colectores/publicadores y la opción14B aplazada. No reanudar otros trabajos.


## Pausa de entrenamientos — 17 de noviembre

Usuario: «pausa». Entrenamiento sin GLM, auditor, monitor y cola generativa detenidos;
locks de campaña/finalizador/globalGPU/cola libres y GPU0MiB/0% verificados. NO reanudar
sin petición posterior. USER_PAUSED.json en augmentation_no_glm_v1 y generative_authors_v1.
Natural conserva resume.pt paso75, selected.pt paso60, accuracy DEV
19.44%. SHA/pesos finitos/optimizador/RNG/fuentes/notebook y cero exposición
GLM/dev/reserva comprobados. reports/augmentation_no_glm_pause_20261117.json.
Reserva SIN evaluar; balanced SIN iniciar. Generativos18 pausados ANTES de entrenar,
preflight GPU pendiente. El usuario preguntó después por data augmentation: los
colectores/publicadores siguen activos; la pausa se aplicó a entrenamiento y cola.


## Generativos por autor y seguimiento — 17 de noviembre

El usuario pidió informes aproximadamente cada minuto con loss Y accuracy, preguntó
por cabeza multihead-attention+FFN (se explicó; no se lanzó esa nueva variante), y
pidió después generativos por autor para clasificar por probabilidad. Aclaró «18,
incluidos glm». Esto incluye GLM SOLO en el nuevo piloto generativo; la ablación
sin GLM conserva su exclusión. Se explicó que son18 adaptadores de una base Qwen,
no acceso/entrenamiento de los18 modelos propietarios ni seq2seq de pares inexistentes.

Piloto preparado outputs/generative_authors_v1/, fuentes research/20261117/generative_authors/,
notebook autosuficiente kernel ml notebooks/convergencia/qwen_generativo_por_autor.ipynb.
Base local completa Qwen3-8B Base NF4 (36bloques y lm_head),18 LoRA independientes r8,
3épocas por autor, batch4/micro1, LR2e-5, semilla44, máximo384tokens; originales FIT1727
solamente, GLM96 por autor, Fable95. Sin augmentation. CPU checks pasaron muestreo
propio por autor/cero exposición dev-reserva/pérdida next-token y ranking18clases.
Son1296 pasos total/5181 exposiciones. Preflight GPU PENDIENTE, obligatorio al ejecutar.
Selección por NLL DEV de cada autor;18 selecciones selladas antes de reserva.
Clasificación argmax log-probabilidad media del mismo texto por los18 adaptadores;
no generación de continuaciones. Accuracy/BA/F1/precision por autor y bootstrap por prompt.

Cola wait_and_run.py lanzada; PID en outputs/generative_authors_v1/queue_launch.json.
Espera auditoría independiente PASSED y ausencia de error de augmentation_no_glm_v1;
no compite por GPU, respeta Solar/lock global. Consultar queue_state.json, queue.log,
launch.json, state.json y error.json. NO duplicar. Manifiesto fija core/notebook/receta.
Informe reports/generative_authors_plan_20261117.json. Usuario sugirió Qwen más potente
como alternativa: se comprobó14B completo NF4≈9,94GB de archivos, GPU8GB; requeriría
offloadCPU u otra GPU. Se mantuvo8B como piloto y14B como siguiente opción, sin descarga,
compra, cambio de base o expansión automáticos.

Ablación sin GLM sufrió gradientes no finitos antes del siguiente checkpoint tras70.
Último checkpoint íntegro60 y accuracy DEV19,44% (84/432). Incidente original archivado
en outputs/augmentation_no_glm_v1/incidents/nonfinite_20261117T142236Z/.
Diagnóstico separado research/20261117/augmentation_no_glm_diagnostic/probe.py,
outputs/augmentation_no_glm_diagnostic_v1/: replay60→80 completo sin reproducir fallo,
loss65/70 idénticos, pesos originales intactos. NO se afirmó causa resuelta.
Reanudación desde60 con misma receta/source/notebook/protocolo/optimizador/RNG;
resume_audit.json documenta hashes, intento2. PIDs vigentes en launch/finalizer_launch.
No desactivar comprobaciones de gradientes ni ocultar fallos. Monitor cada60s reanudado:
minute_monitor_launch.json, minute_status.json/jsonl. Solo lee estado, no modifica entrenamiento.
Si vuelve a fallar, revisar; no iniciar reintentos ciegos ni cambiar fuentes congeladas.


## Ablación sin GLM autorizada — 17 de noviembre

Usuario pidió entrenar sin GLM pero evaluar incluyendo GLM, y aclaró explícitamente
«Excluir todos los ejemplos de GLM»: originales y sintéticos de glm-5.3/5.3-flash.
Campaña NUEVA outputs/augmentation_no_glm_v1/; fuentes aisladas
research/20261117/augmentation_no_glm/. Notebook autosuficiente kernel ml:
notebooks/convergencia/qwen_augmentation_sin_glm.ipynb; usuario pidió abrirlo para revisar.
Ejecutor GPU y finalizador independientes lanzados; PIDs en launch.json y
finalizer_launch.json. Consultar gpu_state.json, natural/state.json, balanced/state.json,
execution.log, error.json, finalizer_state.json y procesos antes de actuar. NO duplicar.
No modificar fuentes, notebook, datos ni protocolo tras lanzar.

Dos ajustes Qwen3-14B Base27bloques, QLoRA r16, media8capas→LN→Linear18;
natural y balanced,300pasos cada uno desde base, batch16=8originales+8sintéticos,
semilla44 y misma receta/selección que augmentation_effect_v1. Mantiene18salidas;
GLM no tiene objetivos positivos, pero sus logits no se enmascaran. Se excluyen
192originales FIT y12sintéticos; quedan1535originales FIT+7310sintéticos del snapshot
anterior fijo7322. original.csv conserva originales de GLM para evaluación/auditoría,
pero el sampler nunca usa sus índices FIT. DEV432 y reserva540 intactos, GLM60.
Pesos CE del fit completo original1727 fijos, sin división por cero ni reponderación.
Equilibrado entre14autores sintéticos restantes; no añade v009 ni datos vivos.

Comparación principal de cada brazo contra su natural/balanced histórico CON GLM,
copias verificadas en matched_controls/. Control sin augmentation también disponible.
Selección de ambos checkpoints por desarrollo, sellados antes de inferencia de reserva.
Resultados: accuracy/BA, macro-F1/precision, por autor, GLM60/resto480, IC pareado
por prompt. Reserva histórica y una semilla: ablación exploratoria, no convergencia.
Pruebas CPU pasaron cero GLM/dev/reserva en entrenamiento, pesos idénticos,
muestreo reanudable y cabeza18. Preflight GPU real automático antes de cada brazo;
no afirmarlo pasado sin leer lora_preflight.json. Auditor final comprueba hashes,
exposiciones, checkpoints/RNG/optimizador, métricas y comparación emparejada.
Respeta Solar y lock global GPU. Sin cambios a generación/publicadores/Kaggle.
Informe reports/augmentation_no_glm_execution_20261117.json y resultados al terminar
reports/augmentation_no_glm_results_20261117.json. Sin ampliación automática.


## Augmentation reanudado — 17 de noviembre, tarde

Usuario: «Quiero que sigas con el data augmentation». Procesos anteriores muertos,
locks libres y ausencia de colectores huérfanos verificados fuera del sandbox.
Nueva reanudación en reports/augmentation_resume_20261117_afternoon/resume.json;
auditoría verified.json: 1752 aceptadas v009, +41 desde1.711.
Fuentes research/20261117/augmentation_resume_afternoon/; mismo plan/colector/runner
verificados por SHA, concurrencia3. Continúan Opus4.6/4.8/5. Son SEIS modelos
bloqueados por llamadas interrumpidas inciertas: a Fable5/Luna/Terra se añaden
Sonnet5/p048w060, Sol/p019w200 y Astra/p102w200. Requests/raw y hashes conservados
sin reenvío ni salto a otra tanda; v009_review.json contiene las seis evidencias.

Supervisor v006 PID vigente en supervisor_launch.json; máximo4 colectores globales,
cuotas/esperas intactas. Se corrigió active_browser_slots en tools/retry_augmentation.py:
Poe guarda PID entero y browser objeto JSON. Antes fallaba TypeError al leer Poe;
formatos, deduplicación y locks inválidos comprobados, backup/hashes en supervisor_fix.json.
Supervisor relanzado preservando hijos vivos; no duplicar. Chrome9227 usa perfil
existente y GPU deshabilitada; sin solicitar restaurar pestañas anteriores.
Tres publicadores cada15min activos; PIDs actualizados en watch_launch.json.
v009 publicó1.711 filas, commit ae36a8bf67e3a1d6527850fd1d6b2e09478306d9,
remoto verificado. No repetir v007/v008 completos, no incorporación a entrenamiento.
Los procesos locales no sobreviven a apagar el PC. Consultar estados vivos.


## Augmentation reanudado — 17 de noviembre

Usuario: «mientras, continúa con el data augmentation». Procesos anteriores muertos;
locks verificados. Reanudación en reports/augmentation_resume_20261117/resume.json,
auditoría verified.json. v009 tenía1.433 aceptadas; corte auditado1455.
Wrapper research/20261117/augmentation_resume/resume_v009.py usa el MISMO colector,
plan y runner verificados por SHA; concurrencia3 y todas las tandas pendientes.
Tres llamadas cortadas al apagar no tienen respuesta final verificable:
Claude fable5/p101w150, GPT5.6luna/p109w200 y GPT5.6terra/p085w150.
Requests/raw intactos y hashes en v009_review.json; modelos bloqueados, sin reenvío
ni salto a otra tanda. Los otros seis modelos continúan. No duplicar procesos.

Supervisor v006 reanudado con máximo4 colectores browser, políticas diarias intactas;
nuevo PID en reports/augmentation_resume_20261117/supervisor_launch.json.
Chrome perfil existente en9227, GPU deshabilitada; antiguas pestañas pendientes no
se restauraron. Primer acceso Kimi agotó tiempo antes de enviar; supervisor espera.
No saltar verificaciones manuales/cuotas ni desbloquear peticiones inciertas.

Tres publicadores cada15min reanudados; nuevos PID en sus watch_launch.json.
v009 publicó1.433 filas, +60 del cierre anterior, commit5747d3c725b05632eae7e5609a5ccc9b997cf24f
y remoto verificado. v007 completo; v008 tiene2.158 aceptadas/2.160 resueltas:
no repetir los dos rechazos. No incorporación automática al entrenamiento.
Los procesos locales no sobreviven a apagar el PC; verificar procesos/locks al volver.


## Generación con prompts reconstruidos autorizada — 16 de noviembre, noche

El usuario reclamó continuidad y pidió usar los prompts reconstruidos de Discussion.
Fuente exacta pjmathematician/ntl-train-prompts-reconstructed, discusión749455,
descargada en data/external/reconstructed_prompts_20261116/, licencia CC-BY-SA-4.0.
Son reconstrucciones individuales de Claude Sonnet5, NO prompts originales confirmados.
No usar generation_protocol_meta.json ni sus ejemplos: proceden de una segunda
llamada global sobre150 grupos. Solo se usa inferred_prompt de los96 grupos FIT;
24DEV+30reserva excluidos. source_prompt_group conserva el ID oficial, imprescindible
para filtrar cualquier partición futura. No separar derivados solo por prompt_id.
El texto reconstruido se conserva íntegro; se añade únicamente sufijo inglés/párrafo/
longitud. source_domain conserva etiquetas inferidas del autor; domain es anotación
propia en seis áreas, con correspondencias aproximadas explicadas, no oficial.

Lote data/augmentation/pilot_v009_reconstructed_fit_low/; tools/expand_augmentation_v009.py.
96 grupos×12 longitudes×9Claude/GPT=10.368 celdas. Tres tandas de384prompts/modelo
encadenadas en el mismo proceso, sin volver a pedir permiso ni detenerse a240.
Mismos nueve CLI y low de v008; no sustitutos GPT5.5. Concurrencia3. Una llamada por
celda; resultado incierto/cuota/identidad bloquea solo ese modelo. No saltar esos
bloqueos para iniciar otra tanda. Rutas browser y publicadores anteriores siguen aparte.
Consultar launch.json, execution.log, counts.csv, manifest.json, blocked/. El contador
all_cells_resolved distingue plan terminado con rechazos de accepted_rows==planned.
No duplicar ni cambiar runner/plan durante ejecución. Primeras respuestas de los
nueve modelos aceptadas. Informe reports/augmentation_v009_execution_20261116.json.

Publicación al repositorio/main ya autorizado, paquete data/augmentation/releases/v009/.
Primer push43 filas, dfb588dd8677dfff484c3ff10bf725eee92a7054, remoto verificado.
Publicador cada15min, PID en outputs/shared/augmentation_v009_publisher/watch_launch.json;
checkout propio outputs/shared/publish_v009_checkout; fuente publish_augmentation/v009/.
Prompts públicos incluyen origen, reconstrucción, fuente, licencia, confianza autoevaluada
 y tanda. README atribuye a pjmathematician y licencia CC BY-SA4.0 de prompts adaptados.
Whitelisted8 archivos; sin rollouts/secretos/URLsprivadas/textos oficiales. Pruebas
pasaron publicación incremental/concurrencia y rechazo de contaminación de reserva
incluso tras recalcular el hash alterado. No reentrenar automáticamente con este lote.

Antes de v009:7.579 aceptadas v006–v008;8.391 publicadas incluyendo812v005 (que ya
incluyen308v004, NO sumarlas otra vez). La cifra actual suma v009 al corte comprobado.
La cola tiene10.368 celdas previstas, no una promesa de aceptarlas todas. No autoriza
compras, nuevas cuentas ni resolver CAPTCHA automáticamente. Procesos locales no
se reinician solos tras apagar; comprobar procesos/locks antes de retomar.

## Augmentation Qwen completado y auditado — 16 de noviembre, 20:04 Madrid

augmentation_effect_v1 terminó ambos ajustes300pasos, auditor independiente passed.
Desarrollo control38,89%, natural36,34%, equilibrado36,57%. Reserva540 control39,44%,
natural35,37%, equilibrado35,74%; diferencias−4,07/−3,70pp, intervalos incluyen0.
No hay mejora demostrada ni elegibilidad por desarrollo. Seleccionados natural300,
equilibrado240; tope sin convergencia. GPU liberada, ejecutor y auditor terminados.
Snapshot7.322 y todos los artefactos intactos; no ampliación ni reinicio automático.

## Comparación de augmentation autorizada — 16 de noviembre, tarde

El usuario aceptó «adelante» tras proponer medir el efecto de los nuevos datos.
Campaña NUEVA outputs/augmentation_effect_v1/; notebook autosuficiente
notebooks/convergencia/qwen_augmentation_controlado.ipynb, kernel ml. Fuentes en
research/20261116/augmentation_effect/. PID ejecutor en launch.json, auditor CPU
independiente en finalizer_launch.json. Consultar gpu_state.json, natural/state.json,
balanced/state.json, execution.log, error.json, finalizer_state.json antes de actuar.
No duplicar ni modificar core/recipe/build/notebook/protocolo/datos tras lanzar.

Control reutilizado e intacto: screening_qwen_combo_v1/many8_mean, 300 pasos,
seleccionado240, desarrollo38,89%. Misma arquitectura y fábricas de inicialización:
Qwen3-14B Base 27 bloques, QLoRA r16 y media8 capas→LN→Linear18; últimos3
adaptadores congelados. Dos ajustes NUEVOS desde base: natural y balanced.
Cada uno300 pasos, batch16=micro2×8; 8 originales+8 sintéticos por paso.
Mismos pesos CE del fit original, semilla44, LR/política/selección/checkpoints que
el control. Solo cambia el muestreo: natural por fila vs uniforme por los16 autores
que tienen sintéticos. GPT5.5/Kimi solo aportan originales. No se eliminan filas
para equilibrar. Son4.800 exposiciones por brazo, 2.400 originales+2.400 sintéticas;
misma cantidad de pasos/ejemplos, NO mismas épocas/tokens/tiempo/exposición original.

Snapshot fijo7.322 sintéticos, excluidos218 botsPoe. Copias de dos paquetes públicos
con commit/hash, CSV+ledger+prompts en frozen.json y published_snapshots/. 60 subtemas
por lote; se conserva procedencia/identidad experimental. No cambia al crecer v008.
Filtro de duplicados exactos y char5 coseno≥.95 con oficiales; source_prompt_group
reservado excluido; sin garantía de independencia temática universal. Partición
original1727/432/540 por prompt intacta. CPU checks pasaron orden original exacto,
muestreo reanudable, pesos idénticos, máscaras y cero exposición de reserva.
Preflight GPU real automático antes de cada ajuste; comprobar archivo passed antes
de afirmarlo. Auditoría de checkpoints/exposición/optimizador/RNG y selecciones de
ambos brazos selladas antes de inferencia reservada. Finalizador independiente
recalcula BA/F1/logloss/bootstrap y verifica hashes/exposiciones al liberar lock.

GPU respeta Solar y lock global de convergencia. No toca generación/publicadores.
300 pasos son piloto, no convergencia. Desarrollo decide elegibilidad≥1pp; nunca
reserva. Sin ampliación/semillas adicionales ni envíoKaggle automáticos. Informe vivo
reports/augmentation_effect_execution_20261116.json; resultados al terminar en
reports/augmentation_effect_results_20261116.json. Explicabilidad sigue aplazada.
El usuario preguntó por qué Qwen: se explicó reutilización del control limpio, no
superioridad universal; no se ha autorizado/iniciado otro backbone por esa pregunta.

## Claude/GPT ampliados sin equilibrio obligatorio — 16 de noviembre

El usuario pidió «y de claude y gpt? No hace flata ya la distribución uniforme,
haz lo que puedas». Supera la prioridad de esperar cobertura uniforme: generar
más de los modelos disponibles mientras continúan las otras vías v006.
Lote nuevo data/augmentation/pilot_v008_six_areas_low/, 240 prompts propios
(60 subtemas nuevos, seis áreas, cuatro longitudes) × nueve CLI = 2.160 celdas.
Claude fable5, opus4.6/4.8/5 y sonnet5; GPT5.6 luna/sol/terra y GPT6astra.
GPT5.5 sigue sin acceso comprobado; no sustituirlo. Fuentes tools/expand_augmentation_v008.py
 y config/augmentation_v008_topics.json. Identidad, formato y low comprobados con
los mismos colectores; cuentas existentes, sin compras. Cada modelo avanza separado;
una llamada por celda, no reenviar resultados inciertos. No repetir v006/v007.
Generador lanzado con3 workers; PID en launch.json dentro del lote, execution.log,
counts.csv, manifest.json y blocked/ determinan estado real. No duplicar.

La publicación incremental ya autorizada continúa e incluye estas muestras nuevas
en el MISMO repositorio/main, paquete separado data/augmentation/releases/v008/.
Primer push verificado27 filas, bdb132b0d6f53ae218e13914568b886a4828122b.
Publicador cada15min, PID en outputs/shared/augmentation_v008_publisher/watch_launch.json;
consultar state.json,last_pushed.json,watch_state.json,watch.log. Checkout propio
outputs/shared/publish_v008_checkout para no competir por el índice del anterior.
Fuente research/20261116/publish_augmentation/v008/publish.py usa núcleo común
parametrizado conservando defaults v006/v007. Ambas pruebas de publicación local
pasaron: avance remoto concurrente, append, no-op y negativa a retirar filas.
Se publican solo los ocho archivos de la whitelist, sin rollouts ni secretos.
Los dos paquetes son disjuntos; no concatenar revisiones de un mismo paquete.
Continúan supervisor v006 y publicador previo; no reentrenar ni mutar evaluaciones.
Informe reports/augmentation_v008_execution_20261116.json. Estos procesos locales
no se reinician automáticamente al apagar el PC; verificar PIDs/locks al volver.

## Publicación incremental autorizada — 16 de noviembre

El usuario pidió «mientras el data augmentation sigue, intenta ir pusheandolos».
Autorizados pushes incrementales de muestras aceptadas v006 nativo/Poe y v007 al
repositorio existente git@github.com:ZyroEolu-sk/name-that-llm.git, rama main,
data/augmentation/releases/v006_v007/. Esto supera la prohibición previa de
publicar automáticamente SOLO para estos lotes y este destino. No Kaggle ni
rollouts, credenciales, URLs privadas, textos oficiales o checkpoints.
Primer push verificado: 5.419 muestras (3.259 v006, 2.160 v007), commit
016a44d43682a55b3f161c98bc5dbc97b9e5748f. Paquete con ledger mínimo, prompts,
cobertura, manifiesto y verificador/cargador sin dependencias. Poe requiere opt-in
en cargador; fuentes públicas conservan sus etiquetas de identidad experimental.
Publicador local cada15min, solo commits si cambia contenido verificado. PID en
outputs/shared/augmentation_publisher/watch_launch.json; consultar watch_state.json,
state.json, last_pushed.json y watch.log antes de actuar. NO duplicar. STOP en esa
carpeta detiene futuras publicaciones. No se reinicia solo al apagar el PC.
Fuente research/20261116/publish_augmentation/publish.py, templates y prueba local
de concurrencia. Checkout AISLADO outputs/shared/publish_checkout; conservar
README/.gitignore raíz y trabajo ajeno. Añade únicamente ocho archivos públicos
por whitelist pese al ignore de datos. Sin force-push; integra avances remotos,
se detiene para revisión ante conflictos/cambios locales o retirada de filas.
Informe reports/augmentation_incremental_publication_20261116.json. v005_low y
snapshots evaluados permanecen intactos. No incorporar publicación viva a un
experimento activo; fijar commit para reproducibilidad.


## Pilotos completos — 16 de noviembre, 12:41 Madrid

Cola screening terminada: todos los jobs y auditorías de ejecución completos.
Informe reports/screening_completion_20261116.json; locks de controlador/Qwen/GPU
libres verificados. No reentrenar ni ampliar automáticamente. Ambos Qwen300 pasos,
seleccionados240, max_budget_not_converged. Reserva540: many8_mean39,44%;
many8_pool36,30% (−3,15pp, IC95[−7,22;0,93]); desarrollo38,89% vs38,66%.
Referencia sorpresa + PCA36,85% frente a36,30% (+0,56pp, IC95[−1,48;2,78]).
Last4 CNN+sintaxis33,70% frente full30,00%, IC incluye0; desarrollo empatado34,72%.
Focal/Gram/pooling/referencia no alcanzan+1pp en desarrollo; last4 tampoco.
Campos heredados next_seed_eligible basados en reserva NO deciden ampliación:
prevalece outputs/screening_v1/expansion_eligibility.json y selección por desarrollo.
Data augmentation sigue separado. Gemini3.7/151 confirmado429 sin respuesta;
resultado recuperado sin reenvío, supervisor respeta espera por límite.


## Ampliar generación de modelos pendientes — 16 de noviembre

El usuario pidió «y el resto de modelos? consigue tantas muestras como puedas».
Se continúan déficits v006; máximo4 colectores globales incluidos externos, sin gasto
ni sustitutos. PID vigente en reports/augmentation_resume_20261116/resume.json y
estado en reports/augmentation_v006_retry_state.json. Reinicio del supervisor
con hijos vivos preservados/locks verificados en global_limit_activation.json.
No duplicar colectores ni tocar entrenamiento GPU.
Cinco vías nativas permiten saltar peticiones inciertas REVISADAS sin reenviarlas:
data/augmentation/v006_pending_reviews.json exige hashes de request y preflight
exacto. Fuente tools/reviewed_pending.{py,cjs}. Una petición incierta nueva bloquea
la vía; cuotas/CAPTCHA siguen bloqueando. Once comprobaciones de protección pasaron.
GLM-5.3 Poe antiguo confirmado sin puntos, no reenviado; GPT-5.5 CLI revisado una vez
y sigue no soportado. GLM-5.3-Flash directo225 requiere verificación manual, solicitada.
Genspark ahora usa Copiar para evitar saltos/duplicación de fórmulas del renderer;
15 respuestas recuperadas del mismo original, con capturas previas archivadas,
sin nuevas generaciones. Fuente tools/genspark_response_source.cjs y recuperador
research/20261116/augmentation/recover_genspark.cjs; consultar genspark_recovery_state.json.
Gemini-3.8/087 tardía recuperada por copia estable. Qwen conserva como rechazadas
las respuestas de candidatos ambiguos y continúa otros prompts sin repetirlas.
No publicar ni incorporar datos nuevos a entrenamiento/copias evaluadas automáticamente.


## Data augmentation reanudado en paralelo — 16 de noviembre

El usuario pidió continuar el data augmentation al mismo tiempo que los experimentos.
Supervisor v006 reanudado con máximo2 colectores, prioridad Kimi/Qwen y políticas
de cuotas/reintentos vigentes. Ver reports/augmentation_resume_20261116/resume.json
y reports/augmentation_v006_retry_state.json; comprobar procesos/locks antes de actuar.
Base al reanudar: 3.085 pares únicos aceptados de4.320; v007 completo, sin lote nuevo
para modelos mayoritarios. Seis peticiones inciertas preservadas sin reenvío.
Navegador recuperado en9227 con perfil existente y GPU deshabilitada. No incorporar
los nuevos textos al entrenamiento activo ni cambiar las copias evaluadas.


## Reanudación autorizada — 16 de noviembre

El usuario pidió «continúa con los experimentos». Cola reducida reanudada; consultar
outputs/screening_v1/launch.json y state.json para PID/controlador/hijo vivos.
Auditoría reports/screening_resume_20261116.json: selected/resume del primer Qwen,
optimizador/RNG, exposición cero dev/reserva, fuentes/notebooks, GPU y locks verificados.
Marcadores USER_PAUSED y solicitud stop_after_first archivados con sello UTC.
Se omite many8_mean completo (300 pasos, seleccionado240); continúa many8_pool
hasta300, después selección sellada/evaluación de ambos y referencia local Qwen3-8B.
Focal/Gram y last4 completos se omiten. Se conservan protocolo/core/notebooks.
No reactivar colas extensas, ampliar automáticamente, repetir semillas ni explicabilidad.
La parada del 15 de noviembre siguiente es histórica respecto a esta autorización.


## Parada solicitada tras el primer Qwen — 15 de noviembre, 23:08 Madrid

ACTUALIZACIÓN VERIFICADA 23:25 Madrid: primer Qwen completo300 pasos, seleccionado240,
mejor desarrollo38,89%; reserva SIN evaluar. Hijo36094 y vigilante38671 terminados,
GPU libre y ambos locks liberados. Una comprobación inmediata de locks falló al
cerrar; evidencia archivada en outputs/screening_v1/initial_lock_release_error.json.
La auditoría repetida pasó: SHA selected/resume, optimizador/RNG, fuente/notebook,
protocolo y cero exposición dev/reserva verificados. Informe vigente y USER_PAUSED
dicen paused_after_first_qwen. No comenzó el entrenamiento de many8_pool. NO reanudar
sin autorización posterior. El vigilante ahora espera hasta30s por liberación de locks.

INSTRUCCIÓN VIGENTE: «cuando acabe el primer qwen pues terminamos y ya».
Se deja finalizar únicamente many8_mean del piloto300 pasos. NO iniciar después
many8_pool ni referencia local; NO reanudar automáticamente al volver a abrir.
Controlador29047 detenido, hijo36094 sigue hasta finalizar su primer ajuste.
USER_PAUSED.json en outputs/screening_v1/ y outputs/screening_qwen_combo_v1/
bloquea nuevas ejecuciones; el marcador inicial significa parada pendiente al
final del brazo, no que el entrenamiento ya esté parado.

Vigilante independiente research/20261115/screening/pause_after_first_qwen.py;
PID en outputs/screening_v1/pause_after_first_launch.json, log pause_after_first.log.
Al aparecer encoder/complete.json, congela el driver, verifica hashes de selected.pt,
resume.pt con optimizador/RNG, protocolo, fuente/notebook y cero exposición dev/reserva;
después detiene el hijo y comprueba liberación de locks. Informe vivo:
reports/screening_pause_after_first_qwen_20261115.json. Consultar estado real antes
de afirmar que ya se puede apagar. Si falla la auditoría, se detiene igualmente y
se deja stopped_audit_requires_review, sin reanudación automática.

La reserva de Qwen sigue SIN evaluar: el protocolo exige seleccionar ambos brazos
antes de compararlos. Conservar el primer ajuste completo; al retomar con autorización
se omite su entrenamiento y se continúa con pooling, luego evaluación y referencia.
No modificar core/protocolo/notebook durante la parada programada. Kaggle remoto
es independiente y su envío existente no se cancela con esta parada local.

## Prioridad vigente: pilotos cortos antes de ampliar — 15 de noviembre, noche

El usuario aceptó reducir la campaña a una variante representativa por idea y
ampliar solo las favorables. La cola extensa anterior está SUPERADA; dispatch.py
y supplement.py antiguos bloquean su reactivación por superseded_by_screening.json.
Sus controladores22651/23586 se detuvieron sin tocar el entrenamiento hijo activo.
Sintaxis profunda ya completó sus4 ajustes. CNN+sintaxis syntax se deja terminar;
narrow_active.py verifica selected.pt/predicciones y detiene el driver antiguo antes
de continuar los otros brazos. Consultar active_narrowing.json y narrow_active_launch.json.
No reanudar automáticamente los otros3 brazos CNN ni las variantes amplias.

Actualización: el brazo CNN+sintaxis terminó en2520 pasos, seleccionado600,
162/540 (30,00%) frente a155/540 sin CNN; +1,30pp, IC95[-3,15;5,74].
Checkpoint y predicciones verificados; driver28180 detenido y otros brazos aplazados.
Informe reports/screening_syntax_cnn_20261115.json. Cola reducida arrancada,
focal/Gram primero; reports/screening_execution_20261115.json documenta el cambio.

Cola vigente: outputs/screening_v1/plan.json; PID controlador en launch.json,
estado/hijo en state.json. Fuentes separadas research/20261115/screening/.
- piloto_focal_gram.ipynb:5 ajustes (CE suave/dura, focal gamma2, capacidad32,
  Gram32), máximo1200/mínimo300, eval60, paciencia4 y una reducción LR.
- piloto_ultimos_bloques.ipynb: solo last4, reutilizando CNN+sintaxis full ya
  entrenado como control; conserva su política original comparable. Se ejecuta
  únicamente si CNN mejora al control sin CNN ≥1pp en DESARROLLO.
- piloto_qwen_multicapa_pooling.ipynb: media8 vs atención8, máximo300 en ambos.
  R-Drop combinado y extensión1200 aplazados.
- piloto_referencia_local.ipynb: solo referencia Qwen3-8B; segunda aplazada.
Máximo8 ajustes neuronales nuevos, más extracción/clasificadores CPU. Tres pruebas
de política/focal/pooling pasaron; notebooks compilados y hashes históricos intactos.
Son pilotos, NO pruebas de convergencia ni descarte definitivo de negativos.
Elegibilidad para ampliar: ≥1pp en desarrollo, nunca selección por reserva; Gram
debe superar tanto media simple como control de capacidad. Se registra elegibilidad
al terminar; no se lanza automáticamente otra tanda amplia ni semillas adicionales.

Resultados sintaxis profunda reserva540: texto152 (28,15%), POS154 (28,52%),
sintaxis155 (28,70%), sintaxis desordenada166 (30,74%). Efecto sintaxis vs POS:
+1 acierto; vs texto:+3; intervalos incluyen cero. No hay mejora sintáctica demostrada.
Implementación: embedding de token + embedding POS768 + alpha×promedio de hasta
cuatro embeddings sintácticos768, tablas distintas por nivel; alpha entrenable0,1
inicial. Parser fijo; etiquetas codifican constituyente y B/I/E/S, alineadas a subwords.
Se añaden antes de ModernBERT, no después del pooling. Explicabilidad sigue aplazada.

## Todas las ideas disponibles y reproducción pública — 15 de noviembre, tarde

Nueva autorización explícita: «intenta subir al concurso el notebook público» y
«mientras tanto, intentemos probar todas las ideas disponibles». Autoriza ejecutar
las campañas de clasificación que estaban preparadas para uso manual, además de
implementar las pendientes. Explicabilidad sigue aplazada. No repetir resultados
completos ni reabrir colas obsoletas; POS se cubre mediante controles emparejados
de cabeza profunda, no reviviendo POS-only cancelado.

Kaggle: copia privada shengkaizhu/ntl-public-0687-reproduction, versión1,
upstream pengyipeng1/0-687-it-actually-works sin cambios de código ni créditos.
SHA256 2c88b18305b8841a7857a7b61a1598b9b147a2c2ee98fe442baabf022637383f.
Envío58395433 aceptado; consultar reports/public_notebook_submission_20261115.json
y outputs/public_notebook_submission_20261115/ para estado/puntuación. El título
0.687 NO acredita el score de la versión actual: incluye un residual exploratorio.
La ejecución pública fue smoke de3 filas; el envío es de código para reevaluación
completa oculta, no subida de esas etiquetas dummy. Monitor PID en launch.json;
script research/20261115/public_notebook_submission/monitor.py, no duplicar envío.

Campaña local outputs/remaining_ideas_20261115/plan.json, fuentes en
research/20261115/remaining_ideas/. Dispatcher PID en queue_launch.json; hijo vivo
en queue_state.json. Sintaxis profunda reanudada desde resume1260 (no1300 del
estado antiguo), hash/optimizador/RNG/protocolo verificados en resume_audit.json.
Cola: sintaxis profunda4, CNN+sintaxis4, alcance last4/head_only/full3.
Notebooks originales intactos; ejecutor verifica su hash, usa locks y respeta Solar.
Error inicial del launcher por llamarse queue.py (ocultaba stdlib) resuelto renombrando
a dispatch.py; falló antes de entrenar. Errores archivados, no resultados experimentales.

Cola suplementaria espera la liberación de queue.lock; PID en supplement_launch.json.
Incluye focal_gram_controlado.ipynb (12 ajustes: CE suave/dura, focal1/2,
capacidad de media/diagonal/Gram/covarianza32/64) y qwen_multicapa_pooling_rdrop.ipynb
(3 LoRA: media8capas, atención8capas, atención8capas+R-Drop, máximo1200).
Son26 ajustes neuronales en total, NO26 ideas independientes. Fuentes aisladas,
controles propios, selección por desarrollo; nuevas campañas sellan selecciones
antes de reserva. No modificar fuentes/core/notebooks de trabajos en cola: sus
hashes están fijados. Seis pruebas CPU pasaron; preflights GPU reales automáticos
antes del entrenamiento, todavía pendientes para las campañas suplementarias.

Después: referencias_locales_sorpresa.ipynb, dos LLM completos preentrenados
Qwen3-8B Base y Qwen2.5-7B Instruct, sin adaptadores de autoría. Rasgos de sorpresa
por token, clasificación con/sin ellos. NO genera continuaciones ni consulta los
18 autores; no declarar DNA-GPT completo. Salidas remaining_local_reference_v1.

CPU completada y auditada: outputs/remaining_classical_v1/, 11 configuraciones
de logística/AdaBoost/LightGBM/XGBoost/CatBoost y especialistas binarios. Qwen
congelado + PCA128 fit-only: control logístico196/540; Ada104, Cat173, Light168,
XGB157, especialistas190. Negativos conservados; no demuestran inutilidad universal.
CatBoost1.2.10/XGBoost3.4.1 añadidos con uv --no-deps a ml, sin cambiar PyTorch.

Registro de cobertura: coverage.csv y reports/remaining_ideas_execution_20261115.json,
refrescable con refresh_status.py. No afirmar que todas las ideas estén probadas
o implementadas: faltan preparar continuaciones/480 con generadores reales,
adaptadores generativos por autor, intervenciones de prefijo/contraejemplos,
compatibilidad/destilación, transferencia por etapas y extensión Reliable+splices.
Estos pendientes están autorizados, no requieren volver a pedir permiso para
implementación local. La pausa por explicabilidad y límites de procedencia siguen.

## Complementariedad, umbrales e inventario — 15 de noviembre

El usuario autorizó comprobar ensembles y probar umbrales. Evaluaciones CPU
completadas, sin nuevos entrenamientos ni envío Kaggle. Fuentes separadas en
research/20261115/metric_diagnostics/{ensemble_check,threshold_check}.py.
Ensembles con pesos prefijados, outputs/qwen_ensemble_complement_v1/: Qwen
histórico (pareja v005, NO Reliable completo) 270/540; +pooling80/20 271/540;
+R-Drop80/20 262/540. Pooling+R-Drop50/50:216/540 frente a209 del pooling.
Boosting limpio+pooling+R-Drop80/10/10:210/540 frente a203 del boosting.
No seleccionar pesos con esta reserva histórica ni afirmar validación del
ensemble Reliable público0,632: faltan sus predicciones independientes completas.

Umbrales por autor: argmax(log(p)+bias). Se ajustaron solo en desarrollo,
con seis folds por prompt para elegir contracción y selección sellada antes
de leer reserva. Salidas outputs/qwen_thresholds_v1/. Pooling209→212 (+0,56pp);
R-Drop196→204 (+1,48pp); base190 y mezcla50/50 216 sin cambios. Los intervalos
de mejora incluyen cero. Desarrollo ya seleccionó checkpoints; evidencia
exploratoria, no OOF independiente de todo el pipeline. No ajustar umbrales de
Qwen histórico con desarrollo: esos modelos entrenaron también con esos textos.

Inventario solicitado: reports/classification_overview_20261115/ contiene
ideas_y_arquitectura.html, catalogo_ideas.csv (56 entradas, incl. metodología)
y aportaciones_completas.csv (205 comparaciones, NO ensayos independientes).
Incluye negativos, controles y referencias a evidencia. Propuesta de arquitectura
pendiente de discusión: multicapa/pooling/R-Drop, backbones diversos y fusión
validada por prompt. El usuario no limita cómputo al diseñarla; no se ha lanzado
esa campaña. Explicabilidad sigue aplazada.

## Prioridad vigente: clasificación antes de explicabilidad — 15 de noviembre

El usuario indicó: «de momento nos centramos en la clasificación y luego ya en
la explicabilidad». Priorizar las comparaciones de clasificación y la selección
de componentes del ensemble. Aplazar la reparación y reejecución de gradientes
integrados; conservar la incidencia y no presentar esas atribuciones como válidas.
Esta prioridad no autoriza por sí sola a lanzar todas las propuestas pendientes,
reabrir campañas canceladas ni repetir entrenamientos completados.

## Cierre de entrenamientos y fallo de IG — 15 de noviembre

Los tres LoRA terminaron (600 pasos, seleccionados540, max_budget_not_converged).
Reserva540: base35,19%; attention_pool38,70% (+3,52pp; IC95[-0,56;7,59]);
cnn_attention34,07% (-1,11pp); rdrop36,30% (+1,11pp; IC95[-1,48;3,70]).
Procesos5867/5868 terminados. Diagnóstico adicional completo (observador15235 terminado).
Las auditorías originales marcaron passed, pero una revisión posterior encontró
NaN en los CUATRO casos de gradientes integrados. NO declarar explicabilidad
completa/válida ni interpretar IG o retirada de tokens basada en su ranking.
Informe de incidencia: reports/qwen_followup_interpretation_issue_20261115.json.
Conservar originales y sus hashes; cualquier reparación debe ser una ejecución de
atribución separada, sin reentrenar ni modificar checkpoints/protocolo histórico.

## Diagnóstico adicional de métricas — 15 de noviembre

El usuario autorizó añadir métricas y analizar complementariedad. Evaluador separado:
research/20261115/metric_diagnostics/evaluate.py; salidas outputs/qwen_metric_diagnostics_v1/.
Notebook de consulta notebooks/convergencia/qwen_diagnostico_metricas.ipynb (kernel ml):
Ejecutar todo solo lee las salidas y actualiza figuras, nunca entrena ni hace inferencia.
BA principal, macro-F1, log-loss, precisión/recall/F1 por autor, matrices absolutas y
normalizadas. Bootstrap pareado de 3.000 remuestreos por prompt en reserva. Mezclas
base limpio + variante al 50/50 prefijado, diagnóstico exploratorio sin buscar pesos.
No cambia selección de checkpoints, entrenamiento, core, protocolo ni notebook activo.
Desarrollo solo para brazos terminados; reserva solo tras independent_audit.passed.
Observador CPU en segundo plano, PID en outputs/qwen_metric_diagnostics_v1/launch.json;
consultar state.json/observer.log/error.json y procesos antes de actuar. No duplicarlo.
Cuatro pruebas independientes pasaron y notebook ejecutado. Instantánea inicial:
base/pooling/CNN completos; R-Drop aún activo. Las salidas guardadas del notebook
requieren Ejecutar todo para reflejar resultados posteriores. Ningún envío Kaggle.

## Reanudación autorizada — 15 de noviembre

El usuario pidió continuar los entrenamientos pendientes. Qwen followup GPU se
reanudó desde attention_pool/encoder/resume.pt paso330, con SHA256, protocolo,
fuente/notebook y optimizador/RNG verificados. USER_PAUSED.json archivado como
user_pause_resumed_20261115T104513Z.json. GPU libre, locks libres y prioridades
Solar completas al lanzar. PID GPU5867 y auditor5868; consultar siempre los PIDs
y estados vivos en gpu_launch.json/finalizer_launch.json. Informe de reanudación:
reports/qwen_followup_resume_20261115.json. La pausa nocturna siguiente es histórica.

Continúan attention_pool, cnn_attention y rdrop; después evaluación de reserva,
interpretación del clasificador lineal de ocho capas y auditoría final independiente.
No duplicar procesos ni modificar core/protocolo/notebook durante la campaña.
La estructura final del proyecto se estudiará después de estos resultados.

## Guardado para apagar el PC — 15 de noviembre (hora Madrid)

El usuario se va a dormir y va a apagar el PC. Qwen followup GPU se ha pausado;
NO reanudar automáticamente. PID83643 detenido y auditor83933 detenido. GPU/lockglobal
liberados. Estado vigente outputs/qwen_followup_gpu_v1/gpu_state.json y USER_PAUSED.json.
Atención: checkpoint attention_pool/encoder/resume.pt paso330, SHA256 verificado,
optimizador/RNG presentes; mejor desarrollo32,64% paso300. Informe completo
reports/qwen_followup_pause_20261115.json. No hay todavía métricas de reserva de
estos tres LoRA. Pendientes finalizar attention_pool, CNN+atención, R-Drop, evaluación
reservada, interpretación y auditor final. Preflights y protocolos ya guardados.

Para retomar con autorización: verificar hashes y GPU/locks, archivar USER_PAUSED.json,
ejecutar research/20261114/qwen_followup_gpu/execute.py gpu en segundo plano y reactivar
finalize.py; guardar PIDs en gpu_launch.json/finalizer_launch.json. Executor y celdaGPU
bloquean la pausa; no modificar core ni protocolo ni reconstruir notebook. El código
restaura resume.pt con optimizador/RNG. No repetir campañasCPU o boosting completadas.

Boosting LLM completo: reserva540 base35,19%, boosting37,59%, promedio36,85%; +2,41pp
frente a base(IC95[0,37;4,26]), +0,74pp frente a promedio(IC95[-1,48;2,78]). Auditoría
pasó y avisoWindows enviado; no envíoKaggle. Controles independientes alcanzaron tope
sin meseta. CPU Qwen followup27 configuraciones completo. Las notas anteriores de
reanudación/ejecución que siguen son históricas respecto a esta pausa nocturna.


## Continuación Qwen: capas, RepE, LoRA e interpretación — 14 de noviembre

**Actualización:** CPU COMPLETA:27 configuraciones; auditoría independiente verifica métricas,
IDs, hashes y transformaciones solo fit. Control41,85%; sin capa20=42,04% (+0,19pp;
IC95[-2,78;3,15]); ninguna nueva mejora frente a ocho capas alcanza+1pp.
Fuente/protocolo CPU intactos. El launcher GPU inicial82784 se detuvo mientras esperaba
el lock, ANTES de cualquier preflight/ajuste, para separar una corrección de precisión IG.
GPU vigente: `outputs/qwen_followup_gpu_v1/`, fuente `research/20261114/qwen_followup_gpu/`,
notebook `notebooks/convergencia/qwen_lora_interpretacion.ipynb`. Su celda CPU solo lee los
resultados anteriores. IG interpola en FP32 pero convierte a BF16 al entrar al encoder,
y comprueba que el extremo original reproduce las predicciones. No mutar esta fuente activa.
PID GPU vigente en gpu_launch.json (83643 al lanzar). Espera al boosting que otro proceso
reanudó durante esta preparación; no se interrumpió ese trabajo. El notebook CPU anterior
redirige su celda GPU al nuevo, sin cambiar las definiciones CPU ni sus hashes.
Auditor final independiente `qwen_followup_gpu/finalize.py`: solo observa, recalcula métricas,
actualiza reports/qwen_followup_execution_20261114.json y añade resultados al notebook al
terminar. No reentrena ni reanuda procesos. PID en finalizer_launch.json.


El usuario pidió continuar y confirmó explícitamente incluir los tres LoRA: pooling
aprendido, CNN + atención y R-Drop. Campaña nueva `outputs/qwen_followup_v1/`;
notebook autosuficiente `notebooks/convergencia/qwen_capas_contrastes_interpretacion.ipynb`,
kernel ml. Fuentes, constructor, lanzador y pruebas en `research/20261114/qwen_followup/`.
Los dos procesos independientes CPU/GPU están identificados en cpu_launch.json/gpu_launch.json.
Consultar cpu_state.json/gpu_state.json, cpu.log/gpu.log y locks antes de actuar.
No duplicar ni modificar core/protocolo/notebook durante ejecución. No reanuda boosting pausado.
GPU espera Solar (mitb2, augmentation43 y gpu_priority46 si existe), ausencia de GPU_LOCK,
lock global de convergencia y mínimo6GiB libres. No interrumpir otras campañas.

CPU: 27 cabezas usando las medias verificadas del Qwen limpio anterior. Control reproduce
exactamente las predicciones del lineal ocho capas (41,85%). Ocho capas individuales,
ocho leave-one-layer-out, mezcla escalar aprendida, dropout por capa y cuello supervisado128.
PCA separado4/16 por capa vs conjunto32/128, control conjunto144. RepE adaptado: por clase
restar la media de otros autores del MISMO prompt de ajuste, PC1 de diferencias ± por capa;
18×8 puntuaciones a lineal. Control de dirección media y PCA144; todo ajustado solo con fit.
No confundir ese emparejamiento supervisado con PCA local ni inferir autoría universal.
Selección de todas las cabezas antes de reserva; negativos conservados. Sin semillas extra.

GPU: LoRA nuevos desde la misma base Qwen3-14B de27/40 bloques, misma política limpia
1727/432/540 por prompt; máximo600/mínimo180/eval60/paciencia4/checkpoint15, seed44.
Control reutilizado: cabeza media del LoRA limpio (35,19% reserva), NO la cabeza congelada
lineal ocho capas. Pooling reemplaza la media; CNN añade rama residual0,25 con salida cero;
R-Drop dos pasadas, CE media + KL simétrica coef1 (más cómputo, mismos pasos/ejemplos).
Preflights GPU reales prueban backward, actualización descartada y reanudación exacta.
Tres checkpoints seleccionados antes de calcular reserva. Optimizador/RNG preservados.

Interpretación AL FINAL sobre el clasificador histórico lineal ocho capas: 18 ejemplos DEV,
primer ID por clase, primeros4 para IG. CAM firmado exacto con escala LN observada fija;
gradiente×activación de las ramas de lectura (no gradiente total del encoder); IG de entrada
con referencia cero,16/32/64 y residual de completitud publicado. Retirada10% tokens favorables
vs cinco controles aleatorios. No atribuir causalidad lingüística ni interpretar posiciones
contextuales como palabras aisladas. HTML local interpretation/attributions.html.
CPU checks pasaron máscaras, R-Drop, invariancia por prompt/SVD, CAM, IG y resume exacto.
El preflight real de atribución usa un texto de FIT y gradiente hasta embedding de entrada.
Estado real y auditorías, no estas notas de lanzamiento, determinan finalización/éxito.

## Boosting con LLM completos — cola autorizada el 14 de noviembre

**INSTRUCCIÓN VIGENTE: REANUDACIÓN AUTORIZADA 14/11 a19:13UTC.** El usuario pidió
continuar. Solar43–45 completo, GPU libre y locks comprobados. Checkpoint independiente
Qwen3-8B paso75 verificado por SHA256 con optimizador/RNG. USER_PAUSED.json archivado
como user_pause_resumed_*.json; prioridad y protocolo intactos. Lanzador reanudado,
PID actual en launch.json; monitor de notificación Windows reactivado. Las notas de
pausa siguientes son históricas. No duplicar/reiniciar el primer corrector completado.


**INSTRUCCIÓN VIGENTE: PAUSADO POR EL USUARIO el 14/11 a17:02UTC para Solar.**
PID17244 detenido y GPU liberada; no reanudar automáticamente. USER_PAUSED.json
bloquea launcher, executor y celda train. Primer corrector boost_qwen3_8b completo;
independent_qwen3_8b/resume.pt paso75 verificado con optimizador/RNG y hash, informe
reports/llm_boosting_pause_20261114.json. El monitor de avisos43388 también detenido.
Retomar únicamente con autorización posterior, conservando protocolo/core/modelos,
checkpoint y prioridades vigentes de Solar; reactivar entonces el monitor de avisos.
La cola Solar augmentation43 PID31157 ya detectó GPU libre; no lanzar un duplicado.


El usuario pidió aviso al finalizar para pasar a Solar. Monitor independiente
research/20261114/llm_boosting/notify_when_done.py, estado notification_state.json,
PID en notification_launch.json. Notificación Windows comprobada (SHOW_OK).
Avisa tras complete + final_audit.passed y liberación de execution.lock; si falla,
avisa de interrupción sin afirmar éxito. No inicia automáticamente otra prueba Solar.
No duplicar el monitor ni modificar el entrenamiento para añadir avisos.


**Prioridad posterior del usuario:** ejecutar boosting DESPUÉS de Solar Filament
Segmentation. El lanzador usa `execute.py --after-solar`; solar_priority.py espera
`/home/sheng/proyectos/filament-segmentation-2026/runs/mitb2-20261114/status.json`
en comparison_complete, report.json presente y locks de Solar liberados. Si Solar
falla, sigue esperando; no saltarse esta dependencia. Se sustituyó solo el controlador
idle16837, sin tocar el Qwen activo ni Solar. Ver PID nuevo en launch.json.
Mientras espera Solar mantiene solar_priority.lock; luego execution.lock habitual.
No ejecutar directamente el notebook de entrenamiento saltándose esta prioridad.
El código de entrenamiento, las versiones y la selección experimental no cambiaron.


El usuario pidió sustituir los correctores pequeños por modelos buenos y autorizó esperar
la GPU. Campaña nueva `outputs/llm_boosting_v1/`; notebook autosuficiente
`notebooks/convergencia/boosting_llm_lora.ipynb`, kernel ml. Fuente, constructor,
comprobaciones y lanzadores en `research/20261114/llm_boosting/`.
Proceso en segundo plano lanzado, PID inicial16837; consultar launch.json, state.json,
execution.log y execution.lock. Espera a que pca_qwen_lora_v1 complete TODA su campaña,
y después adquiere el lock global outputs/ideas_convergence_v1/training.lock.
No duplicar, reconstruir ni modificar core/notebook/plan durante esta ejecución.

Base: checkpoint limpio seleccionado por desarrollo del Qwen3-14B-Base existente,
27/40 bloques. No usa adaptadores v005. Correctores: Qwen3-8B-Base completo (36 bloques)
y Qwen2.5-7B-Instruct completo (28 bloques), descargados y con revisión/hashes fijados.
QLoRA r16 alpha32 dropout0,05 en todas las proyecciones q/k/v/o/gate/up/down.
Pesos preentrenados NF4 congelados, adaptadores FP32 y cómputo BF16; embedding CPU.
Cabeza de lectura media final→128→64→18. Entrenar CE(F_anterior+0,25*h_nuevo,y),
con anteriores congelados; cada etapa parte de LoRA nuevo, salida inicial cero.
No confundir estos LLM ajustados con las cabezas del piloto CPU anterior.

Cuatro ajustes: boost8B, independiente8B, boost7B, independiente7B. Controles con
mismos modelos, inicialización, ejemplos y presupuesto máximo; promedio aritmético
con la base. 1727 ajuste/432 desarrollo/540 reserva, prompts disjuntos, sin augmentation.
Microbatch2 acumulación8, longitud384, seed44, máximo480 pasos por ajuste, mínimo180,
evaluación60, paciencia4. Tope sin meseta = max_budget_not_converged. Checkpoints cada15
con optimizador/RNG. Selección de prefijo0/1/2 por desarrollo antes de métricas de reserva.
Una inicialización por modelo, sin semillas extra. Reserva histórica: exploratorio;
residuos de ajuste no son OOF. No son métricas del test oculto de Kaggle.

Las pruebas CPU con Qwen2/Qwen3 pequeños pasaron (gradiente LoRA, base congelada,
reanudación exacta). Preflight GPU REAL aún pendiente: automático antes del ajuste,
con dos textos largos, actualización LoRA, memoria y reanudación. Si falla, se registra
failed y no se sustituye silenciosamente por cabezas ni se recortan bloques.
Resultados e informe finales automáticos en results.json/final_audit.json y
reports/llm_boosting_execution_20261114.json. Al lanzar estaba esperando la GPU;
no afirmar que ya haya entrenado ni que tenga resultados. Ideas sección36.


## Boosting neuronal secuencial — piloto CPU del 14 de noviembre

El usuario aclaró que quería modelos sucesivos corrigiendo el ensemble, no añadir XGBoost,
y autorizó probarlo y enviarlo o informar test. Se completó el piloto local de cabezas:
notebooks/convergencia/boosting_neuronal_secuencial.ipynb, kernel ml; fuente, constructor y
lanzador en research/20261114/neural_boosting/. Outputs separados neural_boosting_v1.
Un encoder ModernBERT textual congelado, caché PCA verificada; NO varios LLM completos.
No se tocó Qwen activo. CPU dos hilos y lock propio. Base last_mean_fc y cuatro correctores
con entradas last4/style/last4/style. CE(F_anterior+0,25*h_nueva,y), anteriores congelados.
Control de promedio convencional con cuatro cabezas equivalentes e inicializaciones por
etapa45–48 (miembros, no repeticiones de semilla). Checkpoints incluyen optimizador y RNG.

Desarrollo eligió dos correctores y dos cabezas independientes. Reserva histórica540:
base27,78%, boosting28,33%(+0,56pp;IC95[-0,19;1,30]), promedio28,15%.
Boosting frente a promedio+0,19pp;IC95[-0,93;1,30]. Qwen fijo80/20 con boosting46,67%,
con base48,15%, Qwen solo50%. No mejora demostrada, sin semillas extra ni envío Kaggle.
No llamar a estas métricas test oculto. No descarta boosting de backbones/LoRA distintos.
La selección quedó sellada antes de reserva; final_audit.json verifica hashes, IDs y métricas.
Informe reports/neural_boosting_execution_20261114.json. Ideas sección35; fuente y notebook
coinciden en definiciones, con resultados añadidos al final. El constructor no debe borrar
esa presentación al regenerar. No reentrenar por reabrir el notebook: detecta results.json.


## Qwen, LoRA limpio y ocho capas — 14 de noviembre

El usuario autorizó repetir PCA/ángulos/FC con Qwen y eligió explícitamente **LoRA nuevo
con partición limpia**. Después pidió más capas y una cabeza lineal; aclaró que se refiere
**solo a Qwen**, no a otros tres modelos. Notebook autosuficiente:
notebooks/convergencia/qwen_pca_angulos_fc.ipynb, kernel ml. Fuente, constructores y
pruebas en research/20261114/pca_qwen/. Campaña outputs/pca_qwen_lora_v1/.
Consultar state.json, execution.log, launch.json, execution.lock, training.lock,
encoder/history.json, encoder/resume.pt y procesos. Comparte el lock global de convergencia.
No duplicar, reconstruir ni modificar core.py/protocol.json durante la campaña.

Proceso lanzado en segundo plano: LoRA → congelar checkpoint seleccionado → extracción
→ PCA/FC/lineal/vecinos → reserva y comparaciones entre grupos de capas.
El lanzador ejecuta solo código del notebook. Su PID está en launch.json (11516 al lanzar).
Base local: Qwen3-14B-Base truncado a 27 de 40 bloques, NF4/BF16, 5.120 dimensiones;
pesos/revisión verificadas. Nunca reutiliza los adaptadores v005: habían visto también
los 432 textos de desarrollo. LoRA r16, alpha32, dropout0,05, todos los q/k/v/o/gate/up/down;
base y embedding congelados, embedding en CPU. Cabeza de ajuste media de capa27→128→64→18.
Solo 1.727 IDs de ajuste, desarrollo432 y reserva540, separados por prompt.

Seed44, PagedAdamW8bit, LR adaptador5e-5/cabeza5e-4, warmup20, microbatch2×8=16.
Evalúa desarrollo cada60 pasos, mínimo180, paciencia4 evaluaciones sin mejora >0,2pp,
tope600 etiquetado max_budget_not_converged si no hay meseta. Guarda checkpoint cada15,
optimizador/RNG/exposición por ID; el mejor se selecciona por BA y CE. No semillas extra.
GPU determinista y CUBLAS_WORKSPACE_CONFIG=:4096:8: la prueba de restauración reprodujo
pesos, gradientes y pérdida exactamente. Los intentos previos de preflight quedaron
archivados sin entrenamiento de producción; el primer umbral7GiB era excesivo para WSL.
Preflight real con backward/actualización descartada: pico5,42GiB; ejecución observada~5,74GiB.
Las dependencias peft0.18.0, bitsandbytes0.49.2 y accelerate1.12.0 se añadieron a ml con uv.

Grupos: last=[27], last4=[24,25,26,27], many8=[2,4,6,8,12,16,20,24]. Se cachean las once
capas necesarias en una pasada, con RMSNorm final aplicada una vez por token y capa.
Qwen es causal; máximo384 tokens, sin EOS/BOS añadidos y excluyendo padding/especiales.
**many8 termina en24**: cambia selección y cantidad; no atribuir automáticamente a cantidad.
41 familias / 101 configuraciones: 38 cabezas (MLP o lineal) y63 configuraciones de vecinos.
Incluye las24 familias anteriores, las mismas familias para many8, y controles lineales
para los tres grupos. La petición literal: media de tokens → LayerNorm sin parámetros
por capa (eps1e-5) → concatenar → Linear(18); comparar con PCA32/128 + Linear(18).
PCA local exacto FP32; PCA compartido exacto mediante Gram de muestras FP64 (equivalente
a SVD, sin aproximación aleatoria). Bases y escaladores solo con ajuste; vecinos de ajuste
excluyen todo el prompt. FC/lineales CPU, máximo200 épocas, mínimo30, paciencia20.

Después de todas las selecciones de desarrollo se evalúa reserva. La cabeza original
del LoRA limpio se conserva como referencia distinta. Se mantiene además la mezcla fija
80% Qwen histórico +20% candidato, sin usar su desarrollo ni ajustar pesos; no confundir
con Qwen limpio ni ensemble final. Reportar controles propios y comparaciones de capas.
No extrapolar a ModernBERT: cambia encoder, tokenización y entrenamiento. Una semilla y
reserva histórica, muchas comparaciones, desarrollo reutilizado: evidencia exploratoria.
Resultados completos results.json/summary_all.csv, presentación summary_nonnegative.csv;
comparaciones específicas de capas layer_comparisons.json. Informe de lanzamiento:
reports/pca_qwen_execution_20261114.json. No inventar métricas pendientes.
Auditor automático de cierre: research/20261114/pca_qwen/finalize_when_done.py; espera
el lock de ejecución, no entrena. PID en finalizer_launch.json. Verifica exposiciones,
predicciones, hashes y métricas; actualiza el informe y añade resultados al notebook.
launch_audit.json verifica el checkpoint real de arranque, sin exposición de desarrollo/reserva.



## PCA, ángulos y FC — campaña autorizada el 14 de noviembre

El usuario pidió ejecutar todas las ideas PCA/ángulos/FC propuestas y sus derivadas.
Notebook autosuficiente: notebooks/convergencia/pca_angulos_fc.ipynb, kernel ml.
Fuente, constructor, comprobaciones y lanzador en research/20261114/pca_geometry/.
Campaña separada outputs/pca_geometry_v1/; consultar state.json, execution.log,
execution.lock, training.lock y procesos antes de actuar. Comparte el lock global
outputs/ideas_convergence_v1/training.lock. No duplicar ni reconstruir sobre ejecución.

Encoder fijo: checkpoint seleccionado del control **texto solo** originals/control_seed44
de convergencia; hashes verificados. No es el control CNN/sintaxis ni se reajusta ModernBERT.
Última capa (22) y últimas cuatro (19/20/21/22), normalizadas con final_norm;
se excluyen padding y especiales. Se reutilizan 1.727/432/540 originales por prompt.
Extracción GPU BF16; PCA exacto FP32 por Gram centrado, ocho ejes; FC en CPU con dos hilos.

24 familias y 62 configuraciones: 20 FC y 42 vecinos. Controles de media con FC/coseno,
media centrada, PCA compartido (32/128) con FC/vecinos, residuo con FC, espectro local con
FC, geometría local con FC, media+geometría con FC, vecinos por subespacios (rangos 1/4/8,
k 1/5/15), similitudes por clase con FC; además cambios de subespacio entre capas con FC
y su fusión. Selección por desarrollo bloqueada antes de calcular reserva.
Las características angulares de ajuste excluyen todas las referencias del mismo prompt.
Proyectores/covarianzas evitan signos arbitrarios; no comparar ejes de un mismo PCA.

FC d→128→64→18, seed44, dropout 0,25, máximo 200 épocas, mínimo 30 y paciencia 20.
Tope sin meseta se etiqueta max_budget_not_converged. Checkpoints incluyen optimizador/RNG.
PCA/escaladores/base común solo con ajuste; encoder ya seleccionado con el desarrollo
histórico: evidencia exploratoria. Dimensiones/capacidades varían entre FC.
Referencia Qwen existente con mezcla fija 80/20, sin ajuste de pesos; no es ensemble final.
No semillas extra automáticas; +1 pp solo elegibilidad para considerar repetir.

Resultados completos results.json y summary_all.csv; presentación sin empeoramientos
summary_nonnegative.csv. Caché por texto reanudable; no alterar protocolos históricos.
Pruebas exactas contra SVD CPU/SciPy, invariancia al signo, exclusión por prompt y
reanudación FC idéntica pasaron. Preflight GPU real: cuatro textos, pico 0,62 GiB.
Informe de lanzamiento: reports/pca_geometry_execution_20261114.json.
Campaña completada el 14 de noviembre: 24 familias, 62 configuraciones; 20 FC por meseta.
PCA compartido + FC última capa: 28,15% frente a 27,78% (+0,37 pp).
Geometría PCA + FC cuatro capas: 27,96% frente a 26,67% (+1,30 pp; IC95 [0, 2,59]).
PCA compartido + vecinos cuatro capas: 28,33% frente a 27,78% (+0,56 pp).
Todos esos intervalos incluyen cero. Ninguna mezcla supera Qwen solo (50%).
No se lanzaron semillas extra. final_audit.json verifica predicciones, hashes y métricas.
angular_diagnostics.json usa solo desarrollo: mayor afinidad para el mismo LLM,
pero el encoder ya es supervisado; no demuestra una propiedad universal del generador.

La covarianza truncada proyectada es afín a la propuesta Gram, pero no ejecuta aquella
campaña completa ni utiliza una proyección entrenable de extremo a extremo.


## Organización de notebooks siguiendo AAPI — 13 de noviembre

El usuario pidió ordenar el código siguiendo los notebooks de AAPI de 4.º de
CDIA (OneDrive UPM), aclarando que **no deben cambiar lógica ni resultados**.
Se reorganizaron los seis notebooks originales de ideas y los 21 notebooks de
`notebooks/convergencia/`. Entrada: `notebooks/indice.ipynb`. Se separaron bloques
por responsabilidad y se formateó Python; se conserva el orden de operaciones,
los parámetros, las salidas guardadas, kernels y metadatos de los protocolos.
No se reentrenó ni se interrumpieron procesos por esta revisión.

Informe: `reports/notebook_organization_20261113.json`. Copias exactas anteriores:
`research/20261113/notebook_organization/originals.zip`. Los hashes históricos
siguen identificando esas fuentes originales; no sustituirlos por hashes de la
presentación nueva. Se verificó igualdad del AST ordenado en los 27 notebooks y
compilación de cada celda. Las siete variantes actuales dieron pesos iniciales,
pérdidas y gradientes idénticos antes/después con un encoder pequeño en CPU;
esto no es otro entrenamiento de ModernBERT. Evidencia en `numerical_check.json`.

Las celdas divididas llevan `metadata.ntl_layout.original_cell_id`. Los bloques
de ejecución `train`, `preflight` y `results` conservan sus identificadores.
El ejecutor del parser selecciona también las partes. Los constructores antiguos
de CNN/capas/seis ideas que editan cadenas usan `tools.notebook_sources` para
recuperar el formato original, tras comprobar que la lógica visible es idéntica.
Si se cambia después la lógica, actualizar explícitamente el constructor; no
ignorar la comprobación ni reconstruir sobre una campaña activa. Las nuevas
ediciones deben conservar este estilo y no volver a reunir todo en macroceldas.
Black se instaló con uv en ml para esta tarea; no se requiere para entrenar.

## Seis ideas y complementariedad con Qwen: ejecución autorizada

El usuario pidió «puedes probar cada cosa a ver qué es lo que nos da?» tras
enumerar seis ideas. Esta petición autoriza ejecutar **esta campaña nueva**;
no reanudar las colas antiguas ni los notebooks que quedaron para uso manual.
Notebook autosuficiente `notebooks/convergencia/seis_ideas_ensemble_qwen.ipynb`.
Fuente y lanzador en `research/20261113/ideas_ensemble/`; usa ml y GPU.
Antes de actuar consultar `outputs/ideas_qwen_complement_v1/execution_state.json`,
`state.json`, `execution.lock`, `training.lock`, `execution.log` y procesos.
Comparte lock global con otros entrenamientos del proyecto. No duplicarlo.

Siete ajustes seed44: control CNN+atención+POS/sintaxis con cabeza profunda,
attention_pool, layer_mix, syntax_groups, rdrop, dilated_cnn y label_dropout.
Se cambia una cosa por vez, con protocolo y pesos compartidos verificados.
R-Drop dobla pasadas: igualdad de política de pasos, no de FLOPs. Los grupos
usan spans en preorden del parser cacheado (los árboles impresos no se pueden
releer fiablemente cuando las hojas contienen paréntesis), padres reconstruidos
por anidamiento y dos rondas de mensajes. No reejecuta el parser.

Ensemble de referencia: promedio 50/50 de las dos variantes Qwen14B v005 guardadas,
con los mismos 540 IDs y clases alineados. Mezcla fija 80% Qwen + 20% candidato,
también para el control. No hay Qwen de desarrollo fuera de su entrenamiento;
por tanto no se ajustan pesos a ese desarrollo ni a reserva. No equivale al
ensemble final del usuario. Comparar candidato/control, Qwen+candidato/Qwen+control
y Qwen+candidato/Qwen. Resultados incrementales en results.json y summary.csv;
conservar negativos e intervalos por prompt. Sin semillas extra automáticas.
Umbral +1 pp en la comparación de ensemble para considerar repetir.

Pasaron pruebas CPU y preflight GPU real para las siete variantes, con backward,
actualización descartada y memoria de optimizador para lote 8 de textos largos
(~3,1 GB asignados por PyTorch). Informe de lanzamiento:
`reports/six_ideas_execution_20261113.json`. La extracción de datos nuevos sigue
separada; esta campaña utiliza únicamente originales.

## Reanudación de augmentation del 13 de noviembre

El usuario pidió «generar respuestas nuevas». Se reanudó el supervisor v006
existente, con prioridad de déficits y sin abrir otro lote mayoritario; v007 ya
tenía sus 2.160 aceptadas. Línea base v006: 3.026 pares únicos aceptados. Consultar
`reports/augmentation_resume_20261113/`, estado vivo y procesos antes de actuar.
No duplicar el supervisor ni reenviar peticiones inciertas. Los nuevos datos no
se incorporan automáticamente al entrenamiento ni a la copia evaluada de 5.512.

Chromium usa el perfil existente y puerto 9227. Se restauraron 111 pestañas;
las antiguas de automatización se cerraron tras inventariarlas, conservando las
conversaciones inciertas. Playwright antiguo no conectaba: el supervisor hereda
`PLAYWRIGHT_MODULE=/home/sheng/venvs/ml/lib/python3.12/site-packages/playwright/driver/package`.
Los colectores de navegador y Poe admiten esta variable. Comando en RETRIES_V006.md.

La interfaz nueva de Qwen usa «Ask Qwen» y puede mostrar una sola respuesta del
total paginado 1/N. El adaptador soporta esa entrada y rechaza candidatos múltiples
también por paginación. Qwen3.8-Max fue comprobado sin enviar, modo visible Auto
(no afirmar low observado). Se archivó solo el bloqueo de 026; su petición y
respuesta ambigua rechazada permanecen intactas y no se reenvían. El supervisor
continúa por celdas no enviadas. Ver qwen_review.json de la reanudación.

## Comparación manual de capas entrenables

El usuario autorizó comparar ajuste completo, últimos bloques y cabeza.
Notebook independiente: `notebooks/convergencia/cnn_sintaxis_comparacion_capas.ipynb`,
kernel ml; campaña `outputs/syntax_cnn_finetune_v1/`. Tres ajustes seed44, orden
last4/head_only/full, siempre la misma arquitectura CNN + atención + sintaxis.
last4 entrena los bloques 19–22 y final_norm; head_only congela ModernBERT entero.
En los tres se entrenan los módulos nuevos, incluidos embeddings POS/sintaxis.
No usar no_grad/detach alrededor del encoder congelado: se necesitan gradientes
hacia esos embeddings. Los parámetros congelados no entran en AdamW y sus módulos
usan eval. Las auditorías y recuentos distinguen parámetros congelados/entrenables.
No se lanzó entrenamiento; las pruebas CPU usan un encoder pequeño de 22 bloques,
y el preflight GPU queda para la ejecución manual. Constructor y pruebas en
`research/20261113/finetune_scope/`. No modificar los ajustes anteriores activos.

## Notebook manual CNN + atención + sintaxis

El usuario pidió combinar CNN con sintaxis en otro notebook para ejecutarlo él.
`notebooks/convergencia/cnn_atencion_sintaxis.ipynb` usa el kernel **ml (venv)**,
`/home/sheng/venvs/ml/bin/python`. Las dependencias nuevas se añaden a ml con uv;
se instaló transformers 4.57.6 y su resolución compatible. No lanzar entrenamiento
automáticamente ni interrumpir la campaña sintáctica que ya ejecuta el usuario.

Constructor y comprobaciones: `research/20261113/syntax_cnn/`. Resultados separados:
`outputs/syntax_cnn_v1/`. Cuatro ajustes seed44: syntax (combinación), pos_control
(POS + CNN/atención), text_control (texto + CNN/atención), syntax_only (sintaxis
sin CNN/atención). Todos mantienen la cabeza profunda; la rama CNN usa entrada
384, kernels 2/3/4/5, 32 canales por kernel, dos bloques de atención de 128
dimensiones y suma residual de logits con peso 0,25. Los controles se reentrenan
en el mismo entorno; no confundir sus nombres con los de syntax_deep_v2.

El usuario retiró posteriormente el verbose por minuto: el nuevo notebook solo
imprime las evaluaciones habituales, sin hilo de monitorización. Las comprobaciones
GPU están embebidas para la ejecución manual; las comprobaciones del nuevo módulo
en CPU no equivalen a un ajuste o preflight completo de ModernBERT en GPU.

## Cambio posterior: cabeza profunda y ejecución manual

El usuario pidió más capas FC decrecientes y algo más de dropout, después
**parar POS y priorizar sintaxis**, y finalmente **abrir el notebook para
ejecutarlo él mismo**. Esta es la instrucción vigente: no lanzar automáticamente
los ajustes nuevos ni reanudar POS o la cola antigua.

Notebook vigente: `notebooks/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb`.
Kernel: `NTL Sintaxis · cabeza profunda`, con `.venv-syntax-parser/bin/python`.
Se ejecuta manualmente con Ejecutar todo. Modelo ModernBERT-base, 22 bloques de
encoder, cabeza 768→384→192→96→18, LayerNorm/GELU y dropout 0,25 en las tres
capas ocultas. El primer bloque se aplica por token, luego promedio con máscara,
después las otras capas. El dropout del encoder no se cambia incidentalmente.

Orden de ajustes nuevos: syntax, pos_control, text_control, syntax_shuffled;
todos con la misma cabeza profunda y seed44. Primero sintaxis por petición del
usuario. Comparar con el 25,93% histórico cambia también la cabeza; no atribuir
esa diferencia solo a sintaxis. Los controles nuevos aíslan las aportaciones.
La celda de entrenamiento imprime toda la información disponible **cada minuto**
(preferencia posterior a cinco minutos), además del verbose por evaluación.

Campaña nueva `outputs/syntax_deep_v2/`; consultar protocolo, preflight, state,
training.lock y procesos antes de actuar. `reports/syntax_deep_execution_20261113.json`
indica ready_for_manual_execution hasta que el usuario ejecute. El constructor
está en `research/20261113/syntax_deep/build.py`; no reconstruir sobre entrenamientos.

POS quedó detenido sin evaluación de reserva: checkpoint 1980 con optimizador
y RNG, seleccionado 900, BA de desarrollo 25,46%. POS-only no empezó y queda
cancelado. El pipeline antiguo de sintaxis se detuvo antes de entrenar; sus dos
ajustes no deben relanzarse. Ver `reports/pos_stop_syntax_priority_20261113.json`.

La extracción sintáctica en GPU sí terminó: 2.699 filas en ~233 s. Caché y árboles
en `outputs/syntax_labels_v1/features/`, reutilizados por v2. Se corrigió el uso
de inference_mode porque TreeCRF necesita autograd interno al decodificar; los
pesos del parser permanecen congelados. La identidad del intento fallido está
archivada, sin filas aceptadas, en features_failed_inference_mode.

## Sintaxis jerárquica y seguimiento del 13 de noviembre de 2026

El usuario autorizó probar la propuesta de grupos sintácticos jerárquicos y
el control de etiquetas desordenadas, e indicó **usar GPU también para el
parser**. Pidió imprimir el último verbose cada cinco minutos durante el
seguimiento. El monitor de consola es
`research/20261113/syntax_labels/watch_verbose.py`; la fuente del verbose es
el último registro de `history.json`, no una métrica final de reserva.

Notebook autosuficiente: `notebooks/convergencia/sintaxis_jerarquica.ipynb`.
Pipeline en segundo plano: `research/20261113/syntax_labels/execute_pipeline.py`.
Espera a que termine la cola POS y ejecuta extracción con benepar_en3 en GPU,
después `syntax` y `syntax_shuffled`, semilla 44, hasta meseta. No duplicar ni
interrumpir POS. Consultar `outputs/syntax_labels_v1/execution_state.json`,
`features_state.json`, `state.json`, `execution.lock`, `execution.log` y procesos.
El entorno `.venv-syntax-parser` mantiene aisladas sus dependencias; el
entrenamiento usa el mismo `.venv-qwen-augmentation` de los controles.

Modelo: texto + POS + alpha por la media de cuatro embeddings de ancestros
cercanos, distintos por nivel, que codifican tipo de constituyente y límite
B/I/E/S. Alpha se aprende desde 0,1. Parser congelado, solo prefijo visible.
Control desordenado: permutar recorridos completos entre palabras dentro de
cada frase, conservando el multiconjunto por frase a nivel de palabra.
Los controles originales y POS no se reentrenan ni se sobrescriben.

La idea está en sección 30 y tabla HTML; el lector de resultados está en la
comparación general. `reports/syntax_labels_execution_20261113.json` registra
los efectos frente a POS, frente a texto solo y frente al control desordenado.
No confundir incremento frente a POS con incremento total frente a texto.
Una semilla y reserva histórica: evidencia exploratoria. Mantener umbral +1 pp,
no lanzar semillas extra automáticamente y conservar negativos para auditoría.

## Prueba de texto + etiquetas POS del 13 de noviembre de 2026

El usuario aclaró que quiere **texto original + etiquetas POS**, y propuso
sumar sus embeddings como se hace con embeddings posicionales. El piloto
implementa exactamente esa suma antes de ModernBERT, conservando RoPE.
No confundir POS (categoría gramatical) con posición.

Notebook autosuficiente: `notebooks/convergencia/texto_y_etiquetas_pos.ipynb`.
Lanzador: `research/20261113/pos_labels/execute_notebook.py`. Consultar
`outputs/pos_labels_v1/execution_state.json`, `state.json`, `execution.lock`,
`training.lock`, `execution.log` y procesos antes de actuar; no duplicarlo.
Las pruebas son `text_pos` y `pos_only`, seed44, hasta meseta de desarrollo.
El control original 25,93% se reutiliza tras verificar hashes, inicialización,
protocolo y entorno; el preflight pasó. La variante solo POS retiene longitud,
segmentación, espacios aislados y tokens especiales: no es sintaxis pura.
Etiquetador NLTK local preentrenado, sin ajuste a autores; se etiqueta solo el
prefijo que ve ModernBERT. No son datos nuevos ni nuevas generaciones.

La idea está en la tabla y sección 29 de `ideas-name-that-llm.html`, y el lector
de resultados se añadió al notebook de comparación general. El informe vivo
es `reports/pos_labels_execution_20261113.json`. No inferir mejora de métricas
de desarrollo; esperar `comparison.json` y `complete.json` de cada brazo.
No se lanzan semillas adicionales automáticamente; se conserva el umbral +1 pp.
Los negativos se conservan para auditoría y se filtran de la presentación.
La cola de convergencia anterior terminó el 11 de noviembre; no se reabre.

## Reanudación del 11 de noviembre de 2026

El usuario confirmó después: **realizar todos los ajustes pendientes en local**. `remaining_execution_host=local` en el plan. No lanzar nuevos kernels de Kaggle para esta cola; conservar los resultados remotos históricos.

La cola se reanudó tras corregir la conversión uint16→int64 de longitudes y la auditoría que miraba solo el prefijo de embeddings. La implementación correctiva está embebida y registrada por separado en `mezclas_originales.ipynb`; los hashes históricos permanecen intactos. Hay 33 ajustes completos importados y verificados de 43 activos tras la política de semillas, más las tres pruebas prioritarias terminadas fuera de esta campaña.

Se recuperaron ocho resultados completos de los kernels cancelados, cuatro por semilla, verificando protocolo, hashes y predicciones. Los checkpoints CNN de semillas 42 y 43 están restaurados en pasos 1200 y 720, con optimizador y RNG; se conserva la copia remota original. Kaggle rechazó sus salidas canceladas como `kernel_sources`; el intento de continuación se detuvo antes de entrenar. Los ajustes pendientes se trasladan a la cola local mediante `originales_recuperados.ipynb`. Cambian GPU y versión de PyTorch: mantener esa limitación al comparar con controles remotos; no describirlos como repeticiones íntegramente en el mismo host.

Al transferir los trabajos no iniciados se aplica la regla vigente de +1 pp: se retiran subspace/originals/seed42 y seed43 (seed44: −0,185 pp). Se conservan las CNN ya iniciadas. Quedan diez ajustes por terminar al reanudar: seis de mezclas/control y cuatro de originales. El número puede bajar si la política retira repeticiones de mezclas. No reintroducir los trabajos cancelados.

Consultar `reports/convergence_resume_20261111.json`, `reports/convergence_local_recovery_20261111.json`, `reports/convergence_remote_recovered_20261111.json`, los estados vivos y los procesos. La cola usa `queue_resume_20261111.log`. Se programó una actualización del dispatcher **entre notebooks**, con estado en `recovery_dispatcher_activation.json`; no duplicarla ni detener el entrenamiento activo. Los avisos de Windows se reactivaron. El plan JSON es la fuente actual de la cola.

## Resultado posterior: las tres pruebas prioritarias ya terminaron

Consultar `reports/priority_perturbations_execution_20261110.json` y
`notebooks/convergencia/comparacion_permutacion_omision.ipynb`.
Semilla 44, control original 25,93%: permutar palabras 27,78% (+1,85 pp),
omitir palabras 24,81% (−1,11 pp), permutar frases 27,41% (+1,48 pp).
Todas pararon por meseta; los tres intervalos por prompts incluyen cero.
Las dos permutaciones pasan el umbral práctico del usuario, sin confirmación
independiente; no se lanzaron más semillas. Omisión queda sin más repeticiones.
La cola general YA se reanudó desde el checkpoint 1080 de originals/triplet_seed44;
se verificó avance a 1120 con un kernel nuevo. Consultar estado actual antes de
actuar. Las notas de pausa siguientes describen el proceso histórico.

## Hallazgo de seguimiento remoto durante las pruebas prioritarias

`kaggle kernels logs --follow OWNER/SLUG` SÍ permite ver los registros vivos;
el comando sin `--follow` devuelve solo el registro persistido, vacío mientras
corre. Capturas acotadas en `outputs/ideas_convergence_v1/remote_live_seed*.log`.
`reports/convergence_remote_live_completed_20261110.json` conserva seis resultados
reportados (base/style/memory de semillas 42 y 43), todavía sin predicciones
descargadas/verificadas. No sumarlos como artefactos importados.
Las T4/FP32 tardan ~3,6 s/paso: siete ajustes secuenciales excederán probablemente
las sesiones solicitadas de 43.200 s. Al terminar una sesión comprobar si hay
salidas parciales, preservarlas y planear solo lo pendiente; el importador actual
solo contempla COMPLETE y espera siete brazos. No repetir automáticamente todo
el notebook. El intento de descargar archivos mientras RUNNING devolvió cero.

## Prioridad posterior: permutación y omisión

El usuario aclaró después que pensaba en **frases completas** y autorizó conservar
también palabras. Se añadió `notebooks/convergencia/permutacion_frases.ipynb`, con
snapshot `data/experiments/sentence_perturbations_v001/`: mismos 863 IDs seleccionados,
856 textos cambian y 7 tienen menos de dos frases según el separador heurístico.
Son ahora TRES contrastes prioritarios. `execute_sentence_after_words.py` espera
las dos primeras pruebas y ejecuta la tercera. Consultar además
`sentence_execution_state.json` y `sentence_execution.log` en el directorio de
salidas prioritario. `priority_comparisons_required` del plan mantiene pausada la
cola general hasta que existan las TRES comparaciones, aunque el primer lanzador
quite `local_paused_by_user` al completar sus dos trabajos. No duplicar ninguno.

El usuario pidió pausar temporalmente los entrenamientos locales y priorizar
estas dos pruebas. La cola general conserva `local_paused_by_user=true` hasta
que terminen; el dispatcher mantiene el seguimiento remoto de Kaggle. El ajuste
originals/triplet_seed44 se pausó con checkpoint verificado en paso 1080, con
optimizador y RNG. Ver `reports/priority_perturbations_pause_20261110.json`.

Notebooks autosuficientes: `notebooks/convergencia/permutacion_palabras.ipynb`
y `omision_palabras.ipynb`. Lanzador sin lógica de entrenamiento:
`research/20261110/priority_perturbations/execute_notebooks.py`. Consultar primero
`outputs/priority_word_perturbations_v1/execution_state.json`, `state.json`,
`execution.lock` y procesos; no duplicarlo. Reutilizan el control originals/control_seed44
de la campaña hasta meseta (25,93%); mismos parámetros, inicialización y particiones,
con auditoría de igualdad antes de calcular la comparación.

El snapshot separado `data/experiments/word_perturbations_v001/` transforma las
mismas 863 de 1.727 filas de ajuste: 10% de posiciones de palabras permutadas o
eliminadas, con puntuación y espacios conservados. La selección es por clase y
determinista. Desarrollo y reserva siguen originales; el preflight comprobó
igualdad exacta de sus tokens. No son respuestas auténticas ni filas nuevas.
Es un piloto de dos ajustes con seed44 hasta meseta. No añadir semillas si la
mejora no alcanza 1 pp. El resultado de una semilla sigue siendo exploratorio.

El lanzador avisa por Windows al completar cada prueba y, tras ambas comparaciones,
quita la pausa para que la cola anterior reanude su checkpoint. Si falla, deja la
cola pausada y registra el error. El usuario pidió conocer los resultados; no
confundir progreso de desarrollo con accuracy final de reserva.

## Regla posterior del usuario: no repetir mejoras menores de 1 punto porcentual

El usuario fijó este umbral para ahorrar semillas. `notebooks/convergencia/politica_repeticiones.ipynb`
contiene la política, reflejada en `research/20261110/convergence/seed_policy.py`.
La cola la aplica entre ajustes: media de diferencias de accuracy frente al base
de la misma condición y semilla, sobre pares terminados por meseta. No trasladar
resultados entre originales y augmentation. Conservar controles ordinarios,
resultados y trabajos iniciados. En mezclas, retirar controles y variantes futuros
juntos si el efecto de los pares disponibles queda por debajo del umbral.
La primera aplicación retira augmentation_5512/seed44 para memory, triplet y
subspace: quedan 45 ajustes (31 locales, 14 remotos ya enviados). El plan JSON
es dinámico y puede reducirse después; no reintroducir ajustes cancelados.
La selección usa la reserva histórica y es exploratoria, con distinto número de
semillas por idea; no presentarla como evidencia independiente de eficacia.
Consultar `outputs/ideas_convergence_v1/seed_policy_events.jsonl` y
`seed_policy_activation.json`. La activación cambia el dispatcher entre notebooks,
sin interrumpir el entrenamiento activo. Las cifras 48 y 34 de abajo son históricas.

## Reanudación actualizada el 10 de noviembre de 2026

Leer ahora primero `notebooks/estado_y_reanudacion_20261110.ipynb` y
`reports/convergence_execution_20261110.json`. La batería hasta meseta ya tiene
implementación y una cola local activa; no seguir describiéndola como un plan
sin lanzar. Quedan 48 ajustes, 34 asignados a local y 14 a Kaggle. Consultar
`outputs/ideas_convergence_v1/queue_state.json`, `state.json`, `remote_state.json`
y procesos/locks antes de reanudar. La cola espera al control de mezclas anterior,
reanudado después del apagado; no duplicar ni interrumpir ese entrenamiento.

Los notebooks de entrenamiento respectivos están en `notebooks/convergencia/`;
las seis ideas originales tienen enlaces y lectura de los resultados nuevos.
`research/20261110/convergence/execute_queue.py` solo orquesta notebooks e importa
resultados; todas las definiciones de entrenamiento están embebidas en ellos.
`reports/convergence_preflight_20261110.json` registra las comprobaciones.
Topes sin meseta se etiquetan `max_budget_not_converged`; no garantizar máximos.

El usuario autorizó paralelizar en Kaggle. Se envían únicamente código y fuentes
oficiales/públicas, sin lotes privados generados. Kernels reales:
`shengkaizhu/ntl-convergence-originals-seed-42-v1` y
`shengkaizhu/ntl-convergence-originals-seed-43-v1`. El kernelspec de v1 fue
incorrecto; v2 usa python3. La corrección de seed42 quedó inicialmente bloqueada
por dos sesiones GPU simultáneas; el monitor registra y reintenta esa subida
conocida, no peticiones inciertas. Consultar versiones reales antes de subir.
No confundir aceptado/QUEUED con entrenamiento activo o completado.

`notebooks/comparacion_todos_los_experimentos.ipynb` y
`reports/comparison_all_20261110/` comparan todas las pruebas accesibles, con
accuracy base/idea, BA, intervalos y fuentes. Se actualizan desde la cola.
El índice detallado incluye copias, rejillas y épocas; no sumarlas como ensayos
independientes. Se preservan todos los resultados históricos de presupuesto fijo.
Reliable 0,632 + mezclas sigue como borrador separado, no lanzado. Focal loss no
se ha implementado. Mantener estas distinciones en respuestas al usuario.


El usuario retiró después todos los ajustes con augmentation anterior (2.837).
Se cancelaron 21 trabajos y se detuvo su único ajuste activo. No reintroducir
`augmentation_2837` en la cola. La cancelación y los artefactos parciales se
conservan en `reports/convergence_remove_old_augmentation_20261110.json` y
`outputs/ideas_convergence_v1/augmentation_2837/`. Las pruebas históricas siguen
como evidencia; no se borraron datos ni resultados.

El usuario retiró también los 21 ajustes de `augmentation_5512_kimi2`.
No programar augmentation anterior ni Kimi ×2. Quedan originales, augmentation
5.512 con pesos habituales y mezclas/control. El ajuste activo con 5.512 y peso
habitual se reanuda desde su checkpoint al reiniciar el dispatcher. Ver
`reports/convergence_remove_kimi_weight_20261110.json`.

## Punto de reanudación antes de las 23:00 del 9 de noviembre

Leer primero `notebooks/estado_y_reanudacion_20261109.ipynb` y
`reports/research_handoff_20261109.json`. El usuario pidió guardar todo antes
de irse a dormir. El entrenamiento local de mezclas seguía activo; consultar
su estado real y checkpoint antes de reanudar y no duplicar procesos.

Quedan dos trabajos autorizados que todavía NO estaban ejecutándose al guardar:
1. Añadir las 163.970 mezclas al mejor ensemble Reliable v2 (0,632). Hay un
   borrador de entrenamiento del SVC de dominio en
   `notebooks/ensemble_0632_augmentation_entrenamiento.ipynb`, aún con
   `RUN_TRAINING=False`, y fuentes preservadas en
   `research/20261109/reliable_splice/`. Faltan pruebas, despliegue, integración
   y evaluación del ensemble completo. Ver
   `reports/reliable_splice_preparation_20261109.json`.
2. Repetir todos los escenarios de ModernBERT hasta parada por desarrollo,
   incluidos más datos y Kimi ×2. El usuario eligió expresamente ese alcance.
   `reports/convergence_study_plan_20261109.json` enumera 90 ajustes previstos;
   la política detallada es un borrador y no hay cola lanzada. Se estimaron
   12–30 horas locales, aparte de la ejecución actual y Kaggle. Conservar la
   comparación anterior de presupuesto fijo; un tope alcanzado sin meseta no
   se debe llamar convergencia.

La idea Focal Categorical Cross Entropy sí quedó registrada en
`ideas-name-that-llm.html`, sección 27, y
`reports/idea_focal_loss_20261109.json`. No está implementada ni forma parte
de los entrenamientos solicitados; no cambiar la pérdida incidentalmente.

## Fuente de verdad y categorías del concurso

Antes de diseñar, ampliar o explicar el data augmentation, leer el overview oficial y la descripción de los datos. No inferir el alcance del concurso a partir de unos pocos ejemplos del train ni tratar las decisiones históricas del proyecto como requisitos oficiales.

- Overview: https://www.kaggle.com/competitions/name-that-llm/overview/abstract
- Datos: https://www.kaggle.com/competitions/name-that-llm/data
- Overview comprobado el 7 de noviembre de 2026.

El overview enumera exactamente seis áreas: filosofía (philosophy), física (physics), matemáticas (mathematics), biología (biology), informática (computer science) y prosa creativa (creative prose). Los nombres internos equivalentes son philosophy, physics, mathematics, biology, computing y creative. No inventar áreas oficiales adicionales.

Distinguir siempre:
- Área: una de las seis categorías anteriores.
- Subtema: el asunto concreto, por ejemplo superconductividad o equilibrio de Nash.
- Prompt: una instrucción concreta y sus variantes de longitud o estilo.

Los subtemas pueden pertenecer a una o varias áreas; su clasificación debe justificarse por la tarea solicitada. No sumar el número de subtemas al número de áreas.

## Diseño y auditoría del aumento de datos

Antes de enviar nuevas generaciones o ampliar un plan:
1. Contrastar el plan con las seis áreas oficiales y con la petición vigente del usuario.
2. Registrar el área y el subtema por separado; revisar los casos ambiguos.
3. Revisar una tabla de cobertura por área y modelo, además de longitudes y número de subtemas distintos. Distinguir planificado, generado y aceptado.
4. Cubrir las seis áreas de forma deliberada y evitar concentrar casi todo el lote en unos pocos asuntos. La distribución elegida es una decisión del experimento; el overview no prescribe cuotas iguales por área.
5. No presentar como cobertura equilibrada un lote que solo añade un prompt por área a muchas variantes de unos pocos subtemas.
6. Mantener el plan y la procedencia de los lotes históricos. Si se corrige la distribución, crear una versión identificable sin reescribir respuestas, sus etiquetas ni resultados ya obtenidos.

Advertencia histórica: pilot_v004 tiene 50 prompts basados en solo cinco grupos del train: p003 (equilibrio de Nash), p073 (comunidad de ciencia de datos), p081 (pérdida de lenguas y cosmos), p097 (sistema vestibular) y p120 (muerte térmica). Los prompts 051–056 añadieron un ejemplo por cada área oficial. Esos cinco asuntos NO son categorías oficiales, y los seis últimos prompts NO son seis áreas adicionales. No describir este lote como once áreas ni asumir que representa equilibradamente las seis áreas del concurso. Las instrucciones originales de esos grupos no están disponibles: las variantes son inferencias del proyecto a partir de respuestas oficiales.

## Procedencia y evaluación

- Conservar modelo generador, clase objetivo, estado de identidad, instrucciones y evidencia. Los sustitutos GPT-5.6 para GPT-5.5 son experimentales y no cuentan como respuestas auténticas de GPT-5.5.
- No reenviar automáticamente peticiones de resultado incierto. Conservar en attempt_history los intentos fallidos que se reintenten y no duplicar respuestas aceptadas.
- Separar las generaciones posteriores de la copia exacta usada en cada evaluación.
- Agrupar la validación por prompt oficial y excluir también los derivados cuyo source_prompt_group esté reservado.
- Evaluar el efecto del aumento con control y variante comparables. Informar balanced accuracy, diferencia e incertidumbre. Una prueba de un componente y una semilla no demuestra mejora del ensemble ni del leaderboard.
- Fijar y registrar el razonamiento por llamada. En Codex contrastar el valor solicitado con `turn_context.effort` del rollout; no describir un valor predeterminado supuesto como observado. En Claude distinguir `--effort` solicitado del presupuesto efectivo no expuesto por el proveedor. Los textos de un selector que incluyan todas sus opciones son evidencia ambigua.

## Sustitución solicitada el 7 de noviembre de 2026

El usuario pidió eliminar del lote activo las generaciones de Claude y Codex y crear una tanda con los mismos prompts usados en el experimento, cambiando el razonamiento. Las 560 filas CLI de pilot_v004, incluidos los sustitutos de GPT-5.5, se eliminaron del lote activo con sus archivos de generación; quedan 308 filas de otros proveedores. El manifiesto de eliminación está en reports/augmentation_v005_deletion.json. No regenerar esas filas con el generador histórico.

La sustitución se recoge en pilot_v005_low: 56 instrucciones compartidas, nueve modelos directos, razonamiento low explícito, sin sustitutos de GPT-5.5. El usuario eligió conservar esos prompts para esta comparación; su desequilibrio temático sigue documentado. Los artefactos de la evaluación v004 permanecen como evidencia histórica, no como datos activos. La comparación nueva mantiene la partición oficial y congela los datos de navegador de la evaluación previa.

Una revisión automática rechazó subir el nuevo lote privado a Kaggle sin autorización explícita para el destino y el payload. Preparar localmente está autorizado; antes de ejecutar la subida o el notebook remoto, comprobar reports/augmentation_v005_remote_approval.json y obtener esa autorización si sigue pendiente.

## Repositorio compartido

El usuario indicó git@github.com:ZyroEolu-sk/name-that-llm.git como repositorio
para compartir el data augmentation. La publicación v005_low se pusheó a main
en el commit 1404696b34b894e50e761815be8beea58ae67060, bajo
data/augmentation/releases/v005_low/. El paquete tiene README.md y AGENTS.md
propios, evidencia mínima y cargador autónomo. La copia de trabajo usada para
publicar fue /tmp/ntl-augmentation-publish-v005; este workspace no tenía un
repositorio Git utilizable. Consultar reports/augmentation_release_share.json.
No sustituir el README ni el .gitignore del remoto por las versiones locales
completas: el remoto contiene trabajo adicional de otros colaboradores.

## Ampliación autorizada el 7 de noviembre: v006

El usuario pidió generar tanto data augmentation como sea posible e informar
de los modelos con problemas. El lote `pilot_v006_six_areas` tiene 240 prompts
nuevos compartidos: diez subtemas por cada una de las seis áreas y cuatro
longitudes por subtema. Las 4.320 celdas son planificadas; consultar los recuentos
aceptados actuales. No reescribir ni ampliar la copia evaluada de v005.

Se usan las cuentas existentes y cuotas gratuitas web, sin compras. El bot
oficial exacto de Poe puede servir como vía alternativa para los modelos
bloqueados; `pilot_v006_poe` comparte los mismos prompt_id y no añade otras
1.200 celdas únicas. Su identidad sigue siendo experimental. No duplicar pares
aceptados ni reenviar por otra vía una petición nativa de resultado incierto.

Los coleccionadores son `tools.expand_augmentation`,
`tools/expand_browser_augmentation.cjs` y `tools/expand_poe_augmentation.cjs`.
El estado conjunto está en `reports/augmentation_v006_status.json` y se actualiza
con `tools.summarize_expansion_status`. Los fallos detienen solo la vía afectada.

Los primeros selectores de Gemini incluyeron todas las opciones en su texto;
esa evidencia es ambigua. Se conserva el texto original y se marca el esfuerzo
observado como desconocido. El colector corregido espera a que cierre el menú
y comprueba el valor seleccionado. No asumir `low` para toda la colección.

El usuario autorizó después reintentos persistentes y otros medios. Está activo
`tools.retry_augmentation`, con política posterior en
`data/augmentation/v006_retry_policy.json` y estado en
`reports/augmentation_v006_retry_state.json`. No iniciar otro supervisor ni
detener el existente sin atender la petición vigente del usuario. Los fallos
conocidos se archivan antes del replay; los inciertos no se reenvían y los
CAPTCHA no se resuelven automáticamente. Cuotas agotadas se revisan con espera,
sin compras ni cambios de cuenta. Consultar `data/augmentation/RETRIES_V006.md`.

Las alternativas externas están en
`data/external/augmentation_v006_alternatives/`. Distinguir candidatos filtrados
de seis áreas, pool amplio sin área revisada y generaciones propias. No sumarlos
como llamadas nuevas ni tratar atribuciones del publicador como verificación
independiente del proveedor.

## Nueva generación solicitada el 9 de noviembre: v007

El usuario pidió generar nuevos datos. Se reanudó el supervisor existente de
v006 tras comprobar que estaba parado; su política de reintentos se mantiene.
Ante los límites web, se creó `pilot_v007_six_areas_low` con 240 instrucciones
nuevas: diez subtemas nuevos por área oficial y cuatro longitudes por subtema.
Los nueve modelos CLI que completaron v006 tienen 2.160 celdas planificadas;
consultar `data/augmentation/pilot_v007_six_areas_low/manifest.json` para los
recuentos aceptados. No presentarlo como cobertura de las 18 clases.

El colector es `tools.expand_augmentation_v007`, con temas en
`config/augmentation_v007_topics.json`, razonamiento low explícito, identidad
y formato comprobados por los colectores existentes y sin sustitutos.
`reports/augmentation_v007_launch.json` registra el lanzamiento; el registro es
`outputs/augmentation_v007_cli.log`. Antes de reanudar, comprobar su proceso y
lock: no duplicar un colector activo ni reenviar resultados inciertos.
Los planes y respuestas de v004/v005/v006 no se incorporan a v007 ni se cambian.
El lote nuevo no está evaluado ni publicado automáticamente.

El 9 de noviembre el usuario pidió uniformidad entre modelos. La política
posterior está en `data/augmentation/balance_policy_20261109.json` y la tabla
de déficits en `reports/augmentation_balance_20261109.csv`. Terminar únicamente
la cola v007 ya lanzada; no abrir otro lote para los modelos sobrerrepresentados
mientras se atienden los déficits. Priorizar modelos escasos y cobertura de las
seis áreas, subtemas y longitudes. Los hitos de 56 y 296 textos totales por
modelo son objetivos de cobertura, no planes nuevos ni autorización de gasto.
No eliminar datos, duplicar textos ni sustituir modelos para igualar recuentos.

Qwen v006/015 quedó rechazado por dos candidatos de identidad ambigua. Tras
comprobar una conversación nueva vacía con Qwen3.8-Max el 9 de noviembre,
se archivó solo el bloqueo para continuar con otros prompts. Su petición,
respuesta rechazada y candidatos se conservan; no reenviar ni aceptar esa celda.
La revisión está en `pilot_v006_six_areas/attempt_history/qwen3.8-max/`.

El usuario reiteró después que se intentara sin parar con Kimi y Qwen. El
supervisor v006 prioriza ambos; para saturación usa esperas de 5/10/15 minutos,
con máximo de 15 minutos, salvo Retry-After mayor. No se acortan cuotas diarias
ni límites de velocidad y siguen protegidas las llamadas inciertas. La política
vigente está en `v006_retry_policy.json`; ver `RETRIES_V006.md`.

## Prueba de más datos y ponderación de Kimi del 9 de noviembre

El usuario pidió comprobar si ampliar los datos y ponderar más Kimi mejora el
modelo, y eligió el ensemble de ModernBERT recomendado. El experimento local
está en `research/20261109/augmentation_kimi/`, con resultados bajo
`outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/`.
Consultar `state.json` y `reports/augmentation_kimi_execution_20261109.json`
antes de reanudar: hay un lock exclusivo y no se debe duplicar el proceso.

La copia nueva conserva los lotes activos v004–v007 y aplica el filtro de
identidad y contaminación de la comparación anterior. Tiene 5.512 textos
aceptados, frente a 2.837 antes. Solo dos de los tres textos extra de Kimi
son admisibles: el tercero deriva de p081, reservado. Los bots de Poe siguen
excluidos por la misma lista de estados de identidad de la prueba anterior.
No convertir esas exclusiones experimentales en un borrado del lote activo.

Se comparan 50% de microbatches aumentados con peso habitual y el mismo
muestreo con peso de pérdida Kimi ×2, sobre originales y aumentados. Son
siete arquitecturas y tres semillas por condición (42 ajustes), con todos
los parámetros entrenables y los mismos pasos que antes. El control anterior
usaba 25%; ampliar pool y exposición cambia conjuntamente. Se conservan
los 432 originales de desarrollo y 540 de reserva, así como las copias y
resultados históricos. La reserva ya ha sido examinada: es evidencia
exploratoria, no confirmación independiente ni score de leaderboard. No
subir este nuevo payload privado a Kaggle automáticamente.

Los 42 ajustes finalizaron y pasaron `verification.json`. La BA del ensemble
ponderado fue 24,63% con originales, 23,15% con augmentation anterior, 23,52%
con más datos y 20,37% con más datos + Kimi ×2. Más datos frente al lote anterior:
+0,37 pp, IC95 [-1,85; +2,59], inconcluso. Kimi ×2 frente a los mismos datos
con peso habitual: -3,15 pp, IC95 [-5,74; -0,74]; aciertos Kimi 6→13 de 30,
pero falsos positivos 18→80. No promover el peso ×2 a partir de esta prueba.
`results.json`, `resumen.csv`, `paired_differences.pdf` y el archivo
`ensemble_predictions_portable.npz` conservan los resultados. Este último
se carga con `allow_pickle=False`. No confundir estas métricas del ensemble
de tres semillas con la media de BA de los miembros individuales.

## Presentación científica de los notebooks de nuestras ideas

El usuario aclaró que la presentación como informe científico se aplica a los
seis notebooks donde implementamos nuestras ideas: `cnn_embeddings.ipynb`,
`stylometry_tfidf.ipynb`, `siamese_hard_negatives.ipynb`, `conv_transformer.ipynb`,
`style_memory.ipynb` y `prompt_subspace.ipynb`, bajo `notebooks/`. No extender
esta revisión a EDA, baselines anteriores, envíos de Kaggle ni copias históricas.

Mantener resumen, pregunta e hipótesis justificadas, notación y ecuaciones que
correspondan al código, controles y selección, explicación de los bloques,
resultados interpretados, limitaciones y referencias primarias. Definir símbolos,
dimensiones, máscaras, normalizaciones y pérdidas. Distinguir BA OOF, media entre
semillas, score de selección y score público. No inventar métricas ni salidas.

La primera revisión incluyó por error 20 notebooks. Tras la aclaración se
restauraron los otros 14 a sus bytes locales anteriores, conservando la revisión
solo en los seis indicados. `reports/notebook_paper_revision_20261107.json`
registra el alcance vigente y la restauración. El ZIP de originales conserva
las copias locales previas; no reconstruye cualquier versión remota. Mantener
los hashes históricos de entrenamientos/envíos sin reescribirlos por cambios
de documentación.

## Recombinación experimental de originales solicitada el 9 de noviembre

El usuario autorizó crear las 163.970 parejas ordenadas de fragmentos del mismo
modelo a partir de los 1.727 originales de ajuste y entrenar con ellas, tras
recibir una estimación de espacio. El snapshot separado está en
`data/experiments/splice_originals_v001/`: no es un lote de respuestas auténticas
nuevas ni se incorpora al augmentation activo. Su carpeta inicial ocupa
11,15 MiB. `manifest.json` conserva hashes, ambos ancestros y auditorías.

La preparación completa está en `notebooks/preparacion_mezclas_originales.ipynb`
y el entrenamiento en `notebooks/experimento_mezclas_originales.ipynb`.
Se usa un corte fijo por palabras; se conservan las 80 mezclas fuera de 40–250
palabras por espacios. Área y subtema quedan desconocidos porque el CSV oficial
no ofrece esas anotaciones; no afirmar equilibrio temático. Los 432 originales
de desarrollo y 540 de reserva no aportan fragmentos.

La prueba local compara ModernBERT-base totalmente entrenable con todas las
mezclas frente a originales repetidos: una pasada de 165.697 entradas y 5.179
pasos por condición, misma secuencia de clases y semilla 42. El control histórico
de 300 pasos no es comparable como control principal. Se informa BA, diferencia
e intervalo por prompts; una semilla y la reserva histórica solo dan evidencia
exploratoria. No publicar ni enviar este experimento automáticamente a Kaggle.

Consultar `reports/splice_originals_execution_20261109.json` y
`outputs/experiments/splice_originals_v001/state.json` antes de reanudar. El
notebook espera a que quede libre la GPU y tiene locks exclusivos; no duplicar
el proceso ni detener otros entrenamientos. El lanzador
`research/20261109/splice_originals/execute_notebook.py` solo ejecuta el notebook;
la lógica está íntegramente en sus celdas. Hay checkpoints reanudables con
optimizador, scheduler y RNG; el checkpoint elegido usa solo desarrollo.

### Preferencia de presentación del 10 de noviembre

El usuario pidió omitir de la presentación las variantes que empeoran el resultado.
El notebook de comparación filtra por diferencia de accuracy no negativa cuando
ambos valores existen, y por BA en los demás casos. Mostrar el control y marcar
las mejoras estadísticamente inconclusas. Mantener los resultados históricos
para auditoría; esta petición de presentación no canceló la batería hasta meseta.
Las exportaciones filtradas son `ideas_sin_empeoramientos.csv` y
`modernbert_sin_empeoramientos.csv`, en `reports/comparison_all_20261110/`.

La idea GRAM MATRIX se registró el 10 de noviembre en `ideas-name-that-llm.html`,
sección 28, y `reports/idea_gram_matrix_20261110.json`. Es una propuesta de
segundos momentos entre canales de embeddings con máscara y normalización por
longitud, no una mejora demostrada. No está implementada ni añadida a la cola.
