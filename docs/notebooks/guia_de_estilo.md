# Cómo escribir notebooks limpios

Esta guía describe el estilo que el usuario quiere en los notebooks. Está destilada de un notebook suyo que tomó como modelo: `entrega3.ipynb` (series temporales y contraste de una hipótesis) del proyecto `Actividad-Repositorios-Github-2025`. Los ejemplos salen de ahí; las reglas valen para cualquier tema.

Se aplica a los notebooks nuevos y a los que el usuario pida reescribir. No autoriza a reformatear por iniciativa propia los notebooks de campañas con rutas o bytes congelados, y no cambia ninguna otra regla de `AGENTS.md`.

## La idea

Un notebook limpio se lee de arriba abajo como un informe razonado en el que el código es la prueba de cada afirmación. El lector es un compañero que sabe Python y conoce la materia, pero no ha visto el proyecto ni estuvo presente mientras se hacía el trabajo.

De ahí sale casi todo lo demás: cada celda hace una sola cosa, el texto dice qué se hace y por qué antes de hacerlo, y después de cada resultado dice qué se ve en él, con cifras.

Como orden de magnitud, el notebook de referencia tiene 196 celdas: 105 de Markdown y 91 de código. La celda de código mediana tiene 9 líneas y la más larga 23. En 828 líneas de código hay 13 comentarios. Se ejecutó de principio a fin en orden, sin errores ni avisos en las salidas.

## Esqueleto

1. **Título.** Una celda con un único `#` que dice qué estudia el notebook.
2. **Pregunta y recorrido.** Una celda corta con la pregunta o hipótesis que se quiere responder y una frase que reparte las secciones: «Las secciones 2 a 7 estudian… La sección 8 contrasta la hipótesis».
3. **`## 1. Preparación y carga`**, en este orden y en celdas separadas:
   - todos los imports del notebook, y solo imports;
   - rutas y constantes generales;
   - el estilo de los gráficos, definido una sola vez;
   - la lectura de los datos, pidiendo solo las columnas que se usan.
4. **Secciones numeradas** `## 2. …` con subsecciones `### 2.1 …`. La numeración permite citar: «como vimos en la sección 2.4».
5. **Cierre.** Una sección final que responde a la pregunta del principio: qué se concluye, con qué cifras y con qué límites.

Los títulos son cortos y a menudo son la pregunta que la sección responde: «¿Forman los datos una serie temporal regular?», «¿Son estacionarias?», «¿Depende el resultado de los umbrales?». Dentro de una subsección no hay un cuarto nivel de títulos; si hace falta separar pasos, se usa una entradilla en negrita al empezar el párrafo: «**Días con menos de la mitad de la mediana.**».

Cada sección abre con un párrafo que la enlaza con lo anterior y dice qué se va a hacer, y cierra con lo que deja para la siguiente: un «**Conclusión.**», un «**Resumen.**» o un apartado «Qué implica para el modelado».

## El ritmo: explicar, hacer, leer

La unidad básica son tres celdas.

**Antes del código**, una celda de Markdown dice qué se va a hacer y por qué:

> ### 2.1 Fechas de los mensajes
>
> Comparamos los días que tienen algún mensaje con los 300 días que debería tener el periodo. Si coinciden, no falta ninguna fecha y el paso entre observaciones es siempre de un día.

**El código** hace solo eso y termina mostrando su resultado:

```python
volumen.loc[volumen.mensajes < 0.5 * mediana]
```

**Después del resultado**, otra celda de Markdown lo lee con las cifras que acaban de salir:

> Del 9 al 13 de octubre solo hay entre 6 y 11 mensajes al día, y 40 el día 14. Las incidencias, los comentarios y los *pushes* de los 46 repositorios caen casi a cero a la vez: entre 0 y 3 comentarios al día, cuando ningún otro día del periodo baja de 198.

No todas las celdas necesitan las tres partes. Una celda que solo define una función o carga una tabla no lleva lectura posterior, y dos o tres celdas de código seguidas son normales cuando forman un mismo paso. Lo que no debe ocurrir es que una tabla o una figura importante quede sin leer, ni que aparezca código sin que el texto anterior haya dicho para qué sirve.

Si una celda necesita un comentario de varias líneas para entenderse, ese comentario es en realidad la celda de Markdown que falta.

## El texto

- **Primera persona del plural y frases cortas.** «Comprobamos», «Nos quedamos con», «Dejamos fuera». Sin emojis, sin exclamaciones y sin frases de relleno como «A continuación vamos a proceder a…».
- **Se cuenta lo que se hace y lo que se ve.** El texto no es una lista de advertencias ni de cosas que el notebook no hace. Una cautela se escribe una vez, donde afecta a la lectura de un resultado.
- **Los conceptos se explican en una frase la primera vez que aparecen.** «La autocorrelación simple (ACF) mide cuánto se parece la serie a sí misma desplazada un número de días.» «MAE, el error absoluto medio: cuánto se equivoca el modelo de media.» De una prueba estadística se dice qué hipótesis pone a prueba y cómo se lee el p-valor.
- **Cada decisión lleva su motivo.** «Usamos la forma aditiva porque el ciclo semanal es una cantidad fija de mensajes, no un porcentaje del nivel.» «Dejamos fuera la polaridad media porque se mueve en espejo con el porcentaje de negativos.»
- **Los umbrales elegidos a mano se declaran como tales.** «El mínimo de 5 lo fijamos nosotros, y en el apartado 8.6 comprobamos qué ocurre con otros valores.»
- **La lectura de un resultado va en viñetas con entradilla en negrita y cifras concretas:**

  > - **Volumen.** Sí hay patrón semanal: sábados y domingos se recopilan unos 91 mensajes al día, frente a 99–103 de lunes a viernes, alrededor de un 10 % menos.
  > - **Entropía.** No cambia con el día de la semana (entre 9,47 y 9,52 bits).

- **Las cifras del texto son las de las salidas.** Llevan unidad y formato español (coma decimal, espacio antes de `%`). Si el notebook se vuelve a ejecutar y un número cambia, el texto se actualiza.
- **Antes de una figura se dice cómo leerla:** «La línea fina es el valor diario y la gruesa el semanal. La franja gris marca el hueco de recogida de octubre».
- **Los nombres de columnas y archivos van en formato de código** (`dormant_65d`, `motivation.md`), y las afirmaciones sobre hechos externos llevan su enlace.
- **Una tabla en Markdown** sirve cuando hay que presentar varias cosas con los mismos atributos, por ejemplo cada indicador con lo que mide y su columna. Una fórmula en LaTeX solo cuando es la definición del modelo que se va a usar.

## El código

- **Celdas cortas, una idea por celda.** Si una celda pasa de unas 20 líneas, casi siempre contiene dos pasos que se pueden separar. Una celda que produce un resultado visible produce uno solo.
- **Los imports van todos en la primera celda de código,** ordenados, y no vuelven a aparecer.
- **Nombres en español, completos y descriptivos:** `dias_esperados`, `paso_entre_dias`, `semanas_completas`, `volumen_sin_commits`. No se usan `df`, `tmp`, `x`, `res` ni abreviaturas. Las condiciones intermedias también tienen nombre: `es_commit`, `dias_poco_fiables`, `sin_release`.
- **Las constantes van en mayúsculas y se definen justo antes de usarse por primera vez,** no en un bloque de configuración al principio: `MIN_MENSAJES_DIA = 30`, `UMBRAL_ANOMALIA = 3`, `DIAS_PRUEBA = 28`. Solo las rutas y lo que usa todo el notebook van en la preparación. No quedan números sueltos sin nombre en mitad del código.
- **Rutas relativas a la raíz del proyecto,** que se localiza subiendo desde la carpeta actual hasta encontrar un archivo conocido:

  ```python
  RAIZ = next(carpeta for carpeta in [Path.cwd(), *Path.cwd().parents]
              if (carpeta / "data/processed/mensajes_con_indicadores.parquet").is_file())
  DATOS = RAIZ / "data/processed"
  RESULTADOS = RAIZ / "results"
  ```

- **Funciones pequeñas, y solo cuando algo se repite o merece un nombre.** Tienen entre 3 y 10 líneas, un docstring de una línea que dice qué hacen o qué devuelven, y están en su propia celda, justo antes del primer uso, presentadas por el Markdown anterior. Sin anotaciones de tipos, clases, `try/except`, `logging` ni argumentos por si acaso.

  ```python
  def partir(serie, dias_prueba=DIAS_PRUEBA):
      """Separa una serie en entrenamiento y prueba sin desordenarla."""
      return serie.iloc[:-dias_prueba], serie.iloc[-dias_prueba:]
  ```

- **Lo que se repite se recorre, no se copia.** Varios modelos o variantes se guardan en un diccionario con nombres legibles como clave (`predicciones["Suavizado triple (Holt-Winters)"]`), y la tabla de resultados se construye a partir de él. Una rejilla de combinaciones acumula filas en una lista y termina en un `DataFrame`.
- **Pandas directo:** `groupby(...).agg(nombre=("columna", "función"))`, `assign`, `pivot`, `reindex`. Sin bucles sobre filas cuando hay una operación de columna.
- **Comentarios, muy pocos.** Solo para un porqué que el código no puede decir: `# mismo orden que la tabla anterior`, `# aviso de statsmodels sobre el formato del resultado`. Lo que explica el paso va en Markdown.
- **Los avisos de las librerías se silencian solo donde se producen,** con `warnings.catch_warnings()` dentro de la función y un comentario que dice qué aviso es. Nunca un `filterwarnings("ignore")` global.
- **No se deja código muerto:** nada comentado, ninguna celda de prueba, ningún interruptor del tipo `ejecutar = False`, ninguna variable sin usar.

## Comprobaciones

Antes de apoyarse en unos datos se comprueba que son lo que se cree, y la comprobación queda a la vista. El notebook define una vez esta función:

```python
def mostrar_comprobaciones(comprobaciones):
    """Muestra el resultado de cada comprobación y se detiene si alguna no se cumple."""
    tabla = pd.Series(comprobaciones, name="correcto").map(bool).to_frame()
    with pd.option_context("display.max_colwidth", None):
        display(tabla)
    assert tabla.correcto.all(), "Alguna comprobación no se cumple."
```

y la usa con frases que cualquiera puede leer:

```python
mostrar_comprobaciones({
    "Identificadores de mensaje únicos": mensajes.id.is_unique,
    "Todas las fechas dentro del periodo": mensajes.dia.between(INICIO, FIN).all(),
    "Ninguna fecha falta: hay mensajes en los 300 días": dias_presentes.equals(dias_esperados),
})
```

- Cada comprobación es una frase en lenguaje llano que afirma algo concreto, con la cifra esperada si la hay.
- Se comprueba al cargar y cada vez que entra una tabla nueva: que describe los mismos casos y suma los mismos totales que las anteriores.
- Si algo falla, el notebook se detiene. No se corrige en silencio ni se sigue con un aviso.
- Un `assert` suelto sirve para una condición única que no merece tabla.

## Tablas y salidas

- **La celda termina con la expresión que se quiere ver.** No hace falta `display()` ni `print()` para una tabla.
- **Se muestra lo justo:** `.head()` tras construir una tabla, `.describe()` para confirmar rangos, las filas que cumplen una condición, o el resumen agregado. Nunca una tabla larga entera.
- **`print` solo para una, dos o tres cifras con su etiqueta:** `print("Semanas completas:", len(semanas_completas), "de", len(semanal))`. Si salen más, es una tabla.
- **El redondeo se hace al mostrar, no en los datos:** `comparacion.round(2)`. El archivo guardado conserva la precisión.
- **Los índices y las columnas que se muestran son legibles:** nombres de modelos, de meses o de indicadores, no códigos.
- **Los resultados que se citan fuera del notebook se guardan** en la carpeta de resultados con un nombre fijo y descriptivo (`errores_modelos_volumen.csv`, `contraste_hipotesis_grupos.csv`), sin fechas ni versiones en el nombre, en la misma celda que los muestra.
- **Ninguna salida contiene avisos, trazas ni registros de progreso.**

## Figuras

El estilo se define una vez en la preparación y no se retoca en cada gráfico:

```python
AZUL = "#2a78d6"
GRIS = "#8a8983"
TINTA = "#0b0b0b"
TINTA_SECUNDARIA = "#52514e"
FONDO = "#fcfcfb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "figure.facecolor": FONDO, "axes.facecolor": FONDO,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c8c2",
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "text.color": TINTA, "axes.labelcolor": TINTA_SECUNDARIA,
    "xtick.color": TINTA_SECUNDARIA, "ytick.color": TINTA_SECUNDARIA,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "savefig.dpi": 160,
})
```

- **Los colores tienen nombre y significado estable** en todo el notebook: azul para la serie principal, gris para el contexto, naranja para lo que se quiere destacar. Una figura con varias categorías usa una lista corta de colores definida junto a ella.
- **Mismo ancho en todas las figuras** (`figsize=(11, alto)`) y `layout="constrained"`.
- **Título que dice qué se muestra, eje vertical con su unidad** y `ylim=(0, None)` cuando la magnitud es una cantidad o un porcentaje. Leyenda sin marco.
- **Dos magnitudes distintas van en dos paneles con el eje horizontal compartido,** no en dos escalas sobre el mismo gráfico.
- **Etiquetas directas cuando ayudan:** el nombre de cada línea junto a su extremo, para no depender solo del color, y una anotación breve sobre lo que se sale de lo normal (una franja para un periodo sin datos, la fecha sobre un punto anómalo).
- **Un gráfico que se repite se dibuja con una función;** el formato de ejes que se repite, también (`eje_meses(ax)`).
- **Cada figura se guarda y se muestra** con las dos últimas líneas de su celda: `fig.savefig(RESULTADOS / "nombre_descriptivo.png")` y `plt.show()`.
- **Una celda, una figura.** Antes, cómo leerla. Después, qué se ve.

## Cómo avanza el análisis

El orden de las celdas es el orden del razonamiento, no el orden en que se fue probando.

- **Primero se revisan los datos y después se usan.** La primera sección de contenido comprueba que los datos sirven para lo que se va a hacer y deja escritas sus deformaciones. Las decisiones posteriores (qué filas se excluyen, qué días no son fiables) citan esa sección.
- **Lo raro se investiga en la celda siguiente.** Cuando un resultado sorprende, el texto lo pregunta («¿Qué ocurrió esos días?», «¿Por qué la prueba no lo detecta?») y la celda siguiente lo responde con datos. No se deja pasar ni se explica con una suposición.
- **Antes de cualquier modelo se fija la referencia más simple.** «Como referencia usamos la predicción más simple posible. Un modelo solo aporta algo si mejora este error.»
- **La complejidad se añade de un paso en un paso y cada paso se mide.** Una tabla final reúne todas las variantes con las mismas métricas, y el texto dice cuánto aporta cada añadido.
- **Una ventaja se descompone hasta saber de dónde viene.** Si un modelo gana, se comprueba en qué casos gana: «Sin el 30 de septiembre los dos modelos empatan».
- **Los umbrales propios se someten a una prueba de sensibilidad** que repite el resultado con otros valores.
- **Los resultados negativos y los límites se escriben igual de claros que los positivos.** «Ningún modelo mejora de forma apreciable a la media.» «Con un único caso, este contraste no podía dar un resultado significativo.» «Evaluamos con una sola partición; habría que repetirlo con otros cortes para darlo por firme.»
- **El cierre responde a la pregunta inicial** con un veredicto en negrita, las cifras que lo sostienen y lo que no se puede afirmar.

## En este proyecto

El notebook de referencia es de análisis de series temporales; aquí el trabajo es de clasificación. Los mismos principios se trasladan así:

- La partición (FIT, desarrollo, reserva) se carga y se comprueba con `mostrar_comprobaciones` antes de calcular ninguna métrica: tamaños, ausencia de solapamiento por prompt y por ancestro.
- La referencia simple va primero y todos los modelos se comparan con ella en una misma tabla, con las mismas métricas y sobre la misma partición.
- Las semillas, los tamaños y los hiperparámetros son constantes con nombre, definidas donde se usan y justificadas en el texto.
- La lectura de cada tabla de métricas dice en qué partición se midió y qué diferencia hay, con su incertidumbre cuando exista.
- El notebook de referencia no tiene celdas de larga duración. Esta guía no decide cómo lanzar, pausar o registrar entrenamientos: para eso mandan `AGENTS.md` y las instrucciones del usuario. Lo que sí se mantiene es que las salidas visibles sean cortas y que cada resultado tenga su lectura.

## Antes de darlo por terminado

1. Reiniciar el kernel y ejecutar todo en orden. Los contadores de ejecución quedan consecutivos y ninguna salida contiene errores ni avisos.
2. Releer solo el Markdown, de arriba abajo: debe entenderse el trabajo y sus conclusiones sin mirar el código.
3. Contrastar cada cifra del texto con la salida de la que procede.
4. Comprobar que cada tabla o figura importante tiene su lectura y que ninguna celda de código aparece sin presentación.
5. Buscar lo que sobra: celdas largas, código comentado, variables sin usar, `print` de depuración, tablas enteras, comentarios que repiten el código.
6. Confirmar que los archivos guardados existen con los nombres que cita el texto.
