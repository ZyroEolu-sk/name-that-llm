# Estado del arte

Detección de estilos de escritura y atribución de textos a modelos de lenguaje. Revisión del 21 de octubre de 2026, orientada al proyecto Name That LLM.

La estilometría y la atribución de autoría estudian las señales que permiten describir cómo se escribe y relacionar un texto con su autor. Para este proyecto, las líneas más relevantes son las representaciones aprendidas de autoría y su combinación con rasgos lingüísticos explícitos, adaptadas a distinguir modelos de lenguaje concretos.

Conviene distinguir tres objetivos:

- **Describir el estilo:** formalidad, complejidad sintáctica, ritmo, vocabulario y otros rasgos.
- **Verificar autoría:** decidir si dos textos proceden del mismo autor.
- **Atribuir autoría:** identificar qué autor o modelo escribió un texto. Esta es la tarea del concurso.

**El principal problema es separar estilo y contenido.** Un clasificador puede reconocer a un autor porque siempre habla de física. Acertar su identidad no demuestra que haya aprendido su estilo. El trabajo *Same Author or Just Same Topic?* propone controlar el contenido durante el entrenamiento y obtiene representaciones menos dependientes del tema. [Wegmann et al., 2022](https://aclanthology.org/2022.repl4nlp-1.26/).

Las líneas más relevantes para el proyecto son las siguientes:

| Línea o trabajos | Qué hacen | Interés para Name That LLM |
| --- | --- | --- |
| **Estilometría clásica** | Mide puntuación, palabras funcionales, patrones de caracteres, categorías gramaticales y estructura. Estas familias de rasgos se describen también en la introducción de [LUAR](https://aclanthology.org/2021.emnlp-main.70/). | Referencia interpretable y económica. El benchmark actual de TF-IDF y SVM captura parte de estas señales. |
| **[LUAR](https://aclanthology.org/2021.emnlp-main.70/) y [STAR](https://arxiv.org/abs/2310.11081)** | Aprenden vectores de autoría mediante entrenamiento contrastivo: acercan textos del mismo autor y separan los de autores distintos. | Se pueden extraer sus vectores y entrenar un clasificador para los 18 modelos del concurso. Su transferencia desde autores humanos debe comprobarse. |
| **[SELMA y CROSSNEWS — AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34659)** | Utilizan representaciones de LLM para atribución y estudian la transferencia entre géneros, como noticias y publicaciones sociales. | Ayudan a plantear cómo reconocer un modelo cuando cambia el tipo de texto. |
| **[OpenTuringBench y OTBDetector — EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1354/)** | Benchmark y método contrastivo orientados a detectar y atribuir textos generados por modelos, con evaluaciones fuera del dominio de entrenamiento y otras condiciones difíciles. | Referencia cercana al problema del concurso, que complementa los estudios sobre autores humanos. |
| **[SSLA — Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1855/)** | Combina rasgos lingüísticos explícitos, representaciones semánticas y señales obtenidas mediante reescritura. | Fundamenta probar un sistema híbrido que combine estilo medible y representaciones aprendidas. La reescritura añade coste de inferencia. |
| **[ATLAS — preprint del 14 de octubre de 2026](https://arxiv.org/abs/2610.19583)** | Aprende distribuciones de texto condicionadas por la familia de origen y compara qué fuente explica mejor cada texto. | Línea reciente para cambios de dominio y versiones; exige adaptación y entrenamiento propios. Su evaluación por familias no equivale a distinguir todas las versiones concretas del concurso. |

La investigación también explora **combinar información de varias capas del transformer**. *Layered Insights*, de EMNLP 2025, encuentra mejoras de generalización frente a utilizar una única representación final. [Alshomary et al., 2025](https://aclanthology.org/2025.emnlp-main.521/).

**Las puntuaciones publicadas no predicen directamente el resultado en este concurso.** Por ejemplo, ATLAS evalúa principalmente la identificación de familias —GPT, Claude, Gemini y otras— incluso ante nuevas versiones. Name That LLM requiere distinguir 18 modelos concretos, incluidos varios de una misma familia. También cambian la longitud de los textos, los datos y las métricas. [Definición y evaluación de ATLAS](https://arxiv.org/html/2610.19583v1).

Para avanzar en el proyecto se propone la siguiente comparación:

1. **Mantener el benchmark actual**, implementado en [tools/baseline.py](../../tools/baseline.py), que combina TF-IDF de palabras y caracteres con un SVM lineal.
2. **Añadir un modelo de rasgos explícitos:** longitud y variación de las frases, puntuación normalizada, conectores, palabras funcionales, diversidad léxica y patrones sintácticos.
3. **Probar LUAR y STAR sin reajustarlos inicialmente**, usando sus vectores con un clasificador sencillo. Ambos ofrecen recursos públicos: [repositorio de LUAR](https://github.com/LLNL/LUAR) y [modelo STAR](https://huggingface.co/AIDA-UPM/star).
4. **Combinar las predicciones** si los métodos cometen errores diferentes y la combinación mejora la validación.
5. **Probar entrenamiento contrastivo adaptado:** ejemplos positivos del mismo modelo con prompts diferentes y negativos de modelos diferentes respondiendo al mismo prompt. Es una propuesta para reducir la dependencia del tema, cuya utilidad debe medirse en nuestros datos.

La comparación debe mantener la **validación por `prompt_id`** y examinar los resultados por tema, longitud y tipo de tarea. Si se utilizan prompts reconstruidos para generar datos adicionales, sus derivados deben permanecer en el mismo grupo que el prompt original para evitar introducir información de validación en el entrenamiento.

**BERTopic serviría para estudiar temas y localizar fallos; LUAR, STAR y los métodos de atribución serían los candidatos para aprender el estilo.** Esta separación permite analizar el contenido del corpus y evaluar la atribución sin asumir que un grupo temático identifica al modelo que escribió el texto.
