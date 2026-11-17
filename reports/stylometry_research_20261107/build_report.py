from pathlib import Path
from datetime import datetime, timezone
import hashlib
import html
import json
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/stylometry_research_20261107'
OUT.mkdir(exist_ok=True)
REFS=[]
def ref(key,title,authors,year,url,venue,kind,depth,note):
    REFS.append(dict(key=key,title=title,authors=authors,year=year,url=url,venue=venue,
        publication_type=kind,consultation_depth=depth,note=note,accessed='2026-11-07'))

ref('survey','A survey of modern authorship attribution methods','Stamatatos, Efstathios',2009,'https://doi.org/10.1002/asi.21001','JASIST 60(3), 538–556','revisión revisada','resumen editorial','Taxonomía clásica de tareas y familias de rasgos. La publicación online es de 2008; el volumen es de 2009. No establece un ganador universal para LLMs.')
ref('delta','Delta: a Measure of Stylistic Difference and a Guide to Likely Authorship','Burrows, John',2002,'https://doi.org/10.1093/llc/17.3.267','Literary and Linguistic Computing 17(3), 267–287','artículo revisado','resumen editorial','Comparación mediante frecuencias normalizadas de palabras comunes. Sus condiciones literarias y tamaños de muestra difieren de los del concurso.')
ref('eder','Does size matter? Authorship attribution, small samples, big problem','Eder, Maciej',2015,'https://doi.org/10.1093/llc/fqt066','Digital Scholarship in the Humanities 30(2), 167–182','artículo revisado','resumen editorial','Analiza estabilidad con longitud, idioma y muestreo. Los umbrales de miles de palabras observados en esos corpus no son una imposibilidad universal para textos cortos. Online desde 2013.')
ref('mattr','Cutting the Gordian Knot: The Moving-Average Type–Token Ratio (MATTR)','Covington, Michael A. and McFall, Joe D.',2010,'https://doi.org/10.1080/09296171003643098','Journal of Quantitative Linguistics 17(2), 94–100','artículo revisado','resumen editorial','Motiva ventanas de longitud fija para comparar diversidad léxica. En nuestro extractor, el tratamiento de textos menores que la ventana debe auditarse por separado.')
ref('mtld','MTLD, vocd-D, and HD-D: A validation study of sophisticated approaches to lexical diversity assessment','McCarthy, Philip M. and Jarvis, Scott',2010,'https://doi.org/10.3758/BRM.42.2.381','Behavior Research Methods 42, 381–392','artículo revisado','resumen editorial','Compara validez de índices de diversidad en dos corpus. No convierte una medida de diversidad en un identificador suficiente de autor.')
ref('ngrams','Not All Character N-grams Are Created Equal: A Study in Authorship Attribution','Sapkota, Upendra and Bethard, Steven and Montes, Manuel and Solorio, Thamar',2015,'https://aclanthology.org/N15-1010/','NAACL-HLT, 93–102','artículo revisado','metadatos y partes del PDF','Descompone n-gramas según aspectos lingüísticos. Motiva separar señales de puntuación, frontera de palabra y contenido en lugar de llamar estilo a cualquier n-grama.')
ref('distortion','Authorship Attribution Using Text Distortion','Stamatatos, Efstathios',2017,'https://aclanthology.org/E17-1107/','EACL, 1138–1149','artículo revisado','resumen y partes del PDF','Distorsiona texto antes de extraer rasgos para reducir dependencia temática. La mejora publicada bajo cambio de tema no garantiza mejora en nuestras 18 clases.')
ref('pos','Authorship Attribution with Convolutional Neural Networks and POS-Eliding','Hitschler, Julian and van den Berg, Esther and Rehbein, Ines',2017,'https://aclanthology.org/W17-4907/','Workshop on Stylistic Variation, 53–58','artículo revisado','resumen','Sustituye vocabulario menos frecuente por etiquetas gramaticales en publicaciones científicas. Motiva un canal deslexicalizado; requiere controlar errores del parser.')
ref('syntax','Syntax Encoding with Application in Authorship Attribution','Zhang, Richong and Hu, Zhiyuan and Guo, Hongyu and Mao, Yongyi',2018,'https://aclanthology.org/D18-1294/','EMNLP, 2742–2753','artículo revisado','resumen','Integra representaciones de caminos sintácticos con modelos a nivel de palabra. Es antecedente de un canal sintáctico, no de estilo puro automáticamente identificado.')
ref('wan','Authorship Attribution through Function Word Adjacency Networks','Segarra, Santiago and Eisen, Mark and Ribeiro, Alejandro',2014,'https://arxiv.org/abs/1406.4469','arXiv:1406.4469','preprint consultado','resumen y descripción matemática de los autores','Representa relaciones ordenadas entre palabras funcionales como cadenas de Markov. La versión arXiv consultada se distingue de la comunicación ICASSP de 2013 y de publicaciones posteriores.')
ref('unmask','Measuring Differentiability: Unmasking Pseudonymous Authors','Koppel, Moshe and Schler, Jonathan and Bonchek-Dokow, Elisheva',2007,'https://www.jmlr.org/beta/papers/v8/koppel07a.html','JMLR 8, 1261–1276','artículo revisado','resumen y partes del PDF','Estudia cómo se degrada una separación al retirar rasgos. Se diseñó para verificación con textos largos; aplicarlo directamente a párrafos cortos sería otra hipótesis.')
ref('compression','Text categorization using compression models','Frank, Eibe and Chui, Chang and Witten, Ian H.',2000,'https://researchcommons.waikato.ac.nz/items/c5d87988-f831-43fe-8d60-8d0e4b6c68ff','University of Waikato, working paper','informe de autores','resumen institucional','Antecedente de clasificación con modelos de compresión. Es categorización general y no evidencia directa de discriminación entre modelos de lenguaje.')
ref('ncd','The Similarity Metric','Li, Ming and Chen, Xin and Li, Xin and Ma, Bin and Vitanyi, Paul M. B.',2004,'https://homepages.cwi.nl/~paulv/papers/similarity.pdf','IEEE Transactions on Information Theory 50(12), 3250–3264','artículo revisado','resumen y definición de la medida','La distancia de información teórica se aproxima mediante compresores. El resultado práctico hereda sus sesgos y restricciones, especialmente con textos muy cortos.')
ref('valla','Valla: Standardizing and Benchmarking Authorship Attribution and Verification Through Empirical Evaluation and Comparative Analysis','Tyo, Jacob and Dhingra, Bhuwan and Lipton, Zachary C.',2023,'https://aclanthology.org/2023.ijcnlp-main.43/','IJCNLP-AACL, 649–660','artículo revisado','metadatos y encabezado del PDF','Referencia para estandarizar tareas, conjuntos y comparaciones de atribución/verificación. Importa el protocolo completo, no el nombre de la arquitectura.')
ref('kim','Convolutional Neural Networks for Sentence Classification','Kim, Yoon',2014,'https://arxiv.org/abs/1408.5882','EMNLP 2014','artículo revisado; versión arXiv','resumen','Antecedente de filtros sobre secuencias de embeddings y pooling. Su tarea no es atribución entre LLMs.')
ref('shortcnn','Convolutional Neural Networks for Authorship Attribution of Short Texts','Shrestha, Prasha and Sierra, Sebastian and Gonzalez, Fabio and Montes, Manuel and Rosso, Paolo and Solorio, Thamar',2017,'https://aclanthology.org/E17-2106/','EACL, 669–674','artículo revisado','resumen','CNN de n-gramas de caracteres para tweets, con interpretación de fragmentos. Apoya estudiar texto corto sin trasladar sus porcentajes al concurso.')
ref('cnninterpret','Understanding Convolutional Neural Networks for Text Classification','Jacovi, Alon and Shalom, Oren Sar and Goldberg, Yoav',2018,'https://arxiv.org/abs/1809.08037','BlackboxNLP 2018; arXiv v3 de 2020','artículo de taller','resumen','Los filtros pueden responder a varias clases de n-gramas. Una activación elevada no proporciona por sí sola una etiqueta semántica única.')
ref('attention','Attention Is All You Need','Vaswani, Ashish and others',2017,'https://arxiv.org/abs/1706.03762','NeurIPS 2017','artículo revisado','resumen y mecanismo conocido contrastado con nuestro código','Justifica la interacción por atención y posiciones, no una garantía de superioridad estilométrica.')
ref('bert','BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding','Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina',2019,'https://aclanthology.org/N19-1423/','NAACL-HLT 2019','artículo revisado','resumen','Antecedente del encoder contextual bidireccional. La distinción importante en el proyecto es ejecutar el encoder o consultar solo su tabla de tokens.')
ref('canine','Canine: Pre-training an Efficient Tokenization-Free Encoder for Language Representation','Clark, Jonathan H. and Garrette, Dan and Turc, Iulia and Wieting, John',2022,'https://aclanthology.org/2022.tacl-1.5/','TACL 10, 73–91','artículo revisado','resumen y metadatos','Antecedente de codificación a nivel de caracteres con reducción de longitud. No es un benchmark de atribución de los modelos del concurso.')
ref('luar','Learning Universal Authorship Representations','Rivera-Soto, Rafael A. and Miano, Olivia Elizabeth and Ordonez, Juanita and Chen, Barry Y. and Khan, Aleem and Bishop, Marcus and Andrews, Nicholas',2021,'https://aclanthology.org/2021.emnlp-main.70/','EMNLP, 913–919','artículo revisado','resumen y secciones de objetivo/arquitectura del PDF','Representa colecciones de textos y estudia transferencia entre dominios. La transferencia es desigual: no hay universalidad garantizada para un solo párrafo de un LLM.')
ref('cisr','Same Author or Just Same Topic? Towards Content-Independent Style Representations','Wegmann, Anna and Schraagen, Marijn and Nguyen, Dong',2022,'https://aclanthology.org/2022.repl4nlp-1.26/','RepL4NLP, 249–268','artículo de taller','resumen','Controla contenido mediante conversación/dominio al entrenar verificación. Distingue buen rendimiento de autoría y una representación de estilo general.')
ref('stel','Does It Capture STEL? A Modular, Similarity-based Linguistic Style Evaluation Framework','Wegmann, Anna and Nguyen, Dong',2021,'https://aclanthology.org/2021.emnlp-main.569/','EMNLP, 7109–7130','artículo revisado','resumen y descripción de la tarea','Evalúa similitud de estilo controlando contenido. Sus dimensiones son acotadas: no equivalen a medir todo el estilo ni la clasificación de 18 autores.')
ref('lisa','Learning Interpretable Style Embeddings via Prompting LLMs','Patel, Ajay and Rao, Delip and Kothary, Ansh and McKeown, Kathleen and Callison-Burch, Chris',2023,'https://aclanthology.org/2023.findings-emnlp.1020/','Findings of EMNLP, 15270–15290','artículo revisado','resumen','Construye StyleGenome y aprende atributos de estilo interpretables a partir de anotación sintética. Las categorías y errores del anotador forman parte de lo aprendido.')
ref('styledistance','StyleDistance: Stronger Content-Independent Style Embeddings with Synthetic Parallel Examples','Patel, Ajay and Zhu, Jiacheng and Qiu, Justin and Horvitz, Zachary and Apidianaki, Marianna and McKeown, Kathleen and Callison-Burch, Chris',2025,'https://aclanthology.org/2025.naacl-long.436/','NAACL, 8662–8685','artículo revisado','secciones de método, evaluación y limitaciones del PDF','Entrena RoBERTa con paráfrasis sintéticas y variaciones controladas de 40 atributos. Sus límites incluyen sesgo sintético y foco en frases; nuestra transferencia congelada no mejora el control.')
ref('steb','STEB: Style Text Embedding Benchmark','Rivera Soto, Rafael and Wegmann, Anna and Aggazzotti, Cristina',2026,'https://arxiv.org/abs/2606.31741','arXiv:2606.31741v1','preprint','resumen y repositorio de autores','Agrupa 96 datasets de siete lenguas y varias tareas; el resumen no identifica un embedding superior en todas. La diversidad de tareas impide una clasificación única de modelos.')
ref('bagnall','Author Identification using Multi-headed Recurrent Neural Networks','Bagnall, Douglas',2016,'https://arxiv.org/abs/1506.04891v2','CLEF 2016 / arXiv v2; original de 2015','trabajo de evaluación; versión arXiv','resumen','Comparte una RNN de caracteres y separa cabezas de predicción por autor. Es antecedente directo de una alternativa generativa pequeña, todavía no ensayada aquí.')
ref('alm','Attributing authorship via the perplexity of authorial language models','Huang, Weihang and Murakami, Akira and Grieve, Jack',2025,'https://doi.org/10.1371/journal.pone.0327081','PLOS ONE, e0327081','artículo revisado','resumen y descripción del método','Adapta un modelo de lenguaje por autor y compara predictibilidad. Esa likelihood aprendida no es la probabilidad del generador original cerrado.')
ref('colbert','ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT','Khattab, Omar and Zaharia, Matei',2020,'https://arxiv.org/abs/2004.12832','SIGIR 2020','artículo revisado; versión arXiv','resumen y definición del mecanismo de comparación','Compara vectores de tokens después de codificar textos por separado. La tarea original es recuperación; la adaptación de autoría requiere su propia evaluación.')
ref('scorer2026','Where Does Authorship Signal Emerge in Encoder-Based Language Models?','Kulumba, Francis and Vimont, Guillaume and Romary, Laurent and Cafiero, Florian',2026,'https://arxiv.org/html/2605.19908v2','arXiv:2605.19908v2; under review según la ficha','preprint','resumen y lectura selectiva de secciones 2–4','Distingue disponibilidad de rasgos y uso por el scorer en un corpus académico. Se examinan críticamente las generalizaciones sobre orden y gradientes; no es una mejora medida en nuestro concurso.')
ref('triplet','In Defense of the Triplet Loss for Person Re-Identification','Hermans, Alexander and Beyer, Lucas and Leibe, Bastian',2017,'https://arxiv.org/abs/1703.07737','arXiv:1703.07737','preprint metodológico','resumen y mecanismo batch-hard','Antecedente de minería métrica en visión. Nuestra restricción de positivos/negativos por prompt es una adaptación distinta.')
ref('supcon','Supervised Contrastive Learning','Khosla, Prannay and Teterwak, Piotr and Wang, Chen and Sarna, Aaron and Tian, Yonglong and Isola, Phillip and Maschinot, Aaron and Liu, Ce and Krishnan, Dilip',2020,'https://arxiv.org/abs/2004.11362','NeurIPS 2020','artículo revisado; versión arXiv','resumen y objetivo','Permite varios positivos por clase. Sus resultados visuales no demuestran que reemplazar CE por SupCon mejore la atribución textual.')
ref('dann','Domain-Adversarial Training of Neural Networks','Ganin, Yaroslav and Ustinova, Evgeniya and Ajakan, Hana and Germain, Pascal and Larochelle, Hugo and Laviolette, Francois and March, Mario and Lempitsky, Victor',2016,'https://www.jmlr.org/papers/v17/15-239.html','JMLR 17(59), 1–35','artículo revisado','resumen y mecanismo de inversión de gradiente','Justifica un objetivo adversarial de dominio. Penalizar prompt en nuestro clasificador es una propuesta, no el experimento original del artículo.')
ref('sae','Sparse Autoencoders Find Highly Interpretable Features in Language Models','Cunningham, Hoagy and Ewart, Aidan and Riggs, Logan and Huben, Robert and Sharkey, Lee',2023,'https://arxiv.org/abs/2309.08600v3','arXiv:2309.08600v3','preprint consultado','resumen','Aprende direcciones dispersas a partir de activaciones. No demuestra que un diccionario aprendido en nuestro corpus corresponda a rasgos puros de estilo.')
ref('gltr','GLTR: Statistical Detection and Visualization of Generated Text','Gehrmann, Sebastian and Strobelt, Hendrik and Rush, Alexander',2019,'https://aclanthology.org/P19-3019/','ACL System Demonstrations, 111–116','demostración revisada','resumen','Introduce visualización de predictibilidad y rangos de tokens para detectar generación. Detección humano/máquina y atribución del modelo son objetivos distintos.')
ref('detectgpt','DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature','Mitchell, Eric and Lee, Yoonho and Khazatsky, Alexander and Manning, Christopher D. and Finn, Chelsea',2023,'https://proceedings.mlr.press/v202/mitchell23a.html','ICML, PMLR 202, 24950–24962','artículo revisado','resumen','Usa log-probabilidades y perturbaciones. El acceso requerido a una función probabilística no está disponible para todos nuestros generadores cerrados.')
ref('fastdetect','Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature','Bao, Guangsheng and Zhao, Yanbin and Teng, Zhiyang and Yang, Linyi and Zhang, Yue',2024,'https://arxiv.org/abs/2310.05130v3','ICLR 2024 camera version según arXiv','artículo revisado; versión arXiv','resumen','Acelera el contraste probabilístico y contempla modelos de referencia. Sigue siendo detección y no identificación garantizada de la procedencia original.')
ref('binoculars','Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text','Hans, Abhimanyu and Schwarzschild, Avi and Cherepanova, Valeriia and Kazemi, Hamid and Saha, Aniruddha and Goldblum, Micah and Geiping, Jonas and Goldstein, Tom',2024,'https://arxiv.org/abs/2401.12070v3','arXiv:2401.12070v3','versión arXiv consultada','resumen','Contrasta dos modelos relacionados para detectar texto generado. Dos modelos de referencia no equivalen a disponer de logits de los 18 generadores objetivo.')
ref('raid','RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors','Dugan, Liam and Hwang, Alyssa and Trhlik, Filip and Zhu, Andrew and Ludan, Josh Magnus and Xu, Hainiu and Ippolito, Daphne and Callison-Burch, Chris',2024,'https://aclanthology.org/2024.acl-long.674/','ACL, 12463–12492','artículo revisado','resumen y descripción del benchmark','Estudia dominios, ataques y estrategias de decodificación. Su advertencia sobre cambio de condiciones es relevante, pero no evalúa directamente nuestras 18 clases.')
ref('semeval','SemEval-2024 Task 8: Multidomain, Multimodel and Multilingual Machine-Generated Text Detection','Wang, Yuxia and Mansurov, Jonibek and Ivanov, Petar and Su, Jinyan and Shelmanov, Artem and Tsvigun, Akim and Afzal, Osama Mohammed and Mahmoud, Tarek and Puccetti, Giovanni and Arnold, Thomas',2024,'https://aclanthology.org/2024.semeval-1.279/','SemEval, 2057–2079','informe de tarea compartida revisado','resumen','Subtask B distingue fuentes específicas; A es binaria y C segmenta autoría mixta. No intercambiar métricas ni resultados entre esas tareas.')
ref('fingerprints','Detecting Stylistic Fingerprints of Large Language Models','Bitton, Yehonatan and Bitton, Elad and Nisan, Shai',2025,'https://arxiv.org/abs/2503.01659','arXiv:2503.01659','preprint','resumen y comprobación del criterio de unanimidad','Clasifica cuatro familias con unanimidad de un ensemble. La alta precisión de predicciones aceptadas debe leerse junto a cobertura; no es BA forzada de 18 modelos.')
ref('trace','Who Wrote the Book? Detecting and Attributing LLM Ghostwriters','Shetty, Anudeex and Xu, Qiongkai and Ohrimenko, Olga and Lau, Jey Han',2026,'https://arxiv.org/html/2603.28054v3','arXiv v3; ficha indica aceptación en EMNLP 2026','preprint consultado; aceptación declarada por autores','método TRACE, contexto del corpus y apéndice E','Usa transiciones de rangos/entropía bajo un evaluador. El estudio es de libros; sus curvas de longitud no prueban utilidad con párrafos de cien palabras.')
ref('forge','Forging LLM Authorship Fingerprints with Targeted Rewriting','Yuan, Haohan and Chen, Simin and Niu, Xi and Guo, Hanqing and Xu, Depeng and Zhang, Haopeng',2026,'https://arxiv.org/abs/2609.38831','arXiv:2609.38831v1','preprint','resumen','Estudia reescritura dirigida que cambia la atribución en resumen. Una huella estadística detectable no es una firma criptográfica ni prueba definitiva de identidad.')
ref('calibration','On Calibration of Modern Neural Networks','Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.',2017,'https://proceedings.mlr.press/v70/guo17a.html','ICML, PMLR 70, 1321–1330','artículo revisado','resumen','Fundamenta separar probabilidades softmax y confianza calibrada. La calibración requiere datos de desarrollo propios, no reajuste sobre test.')
ref('modernbert','Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference','Warner, Benjamin and Chaffin, Antoine and Clavie, Benjamin and others',2024,'https://arxiv.org/abs/2412.13663','arXiv:2412.13663','preprint consultado','resumen','Referencia del encoder de varios estudios recientes. Una arquitectura contextual eficiente no constituye por sí misma una solución de estilometría.')

REF_BY_KEY={r['key']:r for r in REFS}
assert len(REF_BY_KEY)==len(REFS)
for i,r in enumerate(REFS,1):r['number']=i

def cite(*keys):
    return ' '.join(f'<a class="cite" href="#ref-{k}">[{REF_BY_KEY[k]["number"]}]</a>' for k in keys)

SECTIONS=[]
def section(key,title,body):
    body=re.sub(r'<eq>(.*?)</eq>',lambda m:eq(m.group(1).strip()),body,flags=re.S)
    body=re.sub(r'\[@([a-z0-9_,]+)\]',lambda m:cite(*m.group(1).split(',')),body)
    SECTIONS.append((key,title,body.strip()))
def eq(body,label=None):
    global EQ_COUNT
    EQ_COUNT+=1
    return '<div class="equation">\\['+body+(r'\tag{'+str(label or EQ_COUNT)+'}')+'\\]</div>'

def code_link(name):return f'<code>notebooks/{name}.ipynb</code>'

CSS='''
:root{--ink:#172331;--blue:#174f74;--muted:#4d5c68;--line:#c8d4df;--paper:#fff;--shade:#f1f5f8;}
*{box-sizing:border-box}body{font:16px/1.58 Georgia,"Times New Roman",serif;color:var(--ink);background:#e8edf1;margin:0}
main{max-width:1100px;margin:28px auto;padding:54px 62px;background:var(--paper);box-shadow:0 2px 14px #0001}
h1,h2,h3,h4,nav,.eyebrow,.badge{font-family:Arial,sans-serif}h1{font-size:38px;line-height:1.14;letter-spacing:-.7px;color:var(--blue);margin:12px 0 20px}
h2{font-size:25px;line-height:1.25;color:var(--blue);border-bottom:1px solid var(--line);padding-bottom:8px;margin:46px 0 20px;break-after:avoid}
h3{font-size:19px;color:#203b50;margin:28px 0 10px;break-after:avoid}h4{font-size:16px;margin:20px 0 6px}
p{margin:12px 0}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}code{font:13px/1.4 monospace;overflow-wrap:anywhere;background:#f2f4f5;padding:1px 3px}
table{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px;line-height:1.4;table-layout:auto}th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{background:var(--shade);font-family:Arial,sans-serif}thead{display:table-header-group}tr{break-inside:avoid}
.eyebrow{font-size:12px;letter-spacing:1.8px;text-transform:uppercase;color:var(--muted)}.subtitle{font-size:20px;color:var(--muted)}.meta{font-size:14px;color:var(--muted)}
.box{padding:16px 20px;background:var(--shade);border-left:4px solid var(--blue);margin:22px 0;break-inside:avoid}.box p:first-child{margin-top:0}.box p:last-child{margin-bottom:0}
p:has(+ .equation){break-after:avoid}.equation{overflow-x:auto;margin:22px 0;padding:4px 0;break-inside:avoid}.cite{font:12px Arial,sans-serif;white-space:nowrap;vertical-align:super}.small{font-size:13px;color:var(--muted)}
nav ol{columns:2;column-gap:36px;font-size:14px;padding-left:24px}nav li{break-inside:avoid;margin:5px 0}ul,ol{padding-left:24px}li{margin:6px 0}.badge{font-size:11px;background:#e6eef4;padding:3px 6px;color:#25475f;border-radius:3px}
.ref{padding:13px 0;border-bottom:1px solid #dce3e9;break-inside:avoid}.ref p{margin:4px 0}.ref-title{font-weight:bold}.url{font:12px/1.35 Arial,sans-serif;overflow-wrap:anywhere}.caption{font-size:13px;color:var(--muted);margin-top:-8px}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:22px}.reading-route{border-top:2px solid var(--blue);padding-top:14px}
@page{size:A4;margin:18mm 17mm 19mm} @media print{body{background:#fff;font-size:10.3pt;line-height:1.42}main{padding:0;margin:0;max-width:none;box-shadow:none}h1{font-size:29pt}h2{font-size:17pt;margin-top:26px}h3{font-size:12.5pt}table{font-size:8.3pt}th,td{padding:5px 6px}.equation{overflow:visible;font-size:9.2pt}.ref{font-size:9.2pt}.small,.meta{font-size:8.5pt}nav ol{font-size:9pt}.cover{break-after:page}.no-print{display:none}a{color:#174f74}.ref a{color:#174f74}}
'''

EQ_COUNT=0
section('synthesis','1. Síntesis para Name That LLM',rf'''
<div class="box"><p><strong>Conclusión de trabajo.</strong> La estilometría ofrece
varias formas de representar regularidades de escritura. Para nuestro problema,
las prioridades son controlar contenido y longitud, conservar estructura local
y comparar mecanismos de lectura de la representación. Una red más profunda o
un embedding llamado “de estilo” no garantizan por sí solos una mejora.</p></div>
<p>Esta revisión conecta teoría, métodos publicados y seis experimentos del proyecto.
La atribución buscada es elegir entre <strong>18 generadores</strong> a partir de una
respuesta corta a un prompt desconocido. El estilo observable puede depender tanto
del modelo como de la tarea y de las condiciones de generación. No es una constante
inmutable del nombre comercial del autor.</p>
<table><thead><tr><th>Idea principal</th><th>Consecuencia práctica</th></tr></thead><tbody>
<tr><td>Autoría, similitud de estilo y detección de IA son tareas diferentes.</td><td>Elegir la métrica y el control para atribución de modelos; no trasladar cifras de detección binaria.</td></tr>
<tr><td>El contenido puede simular señal de autor.</td><td>Separar por prompt, comparar dentro de temas y auditar derivados de grupos reservados.</td></tr>
<tr><td>Los rasgos explícitos son auditables, pero ruidosos en textos cortos.</td><td>Usar tasas, ventanas y suavizado; medir sensibilidad a longitud y tokenización.</td></tr>
<tr><td>Una representación y su scorer forman una receta conjunta.</td><td>Comparar pooling, cabeza lineal e interacción local con el mismo encoder.</td></tr>
<tr><td>Una coordenada o filtro no equivale a una regla pura de estilo.</td><td>Separar visualización, probing, ablación e interpretación causal.</td></tr>
</tbody></table>
<p>La literatura de transferencia y evaluación de embeddings respalda prestar
atención a estas distinciones, aunque no proporciona una arquitectura ganadora
universal para nuestras clases. {cite('cisr','luar','steb')}</p>
<p><strong>Prioridad recomendada:</strong> comenzar con canales deslexicalizados y
relaciones entre palabras funcionales; después estudiar interacción tardía de
tokens o fragmentos. Esta priorización es una inferencia para el proyecto, no
una mejora ya medida.</p>
''')

section('scope','2. Alcance, búsqueda y nivel de evidencia',rf'''
<p>Revisión amplia orientada a decisiones, con corte de consulta el
<strong>7 de noviembre de 2026</strong>. Incluye <strong>{len(REFS)} referencias</strong>
desde métodos clásicos hasta preprints de 2026. Se buscaron términos como
<em>stylometry</em>, <em>cross-topic authorship attribution</em>, <em>content-independent
style embeddings</em>, <em>function word adjacency</em>, <em>LLM attribution</em>,
<em>late interaction</em> y <em>short text authorship</em>.</p>
<p>Se priorizaron publicaciones originales, ACL Anthology, arXiv, PMLR, JMLR,
editoriales y repositorios de sus autores. Los resultados de buscadores y las
revisiones se usaron para localizar trabajos; la bibliografía remite a fuentes
primarias o al propio artículo de revisión, no a resúmenes de terceros.
No se trata de una revisión sistemática PRISMA ni de un metaanálisis.</p>
<table><thead><tr><th>Etiqueta</th><th>Qué significa en este documento</th></tr></thead><tbody>
<tr><td>Evidencia publicada</td><td>El trabajo informa un resultado en su propio conjunto y protocolo. Se indica si es artículo, taller o preprint.</td></tr>
<tr><td>Resultado del proyecto</td><td>Se lee de un artefacto local identificado por ruta y hash. No es una reproducción automática de un paper.</td></tr>
<tr><td>Derivación o ejemplo matemático</td><td>Explica una propiedad del método; no mide clasificación de autores.</td></tr>
<tr><td>Hipótesis propuesta</td><td>Requiere su propio control, desarrollo y evaluación. No lleva una puntuación inventada.</td></tr>
</tbody></table>
<p>La bibliografía anota la profundidad de consulta: resumen editorial,
resumen/metadatos o secciones concretas de texto completo. No se afirma haber
leído íntegramente los 45 trabajos. Las recomendaciones se apoyan en esa lectura
acotada y en nuestros ensayos; otras referencias sirven de contexto.</p>
<p>Las revisiones generales y las iniciativas de estandarización muestran por qué
la evaluación depende del dominio, tamaño de muestra y definición de tarea.
{cite('survey','valla')}</p>
''')

section('tasks','3. Qué es medir estilo y qué problema resolvemos',rf'''
<p>La estilometría cuantifica regularidades de elección lingüística: palabras,
construcciones, puntuación, ritmo y organización, entre otras. El análisis puede
ser descriptivo o alimentar una decisión de autoría. Que una variable discrimine
autores en un conjunto no demuestra que sea independiente de contenido, época,
género o proceso de edición.</p>
<table><thead><tr><th>Tarea</th><th>Pregunta</th><th>Salida y evaluación habituales</th></tr></thead><tbody>
<tr><td>Atribución cerrada</td><td>¿Cuál de los autores candidatos escribió el texto?</td><td>Una etiqueta; BA, accuracy, macro-F1 y confusiones.</td></tr>
<tr><td>Verificación</td><td>¿Dos muestras comparten autor?</td><td>Similitud o decisión binaria; AUC, tasas de error y umbral.</td></tr>
<tr><td>Atribución abierta</td><td>¿Es de un candidato conocido o de otra fuente?</td><td>Clase o rechazo; rendimiento y cobertura con desconocidos.</td></tr>
<tr><td>Similitud de estilo</td><td>¿Qué textos se parecen en una dimensión de escritura?</td><td>Ranking o preferencia, con contenido controlado.</td></tr>
<tr><td>Detección humano/IA</td><td>¿Se escribió o se generó?</td><td>Dos clases; no identifica necesariamente al generador.</td></tr>
<tr><td>Cambio de estilo</td><td>¿Dónde cambia la autoría o la forma de escribir?</td><td>Segmentos o fronteras; exige otra unidad de evaluación.</td></tr>
</tbody></table>
<p>Valla organiza atribución y verificación; SemEval-2024 Task 8 separa detección,
atribución de fuente y cambio humano/máquina. Esa separación evita comparar
puntuaciones que responden a problemas distintos. {cite('valla','semeval')}</p>
<p>En nuestro corpus, <code>model</code> es la clase, <code>text</code> la entrada y
<code>prompt_id</code> la unidad de agrupación. Hay 2.699 textos, 150 grupos y
18 clases; falta una respuesta de claude-fable-5 en p002. Las seis áreas oficiales
son filosofía, física, matemáticas, biología, informática y prosa creativa.
Ni las seis familias de proveedores ni los cinco subtemas históricos son áreas
oficiales adicionales. Este alcance procede de las instrucciones del proyecto
y el <a href="https://www.kaggle.com/competitions/name-that-llm/overview/abstract">overview oficial</a> y la <a href="https://www.kaggle.com/competitions/name-that-llm/data">descripción de datos</a>.</p>
<h3>Modelo conceptual de la observación</h3>
<p>Una respuesta puede representarse como una muestra de una distribución
condicionada por autor \(A\), prompt \(G\), razonamiento \(R\), longitud pedida \(L\),
decodificación \(D\), versión \(V\) y otras condiciones \(U\):</p>
{eq(r'X\sim P(X\mid A,G,R,L,D,V,U).')}
<p>Esta expresión organiza factores posibles; no afirma que podamos estimarlos
todos ni que el efecto sea aditivo. Clasificar \(A\) desde \(X\) puede explotar
correlaciones con los demás factores. Por ello, una “huella del modelo” se debe
entender como regularidad bajo condiciones, no como firma criptográfica.</p>
''')

section('features','4. Inventario razonado de rasgos estilométricos',rf'''
<table><thead><tr><th>Familia</th><th>Ejemplos</th><th>Señal posible y principal confusión</th></tr></thead><tbody>
<tr><td>Palabras funcionales</td><td>Artículos, preposiciones, pronombres, auxiliares.</td><td>Preferencias gramaticales; también dependen de género, persona narrativa y tarea.</td></tr>
<tr><td>Léxico y repetición</td><td>Palabras frecuentes, hapax, repeticiones, diversidad.</td><td>Preferencias de elección; muy sensibles a tema y longitud.</td></tr>
<tr><td>N-gramas de caracteres</td><td>Fronteras, sufijos, secuencias con signos y espacios.</td><td>Mezclan morfología, ortografía, vocabulario y formato; no son estilo puro.</td></tr>
<tr><td>Puntuación y ortografía</td><td>Guiones, comas, punto y coma, comillas, contracciones.</td><td>Hábitos observables; pueden venir del sistema, de un editor o de una normalización.</td></tr>
<tr><td>Ritmo</td><td>Longitud de frases y cláusulas, dispersión, alternancia.</td><td>Organización local; segmentadores fallan con abreviaturas, ecuaciones y código.</td></tr>
<tr><td>Gramática superficial</td><td>Distribuciones y n-gramas de POS, voz, formas verbales.</td><td>Construcción de frases; exige auditar tokenizador y tagger.</td></tr>
<tr><td>Sintaxis estructural</td><td>Dependencias, ramas y profundidad del árbol.</td><td>Preferencias estructurales; fuerte dependencia del parser y del dominio.</td></tr>
<tr><td>Relaciones funcionales</td><td>Transiciones y proximidad entre palabras funcionales.</td><td>Orden y combinaciones que las frecuencias marginales pierden; gran escasez por texto.</td></tr>
<tr><td>Discurso y retórica</td><td>Concesiones, conectores, matizadores, cierres y ejemplos.</td><td>Formas de desarrollar una respuesta; fáciles de imponer mediante prompt.</td></tr>
<tr><td>Predictibilidad</td><td>NLL, entropía, rango del token bajo un modelo de referencia.</td><td>Preferencias de continuación relativas a ese evaluador; no logits del autor original.</td></tr>
<tr><td>Representaciones aprendidas</td><td>Vectores de texto, tokens, atributos o prototipos.</td><td>Combinaciones distribuidas de señales; interpretación y transferencia deben medirse.</td></tr>
<tr><td>Formato de código/matemáticas</td><td>Comentarios, operadores, notación, estructura de fragmentos.</td><td>Importante en respuestas técnicas; puede reflejar lenguaje solicitado y contenido.</td></tr>
</tbody></table>
<p>Las familias se solapan. Sapkota y colaboradores muestran la utilidad de
desagregar tipos de n-gramas; los trabajos de distorsión y codificación sintáctica
motivan separar canales de contenido y construcción. {cite('ngrams','distortion','syntax')}</p>
<h3>Normalizar un recuento no elimina todo sesgo de longitud</h3>
<p>Si una señal aparece \(c_j\) veces en \(n\) oportunidades, la tasa es
\(r_j=c_j/n\). Bajo un modelo Bernoulli ideal e independiente, su varianza sería:</p>
{eq(r'\operatorname{Var}(r_j)=\frac{p_j(1-p_j)}{n}.')}
<p>Es un ejemplo explicativo, no un modelo realista completo del lenguaje: los
eventos lingüísticos se agrupan y no son independientes. Aun con tasas, un
texto corto tiene más incertidumbre y muchos ceros. Hay que elegir denominador
coherente: signos por carácter y signos por palabra describen cosas distintas.</p>
<p>Para pequeñas muestras puede ensayarse suavizado con un perfil de entrenamiento
\(q_j\), nunca con todo el conjunto reservado:</p>
{eq(r'\hat p_j=\frac{c_j+\lambda q_j}{n+\lambda}.')}
<p>El parámetro \(\lambda\) se elige en desarrollo. Suavizar y luego estandarizar
no es equivalente a estandarizar primero. Un ratio, un indicador de presencia y
un recuento absoluto deben presentarse como variables diferentes.</p>
''')

section('short','5. Textos cortos, diversidad léxica y estabilidad',rf'''
<p>Los estudios literarios muestran pérdidas de estabilidad al reducir muestras.
Eder encuentra necesidades de miles de palabras en sus corpus y métodos; eso
no establece una cota universal para toda atribución. Las CNN de tweets ilustran
un escenario corto diferente. La longitud útil depende de tarea, autores,
entrenamiento, dominio y distribución de las señales. {cite('eder','shortcnn')}</p>
<h3>Diversidad: TTR, MATTR y otras alternativas</h3>
<p>Si hay \(V\) tipos en \(N\) tokens, \(\mathrm{{TTR}}=V/N\). Aumentar \(N\) tiende
a cambiar esa medida aunque el proceso léxico no cambie. MATTR promedia TTR en
ventanas fijas; para \(N\geq w\):</p>
{eq(r'\operatorname{MATTR}_w=\frac1{N-w+1}\sum_{t=1}^{N-w+1}\frac{|\{x_t,\ldots,x_{t+w-1}\}|}{w}.')}
<p>Con \(N&lt;w\), nuestro extractor usa TTR del texto completo: vuelve a aparecer
dependencia con longitud y cambia la definición operativa. MTLD y HD-D aportan
otras formas de medir diversidad; su validación publicada no garantiza estabilidad
con cualquier número de tokens, tokenizer o mezcla de código y prosa.
{cite('mattr','mtld')}</p>
<h3>Cómo estudiar estabilidad sin fabricar más observaciones</h3>
<p>Conviene medir el rendimiento por bandas de longitud y comprobar si un rasgo
se conserva al tomar fragmentos de una misma respuesta. Esos fragmentos deben
seguir en el mismo grupo de evaluación: multiplicarlos no crea autores ni prompts
independientes. Las ventanas solapadas comparten casi todo su contenido.</p>
<p>En nuestro train todas las respuestas son de un párrafo en el EDA conservado.
Eso limita lo que puede aprenderse sobre organización entre párrafos, encabezados
o listas. Una variable casi constante aporta poco poder discriminativo aquí,
aunque sea importante en otro corpus.</p>
<p>La transformación a minúsculas, la unificación de comillas o la eliminación de
espacios pueden borrar señales útiles. La alternativa es auditar un canal crudo y
otro normalizado, manteniendo reglas fijas y aprendiendo sus pesos solo en ajuste
y desarrollo. No debe suponerse que “limpiar más” siempre ayuda.</p>
''')

section('classic','6. Métodos clásicos: perfiles, márgenes y compresión',rf'''
<h3>Delta y distancias entre perfiles</h3>
<p>Burrows compara frecuencias de palabras comunes estandarizadas. Una formulación
de trabajo usa media y desviación aprendidas en entrenamiento y distancia L1 media:</p>
{eq(r'z_j(x)=\frac{f_j(x)-\mu_j}{\sigma_j},\qquad \Delta(x,a)=\frac1d\sum_{j=1}^d|z_j(x)-z_j(a)|.')}
<p>Las variables constantes se descartan o se protegen numéricamente. Un perfil
por autor puede agregarse desde sus textos de entrenamiento. Las palabras comunes
no son necesariamente solo palabras funcionales. La simplicidad permite inspección;
la sensibilidad a género y muestras pequeñas impide tratarlo como identidad infalible.
{cite('delta')}</p>
<h3>TF-IDF y clasificación regularizada</h3>
<p>N-gramas de palabras y caracteres con SVM constituyen un control práctico.
En un vectorizador con frecuencia sublineal e IDF suavizado:</p>
{eq(r'v_j(x)=(1+\log c_j(x))\left(\log\frac{1+N_T}{1+\operatorname{df}_{j,T}}+1\right),\quad c_j(x)>0.')}
<p>Los términos ausentes reciben cero y se aplica la normalización configurada.
El vocabulario e IDF deben aprenderse en \(T\). Las variantes del proyecto no son
idénticas: cambian mayúsculas, normalización de la unión y presupuesto de selección.
Un cambio de esas decisiones puede explicar diferencias de puntuación.</p>
<p>El SVM decide por márgenes \(s_a=w_a^\top\phi(x)+b_a\). Los coeficientes dependen
de la escala y de rasgos correlacionados. Que un conector tenga gran coeficiente
no prueba que el modelo lo use por una razón lingüística estable ni que ese
conector sea exclusivo del autor. {cite('survey','ngrams')}</p>
<h3>Compresión y modelos de secuencia</h3>
<p>Un modelo que comprime bien un texto le asigna continuaciones predecibles.
Hay antecedentes de categorización mediante compresión. Una distancia normalizada
práctica es:</p>
{eq(r'\operatorname{NCD}(x,y)=\frac{C(xy)-\min(C(x),C(y))}{\max(C(x),C(y))}.')}
<p>\(C\) es longitud comprimida, no el parámetro de SVM. La medida práctica depende
del compresor, su ventana, cabeceras y del orden de concatenación. Para un párrafo
corto, esas constantes pesan mucho. La distancia de información ideal y una
aproximación con gzip no tienen exactamente las mismas garantías.
{cite('compression','ncd')}</p>
<h3>Unmasking</h3>
<p>La verificación por unmasking estudia la degradación de una separación al retirar
sucesivamente rasgos discriminativos. Es otra manera de preguntar si dos conjuntos
difieren profundamente, en vez de confiar en un solo marcador. Su formulación
original sobre textos largos no se traslada sin cambios a nuestras respuestas
cortas. {cite('unmask')}</p>
''')

section('delex','7. Reducir contenido sin destruir la construcción',r'''
<p>La independencia de contenido es un objetivo gradual. El tema cambia qué
palabras y estructuras resultan naturales; borrar sustantivos no separa por
completo estilo y semántica. La distorsión de texto y el POS-eliding son
antecedentes para poner a prueba canales con menos vocabulario temático.
[@distortion,pos]</p>
<h3>Diseño de canales comparables</h3>
<table><thead><tr><th>Canal</th><th>Transformación</th><th>Qué puede perderse</th></tr></thead><tbody>
<tr><td>Crudo</td><td>Texto original con signos y mayúsculas.</td><td>Conserva también tema, entidades y artefactos de formato.</td></tr>
<tr><td>Funcional</td><td>Preserva lista fija de palabras funcionales y puntuación; sustituye otro léxico.</td><td>Elecciones léxicas genuinas del autor.</td></tr>
<tr><td>POS híbrido</td><td>Conserva tokens frecuentes y sustituye seleccionados por categorías gramaticales.</td><td>Errores del parser; la frecuencia de corte puede cambiar qué se oculta.</td></tr>
<tr><td>Caracteres tipados</td><td>Separa n-gramas de signos, fronteras, interiores y otras familias.</td><td>Menor cobertura por subgrupo y mayor búsqueda de configuraciones.</td></tr>
<tr><td>Sintaxis</td><td>POS, dependencias o caminos del árbol con etiquetas reducidas.</td><td>Ambigüedad estructural y fallos con código, fórmulas o fragmentos.</td></tr>
</tbody></table>
<p>Por ejemplo, una transformación ilustrativa podría conservar <em>However, the
… of the …</em> y sustituir el léxico intermedio. Si se usa un número de asteriscos
igual a la longitud original, se conserva longitud de palabra; si se usa un
marcador único, se la elimina. Son intervenciones diferentes, que deben nombrarse
y compararse por separado.</p>
<p>Las reglas por frecuencia se estiman exclusivamente en entrenamiento. La lista
fija de palabras funcionales puede definirse antes del ensayo. El control es el
mismo clasificador sobre texto completo; conviene añadir una variante de solo
canal reducido y otra de fusión. El peso cero debe estar disponible para evitar
forzar una señal que no ayude.</p>
<p>La sintaxis puede aportar información que no recogen los recuentos, pero una
dependencia del parser no es una explicación de autoría validada. Nuestra versión
estilométrica actual usa reglas superficiales y 129 variables; no contiene todavía
una implementación de POS o dependencias. [@syntax]</p>
''')

section('relations','8. Relaciones entre palabras funcionales y perfiles generativos',r'''
<h3>Más allá de contar palabras aisladas</h3>
<p>Dos autores pueden usar cantidades similares de artículos y preposiciones,
pero combinarlos en órdenes distintos. Las Word Adjacency Networks modelan
proximidades dirigidas entre palabras funcionales y permiten interpretarlas como
transiciones. Esa relación es una señal distinta de sus frecuencias marginales.
[@wan]</p>
<p>Una adaptación sencilla para estudiar aquí podría contar, dentro de ventanas
que no crucen frases, transiciones \(u\to v\) con peso por distancia:</p>
<eq>A_{uv}=\sum_{t}\sum_{\delta=1}^{w}\alpha^{\delta-1}\mathbf1[x_t=u,\ x_{t+\delta}=v].</eq>
<p>Es una formulación de implementación propuesta, inspirada en WAN, no una
reproducción ya ejecutada. Tras suavizar cada fila se obtiene una matriz \(P_a\)
por autor de entrenamiento. Una regla simple de puntuación usa la entropía cruzada
de las transiciones observadas en el texto:</p>
<eq>\operatorname{CE}_{a}(x)=-\frac{\sum_{u,v}n_{uv}(x)\log P_a(v\mid u)}{\max(1,\sum_{u,v}n_{uv}(x))}.</eq>
<p>El WAN publicado compara cadenas mediante entropía relativa, con su tratamiento
de frecuencias estacionarias y soporte. La regla anterior es una adaptación más
simple, no esa medida exacta. Con 80 palabras funcionales hay 6.400 pares posibles:
un párrafo aporta muy pocas transiciones. Por eso hacen falta suavizado, ventanas
cortas y comparación contra solo unigramas.</p>
<h3>Modelo de caracteres compartido, cabeza por autor</h3>
<p>Otra manera de guardar preferencias es aprender a predecir el siguiente carácter.
El antecedente de Bagnall comparte el cuerpo recurrente y separa salidas por autor.
Los Authorial Language Models recientes adaptan modelos por candidato y comparan
perplejidad. Son modelos aprendidos de sus muestras, no acceso al generador original.
[@bagnall,alm]</p>
<eq>\ell_a(x)=-\frac1T\sum_{t=1}^{T}\log p_{\theta,\phi_a}(x_t\mid x_{&lt;t}),\qquad \hat a=\arg\min_a\ell_a(x).</eq>
<p>Una GRU pequeña con 18 cabezas de caracteres sería programable y permitiría
compartir regularidades de lengua. Hay que fijar alfabeto, definición de longitud
y tratamiento de tokens desconocidos. Comparar perplejidades de tokenizadores
distintos no tiene una interpretación directa; con cabezas compartiendo tokenizer
se reduce ese problema.</p>
<p>El control pertinente sería una cabeza discriminativa sobre el mismo cuerpo y
presupuesto comparable, además de un baseline de n-gramas. Un promedio de pérdidas
por carácter puede seguir respondiendo a tema, idioma y formato. Ninguna de estas
dos propuestas se ha entrenado en nuestros seis notebooks.</p>
''')

section('architectures','9. Arquitecturas que pueden conservar patrones de escritura',r'''
<h3>Representación estática y contextual</h3>
<p>Una tabla de embeddings asigna un vector a cada ID de token; ejecutar un encoder
contextual cambia ese vector según el resto de la secuencia. Nuestros primeros
experimentos CNN usan una tabla Qwen congelada de 5.120 dimensiones, no la ejecución
de Qwen completo. StyleDistance y RoBERTa congelados sí ejecutan un encoder
contextual y producen 768 dimensiones por posición. La distinción cambia qué
patrones pueden existir antes de entrenar el clasificador. [@bert,modernbert]</p>
<h3>CNN: filtros que recorren posiciones</h3>
<p>Para vectores de token \(u_t\), un filtro de ancho \(k\) puede responder a una
construcción local mediante:</p>
<eq>a_{t,f}^{(k)}=\operatorname{ReLU}\left(b_{k,f}+\sum_{j=0}^{k-1}\langle w_{k,f,j},u_{t+j}\rangle\right).</eq>
<p>La CNN desplaza el filtro por la secuencia y combina canales. Máximo y media
resumen presencia intensa y frecuencia de activación. Hay antecedentes sobre
vectores de palabras y sobre caracteres de textos cortos. Un filtro puede responder
a varias familias de n-gramas: su identidad no se deduce de un solo ejemplo de
máxima activación. [@kim,shortcnn,cnninterpret]</p>
<p>Las ventanas con padding deben excluirse del pooling. Un max sobre posiciones
artificiales puede convertirse en una señal involuntaria de longitud. Los
asserts de invariancia de nuestros notebooks verifican esa propiedad del código;
no constituyen evidencia de mejora predictiva.</p>
<h3>Activaciones CNN como secuencia de un Transformer</h3>
<p>En el híbrido ya implementado, la atención recibe activaciones por posición,
no los pesos de los filtros. Cada token de esa nueva secuencia resume patrones
locales de varios anchos. Atención y posiciones pueden relacionarlos a distancia:</p>
<eq>\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V.</eq>
<p>\(M\) impide atender a claves de padding. La capacidad adicional puede ayudar o
sobreajustar. Un control con identidad y partes comunes inicializadas igual aísla
una ablación de receta; falta todavía un control con igual número de parámetros.
La atención publicada originalmente es un mecanismo general, no un resultado de
estilometría entre nuestros generadores. [@attention]</p>
<h3>Por qué tratar los embeddings como una imagen exige una justificación</h3>
<p>Las coordenadas adyacentes de un embedding no son píxeles vecinos. Para una
transformación invertible \(R\), una cabeza lineal puede reparametrizarse sin
alterar sus logits:</p>
<eq>h'=Rh,\qquad W'=WR^{-1},\qquad W'h'=Wh.</eq>
<p>Esta identidad matemática ilustra que la función predictiva no fija un
significado lingüístico único por coordenada. Una convolución 2D sobre una cuadrícula
arbitraria introduce un supuesto de vecindad entre canales que debe comprobarse.
No demuestra que tal red nunca funcione; justifica comparar contra convolución 1D
por tokens y contra una proyección que no suponga esa geometría.</p>
<p>CANINE muestra otra vía para representar caracteres sin un vocabulario de
subpalabras convencional. Su diseño es antecedente arquitectónico, no evidencia
de una superioridad ya medida en este concurso. [@canine]</p>
''')

section('embeddings','10. Embeddings de estilo, pérdidas y evaluación específica',r'''
<table><thead><tr><th>Trabajo</th><th>Qué aporta</th><th>Qué no garantiza</th></tr></thead><tbody>
<tr><td>LUAR</td><td>Representaciones de autoría a partir de colecciones; transferencia entre dominios.</td><td>Transferencia uniforme al estilo de una única respuesta de un LLM.</td></tr>
<tr><td>CISR / Wegmann y colaboradores</td><td>Entrenamiento de verificación con control de conversación o dominio.</td><td>Eliminar toda señal temática o capturar todo estilo.</td></tr>
<tr><td>LISA</td><td>Atributos de estilo interpretables aprendidos de anotación sintética.</td><td>Que la interpretación del anotador sea correcta o relevante para nuestras clases.</td></tr>
<tr><td>StyleDistance</td><td>Contraste sobre paráfrasis y variaciones controladas de atributos.</td><td>Mejorar automáticamente un clasificador congelado de 18 modelos.</td></tr>
<tr><td>STEL</td><td>Pruebas de similitud de estilo con contenido controlado.</td><td>Ser un modelo o una evaluación completa de autoría.</td></tr>
<tr><td>STEB</td><td>Benchmark de múltiples tareas de estilo y lenguas.</td><td>Un ranking de modelos que valga para todos los objetivos.</td></tr>
</tbody></table>
<p>LUAR observa transferencia desigual. CISR distingue verificación de autor y estilo
independiente del tema. LISA ofrece una representación cuyo objetivo incluye
atributos interpretables. Son aproximaciones con objetivos distintos; una
comparación debe mantener tanto el encoder como su forma de uso identificados.
[@luar,cisr,lisa]</p>
<p>StyleDistance entrena RoBERTa con tripletas sintéticas de 40 atributos. Su artículo
evalúa control de contenido y reconoce sesgos de generación y foco a nivel de frase.
STEL y STEB proporcionan maneras complementarias de evaluar representaciones;
nuestros tres probes manuales no sustituyen esos benchmarks. [@styledistance,stel,steb]</p>
<h3>Contraste supervisado con más de un positivo</h3>
<p>En vez de un solo positivo por ancla, SupCon puede promediar varios. Para vectores
normalizados \(z_i\), temperatura \(\tau\) y positivos \(\mathcal P_i\):</p>
<eq>\mathcal L_{\rm SupCon}=-\sum_i\frac1{|\mathcal P_i|}\sum_{p\in\mathcal P_i}\log\frac{\exp(z_i^\top z_p/\tau)}{\sum_{j\ne i}\exp(z_i^\top z_j/\tau)}.</eq>
<p>Se inspira en un objetivo publicado en visión; la adaptación textual debe tratar
correctamente varios textos del mismo autor y la selección por prompt. Un positivo excluido por la regla de prompt no debe convertirse automáticamente en un falso negativo. Los positivos
de otro prompt y negativos del mismo prompt intentan reducir atajos de contenido.
Los negativos más difíciles pueden ser ruido o autores con estilos realmente
parecidos; minarlos con más agresividad no garantiza mejor clasificación.
[@supcon,triplet]</p>
<h3>Memoria de prototipos</h3>
<p>Un banco de centros por autor conserva varias regiones de la representación.
Nuestra regla de máximo de similitud necesita igual número de centros por clase;
de lo contrario, una clase con más oportunidades puede ganar por cobertura.
KMeans dentro del autor puede separar temas en vez de estilos. El espacio, el
centrado, la cantidad de centros y la regla de decisión son hipótesis independientes.</p>
''')

section('scoring','11. La lectura de la representación: pooling e interacción tardía',r'''
<p>Un preprint de 2026 estudia modelos de autoría con el mismo encoder, datos y
objetivo, pero distintos scorers, en un corpus académico. Sus análisis distinguen
rasgos linealmente recuperables y señales que afectan la decisión. Motiva examinar
el scorer; no predice una ganancia de tamaño fijo en nuestro concurso.
[@scorer2026]</p>
<h3>Un vector frente a un conjunto de vectores</h3>
<p>La media reduce \(L\times d\) números a \(d\). La interacción tardía conserva
vectores locales hasta compararlos. ColBERT es un antecedente en recuperación.
Una versión normalizada de MaxSim que podríamos ensayar es:</p>
<eq>s(q,d)=\frac1{|q|}\sum_{i=1}^{|q|}\max_{j\in[|d|]}\cos(h_i^q,h_j^d).</eq>
<p>El promedio en lugar de suma es una decisión propuesta para controlar longitud.
No hace desaparecer la ventaja de un candidato largo que ofrece más oportunidades
para un máximo. Puede simetrizarse \(s_{\rm sym}(q,d)=[s(q,d)+s(d,q)]/2\) o limitar
de igual manera las memorias de candidatos. El score puede seguir prefiriendo
coincidencias de contenido. [@colbert]</p>
<h3>Ejemplo numérico comprobado</h3>
<p>Sean \(Q=\{(1,0),(0,1)\}\), \(D_1=Q\) y
\(D_2=\{(1,1)/\sqrt2,(1,1)/\sqrt2\}\). El coseno entre promedios es uno en ambos
casos, mientras que el MaxSim normalizado anterior da:</p>
<eq>s(Q,D_1)=1,\qquad s(Q,D_2)=1/\sqrt2\simeq0.7071.</eq>
<p>El ejemplo se verificó numéricamente y se guarda en
<code>geometry_checks.json</code>. Demuestra que las reglas leen información
distinta, no que una de esas geometrías sea una característica real de autoría.</p>
<h3>Dos matices para no sobrerinterpretar el mecanismo</h3>
<p><strong>Orden.</strong> Promediar un conjunto fijo de vectores es invariante a
permutar sus filas. Un encoder contextual puede cambiar todos esos vectores al
reordenar el texto. Por tanto, mean pooling contextual no implica que el modelo
sea incapaz de representar orden. MaxSim tampoco incorpora por sí solo una
restricción de orden: esa información puede llegar desde el encoder o los fragmentos.</p>
<p><strong>Gradientes.</strong> La asimetría de MaxSim importa. Ignorando empates,
si \(j^*(i)\) es la mejor referencia de cada token consulta, entonces:</p>
<eq>\frac{\partial s}{\partial h_i^q}=\frac1{|q|}\frac{\partial\cos(h_i^q,h_{j^*(i)}^d)}{\partial h_i^q},\qquad
\frac{\partial s}{\partial h_j^d}=\frac1{|q|}\sum_{i:j^*(i)=j}\frac{\partial\cos(h_i^q,h_j^d)}{\partial h_j^d}.</eq>
<p>Una fila de referencia no seleccionada puede recibir gradiente cero; cada token
consulta sí tiene un mejor emparejamiento, aunque su derivada concreta pueda
anularse. No sería correcto generalizar que “la mayoría de tokens no recibe
gradiente” a ambos lados de cualquier implementación. Esta es una comprobación
matemática propia, acompañada por un caso de autograd.</p>
<p>En el estudio de 2026 se enmascara también puntuación en una de las recetas.
Copiar esa decisión sin prueba sería arriesgado para nuestro objetivo: nuestros
rasgos explícitos consideran informativa la puntuación. La selección de máscaras
debe ser una ablación, no una propiedad asumida del estilo.</p>
''')

section('interpretation','12. Interpretabilidad: rasgos explícitos, probing y diccionarios dispersos',r'''
<p>Conviene distinguir tres preguntas: si una señal puede recuperarse de la
representación; si el clasificador depende de ella; y si esa dependencia refleja
una propiedad lingüística estable del autor. Probing, ablación y evaluación de
transferencia responden a preguntas diferentes.</p>
<table><thead><tr><th>Procedimiento</th><th>Qué permite observar</th><th>Límite</th></tr></thead><tbody>
<tr><td>Coeficiente lineal</td><td>Contribución bajo una escala y representación fijadas.</td><td>Correlaciones y redundancia impiden leerlo como causa aislada.</td></tr>
<tr><td>Ejemplos de alta activación</td><td>Fragmentos a los que responde un filtro.</td><td>Selección retrospectiva; varios patrones pueden activar el mismo filtro.</td></tr>
<tr><td>Probe de rasgo</td><td>Información accesible para otro predictor.</td><td>No prueba uso por el clasificador original.</td></tr>
<tr><td>Ablación de activaciones</td><td>Dependencia de la decisión respecto a una intervención interna.</td><td>La intervención puede sacar al modelo de su distribución normal.</td></tr>
<tr><td>Pruebas cruzando contenido</td><td>Estabilidad bajo una intervención externa definida.</td><td>La transformación puede cambiar también estilo o naturalidad.</td></tr>
</tbody></table>
<p>LISA es una vía para supervisar atributos con nombres. Otra, más exploratoria,
es aprender un diccionario disperso sobre activaciones. Un objetivo ilustrativo
de autoencoder disperso es:</p>
<eq>\mathcal L_{\rm SAE}=\|h-Dz\|_2^2+\lambda\|z\|_1,\qquad z=\operatorname{ReLU}(Eh+b).</eq>
<p>Se requieren restricciones o normalización del diccionario para evitar que
escalar \(D\) y \(z\) reduzca artificialmente la penalización. El artículo de
autoencoders dispersos estudia interpretabilidad de activaciones; no identifica
por sí solo estilos de nuestros autores. [@lisa,sae]</p>
<p>Un diccionario puede capturar idioma, tema, longitud, palabras y formato, además
de construcción. Para llamar estilístico a un factor habría que evaluar ejemplos
fuera de entrenamiento, controles de contenido y estabilidad. En este proyecto
lo situaría como herramienta de análisis posterior, por detrás de los controles
léxicos y de la comparación de scorers.</p>
''')

section('llms','13. Evidencia específica de LLMs y límites de las huellas',r'''
<h3>Estilo del generador bajo condiciones</h3>
<p>La tarea, el mensaje de sistema, longitud, razonamiento y decodificación pueden
modificar la superficie del texto. RAID documenta sensibilidad de detectores a
cambios de dominio, muestreo y ataques. Es evidencia de detección que motiva
robustez, no una evaluación de atribución de nuestras 18 clases. [@raid]</p>
<p>Un preprint de 2025 clasifica cuatro familias mediante la unanimidad de tres
clasificadores y reporta alta precisión sobre predicciones aceptadas. Para leer
ese resultado hay que conocer la fracción aceptada: abstenerse en casos difíciles
no es lo mismo que producir una etiqueta para todos los ejemplos. Además,
reconocer una familia es distinto de distinguir versiones cercanas de esa familia.
[@fingerprints]</p>
<h3>Rangos, entropías y transiciones bajo un evaluador</h3>
<p>GLTR, DetectGPT, Fast-DetectGPT y Binoculars explotan distintas señales
probabilísticas. Sus accesos y objetivos varían. Log-probabilidad bajo un modelo
de referencia no equivale a la probabilidad que tuvo el token para el generador
original. Un buen detector humano/IA no proporciona automáticamente un score
comparativo entre los 18 modelos. [@gltr,detectgpt,fastdetect,binoculars]</p>
<p>TRACE representa transiciones de rangos o entropías calculados por otro modelo.
GhostWriteBench estudia libros de decenas de miles de palabras. El apéndice de
longitud informa convergencia alrededor de 10.000 tokens para una variante y
50.000 para otra; no valida el método con párrafos de cien palabras. Una versión
de pocos bins y fuerte suavizado sería una nueva hipótesis para textos cortos.
[@trace]</p>
<h3>Detectabilidad y autenticidad</h3>
<p>El preprint ForgePrint estudia reescritura dirigida que desplaza atribuciones
hacia una fuente objetivo. Por tanto, un texto compatible con un perfil no es
prueba definitiva de que se generó con ese modelo. Esta limitación es relevante
para auditar datos sintéticos o sustitutos: el autor real y las condiciones de
generación siguen siendo la procedencia, aunque un clasificador prefiera otra clase.
[@forge]</p>
<h3>Lo que faltaría comprobar en el concurso</h3>
<p>Se necesitan controles con prompts nuevos, longitudes comparables y modelos de
la identidad correcta. Las etiquetas de procedencia del proyecto distinguen
generador, clase objetivo y estado de identidad. El razonamiento solicitado debe
separarse del observado. Un texto de un sustituto o una paráfrasis producida por
otro generador no se convierte en una respuesta auténtica del modelo objetivo.</p>
<p>Esta revisión no propone reenviar peticiones de resultado incierto ni modifica
el supervisor de augmentation. El documento no incorpora sus nuevas filas a
ningún ensayo evaluado.</p>
''')

section('evaluation','14. Protocolo para que una mejora sea interpretable',r'''
<h3>Separación por prompt y selección interior</h3>
<p>Las respuestas al mismo prompt comparten contenido. Una división aleatoria de
filas puede dejar esa señal a ambos lados. El grupo reservado también debe excluir
todos sus derivados si se usa augmentation. Guardar solo IDs nuevos de generación
no elimina esa dependencia.</p>
<p>Vocabularios, escalas, SVD, centros y umbrales se ajustan dentro de entrenamiento.
Calcular embeddings de un encoder congelado sobre los textos completos no ajusta
esas estadísticas. La selección de hiperparámetros requiere su propio desarrollo;
elegir una época por la mejor BA convierte esa reserva en selección.</p>
<h3>Métrica y efecto</h3>
<eq>R_a=\frac{\operatorname{TP}_a}{n_a},\qquad \operatorname{BA}=\frac1{18}\sum_{a=1}^{18}R_a,\qquad
\Delta=\operatorname{BA}_{\rm variante}-\operatorname{BA}_{\rm control}.</eq>
<p>La diferencia se presenta en puntos porcentuales. Contar cuántos autores
mejoran no basta: \(\Delta\) depende de las magnitudes de sus cambios. En una
reserva con 30 textos por autor, un error cambia su recall en 3,33 puntos.
Promediar tres semillas sobre esas filas no crea 90 textos independientes.</p>
<p>Se debe informar si la medida es BA OOF concatenada, media de BA por fold,
media de BA entre semillas o BA del ensemble de probabilidades. En general,
no son la misma función:</p>
<eq>\operatorname{BA}\!\left(y,\arg\max_c\frac1S\sum_s p_{s,c}\right)\ne
\frac1S\sum_s\operatorname{BA}\!\left(y,\arg\max_c p_{s,c}\right).</eq>
<h3>Incertidumbre y varias ideas exploradas</h3>
<p>El bootstrap pareado debe remuestrear prompts enteros con las mismas
predicciones del control y variante. Sus percentiles forman un intervalo
condicional a esos modelos. No incluyen automáticamente repetición de
entrenamiento, selección histórica ni cambio del test.</p>
<eq>I_{.95}=[Q_{.025}(\Delta^*),Q_{.975}(\Delta^*)].</eq>
<p>Una única semilla y un componente no demuestran mejora del ensemble. Probar
muchas ideas sobre la misma reserva incrementa la selección retrospectiva.
La validación cruzada actual tampoco borra que el corpus ya influyó en decisiones
anteriores. Conviene fijar la receta antes de confirmar en nuevos prompts.</p>
<h3>Diagnósticos adicionales</h3>
<p>Además de BA y recall: confusiones dentro de familia, comportamiento por longitud,
truncación, estabilidad de features, coste y calibración. Las probabilidades
softmax no son confianza calibrada; temperature scaling u otros ajustes usan
desarrollo separado. Para sistemas con rechazo se informa rendimiento y cobertura,
no solo precisión entre los aceptados. [@calibration]</p>
''')

def read_json(path):return json.loads((ROOT/path).read_text())
PROJECT=read_json('reports/stylometry_research_20261107/project_evidence.json')['comparisons']
def pc(x):return f'{100*x:.2f}'.replace('.',',')+' %'
def pp(x):return f'{100*x:+.2f}'.replace('.',',')
result_body=r'''
<p>Los valores siguientes se leen de las ejecuciones guardadas; esta investigación
no reentrena modelos. Los dos grupos de protocolo se mantienen separados.
Todos los ensayos usan originales y no incorporan la colección de augmentation
que sigue generándose.</p>
'''
for protocol,title in [('holdout540','15.1. Reserva histórica de 540 textos'),('nested2699','15.2. Cinco folds exteriores y selección interior')]:
    result_body+='<h3>'+title+'</h3><table><thead><tr><th>Experimento</th><th>Control</th><th>Variante</th><th>Δ e intervalo 95%, puntos</th></tr></thead><tbody>'
    for r in PROJECT:
        if r['protocol']!=protocol:continue
        lo,hi=r['interval']
        result_body+=f'<tr><td>{html.escape(r["label"])}</td><td>{html.escape(r["control"])}<br>{pc(r["control_ba"])}</td><td>{html.escape(r["variant"])}<br>{pc(r["variant_ba"])}</td><td>{pp(r["delta"])}<br>[{pp(lo)}; {pp(hi)}]</td></tr>'
    result_body+='</tbody></table>'
    if protocol=='holdout540':
        result_body+='<p>Las CNN iniciales usan una semilla; tripletas y CNN–Transformer usan tres y su medida principal promedia BA por semilla. La estilometría tiene selección del peso en desarrollo. La reserva ya se había observado en el historial del proyecto.</p>'
    else:
        result_body+='<p>Se calcula BA sobre una predicción exterior por cada original. No es la misma comparación que la reserva de 540 textos. Estos datos tampoco son un test externo que nunca haya intervenido en la investigación.</p>'
svg=(OUT/'effects.svg').read_text();svg=svg[svg.index('<svg'):]
result_body+='<figure class="effect-figure">'+svg+'<figcaption class="caption">Figura 1. Cada fila es un efecto pareado dentro de un experimento, con intervalo condicional por prompt. Las filas usan controles y recetas distintos; la figura no ordena arquitecturas por calidad absoluta.</figcaption></figure>'
result_body+=r'''
<h3>Qué nos permiten concluir</h3>
<p>La CNN inicial pierde frente al promedio en esa configuración. El híbrido
CNN–Transformer mejora su propio control alineado; ese control tiene otros
filtros, posiciones y pooling que la CNN inicial. Compararlos como un único
baseline común sería incorrecto.</p>
<p>La fusión de rasgos explícitos obtiene una ganancia observada, pero su intervalo
alcanza cero. La pequeña diferencia de tripletas también incluye ambos signos.
StyleDistance congelado pierde frente a RoBERTa lineal; los prototipos no superan
sus cabezas lineales. La proyección de prompt queda prácticamente empatada.</p>
<p>Estos resultados aconsejan evaluar transferencia y mecanismo de lectura
por separado. No demuestran que las representaciones estilísticas, la reducción
de contenido o los objetivos métricos fracasen en general.</p>
<h3>Autores individuales</h3>
<table><thead><tr><th>Experimento</th><th>Autores con mayor recall</th><th>Autores con menor recall</th></tr></thead><tbody>
'''
for r in PROJECT:
    result_body+=f'<tr><td>{html.escape(r["label"])}</td><td>{r["improved_classes"]}</td><td>{r["worsened_classes"]}</td></tr>'
result_body+='</tbody></table><p>En tripletas mejoran cinco autores y empeoran once, aunque la diferencia media es positiva. El incremento grande de unas clases puede compensar pérdidas pequeñas de otras. Las tablas completas de recall se vinculan en el inventario de evidencia.</p>'
section('project','15. Qué sabemos por nuestros seis experimentos',result_body)

section('experiments','16. Experimentos propuestos y prioridades',r'''
<p>Las propuestas siguientes están <strong>sin evaluar</strong>, salvo los componentes
identificados en la sección anterior. La prioridad combina cercanía a la hipótesis,
coste y posibilidad de interpretar un resultado negativo. No es una predicción
de su puntuación. La documentación se limita a nuestros seis notebooks y no crea
otros cuadernos de entrenamiento.</p>
<table><thead><tr><th>Prioridad</th><th>Hipótesis y contraste</th><th>Control y diagnóstico</th></tr></thead><tbody>
<tr><td>1 · CPU</td><td>Canal funcional/POS y n-gramas tipados aportan señal adicional al TF-IDF actual.</td><td>Mismo SVM y búsqueda interior; comparar crudo, reducido y fusión, incluido peso cero. Auditar longitud y tasa de palabras ocultadas.</td></tr>
<tr><td>2 · CPU</td><td>El orden entre palabras funcionales distingue autores que tienen frecuencias parecidas.</td><td>Unigramas frente a transiciones con igual vocabulario y suavizado. Registrar proporción de transiciones observadas por texto.</td></tr>
<tr><td>3 · GPU / caché</td><td>Una representación local llega mejor al clasificador si se retrasa su agregación.</td><td>Mismo encoder congelado; media, fragmentos e interacción tardía. Igualar número de candidatos, longitud y máscaras.</td></tr>
<tr><td>4 · GPU pequeña</td><td>Predecir caracteres con un cuerpo compartido y cabezas por autor añade una señal generativa útil.</td><td>Cabeza discriminativa sobre el mismo cuerpo, presupuesto comparable y baseline de n-gramas. Comparar NLL y fusión, no solo pérdida de ajuste.</td></tr>
<tr><td>5 · Representación</td><td>Atributos explícitos aprendidos, o un encoder de autoría distinto, complementan los rasgos actuales.</td><td>Misma cabeza y folds; congelado primero. Auditar licencia, tokenizer, pooling y dominio; no elegir por nombre de modelo.</td></tr>
<tr><td>6 · Objetivo</td><td>Varios positivos controlados por prompt son más estables que el único positivo más difícil.</td><td>CE y tripletas ya definidos frente a SupCon o minería moderada; igual encoder, semillas y lotes. Registrar anclas válidas y distancias.</td></tr>
<tr><td>7 · Objetivo adversarial</td><td>Penalizar información de prompt conserva autoría y ayuda ante nuevos prompts.</td><td>Mismo encoder con peso adversarial cero. Seleccionar peso solo en interior; no interpretar adversario débil como eliminación completa de contenido.</td></tr>
<tr><td>8 · Análisis</td><td>Un diccionario disperso produce factores más inspeccionables que filtros o coordenadas aisladas.</td><td>Comparar reconstrucción, estabilidad y ablación con direcciones de control. Medir si son tema, longitud o formato antes de llamarlos estilo.</td></tr>
</tbody></table>
<p>Las prioridades 1–3 se apoyan en antecedentes de distorsión, relaciones y
comparación local, además de nuestros resultados. Las adaptaciones concretas
son nuestras y requieren evaluación. [@distortion,pos,wan,colbert]</p>
<h3>Formulación del adversario, si se ensaya</h3>
<p>Un encoder \(\theta\), cabeza de autor \(\phi\) y adversario de prompt \(\psi\)
pueden entrenarse con un problema de oposición:</p>
<eq>\min_{\theta,\phi}\max_\psi\left[\mathcal L_{\rm autor}(\theta,\phi)-\lambda\mathcal L_{\rm prompt}(\theta,\psi)\right].</eq>
<p>El adversario intenta minimizar su CE y el encoder recibe el signo opuesto.
Es una adaptación del principio de inversión de gradiente, no el experimento
original de adaptación de dominios. Un prompt exterior no es una clase conocida
del adversario; la utilidad debe juzgarse en atribución exterior, no solo en
accuracy interna del adversario. [@dann]</p>
<h3>Plantilla mínima de experimento</h3>
<ol>
<li>Fijar hipótesis, control, transformación y presupuesto antes de mirar la reserva.</li>
<li>Usar los mismos folds, IDs, clases y política de exclusión para ambos brazos.</li>
<li>Aprender transformaciones y seleccionar pesos dentro del entrenamiento exterior.</li>
<li>Guardar predicciones, BA, recall, costes y configuración; informar también empeoramientos.</li>
<li>Confirmar una receta elegida con nuevos prompts o una evaluación adicional definida, sin reescribir su historia.</li>
</ol>
''')

section('reading','17. Ruta de lectura y preguntas abiertas',r'''
<h3>Para entender el problema antes de programar</h3>
<ol>
<li>Stamatatos: taxonomía de métodos y tareas. [@survey]</li>
<li>Burrows y Eder: perfiles, dominio y tamaño de muestra. [@delta,eder]</li>
<li>Sapkota y Stamatatos: qué contienen los n-gramas y qué cambia al ocultar léxico. [@ngrams,distortion]</li>
<li>Wegmann y colaboradores: atribución no equivale a estilo independiente de contenido. [@cisr,stel]</li>
</ol>
<h3>Para trabajar con representaciones</h3>
<ol>
<li>LUAR, LISA y StyleDistance: objetivos y representaciones distintas. [@luar,lisa,styledistance]</li>
<li>ColBERT y el preprint de 2026 sobre scorer: conservar información local hasta comparar. [@colbert,scorer2026]</li>
<li>STEB y Valla: comprobar qué tarea y dominio sustenta cada conclusión. [@steb,valla]</li>
</ol>
<h3>Preguntas abiertas relevantes</h3>
<p>¿Qué señales permanecen cuando se iguala longitud? ¿Qué parte discrimina familia
y qué parte versión del modelo? ¿Cómo cambian los rasgos bajo otra instrucción
de estilo o razonamiento? ¿Una memoria de fragmentos representa autores o temas?
¿Puede una cabeza sencilla leer mejor los mismos tokens? ¿Dónde aporta valor
una anotación interpretable y dónde introduce sesgo del anotador?</p>
<p>No hay en esta revisión una respuesta universal. El resultado útil es una
colección de hipótesis separables y de protocolos que permiten rechazarlas.
El objetivo práctico es atribuir mejor bajo condiciones conocidas y reconocer
qué cambios todavía no se han validado.</p>
''')

def bibliography():
    parts=[]
    for r in REFS:
        names=r['authors'].replace(' and others',' et al.').replace(' and ','; ')
        parts.append(f'''<div class="ref" id="ref-{r['key']}">
<p><strong>[{r['number']}]</strong> {html.escape(names)} ({r['year']}).
<span class="ref-title">{html.escape(r['title'])}</span>. {html.escape(r['venue'])}.</p>
<p><span class="badge">{html.escape(r['publication_type'])}</span>
<span class="small">Consulta: {html.escape(r['consultation_depth'])}.</span></p>
<p class="url"><a href="{html.escape(r['url'],quote=True)}">{html.escape(r['url'])}</a></p>
<p>{html.escape(r['note'])}</p></div>''')
    return '\n'.join(parts)
section('bibliography','18. Bibliografía anotada',bibliography())

annex=r'''
<h3>A. Ejemplo reproducible de pooling y MaxSim</h3>
<p>Este código no usa datos del concurso y no es un experimento de clasificación.
Es un ejemplo geométrico para interpretar la sección 11.</p>
<pre><code>import torch
from torch.nn.functional import normalize, cosine_similarity
q = torch.tensor([[1., 0.], [0., 1.]])
d1 = q.clone()
d2 = normalize(torch.tensor([[1., 1.], [1., 1.]]), dim=1)
for d in (d1, d2):
    pooled = cosine_similarity(q.mean(0), d.mean(0), dim=0)
    local = (q @ d.T).max(dim=1).values.mean()
    print(float(pooled), float(local))
# Aproximadamente: (1, 1) y (1, 0.7071)
</code></pre>
<p>La comprobación complementaria de autograd obtuvo gradientes no nulos en ambos
tokens consulta y cero en una referencia no seleccionada. Los valores, sin
redondeo editorial, se guardan en <code>geometry_checks.json</code>.</p>
<h3>B. Inventario de evidencia del proyecto</h3>
<p>Los hashes corresponden a los archivos usados para construir las tablas de
esta revisión. El documento no modifica notebooks, pesos, salidas de entrenamiento
ni muestras generadas. Las rutas son relativas a la raíz del proyecto.</p>
'''
for r in PROJECT:
    annex+=f'<h4>{html.escape(r["label"])}</h4><p>{code_link(Path(r["notebook"]).stem)}</p><p><code>{html.escape(r["comparison_path"])}</code><br><span class="small">SHA-256: {r["comparison_sha256"]}</span></p><p class="small">Recall completo: <code>{html.escape(r["per_class_path"])}</code>.</p>'
annex+='<h3>C. Archivos editables y regeneración</h3><p><code>build_report.py</code> contiene la redacción y bibliografía; <code>project_evidence.json</code> y <code>effects.svg</code> conservan los datos y la figura ya preparados. Ejecutar <code>python build_report.py</code> y después <code>python render_report.py</code> regenera el documento. Renderizar requiere Playwright y Chromium; el HTML final y el PDF son autónomos. <code>build_evidence.py</code> reconstruye la figura si están disponibles los artefactos originales y numpy, pandas y matplotlib.</p>'
section('annex','19. Apéndices y procedencia',annex)

def build():
    # Correct bibliographic details verified against the primary pages.
    REF_BY_KEY['stel']['venue']='EMNLP, 7109–7130'
    # Bibliography was rendered above; regenerate it after metadata finalization.
    for i,(key,title,_) in enumerate(SECTIONS):
        if key=='bibliography':SECTIONS[i]=(key,title,bibliography())
    references={'date':'2026-11-07','selection':'Broad, task-oriented review; not an exhaustive systematic review.','references':REFS}
    (OUT/'references.json').write_text(json.dumps(references,indent=2,ensure_ascii=False)+'\n')
    bib=[]
    journal_keys={'survey','delta','eder','mattr','mtld','unmask','ncd','canine','alm','dann'}
    conference_keys={'ngrams','distortion','pos','syntax','valla','kim','shortcnn','cnninterpret','attention','bert','luar','cisr','stel','lisa','styledistance','colbert','supcon','gltr','detectgpt','fastdetect','raid','semeval','calibration'}
    for r in REFS:
        kind='article' if r['key'] in journal_keys else 'inproceedings' if r['key'] in conference_keys else 'misc'
        entry='@'+kind+'{'+r['key']+str(r['year'])+',\\n'
        fields={'title':'{'+r['title']+'}','author':r['authors'],'year':str(r['year']),'url':r['url'],'note':'Consulted 2026-11-07; '+r['publication_type']}
        fields['journal' if kind=='article' else 'booktitle' if kind=='inproceedings' else 'howpublished']=r['venue']
        entry+=''.join('  '+k+' = {'+v+'},\\n' for k,v in fields.items())+'}\\n'
        bib.append(entry)
    (OUT/'references.bib').write_text('\n'.join(bib),encoding='utf-8')
    toc='<nav><h2>Contenido</h2><ol>'+''.join(f'<li><a href="#{key}">{html.escape(title.split(". ",1)[-1])}</a></li>' for key,title,_ in SECTIONS)+'</ol></nav>'
    cover=f'''<header class="cover">
<div class="eyebrow">Name That LLM · dossier de investigación</div>
<h1>Estilometría y atribución<br>de modelos de lenguaje</h1>
<p class="subtitle">Fundamentos, representaciones, evidencia y experimentos para textos cortos</p>
<p class="meta">Consulta bibliográfica: 7 de noviembre de 2026 · Versión 1<br>
{len(REFS)} referencias anotadas · {len(SECTIONS)} capítulos y apéndices · {EQ_COUNT} ecuaciones</p>
<div class="box"><p>Documento de trabajo para decidir y programar experimentos.
Separa resultados de otros autores, evidencia del proyecto, derivaciones matemáticas
y propuestas aún no evaluadas.</p></div>
{toc}
<p class="small reading-route">Lectura rápida: capítulos 1, 11, 15 y 16.
Para fundamentos: capítulos 3–8. Para verificar afirmaciones: bibliografía y apéndices.</p>
</header>'''
    body='\n'.join(f'<section id="{key}"><h2>{html.escape(title)}</h2>{text}</section>' for key,title,text in SECTIONS)
    for key,_,text in SECTIONS:
        assert not any(ord(c)<32 and c!='\n' for c in text),(key,'control character')
    document='<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Estilometría y atribución de modelos de lenguaje</title><style>'+CSS+'''\n.effect-figure svg{width:100%;height:auto}.effect-figure{margin:24px 0;break-inside:avoid}pre{padding:12px;background:#f2f4f5;font:12px/1.4 monospace;white-space:pre-wrap}pre code{font:inherit}
</style>
<script>
window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']],tags:'ams'},
svg:{fontCache:'local'},options:{enableMenu:false},startup:{typeset:true}};
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
</head><body><main>'''+cover+body+'''<footer><p class="small">Fin de la versión 1 · Las propuestas no son mejoras demostradas. Bibliografía y ejemplos reproducibles adjuntos al documento.</p></footer></main></body></html>'''
    (OUT/'estilometria_source.html').write_text(document,encoding='utf-8')
    used=set(re.findall(r'href="#ref-([a-z0-9_]+)"',document))
    assert used==set(REF_BY_KEY),(set(REF_BY_KEY)-used,'uncited references')
    evidence={'created_at_utc':datetime.now(timezone.utc).isoformat(),'date_cutoff':'2026-11-07',
        'document_title':'Estilometría y atribución de modelos de lenguaje','reference_count':len(REFS),'sections':len(SECTIONS),'display_equations':EQ_COUNT,
        'original_experiments_retrained':False,'new_generation_api_calls':0,
        'notebook_scope':'The six existing idea experiments are discussed; none is edited by this research document.',
        'sources':REFS,'project_evidence':PROJECT,
        'research_limits':['Not a systematic exhaustive review.','Consultation depth is recorded per source; full reading is not claimed for all papers.','Preprints and acceptance claims are identified separately.','Scores from different tasks/protocols are not directly comparable.'],
        'geometry_checks':read_json('reports/stylometry_research_20261107/geometry_checks.json'),
        'primary_source_search_terms':['stylometry authorship attribution short samples','character n-gram cross-topic attribution','content-independent style embeddings','function word adjacency networks','LLM authorship attribution','late interaction authorship representations','style embedding benchmark'],
        'input_artifact_hashes':{r['comparison_path']:r['comparison_sha256'] for r in PROJECT}}
    (OUT/'evidence.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'references':len(REFS),'sections':len(SECTIONS),'equations':EQ_COUNT,'source_html':str(OUT/'estilometria_source.html')},ensure_ascii=False))

if __name__=='__main__':build()
