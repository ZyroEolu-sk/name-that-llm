# Créditos y procedencia

## Manuscrito archivado y contribuciones al proyecto

**Shengkai Zhu y Kaihao Wang** firman el borrador archivado *Atribución de textos a modelos de lenguaje con Qwen3-32B: arquitectura, corpus y evaluación de componentes*. El historial de Git conserva contribuciones bajo los nombres ZyroEolu-sk, K06-Z y Shengkai Zhu. Entre ellas, K06-Z incorporó flujos de atribución clásicos y con transformers, cuadernos de Kaggle e informes de experimentos. [PDF archivado](https://github.com/ZyroEolu-sk/name-that-llm/blob/2707359468aa9d9a3b1454b3871cdd3271b2193e/paper/archivo/qwen3_32b_2026-12-02/overleaf_es/main.pdf) · [Historial del repositorio](https://github.com/ZyroEolu-sk/name-that-llm/commits/main/).

**Yao Yan, Martyna Plomecka y Ashley Oldacre** figuran en la cita oficial de *Name That LLM* (Kaggle, 2026), de donde proceden los textos y las etiquetas del concurso. [Competición y cita oficial](https://www.kaggle.com/competitions/name-that-llm/overview/abstract).

**Qwen Team** publicó el modelo Qwen3-32B que usamos como lector. La adaptación LoRA procede de Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang y Weizhu Chen. El módulo gaussiano procede de *Sibling Odds*, publicado por ranjeet258. El cuaderno de Areeb Ali documenta la línea pública de los vetos tipográficos. Las secciones de datos acreditan por separado las fuentes del corpus definitivo y las del ajuste anterior de Qwen3-32B. [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) · [LoRA](https://arxiv.org/abs/2106.09685) · [Sibling Odds](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) · [Areeb Ali](https://www.kaggle.com/code/areebbb/0-721-preserve-glm-to-fable-corrections).

En la campaña anterior de Qwen3-14B-Base empleamos el encoder congelado del Qwen Team y la cuantización NF4 de Tim Dettmers, Artidoro Pagnoni, Ari Holtzman y Luke Zettlemoyer. La versión histórica del artículo incluía una tabla estilométrica adaptada de Efstathios Stamatatos. [Manuscrito histórico y bibliografía](https://github.com/ZyroEolu-sk/name-that-llm/tree/b50a4d30f7c13a77f9e148bf17885565efd015ac/paper/overleaf_es).

## Procedencia de los 81.864 textos del corpus definitivo

El corpus preparado para Qwen3-32B reúne **1.727 respuestas oficiales de entrenamiento**, **2.963 generaciones propias** distribuidas en 13 lotes y **77.174 textos de 66 colecciones externas**. Cada uno de los 18 modelos está representado por 4.548 textos. Los recuentos se obtienen de las columnas `tipo_fuente` y `fuente` del Parquet entregado. [Corpus definitivo](Proyecto/data/processed/entrenamiento_definitivo/train.parquet) · [Preparación de los datos](notebooks/datos/05_datos_del_entrenamiento_definitivo.ipynb).

La tabla acredita la cuenta y la colección registradas para cada texto externo. Si una colección reúne material de terceros, su ficha de publicación documenta la procedencia declarada. Las métricas del lector que acompañan a la entrega corresponden al entrenamiento anterior con 44.447 pasajes. [Cuaderno de entrenamiento](Proyecto/arquitectura/13_entrenar_modelo_final.ipynb) · [Historial del lector](Proyecto/arquitectura/resultados/history.csv).

<details>
<summary>Textos por colección externa</summary>

| Cuenta de publicación | Colección | Textos |
|---|---|---:|
| abdullah1afify | [ntl-generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations) | 2.631 |
| abhinavsaipodugu | [ntl-proxy-gpt-gemini-passages](https://www.kaggle.com/datasets/abhinavsaipodugu/ntl-proxy-gpt-gemini-passages) | 693 |
| adurey | [ntl-proxy-gen-20261031](https://www.kaggle.com/datasets/adurey/ntl-proxy-gen-20261031) | 901 |
| aitahmednasser | [ntl-kaggle-ai-gen](https://www.kaggle.com/datasets/aitahmednasser/ntl-kaggle-ai-gen) | 100 |
| alessandrolair | [ntl-kaggle-benchmarks-generated-passages](https://www.kaggle.com/datasets/alessandrolair/ntl-kaggle-benchmarks-generated-passages) | 757 |
| alperen5252525 | [ntl-public-passage-pool-v1](https://www.kaggle.com/datasets/alperen5252525/ntl-public-passage-pool-v1) | 110 |
| alperen5252525 | [ntl-vertex-gemini-proxy-gpt-generations](https://www.kaggle.com/datasets/alperen5252525/ntl-vertex-gemini-proxy-gpt-generations) | 2.318 |
| aniruduh9 | [ntl-hard-supplement](https://www.kaggle.com/datasets/aniruduh9/ntl-hard-supplement) | 77 |
| arxitekton | [ntl-claude-gen-v1](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v1) | 9.177 |
| arxitekton | [ntl-claude-gen-v2](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v2) | 1.859 |
| asiralabi | [ntl-src](https://www.kaggle.com/datasets/asiralabi/ntl-src) | 146 |
| aswathvanan | [ntl-proxy-passages](https://www.kaggle.com/datasets/aswathvanan/ntl-proxy-passages) | 764 |
| bingli283 | [ntl-gen-pilot-v1](https://www.kaggle.com/datasets/bingli283/ntl-gen-pilot-v1) | 265 |
| carlosoponce | [ntl-own-proxy-passages](https://www.kaggle.com/datasets/carlosoponce/ntl-own-proxy-passages) | 219 |
| chosunghwan | [ntl-gemini-new-prompts](https://www.kaggle.com/datasets/chosunghwan/ntl-gemini-new-prompts) | 391 |
| danielandresmiranda | [ntl-openrouter-glm-kimi](https://www.kaggle.com/datasets/danielandresmiranda/ntl-openrouter-glm-kimi) | 851 |
| darragh1walsh | [ntl-kaggle-ai-gen-run-1](https://www.kaggle.com/datasets/darragh1walsh/ntl-kaggle-ai-gen-run-1) | 1.582 |
| davidpiln | [ntl-vertex-gemini-gen](https://www.kaggle.com/datasets/davidpiln/ntl-vertex-gemini-gen) | 671 |
| dedruck | [ntl-proxy-gen](https://www.kaggle.com/datasets/dedruck/ntl-proxy-gen) | 401 |
| dhananjayk2609 | [ntl-panel-gap-passages-kaggle-benchmarks](https://www.kaggle.com/datasets/dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks) | 344 |
| dominicjamil | [ntl-pools](https://www.kaggle.com/datasets/dominicjamil/ntl-pools) | 7 |
| dophuchung | [ntl-proxy-generations](https://www.kaggle.com/datasets/dophuchung/ntl-proxy-generations) | 155 |
| drjcfmd | [ntl-generated-v2](https://www.kaggle.com/datasets/drjcfmd/ntl-generated-v2) | 5.344 |
| earthmaker | [ntl-own-prompt-generations](https://www.kaggle.com/datasets/earthmaker/ntl-own-prompt-generations) | 155 |
| elliotthankinson | [ntl-exact-gens-v3](https://www.kaggle.com/datasets/elliotthankinson/ntl-exact-gens-v3) | 2.561 |
| elliotthankinson | [ntl-tells-v4](https://www.kaggle.com/datasets/elliotthankinson/ntl-tells-v4) | 2.938 |
| haileycheng | [name-that-llm-same-prompt-passages](https://www.kaggle.com/datasets/haileycheng/name-that-llm-same-prompt-passages) | 161 |
| hansamaqht | [name-that-llm-glm-extra](https://www.kaggle.com/datasets/hansamaqht/name-that-llm-glm-extra) | 92 |
| harshitkmr | [ntl-google-gen-v1](https://www.kaggle.com/datasets/harshitkmr/ntl-google-gen-v1) | 4.578 |
| illiadolenko | [ntl-generated-corpus-v1](https://www.kaggle.com/datasets/illiadolenko/ntl-generated-corpus-v1) | 203 |
| jadkutbi | [ntl-own-proxy-generations](https://www.kaggle.com/datasets/jadkutbi/ntl-own-proxy-generations) | 137 |
| kaplinskiy | [ntl-gpt-proxy-passages](https://www.kaggle.com/datasets/kaplinskiy/ntl-gpt-proxy-passages) | 157 |
| keisukefujiwara | [nlm-extra-gen](https://www.kaggle.com/datasets/keisukefujiwara/nlm-extra-gen) | 732 |
| kenandemirci | [ntl-glm-gemini-generations](https://www.kaggle.com/datasets/kenandemirci/ntl-glm-gemini-generations) | 628 |
| keshavatearth | [ntl-gpt-new-prompts-v1](https://www.kaggle.com/datasets/keshavatearth/ntl-gpt-new-prompts-v1) | 109 |
| kilupy | [ntl-18-model-corpus](https://www.kaggle.com/datasets/kilupy/ntl-18-model-corpus) | 1.487 |
| kilupy | [ntl-claude-family-passages](https://www.kaggle.com/datasets/kilupy/ntl-claude-family-passages) | 3.197 |
| lucasboesen | [ntl-free-proxy-generations](https://www.kaggle.com/datasets/lucasboesen/ntl-free-proxy-generations) | 717 |
| lxdlxdlxd | [ntl-synth-generations-v1](https://www.kaggle.com/datasets/lxdlxdlxd/ntl-synth-generations-v1) | 3.337 |
| mathleteutd | [ntl-12-model-proxy-passages](https://www.kaggle.com/datasets/mathleteutd/ntl-12-model-proxy-passages) | 401 |
| michaelsemenoff | [ntl-own-extra-v1](https://www.kaggle.com/datasets/michaelsemenoff/ntl-own-extra-v1) | 779 |
| michaelsemenoff | [ntl-pool-v3](https://www.kaggle.com/datasets/michaelsemenoff/ntl-pool-v3) | 668 |
| mrralphie | [ntl-pool-b2m](https://www.kaggle.com/datasets/mrralphie/ntl-pool-b2m) | 1 |
| nimithashreea | [ntl-proxy-candidate-generations-20261110](https://www.kaggle.com/datasets/nimithashreea/ntl-proxy-candidate-generations-20261110) | 57 |
| nuridudak | [ntl-130k-clean-passages](https://www.kaggle.com/datasets/nuridudak/ntl-130k-clean-passages) | 4.469 |
| pardheev | [ntl-proxy-extra-passages](https://www.kaggle.com/datasets/pardheev/ntl-proxy-extra-passages) | 430 |
| parkjinsu1 | [ntl-kb-proxy-panels](https://www.kaggle.com/datasets/parkjinsu1/ntl-kb-proxy-panels) | 586 |
| philipvallen | [ntl-pools](https://www.kaggle.com/datasets/philipvallen/ntl-pools) | 346 |
| prvsiyan | [ntl-own-prompt-generations-v1](https://www.kaggle.com/datasets/prvsiyan/ntl-own-prompt-generations-v1) | 143 |
| prvsiyan | [prvsiyans-extended-name-that-llm-dataset](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset) | 2.203 |
| rainycloudss | [ntl-free-proxy-fresh-prompts](https://www.kaggle.com/datasets/rainycloudss/ntl-free-proxy-fresh-prompts) | 83 |
| seyitkaangunes | [ntl-extra-api-passages](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages) | 565 |
| simonrba | [ntl-pool-extra](https://www.kaggle.com/datasets/simonrba/ntl-pool-extra) | 144 |
| tadeuhayashida | [ntl-claude-fable-5-generations](https://www.kaggle.com/datasets/tadeuhayashida/ntl-claude-fable-5-generations) | 951 |
| tamerlanomralinov | [ntl-matched-bench-gen-r1](https://www.kaggle.com/datasets/tamerlanomralinov/ntl-matched-bench-gen-r1) | 6 |
| toanplam | [ntl-fresh-generation-pilot-nov08](https://www.kaggle.com/datasets/toanplam/ntl-fresh-generation-pilot-nov08) | 14 |
| trnhip | [ntl-api-gen](https://www.kaggle.com/datasets/trnhip/ntl-api-gen) | 2.954 |
| trnhip | [ntl-proxy-gen](https://www.kaggle.com/datasets/trnhip/ntl-proxy-gen) | 223 |
| vbandaru | [ntl-extra-passages-w05](https://www.kaggle.com/datasets/vbandaru/ntl-extra-passages-w05) | 918 |
| vidhikishorwaghela | [ntl-own-proxy-generations](https://www.kaggle.com/datasets/vidhikishorwaghela/ntl-own-proxy-generations) | 388 |
| willrice | [name-that-llm-openrouter-harvest](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest) | 8.111 |
| yutoab | [ntl-free-proxy-thin-labels](https://www.kaggle.com/datasets/yutoab/ntl-free-proxy-thin-labels) | 486 |
| zbigniewkirchner | [ntl-extra-gpt-passages](https://www.kaggle.com/datasets/zbigniewkirchner/ntl-extra-gpt-passages) | 340 |
| zeminglii | [ntl-own-exact-route-generations](https://www.kaggle.com/datasets/zeminglii/ntl-own-exact-route-generations) | 609 |
| zitaoxu2002 | [ntl-proxy-passages-pre-ruling](https://www.kaggle.com/datasets/zitaoxu2002/ntl-proxy-passages-pre-ruling) | 221 |
| ziyuzhou1207 | [ntl-zz-proxy-generations](https://www.kaggle.com/datasets/ziyuzhou1207/ntl-zz-proxy-generations) | 126 |
| **Total externo** | | **77.174** |

</details>

## Datos externos del modelo contextual Qwen3-14B

Las 27 colecciones proceden de 25 cuentas de Kaggle. Indicamos la cuenta que publicó cada colección y la licencia registrada al prepararla. Los recuentos corresponden a los textos admitidos para entrenar las cabezas, elegir el umbral de agrupamiento y medirlo. Los datos oficiales se contabilizan aparte. [Inventario del experimento](https://github.com/ZyroEolu-sk/name-that-llm/blob/main/reports/experimentos/modelo_propio_v1/fuentes.csv).

| Cuenta | Colección original | Licencia declarada | Entrenamiento | Calibración | Medición |
|---|---|---|---:|---:|---:|
| abdullah1afify | [ntl-generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations) | CC BY 4.0 | 929 | 162 | 165 |
| adurey | [ntl-proxy-gen-20261031](https://www.kaggle.com/datasets/adurey/ntl-proxy-gen-20261031) | CC BY 4.0 | 538 | 90 | 102 |
| alperen5252525 | [ntl-vertex-gemini-proxy-gpt-generations](https://www.kaggle.com/datasets/alperen5252525/ntl-vertex-gemini-proxy-gpt-generations) | CC BY 4.0 | 691 | 111 | 192 |
| aniruduh9 | [ntl-hard-supplement](https://www.kaggle.com/datasets/aniruduh9/ntl-hard-supplement) | CC BY 4.0 | 9 | 3 | 0 |
| arxitekton | [ntl-claude-gen-v1](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v1) | CC BY 4.0 | 1264 | 210 | 213 |
| arxitekton | [ntl-claude-gen-v2](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v2) | CC BY 4.0 | 861 | 186 | 180 |
| carlosoponce | [ntl-own-proxy-passages](https://www.kaggle.com/datasets/carlosoponce/ntl-own-proxy-passages) | CC BY 4.0 | 63 | 6 | 12 |
| chosunghwan | [ntl-gemini-new-prompts](https://www.kaggle.com/datasets/chosunghwan/ntl-gemini-new-prompts) | CC BY 4.0 | 261 | 75 | 78 |
| darragh1walsh | [ntl-kaggle-ai-gen-run-1](https://www.kaggle.com/datasets/darragh1walsh/ntl-kaggle-ai-gen-run-1) | CC0 1.0 | 746 | 144 | 114 |
| dedruck | [ntl-proxy-gen](https://www.kaggle.com/datasets/dedruck/ntl-proxy-gen) | CC BY 4.0 | 340 | 84 | 81 |
| drjcfmd | [ntl-generated-v2](https://www.kaggle.com/datasets/drjcfmd/ntl-generated-v2) | CC BY-SA 4.0 | 1695 | 306 | 228 |
| haileycheng | [name-that-llm-same-prompt-passages](https://www.kaggle.com/datasets/haileycheng/name-that-llm-same-prompt-passages) | CC BY 4.0 | 64 | 21 | 30 |
| kaplinskiy | [ntl-gpt-proxy-passages](https://www.kaggle.com/datasets/kaplinskiy/ntl-gpt-proxy-passages) | CC BY 4.0 | 223 | 30 | 36 |
| kilupy | [ntl-18-model-corpus](https://www.kaggle.com/datasets/kilupy/ntl-18-model-corpus) | CC BY 4.0 (README) | 283 | 75 | 87 |
| kilupy | [ntl-claude-family-passages](https://www.kaggle.com/datasets/kilupy/ntl-claude-family-passages) | CC BY 4.0 (README) | 3763 | 627 | 609 |
| lucasboesen | [ntl-free-proxy-generations](https://www.kaggle.com/datasets/lucasboesen/ntl-free-proxy-generations) | CC BY 4.0 | 80 | 15 | 9 |
| parkjinsu1 | [ntl-kb-proxy-panels](https://www.kaggle.com/datasets/parkjinsu1/ntl-kb-proxy-panels) | CC BY-SA 4.0 | 61 | 6 | 3 |
| prvsiyan | [ntl-own-prompt-generations-v1](https://www.kaggle.com/datasets/prvsiyan/ntl-own-prompt-generations-v1) | CC BY-SA 4.0 | 76 | 12 | 15 |
| rainycloudss | [ntl-free-proxy-fresh-prompts](https://www.kaggle.com/datasets/rainycloudss/ntl-free-proxy-fresh-prompts) | CC BY 4.0 | 52 | 12 | 6 |
| seyitkaangunes | [ntl-extra-api-passages](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages) | CC BY 4.0 | 491 | 93 | 99 |
| toanplam | [ntl-fresh-generation-pilot-nov08](https://www.kaggle.com/datasets/toanplam/ntl-fresh-generation-pilot-nov08) | CC0 1.0 | 12 | 3 | 0 |
| trnhip | [ntl-api-gen](https://www.kaggle.com/datasets/trnhip/ntl-api-gen) | CC BY 4.0 | 2415 | 429 | 450 |
| willrice | [name-that-llm-openrouter-harvest](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest) | CC BY 4.0 | 1096 | 144 | 195 |
| zbigniewkirchner | [ntl-extra-gpt-passages](https://www.kaggle.com/datasets/zbigniewkirchner/ntl-extra-gpt-passages) | CC BY 4.0 | 336 | 93 | 45 |
| zeminglii | [ntl-own-exact-route-generations](https://www.kaggle.com/datasets/zeminglii/ntl-own-exact-route-generations) | CC BY 4.0 | 89 | 30 | 27 |
| zitaoxu2002 | [ntl-proxy-passages-pre-ruling](https://www.kaggle.com/datasets/zitaoxu2002/ntl-proxy-passages-pre-ruling) | CC BY 4.0 | 128 | 24 | 12 |
| ziyuzhou1207 | [ntl-zz-proxy-generations](https://www.kaggle.com/datasets/ziyuzhou1207/ntl-zz-proxy-generations) | CC BY 4.0 | 135 | 9 | 12 |
| **Total** | | | **16.701** | **3.000** | **3.000** |

En las dos colecciones de kilupy, la declaración de licencia figura en el README del conjunto. Cada ficha enlaza la publicación de origen y su documentación. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

## Cuadernos reproducidos en la campaña histórica de 14B

**0,687 · pengyipeng1.** Su cuaderno identifica la versión 11 de **Areeb Ali (areebbb)** como base. Esa versión remite al trabajo de **ozertuu** y a la copia publicada por **lbjyang**. **CHEN Han (concyclics)** diseñó y entrenó el experto Qwen3-Embedding de varias profundidades y **lightningv08** distribuyó sus pesos. Se reconocen también artefactos de **Lucas Boesen (lucasboesen)** y **vnton37nguyn**, modelos del **Qwen Team** y Llama 3.1 de **Meta Platforms, Inc.**, subido a Kaggle por **Alex Chilton** (*Built with Llama*). Los adjuntos proceden de abdullah1afify, crtproduction, dhruvtibarewal, dophuchung, lightningv08, lucasboesen, nishantdahal, nuridudak, pjmathematician, prvsiyan, seyitkaangunes y zbigniewkirchner. [Cuaderno reproducido](https://www.kaggle.com/code/pengyipeng1/0-687-it-actually-works) · [Versión pública de lbjyang](https://www.kaggle.com/code/lbjyang/ntl-684-ozertuu-mirror).

**0,702 · Alex Chilton (alexchilton), versión 30.** Chilton documentó y comprobó los recursos públicos necesarios para reproducir la versión de **lightningv08**. Este último desarrolló la combinación ponderada, la integración del experto y el clasificador GSQ. La versión deriva del trabajo de **lumibee** sobre autores emparentados y tipografía y de la línea Apex de **ozertuu**. Otras versiones incorporaron aportaciones de **Areeb Ali (areebbb)**, **feiyu26** y **lbjyang**. Las ideas de contexto temático y combinación de predicciones de esta línea también sirvieron de antecedente para nuestro experimento. [Cuaderno reproducido y agradecimientos](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed) · [Versión de lightningv08](https://www.kaggle.com/code/lightningv08/0-702-soft-typography-glm-qwen3-8-27b-lora) · [Registro de nuestros envíos](https://github.com/ZyroEolu-sk/name-that-llm/blob/main/reports/kaggle/entregas_kaggle.csv).

| Componente de la versión 30 | Atribución que recoge el cuaderno |
|---|---|
| Verosimilitud de GLM | José Padilla (estopadilla) desarrolló la etapa de puntuación. jamesliebel preparó los segmentos GGUF. Los pesos proceden de Z.ai y la ejecución usa llama.cpp y ggml. |
| Expertos y adaptadores | CHEN Han (concyclics) entrenó el experto de varias profundidades. nuridudak aportó adaptadores, SVC y encoders. Nishant Dahal aportó LoRA en dos etapas y la mezcla de datos. dhruvtibarewal aportó el encoder y los adaptadores L24. |
| Señales complementarias | Lucas Boesen aportó encoders y pesos de atención. Joseph Adamski figura por el componente ATLAS, kirilltym por las cabezas espectrales, zbigniewkirchner por la LoRA de Qwen3-8B, pjmathematician por UltraBERT y vnton37nguyn por la LoRA de Qwen2.5. |
| Corpus y generaciones | prvsiyan, crtproduction, seyitkaangunes, abdullah1afify y dophuchung. |

Chilton también reconoce a **omerfarukmerey, wadigongren, krshs90, dbvzsbsbs, omkarpattanaik123, heliosli, dangkhoa2016, aboodps, Roman Tamrazov, mercurydust, pablodiegoo, synthreaper, bgunshui, judith007 y avazaku** en las versiones anteriores. El recibo de nuestra reproducción 0,702 deja pendiente la revisión de las licencias de sus adjuntos. Cada modelo y corpus conserva sus propios avisos. [Historial y créditos del cuaderno](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed).

## Otras campañas del repositorio

- Para la selección de **44.447 pasajes de Qwen3-32B**, las compilaciones de entrada las publicaron **crtproduction**, **Nishant Dahal (nishantdahal)** y **danielandresmiranda**. El inventario de Open Pool documenta las fuentes que reunió su compilador. [Open Pool v18](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool/versions/18) · [Handwriting Blend](https://www.kaggle.com/datasets/nishantdahal/ntl-handwriting-blend) · [OpenRouter GLM/Kimi](https://www.kaggle.com/datasets/danielandresmiranda/ntl-openrouter-glm-kimi).
- **pjmathematician** publicó las reconstrucciones de prompts utilizadas en el lote v009, con licencia CC BY-SA 4.0. El proyecto seleccionó los grupos de ajuste y añadió instrucciones de longitud y formato. **prvsiyan** también acredita estas reconstrucciones en su conjunto ampliado. [Reconstrucciones](https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed) · [Conjunto ampliado](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset).
- La combinación histórica **Target60** parte de la receta de **mrpicklerick** y reutiliza recursos de la línea de **Nishant Dahal**. Su inventario acredita la receta LoRA24 de **lightningv08** y **Lucas Boesen**, las vistas de n-gramas de **yangkuangou**, el centrado de **Lucas Boesen**, los modelos de **Qwen Team** y **Microsoft**, y los corpus empleados por los componentes heredados. [Inventario de créditos de Target60](https://github.com/ZyroEolu-sk/name-that-llm/blob/87835fddd67eb95409ec7f4a8a9c6da85b4f3e1f/notebooks/kaggle/target60/source_credits.json). [Receta original](https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1) · [LoRA en dos etapas](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two).
- El cuaderno **Sibling Odds** de **ranjeet258** identifica a **Areeb Ali (areebbb)** como autor de la base y reconoce, entre otros, a **sanpier** y **omerfarukmerey**. Las fichas de los cuadernos públicos de **areebbb** y **zayd88903** documentan los adjuntos. Los cuatro corpus distribuidos con el proyecto pertenecen a **abdullah1afify, dophuchung, lucasboesen y seyitkaangunes** y conservan sus avisos originales. [Sibling Odds](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds) · [areebbb](https://www.kaggle.com/code/areebbb/0-721-preserve-glm-to-fable-corrections) · [zayd88903](https://www.kaggle.com/code/zayd88903/0-721-name-that-llm) · [Versiones y procedencia de los cuatro ZIP](https://github.com/ZyroEolu-sk/name-that-llm/blob/main/data/external/kaggle_public_0721/README.md).

### Fuentes de los 44.447 pasajes de Qwen3-32B

De los 44.447 pasajes, 1.727 proceden del concurso y 42.720 tienen una fuente externa registrada. Esta tabla acredita la colección asignada a cada pasaje admitido, incluso cuando aparece en varias compilaciones. Los recuentos se calcularon sobre las huellas únicas de `datos/procedencia.csv` del paquete de entrenamiento. [Cuaderno de selección y comprobaciones](https://github.com/ZyroEolu-sk/name-that-llm/blob/main/notebooks/analisis/seleccion_del_corpus_final.ipynb).

| Cuenta de publicación | Colección original | Licencia declarada | Pasajes |
|---|---|---|---:|
| abdullah1afify | [ntl-generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations) | CC BY 4.0 | 93 |
| alperen5252525 | [ntl-public-passage-pool-v1](https://www.kaggle.com/datasets/alperen5252525/ntl-public-passage-pool-v1) | CC BY-SA 4.0 | 12 |
| alperen5252525 | [ntl-vertex-gemini-proxy-gpt-generations](https://www.kaggle.com/datasets/alperen5252525/ntl-vertex-gemini-proxy-gpt-generations) | CC BY 4.0 | 2575 |
| arxitekton | [ntl-claude-gen-v1](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v1) | CC BY 4.0 | 12386 |
| arxitekton | [ntl-claude-gen-v2](https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v2) | CC BY 4.0 | 2848 |
| asiralabi | [ntl-src](https://www.kaggle.com/datasets/asiralabi/ntl-src) | CC BY-SA 4.0 | 4 |
| bingli283 | [ntl-gen-pilot-v1](https://www.kaggle.com/datasets/bingli283/ntl-gen-pilot-v1) | CC BY 4.0 | 13 |
| chosunghwan | [ntl-gemini-new-prompts](https://www.kaggle.com/datasets/chosunghwan/ntl-gemini-new-prompts) | CC BY 4.0 | 28 |
| danielandresmiranda | [ntl-openrouter-glm-kimi](https://www.kaggle.com/datasets/danielandresmiranda/ntl-openrouter-glm-kimi) | CC BY 4.0 | 1490 |
| davidpiln | [ntl-vertex-gemini-gen](https://www.kaggle.com/datasets/davidpiln/ntl-vertex-gemini-gen) | CC BY 4.0 | 28 |
| dominicjamil | [ntl-pools](https://www.kaggle.com/datasets/dominicjamil/ntl-pools) | CC0 1.0 | 10 |
| drjcfmd | [ntl-generated-v2](https://www.kaggle.com/datasets/drjcfmd/ntl-generated-v2) | CC BY-SA 4.0 | 441 |
| earthmaker | [ntl-own-prompt-generations](https://www.kaggle.com/datasets/earthmaker/ntl-own-prompt-generations) | CC BY 4.0 | 2 |
| elliotthankinson | [ntl-exact-gens-v3](https://www.kaggle.com/datasets/elliotthankinson/ntl-exact-gens-v3) | CC BY 4.0 | 3 |
| elliotthankinson | [ntl-tells-v4](https://www.kaggle.com/datasets/elliotthankinson/ntl-tells-v4) | CC BY 4.0 | 3918 |
| harshitkmr | [ntl-google-gen-v1](https://www.kaggle.com/datasets/harshitkmr/ntl-google-gen-v1) | CC BY 4.0 | 221 |
| kenandemirci | [ntl-glm-gemini-generations](https://www.kaggle.com/datasets/kenandemirci/ntl-glm-gemini-generations) | CC BY 4.0 | 42 |
| keshavatearth | [ntl-gpt-new-prompts-v1](https://www.kaggle.com/datasets/keshavatearth/ntl-gpt-new-prompts-v1) | CC BY 4.0 | 6 |
| kilupy | [ntl-claude-family-passages](https://www.kaggle.com/datasets/kilupy/ntl-claude-family-passages) | CC BY 4.0 (README) | 1 |
| lxdlxdlxd | [ntl-synth-generations-v1](https://www.kaggle.com/datasets/lxdlxdlxd/ntl-synth-generations-v1) | CC BY 4.0 | 4364 |
| michaelsemenoff | [ntl-pool-v3](https://www.kaggle.com/datasets/michaelsemenoff/ntl-pool-v3) | CC BY 4.0 | 76 |
| nuridudak | [ntl-130k-clean-passages](https://www.kaggle.com/datasets/nuridudak/ntl-130k-clean-passages) | CC BY-SA 4.0 | 2 |
| philipvallen | [ntl-pools](https://www.kaggle.com/datasets/philipvallen/ntl-pools) | CC BY 4.0 | 52 |
| seyitkaangunes | [ntl-extra-api-passages](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages) | CC BY 4.0 | 47 |
| simonrba | [ntl-pool-extra](https://www.kaggle.com/datasets/simonrba/ntl-pool-extra) | CC BY-SA 4.0 | 8 |
| tadeuhayashida | [ntl-claude-fable-5-generations](https://www.kaggle.com/datasets/tadeuhayashida/ntl-claude-fable-5-generations) | CC BY 4.0 | 1609 |
| trnhip | [ntl-api-gen](https://www.kaggle.com/datasets/trnhip/ntl-api-gen) | CC BY 4.0 | 235 |
| vbandaru | [ntl-extra-passages-w05](https://www.kaggle.com/datasets/vbandaru/ntl-extra-passages-w05) | CC BY 4.0 | 83 |
| willrice | [name-that-llm-openrouter-harvest](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest) | CC BY 4.0 | 11582 |
| zeminglii | [ntl-own-exact-route-generations](https://www.kaggle.com/datasets/zeminglii/ntl-own-exact-route-generations) | CC BY 4.0 | 541 |
| **Total externo** | | | **42.720** |

### Lecturas de la campaña de seis artículos

| Ensayo exploratorio | Personas que firman el trabajo original |
|---|---|
| Delegación de decisiones | Hussein Mozannar y David Sontag. [Learning to Defer](https://proceedings.mlr.press/v119/mozannar20b.html) |
| Comparación por token | Linyang Li, Pengyu Wang, Ke Ren, Tianxiang Sun y Xipeng Qiu. [Sniffer](https://arxiv.org/abs/2304.14072) |
| Atención entre ventanas | Maximilian Ilse, Jakub Tomczak y Max Welling. [Attention-based Deep Multiple Instance Learning](https://proceedings.mlr.press/v80/ilse18a.html) |
| Contraste con control del tema | Anna Wegmann, Marijn Schraagen y Dong Nguyen. [Same Author or Just Same Topic?](https://aclanthology.org/2022.repl4nlp-1.26/) |
| Agregación por familia | Minseok Ko, Hyunseok Lee, Woomin Song, Beomjun Kim, Jinwoo Shin y Kunwoong Kim. [ATLAS](https://arxiv.org/abs/2610.19583) |
| Huellas gramaticales | Hope McGovern, Rickard Stureborg, Yoshi Suhara y Dimitris Alikaniotis. [Artículo en ACL Anthology](https://aclanthology.org/2025.genaidetect-1.6/) |

### Recursos externos seleccionados para estudio

| Recurso | Autoría o cuenta de publicación |
|---|---|
| [Read the Fingerprints](https://www.kaggle.com/code/areebbb/0-702-read-the-fingerprints) | Areeb Ali (areebbb) |
| [NTL 18-Model Clean External Training Candidates](https://www.kaggle.com/datasets/liuyihuileo/ntl-external-training-candidates-18) | liuyihuileo |
| [NTL Vertex Gemini + proxy GPT generations](https://www.kaggle.com/datasets/alperen5252525/ntl-vertex-gemini-proxy-gpt-generations) | alperen5252525 |
| [Name That LLM OpenRouter Harvest](https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest) | Will Rice (willrice) |
| [All Public + What Failed](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed) | Alex Chilton (alexchilton) |
| [prvsiyan's Extended Name That LLM Dataset](https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset) | prvsiyan |
| [Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) | crtproduction |
| [NTL tells v4](https://www.kaggle.com/datasets/elliotthankinson/ntl-tells-v4) | elliotthankinson |
| [Validación y complementariedad del ensemble](https://www.kaggle.com/competitions/name-that-llm/discussion/753177) | Harshita Kumari. Comentarios de GoPain. |
| [NLM Extra Gen](https://www.kaggle.com/datasets/keisukefujiwara/nlm-extra-gen) | keisukefujiwara |
| [Which LLMs Look Alike?](https://www.kaggle.com/code/asteriospanoras/0-702-which-llms-look-alike-error-map-and-ideas) | Asterios Panoras (asteriospanoras) |
| [Equilibrio de predicciones](https://www.kaggle.com/competitions/name-that-llm/discussion/752365) | Boris Konstantinovskii. Comentarios de GoPain y [cuaderno relacionado de locdunhat](https://www.kaggle.com/code/locdunhat/sinkhorn-rebalancing-under-balanced-accuracy). |
| [NTL 130k Clean Passages](https://www.kaggle.com/datasets/nuridudak/ntl-130k-clean-passages) | nuridudak |
