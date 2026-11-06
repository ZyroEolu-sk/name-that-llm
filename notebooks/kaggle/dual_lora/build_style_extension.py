"""Build the style experiment using completed private version 3 as an input."""

import ast
import hashlib
import json
from pathlib import Path
import textwrap

DIRECTORY = Path(__file__).resolve().parent
cells = []


def markdown(text):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': textwrap.dedent(text).strip().splitlines(keepends=True)})


def code(text):
    text = textwrap.dedent(text).strip() + '\n'
    ast.parse(text)
    cells.append({'cell_type': 'code', 'metadata': {}, 'source': text.splitlines(keepends=True),
                  'outputs': [], 'execution_count': None})


markdown('''
    # Name That LLM · ampliación con representaciones de estilo

    El Dual LoRA original consiguió **34,44 %** en el holdout histórico.
    La versión 3, entrenada en Kaggle con ModernBERT-large, RoBERTa-large y
    clasificadores clásicos, mejoró hasta **43,15 %**: **+8,70 puntos**.
    Todavía no llegó al objetivo del 50 %.

    Esta versión evalúa otra fuente de señales: **StyleDistance** y **CISR
    (AnnaWegmann/Style-Embedding)**, encoders públicos entrenados para representar
    estilo. Sus pesos se mantienen congelados. Se entrenan clasificadores
    supervisados sobre sus representaciones y se compara una pequeña lista
    prefijada de mezclas con la versión 3.

    Se reutilizan exactamente los pesos, predicciones y particiones guardados
    por la versión 3, adjunta como fuente de datos privada y fijada por versión.
    Los clasificadores y la mezcla se eligen únicamente en desarrollo, y se
    fijan antes de evaluar el holdout. **El holdout ya se ha consultado en varias
    versiones; esta es otra evaluación repetida, no una prueba independiente.**

    Todos los textos se codifican individualmente con encoders congelados;
    escaladores y clasificadores se ajustan solo a las filas de entrenamiento
    de cada etapa. No se usan IDs como variables ni etiquetas de test.

    **No se realiza ninguna submission.** El resultado se declara tal como salga,
    sin dar por logrado el 50 %. El test visible solo comprueba inferencia.
''')

previous = json.loads((DIRECTORY / 'dual_lora.ipynb').read_text())
setup = next(cell for cell in previous['cells'] if cell['cell_type'] == 'code')
code(''.join(setup['source']))

sources = {}
for name in ['style_embedding_expert.py', 'run_style_extension.py', 'predict_style_ensemble.py']:
    source = (DIRECTORY / name).read_text(encoding='utf-8')
    ast.parse(source)
    sources[name] = source
hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in sources.items()}
code('import json\n'
     'ROOT = Path("/kaggle/working/style_extension")\n'
     'CODE = ROOT / "code"\n'
     'CODE.mkdir(parents=True, exist_ok=True)\n'
     f'SOURCES = {sources!r}\n'
     'for name, source in SOURCES.items():\n'
     '    (CODE / name).write_text(source, encoding="utf-8")\n'
     f'(CODE / "source_hashes.json").write_text(json.dumps({hashes!r}, indent=2))\n')

code('''
    process = subprocess.Popen([sys.executable, "-u", str(CODE / "run_style_extension.py")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, env=os.environ.copy())
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait() != 0:
        raise RuntimeError("La ampliación no terminó. Consulta logs e informes guardados.")
''')

code('''
    import pandas as pd
    summary = json.loads((ROOT / "reports/run_summary.json").read_text())
    assert summary["status"] == "completed"
    result = summary["holdout"]
    display(pd.DataFrame([
        {"versión": "Dual LoRA", "accuracy": 0.34444444444444444},
        {"versión": "Ensemble v3", "accuracy": 0.43148148148148147},
        {"versión": "Extensión de estilo", "accuracy": result["accuracy"]},
    ]).set_index("versión").style.format("{:.2%}"))
    print("Objetivo 50 % alcanzado:", result["accuracy"] >= 0.5)
    print("Holdout histórico repetido; no es puntuación del leaderboard.")
    print("No se ha realizado ninguna submission.")
''')

markdown('''
    ## Inferencia offline

    `style_ensemble_manifest.json` referencia el ensemble base y los componentes
    de estilo seleccionados. Sus pesos, tokenizadores y clasificadores quedan
    guardados en las salidas de este notebook. La comprobación siguiente vuelve
    a cargar los artefactos con el acceso a Hugging Face desactivado y compara
    las predicciones con las calculadas durante el experimento.
''')

code('''
    offline_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, str(CODE / "predict_style_ensemble.py"),
                    "--artifact-dir", str(ROOT), "--input-csv", str(ROOT / "data/test.csv"),
                    "--output", str(ROOT / "reloaded_test_predictions.parquet")],
                    env=offline_env, check=True)
    pd.testing.assert_frame_equal(pd.read_parquet(ROOT / "test_predictions.parquet"),
                                  pd.read_parquet(ROOT / "reloaded_test_predictions.parquet"))
    print("Recarga offline verificada; no se ha realizado ninguna submission.")
''')

for index, cell in enumerate(cells):
    cell['id'] = f'style-extension-{index:02d}'
notebook = {'nbformat': 4, 'nbformat_minor': 5,
            'metadata': previous['metadata'], 'cells': cells}
(DIRECTORY / 'style_extension.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print(f'Built style extension: {len(cells)} cells; hashes={hashes}')
