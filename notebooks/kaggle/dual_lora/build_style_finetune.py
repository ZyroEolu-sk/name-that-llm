"""Build the final supervised style experiment, reusing completed version 4."""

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
    # Name That LLM · ajuste supervisado del estilo

    Resultados anteriores en el mismo holdout histórico:

    | Configuración | Accuracy / balanced accuracy |
    | --- | ---: |
    | Dual LoRA original | 34,44 % |
    | ModernBERT + RoBERTa + clasificadores clásicos, v3 | 43,15 % |
    | Ensemble anterior + StyleDistance congelado, v4 | 44,26 % |

    El objetivo sigue siendo **50 %**; todavía no se había alcanzado en las
    versiones anteriores. Esta prueba añade dos ajustes supervisados de
    StyleDistance, con media enmascarada de tokens, dropout y tasas de aprendizaje
    moderadas. Uno usa clasificación habitual y el otro agrupa las respuestas
    de entrenamiento por prompt y añade una pérdida que distingue al autor
    entre respuestas al mismo contenido.

    Los grupos se utilizan **solo durante entrenamiento**. En inferencia cada
    texto se clasifica individualmente; no se necesita `prompt_id`, no se usan
    los IDs como variables y no se impone una etiqueta diferente por grupo.

    La versión 4 completa se adjunta como fuente privada fijada por versión.
    Épocas y mezcla se eligen solo en desarrollo, entre 13 combinaciones
    prefijadas que incluyen conservar íntegramente la versión 4. Después se
    reentrena la configuración fijada y se evalúa el holdout.

    **El holdout es histórico y se ha reutilizado en varios experimentos.**
    Sus cifras son una evaluación repetida, no una prueba independiente ni
    una puntuación del leaderboard. No se declara logrado el 50 % sin medirlo.

    **No se realiza ninguna submission.** Solo se guardan modelos, informes y
    `test_predictions.parquet`, con una comprobación posterior de carga offline.
''')

previous = json.loads((DIRECTORY / 'dual_lora.ipynb').read_text())
code(''.join(next(cell for cell in previous['cells'] if cell['cell_type'] == 'code')['source']))

sources = {}
for name in ['train_style_expert.py', 'run_style_finetune.py', 'predict_finetune_ensemble.py']:
    source = (DIRECTORY / name).read_text(encoding='utf-8')
    ast.parse(source)
    sources[name] = source
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
code('import json\n'
     'ROOT = Path("/kaggle/working/style_finetune")\n'
     'CODE = ROOT / "code"\n'
     'CODE.mkdir(parents=True, exist_ok=True)\n'
     f'SOURCES = {sources!r}\n'
     'for name, source in SOURCES.items():\n'
     '    (CODE / name).write_text(source, encoding="utf-8")\n'
     f'(CODE / "source_hashes.json").write_text(json.dumps({hashes!r}, indent=2))\n')

code('''
    process = subprocess.Popen([sys.executable, "-u", str(CODE / "run_style_finetune.py")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, env=os.environ.copy())
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait() != 0:
        raise RuntimeError("El experimento no terminó. Consulta sus logs e informes.")
''')

code('''
    import pandas as pd
    summary = json.loads((ROOT / "reports/run_summary.json").read_text())
    assert summary["status"] == "completed"
    result = summary["holdout"]
    display(pd.DataFrame([
        {"versión": "Dual LoRA", "accuracy": 186 / 540},
        {"versión": "Ensemble v3", "accuracy": 233 / 540},
        {"versión": "Estilo congelado v4", "accuracy": 239 / 540},
        {"versión": "Configuración final seleccionada", "accuracy": result["accuracy"]},
    ]).set_index("versión").style.format("{:.2%}"))
    print("Objetivo 50 % alcanzado:", result["accuracy"] >= 0.5)
    print("Evaluación histórica repetida; no es una puntuación del leaderboard.")
    print("No se ha realizado ninguna submission.")
''')

markdown('''
    ## Comprobación offline

    `finetune_ensemble_manifest.json` referencia los modelos seleccionados,
    incluidos los componentes conservados de versiones anteriores. Los pesos,
    tokenizadores y clasificadores están en las salidas de esta versión.

    El comando de inferencia es `python code/predict_finetune_ensemble.py
    --artifact-dir CARPETA --input-csv textos.csv --output predicciones.parquet`.
    La celda siguiente comprueba la recarga sin acceso a Hugging Face.
''')

code('''
    offline_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, str(CODE / "predict_finetune_ensemble.py"),
                    "--artifact-dir", str(ROOT), "--input-csv", str(ROOT / "data/test.csv"),
                    "--output", str(ROOT / "reloaded_test_predictions.parquet")],
                    env=offline_env, check=True)
    pd.testing.assert_frame_equal(pd.read_parquet(ROOT / "test_predictions.parquet"),
                                  pd.read_parquet(ROOT / "reloaded_test_predictions.parquet"))
    print("Recarga offline verificada; no se ha realizado ninguna submission.")
''')

for index, cell in enumerate(cells):
    cell['id'] = f'style-finetune-{index:02d}'
notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': previous['metadata'], 'cells': cells}
(DIRECTORY / 'style_finetune.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
print(f'Built supervised style experiment: {len(cells)} cells; hashes={hashes}')
