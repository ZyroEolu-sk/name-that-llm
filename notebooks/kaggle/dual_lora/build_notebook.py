"""Build the private Kaggle notebook without running training or submitting."""

import ast
import hashlib
import json
from pathlib import Path
import textwrap

DIRECTORY = Path(__file__).resolve().parent
cells = []


def markdown(source):
    cells.append({'cell_type': 'markdown', 'metadata': {},
                  'source': textwrap.dedent(source).strip().splitlines(keepends=True)})


def code(source):
    source = textwrap.dedent(source).strip() + '\n'
    ast.parse(source)
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': source.splitlines(keepends=True)})


markdown('''
    # Name That LLM · entrenamiento privado mejorado

    Este notebook conserva la identidad **Name That LLM Dual LoRA Private**, pero
    sustituye los dos adaptadores DeBERTa por **ModernBERT-large y RoBERTa-large
    con ajuste completo**, combinables con TF-IDF, NB-SVM y dos modelos de estilo.

    La ejecución anterior obtuvo **34,44 % de accuracy y balanced accuracy** en
    540 textos de 30 prompts reservados; completó seis entrenamientos en 2,95 h.
    La nueva meta es **50 %**, que solo se declarará alcanzada si las métricas
    calculadas lo confirman. La métrica oficial es balanced accuracy.

    **No se realiza ninguna submission.** No se llama a la API de Kaggle desde
    este notebook. El test visible no tiene etiquetas y sus tres filas solo
    permiten verificar inferencia. Se guarda `test_predictions.parquet`.

    Se utilizan exclusivamente los datos oficiales y pesos preentrenados públicos.
    Las reglas permiten modelos públicos. Se mantiene Internet para entrenar y
    descargar las bases; este es un notebook privado de entrenamiento.

    ## Evaluación y mejoras

    - Mismos prompts de ajuste, selección y holdout que la versión anterior.
      `prompt_id` solo separa particiones; ni los IDs ni los prompts identificadores
      entran en los modelos. No se impone una etiqueta distinta por grupo.
    - Épocas y combinación se eligen solo en desarrollo. La búsqueda incluye
      modelos individuales para poder descartar componentes peores.
    - El holdout es una **evaluación histórica repetida**, no una prueba nueva.
      Se evalúa una configuración congelada, sin detener ni elegir épocas con él.
    - La curva de aprendizaje conserva su horizonte de 12 épocas al reentrenar;
      no se comprime hasta la época seleccionada.
    - Los dos modelos neuronales se ejecutan en paralelo, uno por GPU. Se usa
      FP16 nativo en T4, acumulación de gradientes y gradient checkpointing.
    - El modelo final se vuelve a entrenar con todo train. Se conservan pesos,
      tokenizadores, código de inferencia offline, métricas y predicciones.

    Presupuesto máximo: 8,5 horas después de preparar dependencias. Un fallo
    conserva los artefactos parciales y se informa como ejecución incompleta.
''')

code('''
    import os
    import sys
    import subprocess
    from pathlib import Path
    from importlib import metadata
    from packaging.version import Version

    os.environ.update({"TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HOME": "/kaggle/temp/huggingface",
                       "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                       "MKL_NUM_THREADS": "2"})
    torch_before = metadata.version("torch")
    constraint = Path("/tmp/attribution_v2_constraints.txt")
    constraint.write_text(f"torch=={torch_before}\\n", encoding="utf-8")
    requirements = ["transformers==4.57.6", "huggingface-hub==0.36.2",
                    "accelerate>=1.10,<2", "safetensors>=0.4.5,<1",
                    "scikit-learn==1.6.1", "pyarrow>=15", "joblib>=1.3,<2",
                    "librosa>=0.11,<0.12"]
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "--disable-pip-version-check", "--constraint", str(constraint),
                    *requirements], check=True)
    try:
        torchao = metadata.version("torchao")
    except metadata.PackageNotFoundError:
        torchao = None
    if torchao is not None and Version(torchao) < Version("0.16.0"):
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "--yes", "torchao"], check=True)
    assert metadata.version("torch") == torch_before
    print("Dependencias preparadas. PyTorch conservado:", torch_before)
''')

sources = {}
for name in ['train_expert.py', 'classical_expert.py', 'run_experiment.py', 'predict_ensemble.py',
             'split_reference.json']:
    source = (DIRECTORY / name).read_text(encoding='utf-8')
    if name.endswith('.py'):
        ast.parse(source)
    else:
        json.loads(source)
    sources[name] = source
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in sources.items()}
code(
    'import json\n'
    'ROOT = Path("/kaggle/working/attribution_v2")\n'
    'CODE = ROOT / "code"\n'
    'CODE.mkdir(parents=True, exist_ok=True)\n'
    f'SOURCES = {sources!r}\n'
    'for name, source in SOURCES.items():\n'
    '    (CODE / name).write_text(source, encoding="utf-8")\n'
    f'(CODE / "source_hashes.json").write_text(json.dumps({hashes!r}, indent=2))\n'
    'print("Código autónomo preparado:", list(SOURCES))\n'
)

markdown('''
    ## Entrenamiento y evaluación

    Los registros identifican la etapa y el modelo. `SELECTION_LOCKED` muestra
    la configuración elegida antes de evaluar; `HOLDOUT_RESULT` muestra el
    resultado de esa evaluación. `COMPLETED` confirma que también terminó
    el entrenamiento final. El 50 % de desarrollo no basta para declarar
    alcanzado el objetivo en el holdout.
''')

code('''
    process = subprocess.Popen([sys.executable, "-u", str(CODE / "run_experiment.py")],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, bufsize=1, env=os.environ.copy())
    for line in process.stdout:
        print(line, end="", flush=True)
    if process.wait() != 0:
        raise RuntimeError("El experimento no se completó. Consulta attribution_v2/logs y reports.")
''')

code('''
    import pandas as pd
    summary = json.loads((ROOT / "reports/run_summary.json").read_text())
    assert summary["status"] == "completed"
    result = summary["holdout"]
    display(pd.DataFrame([
        {"ejecución": "Dual LoRA anterior", "accuracy": 0.34444444444444444,
         "balanced_accuracy": 0.3444444444444444},
        {"ejecución": "Configuración nueva", "accuracy": result["accuracy"],
         "balanced_accuracy": result["balanced_accuracy"]},
    ]).set_index("ejecución").style.format("{:.2%}"))
    print("Objetivo 50 % en holdout:", result["accuracy_at_least_50_percent"])
    print("Evaluación histórica repetida; no es una puntuación del leaderboard.")
    print("Tiempo total:", round(summary["total_hours"], 2), "horas")
    print("No se ha realizado ninguna submission.")
''')

markdown('''
    ## Artefactos e inferencia offline

    En `attribution_v2/reports/` se conservan la separación de datos, los
    candidatos comparados, la configuración fijada, las métricas y la matriz
    de confusión. `ensemble_manifest.json` referencia los pesos finales.

    Para clasificar un CSV con columnas `id,text`, en un entorno con las mismas
    dependencias y sin Internet:

    ```bash
    python attribution_v2/code/predict_ensemble.py --artifact-dir attribution_v2 --input-csv textos.csv --output predicciones.parquet
    ```

    Esto solo guarda predicciones. No comunica nada a Kaggle ni realiza envíos.
''')

code('''
    offline_env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, str(CODE / "predict_ensemble.py"),
                    "--artifact-dir", str(ROOT), "--input-csv", str(ROOT / "data/test.csv"),
                    "--output", str(ROOT / "reloaded_test_predictions.parquet"),
                    "--batch-size", "4"], env=offline_env, check=True)
    original = pd.read_parquet(ROOT / "test_predictions.parquet")
    reloaded = pd.read_parquet(ROOT / "reloaded_test_predictions.parquet")
    pd.testing.assert_frame_equal(original, reloaded)
    print("Verificada la recarga offline del ensemble y sus predicciones.")
''')

notebook = {'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.13'}},
            'cells': cells}
for index, cell in enumerate(cells):
    cell['id'] = f'attribution-v2-{index:02d}'
(DIRECTORY / 'dual_lora.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n',
                                         encoding='utf-8')
print(f'Built {len(cells)} cells; source hashes: {hashes}')
