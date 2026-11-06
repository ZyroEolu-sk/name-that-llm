"""Build the fixed-weight, offline submission notebook without running it."""

import ast
import hashlib
import json
from pathlib import Path
import textwrap

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
reference = ROOT / 'outputs/kaggle_submission_20261023/reference/style_extension/style_ensemble_manifest.json'
manifest_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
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
    # Name That LLM · mejor ensemble, inferencia offline

    Inferencia con los pesos finales de **Name That LLM Dual LoRA Private v4**,
    también conservados por v6: 70 % del ensemble ModernBERT/RoBERTa/clasificadores
    clásicos y 30 % de StyleDistance con regresión logística.

    Resultado de referencia: **44,2593 % de accuracy y balanced accuracy** en
    un holdout histórico repetido de 540 textos. Esta cifra no es la puntuación
    del leaderboard. No se ajusta ningún modelo ni se seleccionan parámetros aquí.

    Internet está desactivado. Las dependencias y todos los pesos proceden de
    fuentes de datos adjuntas. Se lee exclusivamente el `test.csv` oficial que
    Kaggle proporcione en esta ejecución, incluidos todos los textos ocultos.
    El resultado se guarda como **`submission.parquet`**.
''')

code('''
    import os
    import sys
    import json
    import time
    import hashlib
    import subprocess
    from pathlib import Path
    from importlib import metadata
    from packaging.version import Version

    STARTED = time.time()
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1", "USE_TF": "0", "USE_FLAX": "0",
                       "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
                       "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    input_root = Path("/kaggle/input")
    wheel_directories = sorted({p.parent for p in input_root.rglob("transformers-4.57.6-*.whl")})
    if len(wheel_directories) != 1:
        raise RuntimeError(f"Expected exactly one attached offline wheelhouse: {wheel_directories}")
    wheelhouse = wheel_directories[0]
    runtime = json.loads((wheelhouse.parent / "runtime_manifest.json").read_text())
    assert runtime["status"] == "completed"
    for filename, expected in runtime["wheels"].items():
        assert hashlib.sha256((wheelhouse / filename).read_bytes()).hexdigest() == expected["sha256"]
    core_before = {name: metadata.version(name) for name in ("torch", "numpy")}
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
                    "--no-index", "--find-links", str(wheelhouse), "--no-deps",
                    "--requirement", str(wheelhouse / "requirements.txt")], check=True)
    try:
        torchao = metadata.version("torchao")
    except metadata.PackageNotFoundError:
        torchao = None
    if torchao is not None and Version(torchao) < Version("0.16.0"):
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "--quiet", "--yes", "torchao"], check=True)
    assert {name: metadata.version(name) for name in core_before} == core_before
    for requirement in runtime["requirements"]:
        name, expected = requirement.split("==", 1)
        assert metadata.version(name) == expected
    PACKAGES = {name: metadata.version(name) for name in runtime["packages"]}
    print("Offline environment ready:", PACKAGES)
''')

code(f'''
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This inference notebook expects a Kaggle GPU.")
    candidates = [input_root / "name-that-llm" / "test.csv",
                  input_root / "competitions" / "name-that-llm" / "test.csv"]
    official_tests = [path for path in candidates if path.is_file()]
    if len(official_tests) != 1:
        raise RuntimeError(f"Expected exactly one official competition test.csv: {{official_tests}}")
    test_path = official_tests[0]
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False, usecols=["id", "text"])
    assert len(test) > 0 and test.id.is_unique
    assert test.id.str.strip().ne("").all() and test.text.str.strip().ne("").all()

    manifests = [path for path in input_root.rglob("style_ensemble_manifest.json")
                 if hashlib.sha256(path.read_bytes()).hexdigest() == {manifest_sha!r}]
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one artifact matching the best ensemble hash: {{manifests}}")
    manifest_path = manifests[0]
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == {manifest_sha!r}
    artifact = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    assert manifest["weights"] == {{"base": 0.7, "styledistance": 0.3}}
    assert len(manifest["classes"]) == 18
    output = Path("/kaggle/working/submission.parquet")
    print(f"Predicting {{len(test)}} official test rows using {{artifact}}", flush=True)
    subprocess.run([sys.executable, "-u", str(artifact / "code/predict_style_ensemble.py"),
                    "--artifact-dir", str(artifact), "--input-csv", str(test_path),
                    "--output", str(output), "--batch-size", "4"],
                    env=os.environ.copy(), check=True)
''')

code('''
    prediction = pd.read_parquet(output)
    assert prediction.columns.tolist() == ["id", "model"]
    assert len(prediction) == len(test) and prediction.id.is_unique
    assert prediction.id.tolist() == test.id.tolist()
    assert not prediction.isna().any().any()
    assert set(prediction.model).issubset(manifest["classes"])

    report = {"status": "completed", "test_path": str(test_path), "rows": len(test),
              "classes": manifest["classes"], "weights": manifest["weights"],
              "artifact_path": str(artifact), "model_source_version": 6, "best_ensemble_version": 4,
              "model_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "submission_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
              "cached_test_predictions_used": False, "training_performed": False,
              "network_required": False, "packages": PACKAGES,
              "seconds": time.time() - STARTED}
    Path("/kaggle/working/inference_summary.json").write_text(json.dumps(report, indent=2))
    display(prediction.head())
    print(f"submission.parquet ready: {len(prediction)} rows, validated; {report['seconds']:.1f}s")
''')

for index, cell in enumerate(cells):
    cell['id'] = f'offline-submission-{index:02d}'
notebook = {'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.13'}}, 'cells': cells}
(DIRECTORY / 'inference.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n')
print(f'Built {len(cells)} cells; fixed model manifest SHA256 {manifest_sha}')
