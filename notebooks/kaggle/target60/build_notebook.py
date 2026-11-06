"""Build the private, offline competition notebook from reviewed local sources."""
from pathlib import Path
import json

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def main():
    sources = {name: (HERE / name).read_text() for name in
               ['train_svc.py', 'neural_inference.py', 'run_pipeline.py']}
    intro = '''# Name That LLM · Target60 · entrenamiento y ensemble privado

Este notebook entrena un nuevo **SVC con cuatro representaciones TF-IDF**, usando
las **2.699 filas oficiales** de Name That LLM y los 75.783 textos de un corpus
público. Lo combina con cinco modelos especializados ya entrenados: Qwen3-14B,
Qwen2.5-14B, DeBERTa-v3-large, ModernBERT y Desklib.

La configuración reproduce la receta pública de [mrpicklerick, 0.627](https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1),
basada en [Nishant Dahal](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two)
y los encoders de [Nuri Dudak](https://www.kaggle.com/datasets/nuridudak/ntl-two-stage-encoders).
**62,7 % es la referencia publicada por otro autor, no una puntuación obtenida por
este notebook.** La referencia privada anterior de esta cuenta fue 41,6 %.

## Qué se entrena y qué se evalúa

- Se entrena y guarda el SVC; los pesos neuronales públicos se reutilizan.
- Se mide el SVC por separado en un 20 % de prompts oficiales excluidos de su
  entrenamiento. Para esta comprobación se eliminan del corpus público los textos
  con similitud de contenido ≥0,30 respecto de cualquier texto oficial. El filtro
  reduce contaminación, pero no certifica la independencia de los prompts externos.
- Los checkpoints neuronales públicos han visto todo el entrenamiento oficial.
  Por ello **no se presenta una validación independiente del ensemble completo**.
- El objetivo propio de superar 60 % sigue sin verificarse hasta una evaluación
  autorizada de Kaggle. La métrica del concurso es **balanced accuracy**.
- La ejecución procesa también las tres filas de ejemplo con todos los modelos,
  guarda sus scores y verifica la recarga del clasificador. No usa predicciones ficticias.
- Este notebook **no realiza una submission**. La conexión a Internet está desactivada.

La versión 1 completó el entrenamiento del SVC y las predicciones de ambos Qwen,
pero se detuvo al cargar un tokenizer de DeBERTa guardado con una versión posterior
de Transformers. Esta versión corrige esa compatibilidad y recupera los artefactos
completos de la versión 1, verificando sus hashes. Los scores de Qwen solo se recuperan
si el CSV es exactamente el mismo; un test diferente se procesa de nuevo por completo.

## Configuración fijada

Se combinan log-probabilidades: SVC 1,00; Qwen3 0,40; Qwen2.5 0,20;
DeBERTa 0,25; ModernBERT 0,30; Desklib 0,05. Las dos cabezas centradas tienen
peso 0,10 cada una cuando existen agrupaciones temáticas apropiadas. Se conserva
el balanceo Sinkhorn de la receta para lotes de al menos 50 textos; es una hipótesis
heredada, no información sobre las etiquetas ocultas. No se usan reglas tipográficas.
'''
    setup = '''import os
import sys
import subprocess
from pathlib import Path
from importlib import metadata
from packaging.version import Version

os.environ.update({"TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "2",
                   "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                   "PYTHONUNBUFFERED": "1"})
before = {name: metadata.version(name) for name in ["torch", "numpy"]}
wheels = list(Path("/kaggle/input").rglob("transformers-4.57.6-py3-none-any.whl"))
assert len(wheels) == 1, wheels
requirements = ["transformers==4.57.6", "huggingface-hub==0.36.2",
                "tokenizers==0.22.2", "scikit-learn==1.6.1", "joblib==1.6.0", "librosa==0.11.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                "--no-index", "--find-links", str(wheels[0].parent), "--no-deps", *requirements], check=True)
try:
    incompatible_torchao = Version(metadata.version("torchao")) < Version("0.16.0")
except metadata.PackageNotFoundError:
    incompatible_torchao = False
if incompatible_torchao:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "--yes", "torchao"], check=True)
assert {name: metadata.version(name) for name in before} == before
import torch
assert torch.cuda.device_count() >= 2, "This recipe requires the two-T4 Kaggle accelerator."
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
print("Offline runtime ready:", before, "GPUs:", torch.cuda.device_count())
'''
    credits = '''## Procedencia y licencias

- Receta de ensemble: [mrpicklerick](https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1),
  a partir de [Nishant Dahal](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two).
- Adaptadores, DeBERTa y corpus: [NTL two-stage LoRA part two](https://www.kaggle.com/datasets/nishantdahal/ntl-handwriting-blend),
  **CC BY-SA 4.0**. Se conservan las atribuciones de los corpus originales más abajo.
- Encoders complementarios: [Nuri Dudak, NTL Two-Stage Encoders](https://www.kaggle.com/datasets/nuridudak/ntl-two-stage-encoders),
  **Apache 2.0**; los datos subyacentes conservan sus licencias.
- Modelos base: Qwen3-14B-Base y Qwen2.5-14B, Qwen team, Apache 2.0;
  DeBERTa-v3-large, Microsoft, MIT. Los checkpoints conservan sus metadatos originales.
- Datos oficiales: [Name That LLM](https://www.kaggle.com/competitions/name-that-llm/data),
  sujetos a las reglas de la competición.

Este notebook mantiene su visibilidad privada. Si se redistribuyen los artefactos
derivados, deben conservarse las atribuciones y las condiciones de sus fuentes.
'''
    inherited = json.loads((HERE / 'source_credits.json').read_text())
    credits += '\n### Atribuciones originales del corpus y la receta\n\n'
    credits += inherited['inherited_markdown'].replace('## Credits', '')
    cells = [nbf.v4.new_markdown_cell(intro), nbf.v4.new_code_cell(setup)]
    cells.append(nbf.v4.new_code_cell('import json\nROOT = Path("/kaggle/working/target60")\nCODE = ROOT / "code"\nCODE.mkdir(parents=True, exist_ok=True)\nSOURCES = ' + repr(sources) + '\nfor name, source in SOURCES.items():\n    (CODE / name).write_text(source, encoding="utf-8")\nRESUME_MANIFEST = ' + repr(json.loads((HERE / 'resume_manifest.json').read_text())) + '\n(CODE / "resume_manifest.json").write_text(json.dumps(RESUME_MANIFEST, indent=2))\nprint("Reviewed source files:", list(SOURCES))\n'))
    cells.append(nbf.v4.new_code_cell('''previous_reports = list(Path("/kaggle/input").rglob("svc_report.json"))
assert len(previous_reports) == 1, previous_reports
resume_root = previous_reports[0].parent
if resume_root.name == "svc":
    resume_root = resume_root.parent
command = [sys.executable, "-u", str(CODE / "run_pipeline.py"), "--validate-svc", "--resume-root", str(resume_root)]
process = subprocess.Popen(command,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in process.stdout:
    print(line, end="", flush=True)
if process.wait() != 0:
    raise RuntimeError("El entrenamiento o algún miembro del ensemble falló; consultar el log.")
'''))
    cells.append(nbf.v4.new_code_cell('''import pandas as pd
import shutil
summary = json.loads((ROOT / "run_summary.json").read_text())
assert summary["status"] == "completed" and not summary["competition_submission_performed"]
shutil.copy2(ROOT / "predictions.parquet", Path("/kaggle/working/submission.parquet"))
display(pd.DataFrame([
    {"medición": "Mejor submission histórica de esta cuenta", "balanced_accuracy": .416, "procedencia": "Leaderboard histórico"},
    {"medición": "Nuevo SVC: validación por prompt", "balanced_accuracy": summary["svc"]["svc_component_validation"]["balanced_accuracy"], "procedencia": "Medido en versión 1; recuperado y verificado; solo SVC"},
    {"medición": "Receta pública de referencia", "balanced_accuracy": .627, "procedencia": "Puntuación reportada por otro autor"},
    {"medición": "Este ensemble completo", "balanced_accuracy": None, "procedencia": "Pendiente de evaluación autorizada de Kaggle"},
]))
display(pd.read_parquet(ROOT / "predictions.parquet"))
print("Clasificador entrenado:", ROOT / "svc/svc_model.joblib")
print("Informe y procedencia:", ROOT / "run_summary.json")
print("Archivo preparado para evaluación:", "/kaggle/working/submission.parquet")
print("Objetivo propio >60 % verificado:", summary["target_verified"])
print("Submission realizada:", summary["competition_submission_performed"])
'''))
    cells.append(nbf.v4.new_markdown_cell(credits))
    notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbf.validate(notebook)
    nbf.write(notebook, HERE / 'target60.ipynb')
    metadata = {
        'id': 'kai0806dr/name-that-llm-target60-private-ensemble',
        'title': 'Name That LLM Target60 Private Ensemble',
        'code_file': 'target60.ipynb', 'language': 'python', 'kernel_type': 'notebook',
        'is_private': True, 'enable_gpu': True, 'enable_internet': False,
        'machine_shape': 'NvidiaTeslaT4',
        'docker_image': 'gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435',
        'dataset_sources': ['nishantdahal/ntl-handwriting-blend', 'nuridudak/ntl-two-stage-encoders',
                            'kai0806dr/name-that-llm-target60-trained-artifacts'],
        'competition_sources': ['name-that-llm'],
        'kernel_sources': ['kai0806dr/name-that-llm-offline-runtime/1'],
        'model_sources': ['qwen-lm/qwen-3/Transformers/14b-base/1',
                          'qwen-lm/qwen2.5/Transformers/14b/1'],
    }
    (HERE / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Built', HERE / 'target60.ipynb')


if __name__ == '__main__':
    main()
