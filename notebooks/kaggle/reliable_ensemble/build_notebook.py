"""Package the new private Kaggle notebook; never execute its model cells locally."""
from pathlib import Path
import argparse
import ast
import json

import nbformat as nbf


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'target60'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-domain', action='store_true', help='Include only after the private SVC experiment completes')
    parser.add_argument('--domain-version', type=int, default=1)
    args = parser.parse_args()
    if args.domain_version < 1:
        parser.error('domain-version must be positive')
    sources = {name: (PREVIOUS / name).read_text() for name in
               ['train_svc.py', 'neural_inference.py', 'run_pipeline.py']}
    sources.update({name: (HERE / name).read_text() for name in
                    ['refine_pipeline.py', 'likelihood_refiner.py']})
    for name, source in sources.items():
        ast.parse(source, filename=name)
    previous = json.loads((PREVIOUS / 'target60.ipynb').read_text())
    runtime_setup = ''.join(previous['cells'][1]['source'])
    runtime_setup = 'from pathlib import Path\nassert Path("/kaggle/input").is_dir(), "Run only on Kaggle"\n' + runtime_setup
    intro = '''# Name That LLM · Reliable Ensemble · privado

Nueva implementación sobre **nuestro Target60 v5**, cuya submission 57571546
obtuvo **0,626 de balanced accuracy**. Ese es el control, no la puntuación de
este notebook. Todo entrenamiento, validación e inferencia se ejecuta en Kaggle.

## Cambios propios

1. La inclusión del SVC adaptado se declara explícitamente más abajo. El
   experimento CPU privado compara ponderaciones del dominio oficial y del
   corpus público en tres particiones por prompt. Solo se permite incluirlo
   si cumple el criterio prefijado; entonces se combina al 50 % con el anterior.
2. **ATLAS** aporta evidencia de probabilidad de tokens bajo los 18 autores.
   Su contribución varía suavemente con la incertidumbre del ensemble: para
   margen entre las dos primeras clases menor que 0,4, peso
   `0.18 * (1 - margen / 0.4)`. La mezcla previa a ATLAS conserva al menos el
   82 % del peso en cada texto, antes del balanceo global. Los pesos se fijaron
   antes de la submission; no se ajustaron
   con predicciones neuronales sobre sus propios datos de entrenamiento.
3. Se conserva el agrupamiento temático histórico. Un diagnóstico privado en
   prompts separados encontró que ampliarlo también reducía la precisión de
   los grupos; esa variante no se adopta. No se impone unicidad de autor por tema.

El presupuesto global es de ocho horas, con reserva de cinco minutos para
guardar los resultados. ATLAS procesa primero los textos de menor margen; si
alcanza el presupuesto, las filas restantes conservan la mezcla previa a ATLAS
antes del balanceo global. La máscara
y la cobertura real quedan registradas. Un error de carga o numérico detiene
la ejecución. Las tres filas visibles se procesan también con ATLAS.

## Alcance de la evidencia

La validación del nuevo SVC solo mide ese componente y reutiliza un corpus
público cuya independencia de prompts no puede certificarse por completo.
Los cinco checkpoints neuronales y ATLAS ya vieron los datos oficiales.
**No se declara validación independiente del ensemble completo.** La comparación
con 0,626 requiere una submission y su evaluación real por Kaggle.

Este notebook es privado y no tiene Internet. Produce `submission.parquet`;
la submission se realiza separadamente mediante la autorización del usuario.
No incorpora un notebook público completo ni replica su ensemble: reutiliza
nuestro control y recursos específicos con las atribuciones indicadas al final.
'''
    intro += ('\n**SVC adaptado activado en esta versión:** se adjunta el experimento terminado y se verifica su criterio de aceptación.\n'
              if args.with_domain else
              '\n**SVC adaptado desactivado en esta versión.** Esta candidata conserva exactamente el SVC histórico y añade únicamente el refinamiento ATLAS propio.\n')
    write_sources = (
        'import json\nROOT = Path("/kaggle/working/reliable_ensemble")\n'
        'CODE = ROOT / "code"\nCODE.mkdir(parents=True, exist_ok=True)\n'
        'SOURCES = ' + repr(sources) + '\n'
        'for name, source in SOURCES.items():\n'
        '    (CODE / name).write_text(source, encoding="utf-8")\n'
        'RESUME_MANIFEST = ' + repr(json.loads((PREVIOUS / 'resume_manifest.json').read_text())) + '\n'
        '(CODE / "resume_manifest.json").write_text(json.dumps(RESUME_MANIFEST, indent=2))\n'
        'print("Packaged sources:", list(SOURCES))\n'
    )
    run = '''command = [sys.executable, "-u", str(CODE / "refine_pipeline.py"), "--domain-share", "DOMAIN_SHARE"]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, bufsize=1)
for line in process.stdout:
    print(line, end="", flush=True)
if process.wait() != 0:
    raise RuntimeError("The ensemble failed; inspect the log before submitting.")
'''
    run = run.replace('DOMAIN_SHARE', '.5' if args.with_domain else '0')
    check = '''import numpy as np
import pandas as pd
summary = json.loads((ROOT / "run_summary.json").read_text())
assert summary["status"] == "complete" and summary["is_private"]
assert not summary["competition_submission_performed_by_notebook"]
if summary["rows"] == 3:
    assert summary["atlas"]["processed_rows"] == 3
    assert summary["atlas"]["artifacts_verified"]
submission = pd.read_parquet("/kaggle/working/submission.parquet")
assert list(submission.columns) == ["id", "model"]
assert len(submission) == summary["rows"] and submission.id.is_unique
display(submission)
print("Previous best public score:", summary["reference_public_score"])
print("New full-ensemble public score: pending Kaggle evaluation")
print("Domain SVC included:", summary["domain_component_used"])
domain = summary["domain_experiment"]
if domain is not None:
    display(pd.DataFrame([
        {"candidate": name, "mean_component_balanced_accuracy": item["mean_balanced_accuracy"],
         "gain_vs_control": item["mean_gain_vs_baseline"], "winning_splits": item["winning_splits"],
         "selected": name == domain["selected_candidate"]}
        for name, item in domain["comparison"].items()
    ]))
    print("These validation scores concern the SVC component, not the full ensemble.")
print("ATLAS processed rows:", summary["atlas"]["processed_rows"])
print("Run seconds:", summary["seconds"])
'''
    credits = '''## Fuentes y licencias

- Control propio: [Target60 v5](https://www.kaggle.com/code/kai0806dr/name-that-llm-target60-private-ensemble).
- Investigación propia: [validación del SVC](https://www.kaggle.com/code/kai0806dr/name-that-llm-private-domain-svc)
  y [diagnóstico de grupos](https://www.kaggle.com/code/kai0806dr/name-that-llm-private-calibration-audit).
- ATLAS: Joseph Adamski, [NTL ATLAS Qwen3 8B v1](https://www.kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1).
  Adaptadores y documentación **CC BY-SA 4.0**; biblioteca Python **Apache 2.0**.
  Se carga su biblioteca desde el dataset y se verifican los SHA256 del código,
  bundle, checkpoint y pesos. Idea: [ATLAS](https://arxiv.org/abs/2610.19583).
- Adaptadores Qwen14B, DeBERTa y corpus: Nishant Dahal,
  [NTL handwriting blend](https://www.kaggle.com/datasets/nishantdahal/ntl-handwriting-blend),
  **CC BY-SA 4.0**. El control propio atribuye su mezcla histórica a
  [mrpicklerick](https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1).
- Encoders complementarios: Nuri Dudak,
  [NTL Two-Stage Encoders](https://www.kaggle.com/datasets/nuridudak/ntl-two-stage-encoders),
  **Apache 2.0**; los corpus subyacentes conservan sus licencias.
- Qwen3-8B-Base, Qwen3-14B-Base y Qwen2.5-14B: Qwen team, Apache 2.0.
  DeBERTa-v3-large: Microsoft, MIT. Datos oficiales sujetos a las reglas del concurso.

Todos los nuevos notebooks y artefactos subidos por esta tarea son privados.
Los datasets públicos citados son entradas existentes de sus respectivos autores.
'''
    inherited = json.loads((PREVIOUS / 'source_credits.json').read_text())['inherited_markdown']
    credits += '\n### Atribuciones originales de las entradas del control\n\n' + inherited
    notebook = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell(intro), nbf.v4.new_code_cell(runtime_setup),
        nbf.v4.new_code_cell(write_sources), nbf.v4.new_code_cell(run),
        nbf.v4.new_code_cell(check), nbf.v4.new_markdown_cell(credits),
    ], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbf.validate(notebook)
    nbf.write(notebook, HERE / 'reliable_ensemble.ipynb')
    metadata = json.loads((PREVIOUS / 'kernel-metadata.json').read_text())
    metadata.update(id='kai0806dr/name-that-llm-reliable-private-ensemble',
                    title='Name That LLM Reliable Private Ensemble',
                    code_file='reliable_ensemble.ipynb', is_private=True,
                    enable_gpu=True, enable_internet=False)
    metadata['dataset_sources'].append('josephadamski91/ntl-atlas-qwen3-8b-v1')
    metadata['model_sources'].append('qwen-lm/qwen-3/Transformers/8b-base/1')
    if args.with_domain:
        metadata['kernel_sources'].append('kai0806dr/name-that-llm-private-domain-svc/' + str(args.domain_version))
    (HERE / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    assert metadata['is_private'] is True and metadata['enable_internet'] is False
    print('Packaged private notebook:', HERE / 'reliable_ensemble.ipynb')


if __name__ == '__main__':
    main()
