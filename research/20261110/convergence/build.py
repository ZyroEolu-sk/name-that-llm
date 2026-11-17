from pathlib import Path
import ast,hashlib,json,datetime
import nbformat as nb
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
existing=ROOT/'reports/convergence_execution_20261110.json'
if existing.exists() and json.loads(existing.read_text()).get('status') != 'prepared_not_launched':
 raise RuntimeError('Campaign already launched; use execute_queue.py to resume, not build.py.')
source=(ROOT/'research/20261109/augmentation_kimi/core.py').read_text()
core=source[:source.index('def fit_arm(')]
start=source.index('# Augmentation replaces microbatches;')
end=source.index('def initialize_comparison():',start)
core+=source[start:end]
core+='\nfrom IPython.display import display, Markdown\nimport matplotlib.pyplot as plt\n'
engine=(HERE/'engine.py').read_text()
core_sha=hashlib.sha256(core.encode()).hexdigest();engine_sha=hashlib.sha256(engine.encode()).hexdigest()
(HERE/'embedded_core.py').write_text(core)
setting=f"CORE_SHA256={core_sha!r}\nENGINE_SHA256={engine_sha!r}\n"
ARM_NAMES={'control':'Modelo base ModernBERT','style':'Rama estilométrica','memory':'Rama estilométrica y memoria','triplet':'Siamesa con negativos difíciles','cnn':'CNN sobre embeddings','conv_transformer':'CNN y atención','subspace':'Proyección de subespacio'}
FILES={'control':'modelo_base','style':'stylometry_tfidf','memory':'style_memory','triplet':'siamese_hard_negatives','cnn':'cnn_embeddings','conv_transformer':'conv_transformer','subspace':'prompt_subspace'}
conditions=['originals','augmentation_5512']
# Remote originals: all seven arms for one seed on the same device. Other conditions stay local.
jobs=[dict(condition=c,arm=a,seed=s,host='kaggle' if c=='originals' and s in [42,43] else 'local') for s in [42,43,44] for c in conditions for a in ARM_NAMES]
jobs += [dict(condition=c,arm='control',seed=s,host='local') for s in [42,43,44] for c in ['matched_repeated_originals','all_splices']]
for j in jobs:
 j['notebook']='notebooks/convergencia/'+('mezclas_originales' if j['condition'] in ['all_splices','matched_repeated_originals'] else FILES[j['arm']])+'.ipynb'
 j['status']='prepared'
plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='prepared_not_launched',jobs=jobs,total=48,
 core_sha256=core_sha,engine_sha256=engine_sha,local_fits=34,remote_fits=14,
 remote_payload='Self-contained notebooks, official competition input and public pretrained ModernBERT only. No private generated rows, credentials or trained local weights.',
 comparisons='Every within-condition idea/control comparison uses the same seed host. Cross-condition augmentation comparisons for seeds 42/43 span hosts and possibly precision; record that limitation.',
 estimate_hours=[18,40],estimate_status='provisional; availability and actual development plateau determine runtime')
common_md='''## Protocolo de entrenamiento hasta meseta

Se conservan el backbone ModernBERT-base, los parámetros entrenables, las pérdidas y las particiones históricas: **1.727 originales de ajuste, 432 de desarrollo y 540 de reserva**, sin prompts compartidos. Las mezclas y generaciones entran solo en ajuste. Los checkpoints y la parada se eligen exclusivamente con desarrollo. La reserva ya fue consultada en investigación: el resultado sigue siendo exploratorio.

Evaluación cada **60 pasos**; mínimo **600 pasos**, o **5.179** para recorrer todas las mezclas. Una mejora de más de **0,002 BA** reinicia la paciencia de **8 evaluaciones**. Cuando se agota, la LR se divide por dos. Tras **tres reducciones** y otra paciencia agotada se declara **meseta de desarrollo**. Calentamiento de 60 pasos y LR inicial 2e-5 en backbone / 1e-4 en cabezas. Se guarda siempre la mayor BA observada, con desempate por menor CE, incluso si una mejora pequeña no reinicia la paciencia.

Los límites operativos son 12.000 pasos por ajuste ordinario y 20.716 en mezclas. Alcanzarlos sin meseta se etiqueta `max_budget_not_converged`: **no es convergencia** y conserva el estado reanudable. No se promete un máximo global ni se eligen hiperparámetros mirando la reserva. El presupuesto anterior de 300 pasos queda intacto.

Tres semillas 42/43/44, cuatro escenarios de datos en cada arquitectura; control y mezclas añaden seis ajustes. El pool anterior tiene 2.837 textos y 25 % de microbatches aumentados; el ampliado 5.512 y 50 %, con y sin Kimi ×2. Se preservan esos cambios conjuntos. La pérdida focal sigue siendo una idea no implementada.

Cada checkpoint reanudable conserva modelo, optimizador, RNG, posición de muestreo y estado de la política. Los ajustes completos conservan pesos elegidos, curvas, predicciones y hashes. La implementación completa está en las celdas siguientes. Un lanzador solo ejecuta el notebook; no contiene lógica de entrenamiento.

**Paralelización:** Kaggle recibe los siete brazos con originales de las semillas 42/43; local ejecuta los otros 34 ajustes. Dentro de una condición y semilla, control e ideas comparten host. BF16 se usa donde está disponible y FP32 en los demás casos: las comparaciones de augmentation entre hosts deben conservar esta limitación, además de la variación de entrenamiento. No se suben los lotes privados. Los resultados remotos se importan verificando protocolos y hashes.
'''
setup='''# Solo necesario en Kaggle; el entorno local ya está preparado.
import os, subprocess, sys
os.environ.setdefault('USE_TF','0');os.environ.setdefault('USE_FLAX','0')
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
if os.path.isdir('/kaggle/working'):
    subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.57.6','huggingface-hub==0.36.2','tokenizers==0.22.2'],check=True)
'''
def make(title,selected,remote=False):
 cells=[nb.v4.new_markdown_cell('# '+title+' — hasta meseta de desarrollo\n\nExperimento autorizado el 10 de noviembre de 2026. No contiene métricas inventadas. Ejecutar el entrenamiento tiene coste de cómputo.'),nb.v4.new_markdown_cell(common_md),nb.v4.new_code_cell(setup),nb.v4.new_markdown_cell('## Arquitecturas, características y muestreo\n\nCopia identificada del código de los experimentos previos, conservando todas las pérdidas y capas.'),nb.v4.new_code_cell(core),nb.v4.new_markdown_cell('## Parada, checkpoints, entrenamiento y evaluación'),nb.v4.new_code_cell(setting+engine)]
 if remote:
  for j in selected:
   job={k:j[k] for k in ['condition','arm','seed']}
   cells += [nb.v4.new_markdown_cell('## '+ARM_NAMES[j['arm']]+f" — semilla {j['seed']}"),nb.v4.new_code_cell('notebook_run('+repr([job])+')')]
 else:
  default=[{k:j[k] for k in ['condition','arm','seed']} for j in selected]
  cells += [nb.v4.new_markdown_cell('## Ejecutar los trabajos asignados\n\n`NTL_JOB_JSON` permite que la cola ejecute una sola condición y semilla. Sin esa variable, se recorren los trabajos locales de este notebook; los completos se verifican y reutilizan.'),nb.v4.new_code_cell('JOBS = json.loads(os.environ["NTL_JOB_JSON"]) if os.environ.get("NTL_JOB_JSON") else '+repr(default)+'\nnotebook_run(JOBS)')]
 cells += [nb.v4.new_markdown_cell('## Accuracy base y con la idea\n\nLa tabla muestra cada semilla y la media disponible. Las medias con menos de tres semillas son parciales. Comparar la misma condición; las curvas se consultan por ajuste.'),nb.v4.new_code_cell('show_convergence_results()'),nb.v4.new_code_cell('''histories=list(CAMPAIGN.glob('*/*/history.json'))
if histories:
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for path in histories:
        h=pd.DataFrame(json.loads(path.read_text()));label='/'.join(path.parts[-3:-1])
        axes[0].plot(h.step,h.dev_ba*100,label=label)
        axes[1].plot(h.step,h.train_loss,label=label)
    axes[0].set(xlabel='Pasos',ylabel='Balanced accuracy de desarrollo (%)')
    axes[1].set(xlabel='Pasos',ylabel='Pérdida de entrenamiento')
    if len(histories)<=12:axes[0].legend(fontsize=6)
    plt.show()
''')]
 n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3' if remote else 'ntl-modernbert-common','display_name':'Python 3' if remote else 'NTL ModernBERT','language':'python'},'name_that_llm':{'campaign':'ideas_convergence_v1','core_sha256':core_sha,'engine_sha256':engine_sha,'status':'prepared'}})
 return n
for arm,stem in FILES.items():
 selected=[j for j in jobs if j['arm']==arm and j['condition'] in conditions and j['host']=='local']
 nb.write(make(ARM_NAMES[arm],selected),ROOT/f'notebooks/convergencia/{stem}.ipynb')
nb.write(make('Mezclas de originales y su control',[j for j in jobs if j['condition'] not in conditions]),ROOT/'notebooks/convergencia/mezclas_originales.ipynb')
for seed in [42,43]:
 d=ROOT/f'notebooks/kaggle/convergence_originals_seed{seed}';d.mkdir(parents=True,exist_ok=True)
 nb.write(make(f'ModernBERT: base y seis ideas — originales, semilla {seed}',[j for j in jobs if j['host']=='kaggle' and j['seed']==seed],True),d/'train.ipynb')
 meta=dict(id=f'shengkaizhu/ntl-convergence-originals-seed-{seed}-v1',title=f'NTL Convergence Originals Seed {seed} v1',code_file='train.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,competition_sources=['name-that-llm'],dataset_sources=[],kernel_sources=[],model_sources=[],machine_shape='NvidiaTeslaT4')
 (d/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
(ROOT/'reports/convergence_execution_20261110.json').write_text(json.dumps(plan,indent=2)+'\n')
print('Created 8 local notebooks, 2 remote notebooks, 48 assigned fits.',core_sha,engine_sha)
