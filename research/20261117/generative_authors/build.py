from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[3];SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/generative_authors_v1'
assert not (OUT/'launch.json').exists() and not (OUT/'state.json').exists(),'Do not rebuild after launching'
core=(SOURCE/'core.py').read_text();compile(core,str(SOURCE/'core.py'),'exec')
book=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='ml (venv)',language='python',name='ml'),language_info=dict(name='python')),cells=[])
def cell(kind,id,text):
 c=dict(cell_type=kind,id=id,metadata={},source=text.splitlines(keepends=True))
 if kind=='code':c.update(execution_count=None,outputs=[])
 book['cells'].append(c)
cell('markdown','description',"""# Clasificación generativa: un adaptador Qwen por autor

18 adaptadores independientes, incluidos GLM5.3 y GLM5.3Flash, sobre Qwen3-8B Base completo NF4.
Cada adaptador aprende únicamente los originales FIT de su autor. No son los18 modelos originales
ni se contactan sus servicios: son18 especialistas entrenados sobre la misma base Qwen.
Piloto de3 épocas por autor, batch efectivo4, LoRA r8. Base compartida; un adaptador en GPU cada vez.

La entrada es `text`; `model` determina qué adaptador se entrena. La pérdida predice el token siguiente.
Al clasificar se puntúa el MISMO texto con los18 especialistas y se elige la mayor log-probabilidad
media por token. No se generan respuestas nuevas ni se utiliza el autor conocido en la inferencia.

Particiones por prompt:1727 FIT/432 DEV/540 reserva. Se selecciona la época por NLL DEV
de cada autor; las18 selecciones quedan selladas antes de puntuar la reserva. Accuracy/BA y
métricas por autor se calculan sobre las18 clases. Reserva histórica: resultado exploratorio.
No se incorpora augmentation vivo. No hay ampliación, descarga ni cambio de backbone automáticos.

RUN_TRAINING=False por defecto. La ejecución orquestada espera a resolver la prueba sin GLM
y respeta el lock global GPU y Solar. El preflight GPU debe pasar antes de los18 ajustes.
""")
cell('code','settings',"RUN_TRAINING = globals().get('RUN_TRAINING', False)\n")
cell('code','definitions',core)
cell('code','inspect',"print('Base:', json.loads((OUT/'protocol.json').read_text())['base']['repo'])\nif (OUT/'cpu_checks.json').exists():\n    print(pd.DataFrame.from_dict(json.loads((OUT/'cpu_checks.json').read_text())['fit_rows_by_author'], orient='index', columns=['originales FIT']))\n")
cell('code','run',"if RUN_TRAINING:\n    result = run(preflight_only=globals().get('PREFLIGHT_ONLY', False))\nelse:\n    print('Entrenamiento desactivado. Se pueden revisar el código y los resultados guardados.')\n")
cell('code','results',"if (OUT/'results.json').exists():\n    print((OUT/'results.json').read_text())\nelif (OUT/'state.json').exists():\n    print((OUT/'state.json').read_text())\n")
p=ROOT/'notebooks/convergencia/qwen_generativo_por_autor.ipynb';p.write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n')
files=[SOURCE/n for n in ['core.py','prepare.py','execute.py','check.py','build.py']]+[p]
(SOURCE/'build_manifest.json').write_text(json.dumps({'files_sha256':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}},indent=2)+'\n')
print(p)
