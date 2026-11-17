import ast,json
from pathlib import Path
root=Path(__file__).resolve().parents[3]; here=Path(__file__).parent
source=(here/'core.py').read_text(); lines=source.splitlines(True); tree=ast.parse(source)
starts=[0]+[min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1 for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
starts=sorted(set(starts)); chunks=[''.join(lines[a:b]) for a,b in zip(starts,starts[1:]+[len(lines)])]
assert ''.join(chunks)==source
cells=[]
def cell(kind,s,id,**meta):
    c=dict(cell_type=kind,source=s.splitlines(True),id=id,metadata=meta)
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
cell('markdown',"""# Boosting neuronal secuencial sobre ModernBERT congelado

## Pregunta y autorización
El usuario pidió probar un ensemble donde cada modelo aprende a corregir los anteriores y obtener su resultado de test, o enviarlo al concurso. Este piloto mide la reserva local histórica: no es el test oculto de Kaggle.

## Método
Se reutiliza la cabeza FC del promedio de última capa del control textual, seleccionada por desarrollo. Cuatro correctores neuronales d→128→64→18 se entrenan sucesivamente con CE(F_anterior + 0,25·h_nueva, y). Los componentes anteriores quedan congelados. La salida de cada corrector se inicia en cero. El gradiente respecto a los logits es proporcional a probabilidad−etiqueta; se optimiza el nuevo corrector contra la pérdida conjunta, no una regresión fija a residuos. Es boosting neuronal aditivo por etapas, no AdaBoost ni un promedio de modelos independientes. No se reentrenan cuatro LLM: comparten el encoder congelado.

Entradas alternas: medias de capas 19–22 concatenadas, rasgos explícitos de estilo, y repetición de esas dos vistas con otra inicialización de etapa. Comparador: cuatro cabezas independientes con las mismas entradas, semillas y arquitectura, entrenadas con CE propia y promediadas aritméticamente con la base. Mismo presupuesto máximo; el early stopping y la escala del objetivo pueden producir costes diferentes. Semillas 45–48 identifican miembros, no repeticiones estadísticas.

## Datos y selección
1.727 ajuste, 432 desarrollo, 540 reserva; separados por prompt. Caché y encoder de PCA ModernBERT verificados por hashes. Escaladores solo con ajuste. Encoder ajustado con fit y seleccionado históricamente con este desarrollo; resultados exploratorios. Cabeza base seed44. Correctores en CPU, dos hilos, máximo120 épocas, mínimo20 y paciencia20; tope sin meseta etiquetado explícitamente. Mejor BA y luego CE de desarrollo. Se seleccionan los prefijos por desarrollo, incluyendo la posibilidad de cero correctores. La selección y hashes se guardan antes de evaluar reserva. Se conservan negativos e intervalos por prompt; no hay repeticiones automáticas.

## Ejecución
Kernel ml (venv), Ejecutar todo. CPU exclusivamente; lock propio, sin tocar la campaña GPU de Qwen ni sus archivos. Checkpoints de etapas con optimizador/RNG, reanudación y bundle del ensemble. Se requiere el checkpoint y la caché histórica indicados: las definiciones de entrenamiento están embebidas. La referencia Qwen 80/20, si existe, es fija y solo se evalúa al final; no es el ensemble final del concurso.
""",'design')
for i,s in enumerate(chunks):
    nodes=ast.parse(s).body; name=next((n.name for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef))),'Configuración')
    cell('markdown','### '+name+'\n',f'note-{i}');cell('code',s,f'definition-{i}',boost_definition=True)
cell('code','results = run_campaign()\n','train')
cell('code',"pd.DataFrame(results['holdout']).T\n",'results')
book=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='ml (venv)',language='python',name='ml'),language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)
path=root/'notebooks/convergencia/boosting_neuronal_secuencial.ipynb';path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
print(path,len(cells),'cells compiled')
