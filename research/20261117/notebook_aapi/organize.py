"""AAPI presentation; dry-run by default, --apply backs up then edits. No training."""
import ast, copy, hashlib, importlib.util, json, re, sys, zipfile
from pathlib import Path
import black, nbformat
from functools import lru_cache
from IPython.core.inputtransformer2 import TransformerManager
ROOT=Path('/home/sheng/proyectos/name-that-llm')
HERE=ROOT/'research/20261117/notebook_aapi'
BACKUP=HERE/'originals.zip'
REPORT=ROOT/'reports/notebook_aapi_20261117.json'
REFROOT=Path('/mnt/c/Users/sheng/OneDrive - Universidad Politécnica de Madrid/UPM/4_CURSO-CDIA/1_SEMESTRE/Algoritmos_y_Arquitecturas_para_Procesado_de_Imagenes')
REFS=['Procesamiento de Lenguaje Natural (NLP)/BERT/bert_simplificado.ipynb','Visión por computador/siamese/siamese_clase.ipynb','Visión por computador/MLPMixer/MLPMixer.ipynb']
FROZEN={'notebooks/convergencia/qwen_augmentation_controlado.ipynb','notebooks/convergencia/qwen_augmentation_sin_glm.ipynb'}
spec=importlib.util.spec_from_file_location('old_layout',ROOT/'research/20261113/notebook_organization/organize.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
MODE=black.Mode(line_length=88,string_normalization=False)
TRANSFORM=TransformerManager()
def src(c):return ''.join(c.get('source',[]))
def sha(x):return hashlib.sha256(x).hexdigest()
@lru_cache(maxsize=12000)
def dump(x):return ast.dump(ast.parse(x),include_attributes=False)
@lru_cache(maxsize=6000)
def format_code(text):
    ast.parse(text)
    formatted=black.format_str(text,mode=MODE) if text.strip() else text
    return formatted if dump(formatted)==dump(text) else text
def md(text,identity):return dict(cell_type='markdown',id=identity,metadata={'ntl_aapi':True},source=text.splitlines(keepends=True))
def outputs(b):return [o for c in b['cells'] if c['cell_type']=='code' for o in c.get('outputs',[])]
def code_ast(b):return dump('\n\n'.join(TRANSFORM.transform_cell(src(c)) for c in b['cells'] if c['cell_type']=='code'))
LESSONS=[
('augmentation','Datos sintéticos y generalización','La pregunta es si añadir respuestas sintéticas ayuda a reconocer al autor de textos originales. El contenido del lote, su proporción y el modo de muestreo son factores distintos: cambiarlos a la vez impide atribuir el efecto a uno solo.','Compara cada brazo con su control y distingue pasos, exposiciones a originales y textos únicos.'),
('focal','Pérdida focal y representación Gram','La pérdida focal reduce el peso de ejemplos que el clasificador ya resuelve con confianza. La matriz Gram resume interacciones entre dimensiones de las representaciones; el control de capacidad permite comprobar si el efecto procede de esas interacciones o de añadir parámetros.','Compara focal con entropía cruzada, y Gram con la media y el control de capacidad.'),
('pooling','Cómo resumir tokens y capas','Un encoder produce un vector por token y por capa. El pooling obtiene un vector por texto: la media asigna el mismo peso a los tokens válidos y la atención aprende pesos. Ambas operaciones deben respetar la máscara de padding.','Identifica las capas que se leen, su normalización y los parámetros que se entrenan.'),
('pca','Geometría de las representaciones','PCA construye ejes a partir de los ejemplos de ajuste. Desarrollo y reserva se proyectan sobre esos mismos ejes. Los ángulos y afinidades entre subespacios describen relaciones geométricas que puede aprovechar un clasificador.','Identifica qué datos ajustan cada proyector y compara con los controles de dimensión y capacidad.'),
('capas','Información distribuida entre capas','Las capas intermedias ofrecen representaciones distintas del mismo texto. Leer varias capas, aprender su combinación o retirar una permite estudiar la información utilizada por el clasificador.','Distingue las capas que se leen de las capas cuyos pesos reciben gradientes.'),
('ultimos_bloques','Alcance del ajuste','Congelar parte del encoder cambia qué parámetros aprenden. Ajustar los últimos bloques conserva más de la representación preentrenada; ajustar todo permite modificar también sus primeras etapas.','Comprueba los parámetros entrenables y el criterio de selección de cada brazo.'),
('sintaxis','Texto y estructura sintáctica','Las etiquetas POS describen categorías gramaticales y las sintácticas representan constituyentes. Para combinarlas con el texto deben alinearse con los subwords del tokenizer y excluir el padding.','Los controles de texto, POS y sintaxis desordenada separan estructura lingüística, información adicional y capacidad.'),
('pos','Categorías gramaticales y subwords','Una palabra puede dividirse en varios subwords. La señal POS debe alinearse con ellos antes de combinarse con las representaciones léxicas.','Revisa los tokens especiales y compara solo resultados disponibles bajo el mismo protocolo.'),
('boosting','Corrección secuencial de errores','En boosting cada etapa intenta complementar las predicciones acumuladas. Para medir el efecto de la secuencia hay que compararla con el modelo inicial y con una combinación simple de los mismos componentes.','Separa la mejora por añadir modelos de la mejora atribuible a la regla de corrección.'),
('siamese','Pares y negativos difíciles','El aprendizaje contrastivo acerca representaciones relacionadas y separa las de autores distintos. Un negativo difícil resulta parecido bajo la representación utilizada; su selección forma parte del experimento.','Comprueba cómo se forman los pares o tripletas y el peso de su pérdida frente a la clasificación.'),
('cnn','Patrones locales sobre embeddings','Una convolución recorre secuencias de embeddings y detecta patrones locales. La anchura del filtro determina cuántos tokens intervienen en cada patrón; el pooling reúne la información para predecir al autor.','Localiza la convolución y su control con las mismas representaciones.'),
('conv_transformer','Convoluciones y atención','La convolución recoge patrones locales mientras que la atención combina información de distintas posiciones. La arquitectura define cómo se conectan antes de obtener los logits de autoría.','Sigue los tensores y separa arquitectura de presupuesto de entrenamiento.'),
('style_memory','Variables lingüísticas y memoria','Las variables lingüísticas describen propiedades explícitas del texto. La memoria introduce una representación adicional de estilo que se combina con la rama textual.','Compara la rama textual, las variables lingüísticas y la memoria con sus controles.'),
('stylometry','Estilometría y señales léxicas','La estilometría resume propiedades como longitud, puntuación y diversidad léxica. TF-IDF representa frecuencias de términos ponderadas por su presencia en el corpus. Sus transformaciones se aprenden con los datos de ajuste.','Distingue las variables de cada rama y la información que añade su combinación.'),
('subspace','Tema y autoría','El contenido del prompt puede dominar la representación aunque la tarea sea reconocer al autor. Este experimento estudia un subespacio relacionado con el prompt y su relación con las señales de estilo.','Comprueba cómo se estima el subespacio y qué datos deciden las direcciones que se conservan.'),
('mezclas','Recombinación de fragmentos','Mezclar fragmentos crea textos a partir de ejemplos existentes. La partición de origen debe respetarse para impedir que un fragmento de evaluación aparezca en entrenamiento.','Compara las mezclas con repetir originales bajo un presupuesto comparable.'),
('permutacion','Perturbaciones del orden','Cambiar el orden de palabras o frases altera parte de la estructura manteniendo parte del contenido. El control intacto ayuda a estudiar la sensibilidad del clasificador.','Identifica la unidad permutada y distingue entrenamiento y evaluación sobre textos intactos.'),
('omision','Retirada de palabras','Omitir palabras reduce la información disponible. Esta perturbación permite estudiar si el entrenamiento obtiene representaciones más estables o pierde señales útiles.','Comprueba la probabilidad de omisión y el control sin perturbaciones.'),
('referencia','Sorpresa bajo un modelo de lenguaje','Un modelo de referencia asigna probabilidades a los tokens. La sorpresa, menos el logaritmo de esa probabilidad, describe qué partes son menos previsibles para ese modelo.','Compara con y sin esos rasgos; esta prueba no equivale a generar continuaciones con cada autor.'),
('qwen_lora','Adaptadores LoRA y lectura de tokens','LoRA añade adaptadores de bajo rango al modelo preentrenado. La cabeza convierte sus representaciones en logits por autor; el pooling y la regularización modifican cómo se aprende esa decisión.','Distingue entrenamiento, métricas de clasificación e interpretación.'),
('tfidf','Clasificación a partir de frecuencias','TF-IDF combina la frecuencia local de términos con su frecuencia en el corpus. El clasificador relaciona esas señales con los autores; el vocabulario forma parte del ajuste.','Examina los n-gramas y separa selección de hiperparámetros y evaluación.'),
('eda','Exploración de los datos','La cobertura por autor, las longitudes y la relación entre textos y prompts permiten detectar desequilibrios y preguntas que requieren controles posteriores.','Lee cada figura junto con la población de textos de la que procede.'),
('prompt_reconstruction','Prompts y agrupación','La relación entre un prompt y sus respuestas determina la agrupación de ejemplos. La reconstrucción de un prompt es una inferencia distinta de su texto original confirmado.','Examina la evidencia de cada agrupación y su papel en la partición.'),
]
def lesson(p):
    for key,title,body,question in LESSONS:
        if key in p.stem:return title,body,question
    if any(x in p.stem for x in ['auditoria','estado','avisos','politica']):
        return 'Lectura del estado y del protocolo','Este cuaderno reúne comprobaciones y artefactos. Su interpretación depende de qué ejecución produjo cada archivo y de si el estado corresponde a preparación, entrenamiento o evaluación.','Relaciona cada estado con su fuente antes de concluir que una prueba terminó.'
    if any(x in p.stem for x in ['comparacion','validacion','diagnostico']):
        return 'Comparación de experimentos','Una comparación requiere alinear ejemplos, clases y protocolos. Desarrollo selecciona configuraciones; las métricas de reserva describen su evaluación posterior.','Lee cada diferencia con su control, su partición y la incertidumbre disponible.'
    return 'Recorrido del experimento','La introducción identifica el objetivo del cuaderno. Seguimos los datos desde su preparación hasta las predicciones y tablas, distinguiendo definiciones y llamadas que las ejecutan.','Relaciona configuración, datos y salida de cada bloque.'
EXTRA={
'load_encoder':('Carga del encoder seleccionado','Recuperamos el checkpoint y comprobamos su identidad antes de extraer representaciones.'),
'setup':('Preparación del protocolo','Leemos el protocolo y comprobamos los archivos de entrada que identifican esta ejecución.'),
'configure_arm':('Configuración de la variante','Seleccionamos los componentes y parámetros correspondientes al brazo que se va a comparar.'),
'Head':('Cabeza de clasificación','Transformamos la representación del texto en una puntuación por autor mediante las capas definidas aquí.'),
'MixedLayers':('Mezcla aprendida de capas','La cabeza aprende cómo combinar representaciones de varias capas antes de clasificar el texto.'),
'DroppedLayers':('Regularización de la lectura multicapa','Esta variante introduce dropout en la lectura de capas para estudiar su efecto sobre la clasificación.'),
'new_lora':('Adaptadores LoRA','Construimos los adaptadores de bajo rango que recibirán las actualizaciones del ajuste.'),
'qwen_base':('Encoder Qwen preentrenado','Cargamos el modelo de partida y fijamos su configuración antes de añadir la cabeza de autoría.'),
'qwen_readout':('Lectura de capas y tokens','Convertimos las salidas del encoder en la representación utilizada por el clasificador.'),
'tokenize_qwen':('Tokenización','Transformamos los textos en identificadores y máscaras con la longitud prevista.'),
'optimizer_qwen':('Optimizador','Definimos cómo se actualizan los parámetros habilitados para el ajuste.'),
'ExactDualPCA':('PCA en el espacio dual','Calculamos PCA usando relaciones entre ejemplos; la proyección obtenida se aplica a los demás conjuntos.'),
'local_pca':('PCA local','Calculamos un subespacio de las representaciones de tokens y retenemos sus direcciones principales.'),
'training_objective':('Objetivo de entrenamiento','Combinamos los términos de la pérdida según la variante evaluada.'),
'run_augmentation':('Comparación con sintéticos','Coordinamos los brazos de muestreo y sus artefactos siguiendo el protocolo congelado.'),
'FrozenCPUEmbedding':('Embeddings congelados','Conservamos la tabla de embeddings en CPU; sus parámetros no se ajustan en esta variante.')}
TOPICS={
'imports':('Bibliotecas y entorno','Cargamos las bibliotecas y preparamos las opciones utilizadas por el código siguiente.'),
'settings':('Constantes y configuración','Fijamos parámetros, rutas y opciones que consultan los siguientes bloques.'),
'data':('Carga y preparación de datos','Preparamos los ejemplos y su organización antes de construir los lotes del modelo.'),
'model':('Arquitectura del modelo','La clase siguiente define los componentes del modelo y cómo transforma sus entradas.'),
'train':('Entrenamiento y selección','Organizamos el ajuste y la selección según las métricas del protocolo.'),
'metrics':('Predicciones y evaluación','Calculamos o reunimos predicciones y métricas para comparar las variantes.'),
'save':('Archivos y estado','Gestionamos los artefactos y el estado necesarios para consultar o reanudar la ejecución.'),
'features':('Representaciones y características','Transformamos las entradas en las características que utiliza el clasificador.'),
'check':('Comprobaciones previas','Verificamos las condiciones necesarias para continuar con esta etapa.'),
'run':('Ejecución del experimento','Conectamos los componentes definidos anteriormente y ejecutamos la etapa indicada.')}
def category(n):
    name=getattr(n,'name','').lower()
    if isinstance(n,(ast.Import,ast.ImportFrom)):return 'imports'
    if isinstance(n,ast.ClassDef):return 'model'
    for key,terms in [('save',('save','atomic','sha','digest','lock','status','state_rng','set_rng')),('check',('check','preflight','verify','audit')),('metrics',('predict','metric','evaluat','result','compar','bootstrap','score','plot','show')),('data',('load','split','rows','batch','sampl','tokeniz','dataset','inputs','prepare_snapshot')),('train',('train','fit','loss','objective','optim','plateau')),('features',('pca','feature','extract','affinity','subspace','style','readout')),('run',('run','execute','main','campaign'))]:
        if any(t in name for t in terms):return key
    return 'settings'
def describe(text,cid):
    try:tree=ast.parse(text)
    except SyntaxError:return 'Entorno de Jupyter','Esta celda contiene las órdenes específicas del entorno de ejecución.'
    defs=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
    if defs:
        n=defs[0]
        if any(isinstance(v,(ast.Import,ast.ImportFrom)) for v in tree.body):title,body=('Bibliotecas, constantes y utilidades','Preparamos el entorno, fijamos la configuración y definimos las primeras utilidades del experimento.')
        elif n.name in EXTRA:title,body=EXTRA[n.name]
        elif n.name in old.MODELS:title,body=old.MODELS[n.name]
        elif n.name in old.LOOKUP:title,body=old.TOPICS[old.LOOKUP[n.name]]
        else:title,body=TOPICS[category(n)]
        names=', '.join(chr(96)+d.name+chr(96) for d in defs[:4])
        if len(defs)>4:names+=' y sus auxiliares'
        return title,body+'\n\nDefiniciones: '+names+'.'
    if cid.startswith(('train','run','execute')):return TOPICS['run']
    if any(x in cid for x in ['results','evaluation','plot']):return TOPICS['metrics']
    if 'preflight' in cid:return TOPICS['check']
    if tree.body and all(isinstance(n,(ast.Import,ast.ImportFrom)) for n in tree.body):return TOPICS['imports']
    if 'read_csv' in text or 'read_parquet' in text:return TOPICS['data']
    if 'plt.' in text or 'display(' in text:return TOPICS['metrics']
    return TOPICS['settings']
def split_source(text):
    tree=ast.parse(text);lines=text.splitlines(keepends=True);bounds=[0];previous=None
    group=category(tree.body[0]) if tree.body else 'settings'
    for n in tree.body:
        start=min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1
        cat=category(n)
        definition=isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))
        prevdef=isinstance(previous,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))
        # No extra IPython implicit displays at newly introduced cell boundaries.
        if start>bounds[-1] and previous is not None and not isinstance(previous,ast.Expr):
            if ((definition or prevdef) and (cat!=group or start-bounds[-1]>65)) or (cat!=group and start-bounds[-1]>30):
                bounds.append(start);group=cat
        previous=n
    parts=[''.join(lines[a:b]).strip()+'\n' for a,b in zip(bounds,bounds[1:]+[len(lines)])]
    assert dump('\n'.join(parts))==dump(text)
    return parts or [text]
def transform(book,relative,copy_only=False):
    result=copy.deepcopy(book);result['cells']=[];records=[];used={c.get('id') for c in book['cells']}
    def ident(value):
        base=re.sub('[^a-zA-Z0-9_-]','-',value)[:55];candidate=base;suffix=0
        while candidate in used:suffix+=1;candidate=base[:49]+'-'+str(suffix)
        used.add(candidate);return candidate
    for index,cell in enumerate(book['cells']):
        if cell['cell_type']!='code':result['cells'].append(copy.deepcopy(cell));continue
        text=src(cell);cid=cell.get('id') or ident('original-'+str(index))
        try:
            formatted=format_code(text)
        except (SyntaxError,black.InvalidInput):formatted=text
        protected=bool(re.search(r'(^train|^preflight|^run$|^execute|results|extract$|prepare-features)',cid))
        can_split=len(formatted.splitlines())>90 and not protected and not cell.get('outputs') and cell.get('execution_count') is None
        try:parts=split_source(formatted) if can_split else [formatted]
        except SyntaxError:parts=[text]
        for i,part in enumerate(parts):
            new=copy.deepcopy(cell);new['id']=cid if i==0 else ident(cid[:35]+'-aapi-'+str(i));new['source']=part.splitlines(keepends=True)
            new.setdefault('metadata',{})['ntl_aapi']={'original_cell_id':cid,'part':i}
            if i>0:new['execution_count']=None;new['outputs']=[]
            prev=result['cells'][-1] if result['cells'] else {}
            explained=prev.get('cell_type')=='markdown' and len(src(prev).strip())>25
            if not explained or len(parts)>1:
                title,body=describe(part,cid);result['cells'].append(md('### '+title+'\n\n'+body+'\n',ident(new['id']+'-guide')))
            result['cells'].append(new)
        records.append({'id':cid,'parts':len(parts),'before_lines':len(text.splitlines()),'after_max_lines':max(len(p.splitlines()) for p in parts)})
    title,body,reading=lesson(Path(relative))
    guide='## Antes de empezar\n\n### '+title+'\n\n'+body+'\n\n**Qué observar.** '+reading+'\n'
    if copy_only:guide+='\nCopia de lectura organizada del [notebook original](../'+Path(relative).name+'). La ejecución histórica sigue vinculada al original. Se conservan los controles de ejecución del cuaderno.\n'
    result['cells'].insert(1 if result['cells'] and result['cells'][0]['cell_type']=='markdown' else 0,md(guide,ident('aapi-introduction')))
    entries=[]
    for c in result['cells']:
        if c['cell_type']!='markdown':continue
        headings=re.findall(r'^## (.+)$',src(c),re.M)
        if headings:
            a=ident('aapi-section-'+str(len(entries)+1));c['source']=('<a id="'+a+'"></a>\n\n'+src(c)).splitlines(keepends=True);entries.append((headings[0],a))
    if len(entries)<3:
        for c in result['cells']:
            if c['cell_type']!='markdown':continue
            hs=re.findall(r'^### (.+)$',src(c),re.M)
            if hs and not re.search(r'^## ',src(c),re.M) and hs[0] not in [e[0] for e in entries]:
                a=ident('aapi-section-'+str(len(entries)+1));c['source']=('<a id="'+a+'"></a>\n\n'+src(c)).splitlines(keepends=True);entries.append((hs[0],a))

    toc='## Guía de lectura\n\n'+'\n'.join(f'{i}. [{t}](#{a})' for i,(t,a) in enumerate(entries,1))+'\n'
    result['cells'].insert(1,md(toc,ident('aapi-contents')))
    result.setdefault('metadata',{})['ntl_aapi_layout']={'version':1,'original_path':relative,'original_archive':str(BACKUP.relative_to(ROOT)),'presentation_only':True,'reference_style':'AAPI: explicación, constantes, datos, modelo, entrenamiento y evaluación'}
    return result,records
def verify(before,after):
    assert code_ast(before)==code_ast(after),'Ordered AST differs'
    assert outputs(before)==outputs(after),'Saved outputs differ'
    for k,v in before.get('metadata',{}).items():assert after['metadata'][k]==v,k
    for c in after['cells']:
        if c['cell_type']=='code':compile(TRANSFORM.transform_cell(src(c)),'<notebook>','exec')
    ids=[c['id'] for c in after['cells']];assert len(ids)==len(set(ids))
    for c in before['cells']:
        if c['cell_type']!='code' or not c.get('id'):continue
        parts=[x for x in after['cells'] if x['cell_type']=='code' and x['metadata']['ntl_aapi']['original_cell_id']==c['id']]
        assert parts and parts[0]['id']==c['id']
        assert dump(TRANSFORM.transform_cell(src(c)))==dump('\n'.join(TRANSFORM.transform_cell(src(x)) for x in parts))
        assert parts[0].get('execution_count')==c.get('execution_count')
        for x in parts:
            for k,v in c.get('metadata',{}).items():assert x['metadata'][k]==v
    nbformat.validate(nbformat.from_dict(after))
def main(apply=False):
    references=[{'path':str(REFROOT/r),'sha256':sha((REFROOT/r).read_bytes())} for r in REFS]
    prepared=[];excluded=[]
    for p in sorted((ROOT/'notebooks').rglob('*.ipynb')):
        relative=str(p.relative_to(ROOT))
        if 'aapi' in p.parts:continue
        if 'artifacts' in p.parts or 'ntl_public_0687_reproduction' in p.parts:
            excluded.append({'path':relative,'sha256':sha(p.read_bytes()),'reason':'Historical artifact or unchanged public reproduction'});continue
        raw=p.read_bytes();book=json.loads(raw)
        assert not book.get('metadata',{}).get('ntl_aapi_layout'),'Already organized: '+relative
        new,records=transform(book,relative,relative in FROZEN)
        if p.name=='indice.ipynb':
            new['cells'].append(md('## Cuadernos de augmentation organizados\n\n- [Control, muestreo natural y equilibrado](convergencia/aapi/qwen_augmentation_controlado.ipynb).\n- [Comparación sin GLM](convergencia/aapi/qwen_augmentation_sin_glm.ipynb).\n\nEstas copias permiten estudiar el código por bloques. Los originales permanecen vinculados a sus ejecutores y auditorías.\n','aapi-augmentation-links'))
        try:verify(book,new)
        except Exception as e:raise RuntimeError(relative) from e
        destination=p.parent/'aapi'/p.name if relative in FROZEN else p
        encoded=(json.dumps(new,ensure_ascii=False,indent=1)+'\n').encode()
        prepared.append((p,destination,raw,encoded,records))
    report={'status':'validated','references':references,'original_notebooks':len(prepared)+len(excluded),'modified_in_place':sum(p==d for p,d,*_ in prepared),'presentation_copies':sum(p!=d for p,d,*_ in prepared),'excluded':excluded,'backup':str(BACKUP.relative_to(ROOT)),'training_launched':False,
    'checks':['ordered AST equality','per-original-cell AST equality','Jupyter cell compilation','saved outputs equality','original metadata and execution counts','unique cell IDs','nbformat schema'],
    'notebooks':[{'source':str(p.relative_to(ROOT)),'destination':str(d.relative_to(ROOT)),'before_sha256':sha(raw),'after_sha256':sha(enc),'code_cells_before':len(rs),'code_cells_after':sum(r['parts'] for r in rs),'split_original_cells':sum(r['parts']>1 for r in rs)} for p,d,raw,enc,rs in prepared]}
    if apply:
        assert not BACKUP.exists(),'Backup already exists'
        for p,d,raw,enc,_ in prepared:
            assert p.read_bytes()==raw,'Concurrent change: '+str(p)
            if p!=d:assert not d.exists(),'Copy already exists'
        for r in excluded:assert sha((ROOT/r['path']).read_bytes())==r['sha256']
        HERE.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(BACKUP,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for p,d,raw,enc,_ in prepared:z.writestr(str(p.relative_to(ROOT)),raw)
        written=[]
        try:
            for p,d,raw,enc,_ in prepared:
                assert p.read_bytes()==raw,'Concurrent edit: '+str(p)
                d.parent.mkdir(parents=True,exist_ok=True)
                temp=d.with_suffix('.aapi.tmp');temp.write_bytes(enc);temp.replace(d);written.append((p,d,raw,enc))
            for p,d,raw,enc,_ in prepared:
                assert d.read_bytes()==enc
                if p!=d:assert p.read_bytes()==raw
            for r in excluded:assert sha((ROOT/r['path']).read_bytes())==r['sha256']
        except Exception:
            for p,d,raw,enc in reversed(written):
                if d.read_bytes()==enc:
                    if p==d:d.write_bytes(raw)
                    else:d.unlink()
            raise
        report['status']='complete';REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['notebooks','references','excluded']},ensure_ascii=False,indent=2))
    print('Split cells:',sum(n['split_original_cells'] for n in report['notebooks']))
    print('Code cells:',sum(n['code_cells_before'] for n in report['notebooks']),'->',sum(n['code_cells_after'] for n in report['notebooks']))
    if not apply:
        p,d,raw,enc,r=next(t for t in prepared if t[0].name=='qwen_augmentation_controlado.ipynb')
        print('SAMPLE',str(d.relative_to(ROOT)))
        for c in json.loads(enc)['cells'][:12]:print(c['cell_type'],src(c)[:450].replace('\n',' | '))
    return report
if __name__=='__main__':main('--apply' in sys.argv)
