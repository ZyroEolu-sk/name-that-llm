"""Envía cada versión comprobada una sola vez y sigue sus recibos de Kaggle."""
import fcntl
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

from acceso_kaggle import autenticar

RAIZ = Path(__file__).resolve().parents[2]
os.chdir(RAIZ)
ETIQUETA = 'public_0702_rama_completa_v1'
INFORME = Path('reports/experimentos') / ETIQUETA
SALIDA = Path('outputs') / ETIQUETA
VARIANTES = Path('reports/experimentos/public_0702_variantes_v1')
PAQUETES = pd.read_csv(VARIANTES / 'paquetes.csv').set_index('variante')
CONTROL = Path('reports/experimentos/public_0702_generativos_v1')
NOMBRES = ['rama_completa', 'sin_apex', 'sin_glm'] + [
    v for v in PAQUETES.index if v.startswith('sin_') and v not in ('sin_apex', 'sin_glm')]
COMPETICION = 'name-that-llm'
FALLOS = {'ERROR', 'FAILED', 'CANCELLED', 'CANCELED', 'CANCEL_REQUESTED'}
FIN = {'puntuado', 'error_oficial', 'error_kernel', 'rechazo', 'cerrado'}


def ahora():
    return datetime.now(timezone.utc).isoformat()


def guardar(path, objeto):
    temporal = path.with_suffix('.tmp')
    temporal.write_text(json.dumps(objeto, ensure_ascii=False, indent=2, default=str))
    temporal.replace(path)


def cargar(path):
    return json.loads(path.read_text()) if path.exists() else {}


def escribir(nombre, datos, **actualizacion):
    datos.update(actualizacion, utc=ahora())
    guardar(INFORME / (nombre + '.json'), datos)


def registrar(nombre, operacion, respuesta):
    with (INFORME / 'operaciones.jsonl').open('a') as f:
        print(json.dumps(dict(utc=ahora(), variante=nombre, operacion=operacion,
                              respuesta=respuesta), default=str), file=f, flush=True)


def carpeta(nombre):
    if nombre == 'rama_completa':
        return SALIDA / 'kernel'
    return Path('outputs/public_0702_variantes_v1/kaggle') / nombre


def celdas(path):
    return [(c['cell_type'], ''.join(c['source'])) for c in cargar(path)['cells']]


def version_identica(api, nombre, meta):
    solicitud = ApiGetKernelRequest()
    solicitud.user_name, solicitud.kernel_slug = meta['id'].split('/')
    with api.build_kaggle_client() as cliente:
        respuesta = cliente.kernels.kernels_api_client.get_kernel(solicitud)
    datos = respuesta.metadata
    assert datos.ref == meta['id'] and datos.is_private and not datos.enable_internet
    fuente = json.loads(respuesta.blob.source)
    assert [(c['cell_type'], ''.join(c['source'])) for c in fuente['cells']] == celdas(carpeta(nombre) / meta['code_file'])
    return datos.current_version_number


def verificar(api, nombre, metadata, version):
    destino = SALIDA / 'remoto' / nombre
    destino.mkdir(parents=True, exist_ok=True)
    ref = metadata['id'] + '/' + str(version)
    assert version_identica(api, nombre, metadata) == version
    api.kernels_output(ref, str(destino), file_pattern=r'(submission[.]parquet|auditoria_hibrido[.]csv)$',
                       force=True, quiet=True)
    muestra = pd.read_parquet(destino / 'submission.parquet')
    ids = pd.read_csv('data/raw/competition/test.csv', dtype=str).id.tolist()
    autores = set(pd.read_csv('data/raw/competition/train.csv').model)
    assert muestra.columns.tolist() == ['id', 'model'] and muestra.id.astype(str).tolist() == ids
    assert muestra.id.is_unique and muestra.model.isin(autores).all() and len(autores) == 18
    if nombre == 'rama_completa':
        aud = pd.read_csv(destino / 'auditoria_hibrido.csv').iloc[0]
        assert aud.rama == 'contextual_y_generativa' and aud.ruta == 'smoke_svc'
        assert aud.cero_identico and aud.filas_con_senal > 0 and aud.diferencia_maxima > 0
        assert np.isclose(aud.peso, .1) and np.isclose(aud.peso_generativo_interno, .24367821789209337)
    return len(ids)


def clasificar_rechazo(mensaje):
    m = mensaje.lower()
    if any(s in m for s in ['competition has ended', 'competition is closed', 'deadline has passed']):
        return 'cerrado'
    if any(s in m for s in ['daily submission', 'submissions today', 'submissions per day',
                            'submission limit', 'submissions in the last', 'submissions remaining',
                            'submissions left', 'submission quota', 'maximum number of submissions',
                            'already have a pending', 'concurrent submission', 'maximum batch gpu session',
                            'maximum number of active', 'active submission', 'in progress submission']):
        return 'cuota'
    return 'rechazo'


def peticion(api, nombre, datos, meta, recibos):
    version = datos['push']['versionNumber']
    mensaje = f'NTL-0702-20261122 {nombre} v{version}. ' + (
        'Fixed 10% own contextual Qwen3-14B and 18 Qwen3-8B author adapters before GLM.'
        if nombre == 'rama_completa' else 'Single ablation of the reproduced public 0.702 ensemble.')
    anterior = next((x for x in recibos if x.description == mensaje), None)
    if anterior:
        escribir(nombre, datos, etapa='enviado', ref=int(anterior.ref))
        return
    if datos['etapa'] == 'peticion_envio':
        return
    escribir(nombre, datos, etapa='peticion_envio', mensaje=mensaje)
    try:
        respuesta = api.competition_submit_code('submission.parquet', mensaje, COMPETICION,
                                               meta['id'], version, quiet=True).to_dict()
    except Exception as exc:
        http = getattr(exc, 'response', None)
        if http is None or http.status_code not in (400, 403, 409, 429):
            raise
        respuesta = {'error': str(http.text)[:1500]}
    registrar(nombre, 'envio', respuesta)
    if respuesta.get('ref') and not respuesta.get('error'):
        escribir(nombre, datos, etapa='enviado', ref=int(respuesta['ref']))
    else:
        etapa = clasificar_rechazo(str(respuesta))
        escribir(nombre, datos, etapa=etapa, respuesta=respuesta, proximo=time.time()+900)
        if etapa == 'cuota':
            guardar(INFORME / 'cuota.json', {'proximo': time.time()+900, 'respuesta': respuesta})


def lanzar(api, nombre, datos, meta):
    src = carpeta(nombre) / meta['code_file']
    huella = hashlib.sha256(src.read_bytes()).hexdigest()
    if nombre != 'rama_completa':
        assert huella == PAQUETES.loc[nombre, 'sha256']
    else:
        assert (INFORME / 'control_local.csv').is_file()
    assert meta['is_private'] and not meta['enable_internet'] and meta['competition_sources'] == [COMPETICION]
    escribir(nombre, datos, etapa='peticion_kernel', sha256=huella)
    r = api.kernels_push(str(carpeta(nombre)), timeout='32400', acc='NvidiaTeslaT4').to_dict()
    registrar(nombre, 'kernel', r)
    etapa = 'kernel' if r.get('versionNumber') and not r.get('error') else 'rechazo'
    if 'Maximum batch GPU session count' in str(r):
        etapa = 'capacidad'
    escribir(nombre, datos, etapa=etapa, push=r)
    return etapa


def resultado(fila):
    return dict(estado_kaggle=str(fila.status).split('.')[-1].upper(),
                score_publico=fila.public_score or '', error=getattr(fila, 'error_description', '') or '')


def vuelta(api):
    recibos = api.competition_submissions(COMPETICION, page_size=100)
    por_ref = {int(f.ref): f for f in recibos}
    viejo = por_ref.get(58689752)
    if viejo:
        r = resultado(viejo)
        guardar(CONTROL / 'estado.json', dict(etapa='entrega en concurso',utc=ahora(),referencia=58689752,**r))
        if r['estado_kaggle'] in FALLOS | {'COMPLETE'}:
            guardar(CONTROL / 'resultado.json', dict(referencia=58689752,version=1,**r))
    limite = cargar(INFORME/'competicion.json')['maxDailySubmissions']
    hoy = datetime.now(timezone.utc).date()
    disponibles = limite - sum(f.date.date() == hoy for f in recibos)
    puede_lanzar = True
    for nombre in NOMBRES:
        datos = cargar(INFORME / (nombre + '.json'))
        etapa = datos.get('etapa', 'preparado')
        if etapa in FIN:
            continue
        try:
            meta = cargar(carpeta(nombre) / 'kernel-metadata.json')
            if etapa in ('preparado', 'capacidad') and puede_lanzar:
                if nombre == 'rama_completa' and not (INFORME / 'control_local.csv').exists():
                    continue
                puede_lanzar = lanzar(api, nombre, datos, meta) != 'capacidad'
            elif etapa == 'peticion_kernel':
                version = version_identica(api, nombre, meta)
                escribir(nombre, datos, etapa='kernel', push={'versionNumber': version, 'reconciliado': True})
            elif etapa == 'kernel':
                estado = str(api.kernels_status(meta['id']).status).split('.')[-1].upper()
                escribir(nombre, datos, estado_kernel=estado)
                if estado == 'COMPLETE':
                    n = verificar(api, nombre, meta, datos['push']['versionNumber'])
                    escribir(nombre, datos, etapa='verificado', filas_muestra=n)
                elif estado in FALLOS:
                    escribir(nombre, datos, etapa='error_kernel')
            etapa = datos.get('etapa', etapa)
            if etapa in ('verificado', 'peticion_envio', 'cuota'):
                if etapa == 'peticion_envio' or (disponibles > 0 and time.time() >= cargar(INFORME/'cuota.json').get('proximo',0)):
                    peticion(api,nombre,datos,meta,recibos)
                    if datos['etapa'] == 'enviado':
                        disponibles -= 1
            elif etapa == 'enviado' and int(datos['ref']) in por_ref:
                r = resultado(por_ref[int(datos['ref'])])
                nuevo = 'puntuado' if r['estado_kaggle']=='COMPLETE' else 'error_oficial' if r['estado_kaggle'] in FALLOS else etapa
                escribir(nombre,datos,etapa=nuevo,**r)
        except Exception as exc:
            registrar(nombre, 'incidencia', str(exc)[:800])
    filas = []
    for nombre in NOMBRES:
        datos = cargar(INFORME / (nombre+'.json'))
        filas.append(dict(variante=nombre, etapa=datos.get('etapa','preparado'),
                          version=datos.get('push',{}).get('versionNumber',''),kernel=datos.get('estado_kernel',''),
                          ref=datos.get('ref',''), estado_kaggle=datos.get('estado_kaggle',''),
                          score_publico=datos.get('score_publico','')))
    temporal = INFORME / 'seguimiento.tmp'
    pd.DataFrame(filas).to_csv(temporal,index=False)
    temporal.replace(INFORME/'seguimiento.csv')
    return all(f['etapa'] in FIN for f in filas) and (CONTROL/'resultado.json').exists()


if __name__ == '__main__':
    lock = (SALIDA / 'cola.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (INFORME/'cola.pid').write_text(str(os.getpid()))
    while not (SALIDA/'STOP').exists():
        try:
            if vuelta(autenticar()):
                break
        except Exception as exc:
            registrar('cola', 'incidencia', str(exc)[:800])
        time.sleep(55)
