"""Continúa el protocolo privado desde los recibos que conserva su notebook 06."""
import fcntl
import json
import os
import time
from pathlib import Path

from cola_concurso import RAIZ, ahora, autenticar, guardar

os.chdir(RAIZ)
informes = Path('reports/experimentos/qwen27b_variantes')
salida = Path('outputs/qwen27b_variantes')
cuaderno = Path('research/qwen27b_variantes/06_lanzamiento_y_resultados.ipynb')
lock = (salida / 'seguimiento_06.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
(informes / 'seguimiento_06.pid').write_text(str(os.getpid()))
while not (salida / 'STOP').exists():
    try:
        autenticar()
        ns = {}
        for c in json.loads(cuaderno.read_text())['cells']:
            if c['cell_type'] == 'code':
                exec(compile(''.join(c['source']), str(cuaderno), 'exec'), ns)
        estados = {}
        for receta in ns['recetas'].itertuples(index=False):
            estado = ns['ultimo_estado'](receta.nombre)
            if estado == 'aceptado':
                estado = ns['estado_remoto'](receta.nombre).split('.')[-1].upper()
            estados[receta.nombre] = estado
            if estado in ('ERROR','FAILED','CANCELLED','CANCELED'):
                ns['api'].kernels_output('shengkaizhu/'+receta.slug,str(salida/(receta.nombre+'_remoto')),
                                         file_pattern=r'[.]csv$',force=True,quiet=True)
        guardar(informes/'seguimiento_06.json',dict(utc=ahora(),estados=estados,completos=ns['completos']))
        if len(ns['completos'])==2 or estados['preflight'] in ('ERROR','FAILED','CANCELLED','CANCELED'):
            break
        if all(estados[n] in ('ERROR','FAILED','CANCELLED','CANCELED','COMPLETE') for n in ('qlora_ce','qlora_contrastiva')):
            break
    except AssertionError as exc:
        guardar(informes/'seguimiento_06.json',dict(utc=ahora(),incidencia=str(exc),etapa='revisar preflight y presupuesto'))
        break
    except Exception as exc:
        print(ahora(),str(exc)[:450],flush=True)
    time.sleep(90)
