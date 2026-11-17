# Organización del repositorio

La entrada principal es [el registro de experimentos](../reports/indice.html). La entrada por baseline está en [todos los experimentos](../notebooks/experimentos/README.md), con 79 cuadernos de evidencia y seguimiento que no equivalen a entrenamientos independientes. El catálogo de notebooks fuente conserva los propósitos; cada ficha en reports/experimentos/ conecta conclusiones, controles y fuentes originales.

## Notebooks

Un índice en la raíz, cuatro notebooks en analisis/, cuatro en baselines/, nueve en convergencia/ y cinco en kaggle/: 23 en total. Los 54 históricos permanecen en archivo/. archivo/, kaggle/ y experimentos/kaggle/ están excluidos en .gitignore. experimentos/ reúne todos los resultados disponibles por baseline, incluidos negativos, controles y campañas interrumpidas. Los nueve cuadernos de convergencia conservan rutas y hashes congelados. Las fichas enlazan el código original; las recetas históricas anteriores a ModernBERT se identifican por su ZIP y entrada original.

[Mapa de los ocho movimientos](../reports/repository_cleanup_20261117/organization_manifest.json) · [Archivo anterior](notebooks/archivo.md).

Los ocho cuadernos movidos buscan la raíz recorriendo los directorios superiores. Sus celdas de código, salidas y metadatos se conservan; solo se adaptan enlaces Markdown relativos. Los constructores y auditores históricos que escriben las rutas antiguas no se ejecutaron ni reescribieron: antes de reutilizarlos, resolver la ruta con el mapa y revisar sus expectativas de hashes. No sobrescribir una fuente congelada.

## Experimentos y evidencia

Para trabajo nuevo, usar el mismo identificador en research/<id>/, reports/experimentos/<id>/ y outputs/<id>/. Separar código, conclusiones y archivos pesados. Cada ficha debe indicar pregunta, control, datos/partición, configuración, métrica, diferencia/incertidumbre, conclusión y enlaces a predicciones. Los campos sin enlace directo deben quedar explícitamente pendientes, nunca inventados.

El índice inicial agrupa 232 comparaciones en 38 familias y añade cuatro seguimientos; no son ensayos independientes. Las 432 mediciones históricas y las ideas pendientes siguen accesibles desde el registro. Generador: research/20261117/repository_cleanup/build_registry.py, que solo lee evidencia y escribe documentación.

## Datos, fuentes e historial

Los originales conservan sus rutas data/train.csv, data/test.csv y archivos oficiales asociados; moverlos ahora rompería contratos congelados. data/external/ y data/augmentation/ ya separan fuentes externas y generación. Los nuevos datasets deben incluir procedencia, licencia, versión/hash y separación de particiones.

research/ conserva fuentes históricas por fecha; tools/ agrupa utilidades compartidas. AGENTS.md contiene instrucciones operativas y remite al [historial íntegro](historial/AGENTS_antes_organizacion_20261117.md). Las restricciones de una campaña no caducan al mover su relato al historial.

## Compatibilidad previa

notebooks/artifacts/ enlaza a outputs/notebook_artifacts/; docs/research_20261108/ enlaza a docs/estilometria/; research/20261117/resource_review/ enlaza a recursos_concurso/revision/. Son accesos de compatibilidad, no copias nuevas. Las revisiones históricas con enlaces a recursos aprobados se mantienen para consulta; nuevas descargas van en carpetas nuevas.

La organización local no modifica los checkouts de publicación en outputs/shared/. Git conserva código, configuraciones, notebooks seleccionados e informes pequeños; quedan fuera checkpoints, descargas y cachés según .gitignore, además de Kaggle y archivo. Se mantienen las excepciones de releases autorizadas.

## Cobertura por baseline

La organización por baseline conserva exactamente una ubicación principal por cada una de las 432 filas de resultados, 232 comparaciones y 470 registros de ajustes/desarrollo del histórico. Incluye además estados recientes e inventario de marcadores complete.json (pueden ser copias de controles; no contarlos como ajustes independientes). El generador no entrena ni infiere. [Manifiesto](../reports/repository_cleanup_20261117/baseline_organization/manifest.json).
