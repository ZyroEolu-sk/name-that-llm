"""Comprobar todos los textos y etiquetas del maestro contra las entradas originales."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
master = pd.read_parquet(ROOT / 'data/derived/unificado_v001/datos.parquet',
                         columns=['archivo', 'fila_origen', 'text', 'model'], dtype_backend='pyarrow')
sources = pd.read_csv(ROOT / 'data/derived/unificado_v001/fuentes.csv', keep_default_na=False)
official = pd.read_csv(ROOT / sources.loc[sources.categoria.eq('Original'), 'ruta_lectura'].iloc[0])
models = official['model'].unique().tolist()
checked = 0
for source in sources.itertuples():
    path = ROOT / source.ruta_lectura
    if source.formato == 'csv':
        original = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif source.formato == 'parquet':
        original = pd.read_parquet(path)
    else:
        original = pd.read_json(path, lines=True, dtype=False)
    original['_row'] = range(1, len(original) + 1)
    if source.formato_ancho:
        expected = original.melt(id_vars=['_row'], value_vars=models, var_name='model', value_name='text').dropna(subset=['text'])
    else:
        if path.name in ['teacher_input.csv', 'teacher_input_pairs.csv']:
            labels = pd.read_csv(path.parent / 'teacher_input_labels.csv', dtype=str, keep_default_na=False)
            original = original.merge(labels, on='id', how='left', validate='many_to_one')
        expected = pd.DataFrame({'text': original[source.columna_texto],
                                 'model': original.get(source.columna_modelo or 'model', pd.Series(pd.NA, index=original.index)), '_row': original['_row']})
    actual = master.loc[master['archivo'].eq(source.archivo)]
    for original_column, master_column in [('text', 'text'), ('model', 'model'), ('_row', 'fila_origen')]:
        left = expected[original_column].astype('string[python]').reset_index(drop=True)
        right = actual[master_column].astype('string[python]').reset_index(drop=True)
        if not left.equals(right):
            raise RuntimeError(f'Diferencia en {source.archivo}: {original_column}')
    checked += len(actual)
record = {'passed': checked == len(master) == 1498285, 'sources_checked': len(sources),
          'rows_checked': checked, 'fields': ['text', 'model', 'fila_origen'],
          'method': 'Todas las filas comparadas directamente con cada snapshot original; nulos y vacíos distinguidos.'}
(ROOT / 'reports/datos/limpieza/limpieza_unificada_v001/master_integrity.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
