"""Unión sin filtros de las 116 entradas congeladas del EDA; escritura por archivo."""
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/derived/unificado_v001'
REPORT = ROOT / 'reports/datos/limpieza/limpieza_unificada_v001'
SOURCES = ROOT / 'reports/datos/limpieza/auditoria_completa_v003/fuentes.csv'


def read_source(source):
    path = ROOT / source.ruta_lectura
    if source.formato == 'parquet':
        table = pd.read_parquet(path)
    elif source.formato == 'csv':
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        table = pd.read_json(path, lines=True, dtype=False)
    # Las columnas auxiliares nunca sustituyen metadatos de la fuente.
    for name in ['archivo', 'categoria', 'unidad', 'fila_origen', 'id_registro',
                 'dataset_inventario', 'licencia_inventario', 'ruta_snapshot']:
        if name in table:
            table = table.rename(columns={name: 'original_' + name})
    table['fila_origen'] = range(1, len(table) + 1)
    if path.name in ['teacher_input.csv', 'teacher_input_pairs.csv']:
        labels = pd.read_csv(path.parent / 'teacher_input_labels.csv', dtype=str, keep_default_na=False)
        table = table.merge(labels, on='id', how='left', validate='many_to_one')
    if path.name == 'provenance.jsonl' and 'prvsiyan' in str(path):
        ancestry = pd.read_csv(path.parent / 'passages.csv', dtype=str, keep_default_na=False,
                               usecols=['call_id', 'source_prompt_id'])
        table = table.merge(ancestry, on='call_id', how='left', validate='many_to_one')
        table = table.rename(columns={'refusal_signal': 'is_refusal', 'status': 'request_status'})
    if source.formato_ancho:
        table = table.melt(id_vars=[c for c in table if c not in models], value_vars=models,
                           var_name='model', value_name='text').dropna(subset=['text'])
    else:
        table = table.rename(columns={source.columna_texto: 'text', source.columna_modelo: 'model'})
    if not table.columns.is_unique:
        raise ValueError(f'Columnas ambiguas: {source.archivo}')
    table['archivo'] = source.archivo
    table['categoria'] = source.categoria
    table['unidad'] = 'Frase' if path.name == 'balanced_20k_sentences.parquet' else 'Pasaje'
    table['dataset_inventario'] = source.dataset
    table['licencia_inventario'] = source.licencia_declarada
    table['ruta_snapshot'] = source.ruta_lectura
    return table.astype('string')


if __name__ == '__main__':
    if OUT.exists():
        raise FileExistsError('La versión del maestro ya existe; no se sobrescribe.')
    sources = pd.read_csv(SOURCES, keep_default_na=False)
    original_source = sources.loc[sources.categoria.eq('Original')].iloc[0]
    models = pd.read_csv(ROOT / original_source.ruta_lectura)['model'].unique().tolist()
    columns = ['id_registro']
    # Dos pasadas permiten conocer el esquema sin acumular las 116 tablas en RAM.
    for i, source in enumerate(sources.itertuples(), 1):
        table = read_source(source)
        columns.extend(c for c in table if c not in columns)
        del table
    OUT.mkdir(parents=True)
    schema = pa.schema([(c, pa.int64() if c == 'id_registro' else pa.string()) for c in columns])
    offset = 0
    counts = []
    with pq.ParquetWriter(OUT / 'datos.parquet.incomplete', schema, compression='zstd') as writer:
        for source in sources.itertuples():
            table = read_source(source)
            table['id_registro'] = range(offset, offset + len(table))
            offset += len(table)
            table = table.reindex(columns=columns)
            writer.write_table(pa.Table.from_pandas(table, schema=schema, preserve_index=False), row_group_size=25000)
            counts.append({'archivo': source.archivo, 'filas': len(table)})
            del table
    if offset != 1498285 or len(counts) != 116:
        raise RuntimeError('El recuento difiere de la captura del EDA; revisar antes de usar.')
    (OUT / 'datos.parquet.incomplete').rename(OUT / 'datos.parquet')
    sources.to_csv(OUT / 'fuentes.csv', index=False)
    pd.DataFrame(counts).to_csv(OUT / 'recuento_fuentes.csv', index=False)
    record = dict(rows=offset, sources=len(counts), columns=len(columns), content_filters=False,
                  deduplicated=False, utc=datetime.now(timezone.utc).isoformat(),
                  source_inventory=str(SOURCES.relative_to(ROOT)),
                  note='Captura del EDA, no datos vivos. Metadatos heterogéneos como cadenas; originales íntegros en ruta_snapshot. IDs consecutivos solo de esta versión.')
    (OUT / 'manifest.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    (OUT / 'README.md').write_text('# Maestro sin limpiar\n\n116 tablas de la captura del EDA; 1.498.285 apariciones. No son muestras independientes.\nIncluye versiones, frases, derivados, errores y relaciones con evaluación todavía sin separar.\n\nGenerador: research/limpieza_unificada_v001/prepare.py. No sobrescribir.\nEl texto permanece exacto. El resto de metadatos se homogeneiza como cadenas para la unión.\narchivo, fila_origen y ruta_snapshot permiten recuperar la entrada completa original.\nNo es un dataset aprobado para entrenar o publicar.\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)
