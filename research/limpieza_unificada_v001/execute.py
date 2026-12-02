"""Ejecutar vista previa y verificar balances; las comprobaciones no quedan en el notebook."""
from pathlib import Path
import json
import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / 'notebooks/datos/02_limpieza_versionada.ipynb'
REPORT = ROOT / 'reports/datos/limpieza/limpieza_unificada_v001'
book = nb.read(BOOK, as_version=4)
original_cells = len(book.cells)
book.cells.append(nb.v4.new_code_cell('''import json
# Validaciones del ejecutor: esta celda se retira de la entrega.
checks = {}
checks["source_count"] = len(fuentes) == 116
checks["master_rows"] = filas_maestro == 1498285
checks["balance_per_source"] = bool(balance["diferencia_recuento"].eq(0).all())
checks["unique_texts"] = not limpios["text"].duplicated().any()
checks["known_labels"] = limpios["model"].isin(modelos_oficiales).all()
checks["no_content_signals"] = not limpios["retirar_por_contenido"].any()
checks["no_sentences"] = not limpios["unidad"].eq("Frase").any()
checks["no_conflicting_texts"] = not limpios["text"].isin(textos_conflictivos).any()
checks["no_reserved_texts"] = not limpios["text"].isin(textos_apartados).any()
checks["no_reserved_ids"] = not limpios["id"].isin(ids_reservados).any()
for column in ["source_id", "source_id_a", "source_id_b", "article_id"]:
    checks["no_reserved_" + column] = not procedencias[column].isin(ids_reservados).any()
for column in ["source_prompt_group", "source_prompt_group_a", "source_prompt_group_b", "source_prompt_id"]:
    checks["no_reserved_" + column] = not procedencias[column].isin(grupos_reservados).any()
checks["all_representatives_exist"] = procedencias["id_representante"].isin(limpios["id_registro"]).all()
checks["representative_text_identity"] = procedencias["text"].eq(procedencias["id_representante"].map(limpios.set_index("id_registro")["text"])).all()
checks["representative_label_identity"] = procedencias["model"].eq(procedencias["id_representante"].map(limpios.set_index("id_registro")["model"])).all()
all_ids = pd.concat([apartados["id_registro"], cuarentena["id_registro"], limpios["id_registro"]], ignore_index=True)
checks["every_appearance_accounted_once"] = len(all_ids) == filas_maestro and all_ids.nunique() == filas_maestro
checks["exports_disabled"] = not guardar and not carpeta_limpios.exists() and not carpeta_cuarentena.exists()
checks = {name: bool(value) for name, value in checks.items()}
record = {"passed": all(checks.values()), "checks": checks,
    "master_rows": filas_maestro, "excluded_evaluation": len(apartados), "analyzed": filas_analizadas,
    "invalid_content": len(retiradas), "sentences": len(frases), "unknown_labels": len(etiquetas_pendientes),
    "conflict_rows": len(conflictos), "conflicting_texts": len(textos_conflictivos),
    "duplicates": len(duplicados), "candidates": len(limpios),
    "exports_written": False, "length_filter_applied": False,
    "median_words_candidates": float(limpios["palabras"].median()),
    "median_words_fit": float(longitudes_fit.median()),
    "shorter_than_20": int(limpios["palabras"].lt(20).sum()),
    "longer_than_500": int(limpios["palabras"].gt(500).sum()),
    "review_flags": {c: int(limpios[c].sum()) for c in columnas_avisos}}
carpeta_informe.mkdir(parents=True, exist_ok=True)
(carpeta_informe / "preview_check.json").write_text(json.dumps(record, indent=2) + "\\n")
balance.to_csv(carpeta_informe / "balance_preview.csv")
pasos.to_csv(carpeta_informe / "pasos_preview.csv", index=False)
impacto_longitud.to_csv(carpeta_informe / "escenarios_longitud_preview.csv", index=False)
if not all(checks.values()):
    raise RuntimeError("Failed checks: " + str([k for k, v in checks.items() if not v]))
'''))
try:
    NotebookClient(book, timeout=1200, kernel_name='ml', resources={'metadata': {'path': str(ROOT)}}).execute()
except BaseException:
    nb.write(book, REPORT / 'ejecucion_incompleta.ipynb')
    raise
book.cells = book.cells[:original_cells]
errors = [o for c in book.cells if c.cell_type == 'code' for o in c.get('outputs', []) if o.output_type == 'error']
if errors:
    raise RuntimeError(str(errors))
nb.validate(book)
nb.write(book, BOOK)
print((REPORT / 'preview_check.json').read_text(), flush=True)
