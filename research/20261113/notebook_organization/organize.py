"""Reorganize notebook presentation without changing the executable Python AST.

No notebook cell is executed. Originals and outputs are preserved for audit.
"""

import ast
import copy
import hashlib
import json
from pathlib import Path
import zipfile

import black
import nbformat

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BACKUP = HERE / "originals.zip"
REPORT = ROOT / "reports/notebook_organization_20261113.json"
SIX = ["cnn_embeddings", "stylometry_tfidf", "siamese_hard_negatives",
       "conv_transformer", "style_memory", "prompt_subspace"]
MODE = black.Mode(line_length=88, string_normalization=False)

# Each heading explains a responsibility, as in the AAPI teaching notebooks.
TOPICS = {
    "utilities": ("Archivos y reproducibilidad", "Estas funciones guardan artefactos, verifican su identidad y fijan el estado aleatorio."),
    "data": ("Datos y particiones", "Preparamos los textos y las particiones por prompt. Desarrollo selecciona el checkpoint; reserva mide el resultado final."),
    "features": ("Características lingüísticas", "Calculamos las variables del texto y sus normalizaciones con las mismas reglas del experimento original."),
    "batches": ("Construcción de lotes", "Aquí se seleccionan las filas y se preparan tensores y máscaras para el modelo. Se conserva el orden del muestreo."),
    "inference": ("Predicción y métricas", "Estas funciones calculan predicciones y métricas sin actualizar los pesos del modelo."),
    "rng": ("Estado aleatorio y checkpoints", "Guardamos y restauramos el estado de Python, NumPy y PyTorch para continuar un ajuste."),
    "stopping": ("Parada y reducción del learning rate", "La decisión depende de las evaluaciones de desarrollo y de la política original de paciencia y reducciones."),
    "context": ("Preparación del experimento", "Conectamos datos, cachés, particiones y protocolo. Las comprobaciones conservan la identidad de cada campaña."),
    "training": ("Bucle de entrenamiento", "Este bloque contiene los pasos del optimizador, la evaluación periódica, la selección del checkpoint y la reanudación."),
    "comparison": ("Comparaciones y resultados", "Leemos predicciones guardadas y calculamos las diferencias del protocolo; estas funciones no sustituyen desarrollo por reserva."),
    "checks": ("Comprobaciones del modelo", "Se verifican las condiciones técnicas de esta arquitectura antes de su entrenamiento."),
    "execution": ("Ejecución de la campaña", "Esta función recorre los ajustes previstos y conserva sus archivos de estado y resultados."),
    "parser": ("Extracción y alineación sintáctica", "Alineamos las etiquetas y los constituyentes con los tokens visibles para el clasificador."),
    "settings": ("Configuración", "Constantes y conexiones entre los componentes del bloque siguiente. Los valores se conservan."),
    "imports": ("Librerías y entorno", "Importaciones y opciones necesarias para las definiciones siguientes."),
}
NAMES = {
    "utilities": "sha_file save_json seed_all feature_save feature_sha atomic_json save read record now shared_hash initial_hash",
    "data": "locate_data split_rows prepare_snapshot sentence_spans permute_sentences perturb_words",
    "features": "style_matrix scaler_fit mattr extract_style subspace_from_fit initial_prompt_basis",
    "batches": "TextRows paired_batches batches_for loader tensors inputs_for precision_context",
    "inference": "predict evaluate_rows predict_saved",
    "rng": "atomic_torch state_rng set_rng",
    "stopping": "plateau_update apply_policy job_key",
    "context": "setup_context setup_deep_context setup_hybrid_context setup_ideas_context setup_pos_context setup_scope_context setup_syntax_context",
    "comparison": "pair_comparison paired_delta compare_pos compare_priority show_convergence_results refresh_deep_results refresh_hybrid_results refresh_ideas_results refresh_pos_results refresh_scope_results refresh_syntax_results bootstrap_delta",
    "checks": "preflight preflight_deep preflight_hybrid preflight_ideas preflight_scope preflight_syntax test_syntax_encoding parameter_counts run_technical_checks",
    "execution": "notebook_run run_deep run_hybrid run_ideas run_pos run_scope run_syntax",
    "parser": "align_paths prepare_pos prepare_syntax tree_word_paths prepare_groups",
    "training": "train_to_plateau fit_arm",
}
LOOKUP = {name: topic for topic, names in NAMES.items() for name in names.split()}
MODELS = {
    "CommonModel": ("Modelo base y variantes compartidas", "Define el encoder y las ramas del protocolo común. Las especializaciones que aparecen después conservan su herencia original."),
    "PosModel": ("Modelo: texto y POS", "El embedding POS se suma al embedding léxico antes del encoder. Las máscaras mantienen fuera el padding."),
    "SyntaxModel": ("Modelo: sintaxis jerárquica", "Las etiquetas sintácticas alineadas enriquecen la entrada del encoder según el protocolo de esta prueba."),
    "DeepModel": ("Modelo: cabeza profunda", "El encoder alimenta la proyección por token, el pooling con máscara y las capas densas decrecientes."),
    "HybridModel": ("Modelo: CNN y atención", "La CNN recorre las representaciones contextuales. Su rama de atención aporta logits que se suman a los de la cabeza principal."),
    "ScopeModel": ("Modelo: qué capas se entrenan", "Se controla qué parámetros reciben actualizaciones. Autograd sigue atravesando el encoder para aprender los embeddings añadidos."),
    "IdeasModel": ("Modelo: las seis intervenciones", "Aquí están el pooling aprendido, la mezcla de capas, los grupos sintácticos, la CNN dilatada y el dropout de etiquetas. R-Drop se define en la pérdida."),
    "training_loss": ("Pérdida y R-Drop", "La variante R-Drop combina dos pasadas con dropout y una penalización simétrica de desacuerdo. Se conservan los pesos de la pérdida."),
    "triplet_loss": ("Pérdida contrastiva", "La pérdida compara ejemplos positivos y negativos con las reglas de selección ya fijadas."),
    "load_qwen_reference": ("Predicciones de referencia de Qwen", "Se alinean IDs y clases antes de promediar los dos Qwen guardados. Los pesos de la mezcla permanecen fijos."),
    "minute_verbose": ("Monitor de consola existente", "Se conserva esta función y su comportamiento; esta revisión solo organiza el código."),
    "toast": ("Aviso al terminar", "Notificación de finalización utilizada por la campaña."),
}


def source(cell):
    return "".join(cell.get("source", []))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def ast_text(text):
    return ast.dump(ast.parse(text), include_attributes=False)


def program(book):
    return "\n\n".join(source(c) for c in book["cells"] if c["cell_type"] == "code")


def topic(node):
    name = getattr(node, "name", "")
    if name in MODELS:
        return name
    if name in LOOKUP:
        return LOOKUP[name]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return "imports"
    return "settings"


def description(key):
    if key in MODELS:
        return MODELS[key]
    if key in TOPICS:
        return TOPICS[key]
    return (f"Función `{key}`", "Definición independiente del bloque siguiente.")


def chunks(text):
    """Split only between complete statements, never inside a class/function.

    Avoid introducing implicit IPython display of an intermediate expression.
    Keep imports/constants together until a definition or a substantial block.
    """
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    if not tree.body:
        return [("settings", text)]
    boundaries = [(0, topic(tree.body[0]))]
    previous = None
    current = boundaries[0][1]
    for node in tree.body:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        key = topic(node)
        definition = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        prev_definition = isinstance(previous, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        # Functions stay whole. Closely related short helpers share a cell.
        want_cut = (definition or prev_definition) and (
            key != current or start - boundaries[-1][0] > 70
        )
        if want_cut and previous is not None and not isinstance(previous, ast.Expr):
            boundaries.append((start, key))
            current = key
        previous = node
    result = []
    for i, (start, key) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(lines)
        part = "".join(lines[start:end]).strip() + "\n"
        ast.parse(part)
        result.append((key, part))
    assert ast_text("\n".join(p for _, p in result)) == ast_text(text)
    return result


def rearrange(book, relative):
    result = copy.deepcopy(book)
    result["cells"] = []
    changes = []
    for index, cell in enumerate(book["cells"]):
        if cell["cell_type"] != "code":
            result["cells"].append(copy.deepcopy(cell))
            continue
        old = source(cell)
        formatted = black.format_str(old, mode=MODE) if old.strip() else old
        # Black can normalize docstring whitespace: retain literal contents exactly.
        if ast_text(formatted) != ast_text(old):
            formatted = old
        # Remove misleading inherited comments, not executable statements.
        formatted = "\n".join(line for line in formatted.splitlines() if line.strip() not in {
            "# Snapshot of the previously evaluated notebook functions; no execution on import.",
            "# Only training change: explicit Kimi class-loss multiplier.",
            "# Embedded in each convergence notebook. Never imports another project module.",
        }) + "\n"
        cell_id = cell.get("id", f"original-{index}")
        protected = cell_id in {"train", "results", "preflight", "extract", "prepare-features"}
        # Existing scientific notebooks already have a logical cell structure.
        split = relative.startswith("notebooks/convergencia/") and not protected and len(old.splitlines()) > 90
        parts = chunks(formatted) if split else [("settings", formatted)]
        for part_index, (key, text) in enumerate(parts):
            new_id = cell_id if part_index == 0 else f"{cell_id[:42]}-part-{part_index:02}"
            if len(parts) > 1:
                title, explanation = description(key)
                result["cells"].append(dict(cell_type="markdown", id=f"{new_id}-note", metadata={},
                    source=[f"<a id=\"{new_id}\"></a>\n\n### {title}\n\n{explanation}\n"]))
            new = copy.deepcopy(cell)
            new["id"] = new_id
            new["source"] = text.splitlines(keepends=True)
            new.setdefault("metadata", {})["ntl_layout"] = {"original_cell_id": cell_id, "part": part_index}
            # Preserve historical outputs once, at the end of their original block.
            if part_index < len(parts) - 1:
                new["outputs"] = []
            result["cells"].append(new)
        changes.append(dict(id=cell_id, before_lines=len(old.splitlines()), parts=len(parts),
                            after_max_lines=max(len(t.splitlines()) for _, t in parts)))
    result["metadata"]["ntl_layout"] = dict(
        version=1, original_path=relative,
        original_archive=str(BACKUP.relative_to(ROOT)),
        original_sha256=digest(json.dumps(book, sort_keys=True).encode()),
        change="Presentation only: same ordered AST, constants and stored outputs",
    )
    return result, changes


def outputs(book):
    return [o for c in book["cells"] if c["cell_type"] == "code" for o in c.get("outputs", [])]


def main():
    files = sorted((ROOT / "notebooks/convergencia").glob("*.ipynb"))
    files += [ROOT / "notebooks" / f"{name}.ipynb" for name in SIX]
    assert not BACKUP.exists(), "Original archive already exists; do not overwrite it."
    prepared, records = [], []
    for path in files:
        raw = path.read_bytes()
        book = json.loads(raw)
        relative = str(path.relative_to(ROOT))
        new, changes = rearrange(book, relative)
        new['metadata']['ntl_layout']['original_sha256'] = digest(raw)
        before, after = program(book), program(new)
        assert ast_text(before) == ast_text(after), relative
        assert outputs(book) == outputs(new), relative
        assert all(new['metadata'].get(k) == v for k, v in book['metadata'].items()), relative
        for c in new["cells"]:
            if c["cell_type"] == "code":
                compile(source(c), relative + ':' + c['id'], "exec")
        nbformat.validate(nbformat.from_dict(new))
        encoded = (json.dumps(new, ensure_ascii=False, indent=1) + "\n").encode()
        prepared.append((path, relative, raw, encoded))
        records.append(dict(path=relative, before_sha256=digest(raw), after_sha256=digest(encoded),
                            ast_equal=True, every_cell_compiles=True, outputs_equal=True,
                            metadata_preserved=True, cells=changes))
    # Validate every notebook before replacing any; preserve exact original bytes.
    with zipfile.ZipFile(BACKUP, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for _, relative, raw, _ in prepared:
            archive.writestr(relative, raw)
    for path, _, _, encoded in prepared:
        temp = path.with_suffix('.layout.tmp')
        temp.write_bytes(encoded)
        temp.replace(path)
    REPORT.write_text(json.dumps(dict(status="complete", notebooks=records,
        backup=str(BACKUP.relative_to(ROOT)), training_launched=False,
        training_process_untouched=True, formatter=f"black {black.__version__}",
        scope="Six original idea notebooks and all 21 convergence notebooks; no EDA, Kaggle submissions or exported results"),
        ensure_ascii=False, indent=2) + "\n")
    print(f"Reorganized {len(records)} notebooks; AST, cell syntax, outputs and original metadata verified.")


if __name__ == "__main__":
    main()
