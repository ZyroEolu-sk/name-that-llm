"""Read frozen source cells for historical notebook constructors.

Training executes the visible notebook. Only constructors that patch the old
source text need its original formatting and cell IDs.
"""

import ast
import json
from pathlib import Path
import zipfile


def load_build_source(path):
    current = json.loads(Path(path).read_text())
    layout = current.get("metadata", {}).get("ntl_layout")
    if not layout:
        return current

    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(root / layout["original_archive"]) as archive:
        original = json.loads(archive.read(layout["original_path"]))

    def ordered_ast(book):
        code = "\n\n".join(
            "".join(cell["source"])
            for cell in book["cells"]
            if cell["cell_type"] == "code"
        )
        return ast.dump(ast.parse(code), include_attributes=False)

    if ordered_ast(current) != ordered_ast(original):
        raise ValueError(
            "Notebook logic changed after its presentation refactor; "
            "update the historical constructor explicitly."
        )
    return original
