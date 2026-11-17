"""Run only the observer cell, without occupying a GPU or training kernel."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
notebook = ROOT / "notebooks/convergencia/avisos_finalizacion.ipynb"
for cell in json.loads(notebook.read_text())["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), str(notebook), "exec"))
