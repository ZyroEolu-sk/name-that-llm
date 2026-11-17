import json, os
from pathlib import Path
root=Path(__file__).resolve().parents[3]; os.chdir(root)
book=json.loads((root/'notebooks/convergencia/boosting_neuronal_secuencial.ipynb').read_text())
ns={"__name__":"__notebook__"}
for c in book["cells"]:
    if c["cell_type"]=="code" and (c["metadata"].get("boost_definition") or c["id"]=="train"):
        exec(compile("".join(c["source"]),c["id"],"exec"),ns)
