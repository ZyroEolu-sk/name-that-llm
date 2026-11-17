"""Execute the notebook's own definitions and train cell, without extra model logic."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
parser = argparse.ArgumentParser()
parser.add_argument("--preflight-only", action="store_true")
args = parser.parse_args()
book = json.loads(
    (ROOT / "notebooks/convergencia/qwen_pca_angulos_fc.ipynb").read_text()
)
definitions = "".join(
    "".join(c["source"]) for c in book["cells"] if c["metadata"].get("pca_definition")
)
assert (
    hashlib.sha256(definitions.encode()).hexdigest()
    == book["metadata"]["name_that_llm"]["core_sha256"]
)
assert definitions == (ROOT / "research/20261114/pca_qwen/core.py").read_text()
ns = {"PREFLIGHT_ONLY": args.preflight_only}
for cell in book["cells"]:
    if cell["cell_type"] != "code" or cell["id"] == "results":
        continue
    exec(
        compile(
            "".join(cell["source"]), "qwen_pca_angulos_fc.ipynb:" + cell["id"], "exec"
        ),
        ns,
    )
