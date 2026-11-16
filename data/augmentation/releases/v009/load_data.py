"""Standalone integrity checks and loader. Python 3.10+, standard library only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent

def text_hash(text):
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().casefold().encode()).hexdigest()

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def verify(directory=HERE):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    expected = {"README.md", "AGENTS.md", "samples.csv", "prompts.csv", "provenance.jsonl", "coverage.csv", "load_data.py"}
    if set(manifest["files_sha256"]) != expected:
        raise ValueError("Unexpected package file inventory")
    for name, digest in manifest["files_sha256"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Hash mismatch: " + name)
    rows = read_csv(directory / "samples.csv")
    prompts = read_csv(directory / "prompts.csv")
    prompt_lookup = {p["prompt_id"]: p for p in prompts}
    if len(prompt_lookup) != len(prompts) or len(prompts) != 1152:
        raise ValueError("Expected 1152 unique v009 prompts")
    fit = set(manifest['source_fit_groups'])
    reserved = set(manifest['excluded_dev_groups']) | set(manifest['excluded_holdout_groups'])
    if len(fit) != 96 or len(reserved) != 54 or fit & reserved:
        raise ValueError('Invalid original prompt partition')
    if {p['source_prompt_group'] for p in prompts} != fit:
        raise ValueError('Reconstructed prompts must come only from original fit groups')
    for p in prompts:
        if not p['prompt'].startswith(p['inferred_prompt'] + ' Write one self-contained paragraph'):
            raise ValueError('Reconstruction modified beyond declared wrapper')
        if p['reconstruction_source_sha256'] != manifest['prompt_source_sha256']:
            raise ValueError('Reconstruction source hash mismatch')
    ledger = [json.loads(line) for line in (directory / "provenance.jsonl").read_text().splitlines()]
    evidence = {r["id"]: r for r in ledger}
    if len(evidence) != len(ledger) or len(rows) != len(ledger):
        raise ValueError("Provenance must be one-to-one")
    ids, pairs, hashes = set(), set(), set()
    models = set(manifest["class_labels"])
    if len(models) != 18:
        raise ValueError("The class roster must retain all 18 models")
    for row in rows:
        key = (row["model"], row["prompt_id"])
        digest = text_hash(row["text"])
        if row["id"] in ids or key in pairs or digest in hashes:
            raise ValueError("Duplicate sample, model/prompt pair, or normalized text")
        ids.add(row["id"]); pairs.add(key); hashes.add(digest)
        if row["model"] != row["training_target"] or row["model"] not in models or "surrogate" in row["label_status"]:
            raise ValueError("Invalid or substituted label")
        if digest != row["text_sha256"] or not 40 <= len(row["text"].split()) <= 250 or "\n" in row["text"] or "\r" in row["text"]:
            raise ValueError("Invalid text or format")
        p = prompt_lookup[row["prompt_id"]]
        if any(row[k] != p[k] for k in ["domain", "subtopic", "source_prompt_group", "target_words"]):
            raise ValueError("Prompt metadata mismatch")
        e = evidence[row["id"]]
        for key in ["model", "training_target", "prompt_id", "source_batch", "label_status", "source_label_status", "text_sha256"]:
            if e[key] != row[key]:
                raise ValueError("Sample/provenance mismatch: " + key)
        if e["prompt"] != p["prompt"] or row["provenance_id"] != row["id"]:
            raise ValueError("Prompt or provenance join mismatch")
    if set(evidence) != ids or len(rows) != manifest["accepted_rows"]:
        raise ValueError("Manifest count mismatch")
    if dict(Counter(r["source_batch"] for r in rows)) != manifest["rows_by_source_batch"]:
        raise ValueError("Source counts mismatch")
    counts = {m: sum(r["model"] == m for r in rows) for m in manifest["class_labels"]}
    if counts != manifest["rows_by_model"]:
        raise ValueError("Model counts mismatch")
    coverage = Counter((r["model"], r["source_batch"], r["domain"]) for r in rows)
    supplied = read_csv(directory / "coverage.csv")
    if len(supplied) != len(coverage) or any(coverage[(r["model"],r["source_batch"],r["domain"])] != int(r["rows"]) for r in supplied):
        raise ValueError("Coverage mismatch")
    return manifest

def load_samples(directory=HERE, *, include_platform_bots=False):
    """Validate first; Poe bot records require explicit opt-in."""
    verify(directory)
    rows = read_csv(Path(directory) / "samples.csv")
    if not include_platform_bots:
        rows = [r for r in rows if r["label_status"] != "experimental_platform_selected_bot"]
    return rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = verify()
    print(json.dumps({"verified": True, "accepted_rows": manifest["accepted_rows"], "rows_by_model": manifest["rows_by_model"]}, indent=2))
