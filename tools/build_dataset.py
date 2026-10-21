"""Rebuild a labeled data catalog from original training data and generated batches.

The catalog is a derived CSV, not a replacement for immutable source batches.
It includes experimental/unverified labels explicitly and does not select which
rows should participate in an experiment. Official unlabeled test rows are not
training samples and remain in their source file.
"""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from . import ROOT
from .data_registry import text_hash

SAMPLE_COLUMNS = ["id", "prompt_id", "text", "model"]
COLUMNS = SAMPLE_COLUMNS + ["source", "batch_id", "label_status", "source_file"]


def read_records(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(SAMPLE_COLUMNS) <= set(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {path}: {SAMPLE_COLUMNS}")
        return list(reader)


def discover_sources(root):
    root = Path(root)
    originals = [path for path in (root / "data/original/train.csv", root / "data/train.csv")
                 if path.is_file()]
    if len(originals) != 1:
        raise ValueError("Expected exactly one original train.csv in data/original/ or data/.")
    sources = [(originals[0], "original", "original", "competition_label")]

    # Current layout: use enriched records instead of counting their raw and
    # training exports again. Preserve the provisional Astra label.
    legacy = root / "data/augmentation"
    for filename, batch, status in [
        ("astra_agent_experimental.jsonl", "astra_v001", "experimental_configured_model"),
        ("accepted.jsonl", "registry", "collector_metadata"),
    ]:
        path = legacy / filename
        if path.is_file():
            sources.append((path, "generated", batch, status))

    # Future batches need one canonical train.csv with the four sample columns.
    # Provenance can be supplied per row or as label_status in manifest.json.
    generated = root / "data/generated"
    if generated.is_dir():
        for batch in sorted(generated.iterdir()):
            if not batch.is_dir() or batch.name.startswith("."):
                continue
            path = batch / "train.csv"
            if not path.is_file():
                raise ValueError(f"Generated batch has no canonical train.csv: {batch}")
            status = "unverified"
            manifest = batch / "manifest.json"
            if manifest.is_file():
                status = json.loads(manifest.read_text(encoding="utf-8")).get("label_status", status)
            if not isinstance(status, str) or not status.strip():
                raise ValueError(f"Invalid label_status in {manifest}")
            sources.append((path, "generated", batch.name, status))
    return sources


def build_dataset(root=ROOT, output=None):
    root = Path(root).resolve()
    destination = Path(output) if output is not None else Path("data/all_data.csv")
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    sources = discover_sources(root)
    if destination in {path.resolve() for path, *_ in sources}:
        raise ValueError("The catalog output must not overwrite a source file.")

    rows, seen = [], {}
    for path, source, batch, status in sources:
        for index, record in enumerate(read_records(path), 1):
            if not isinstance(record, dict) or any(
                not isinstance(record.get(column), str) or not record[column].strip()
                for column in SAMPLE_COLUMNS
            ):
                raise ValueError(f"Invalid labeled sample in {path}, record {index}")
            # IDs identify samples; repeated exports of the same sample count
            # once. Conflicting labels, prompts or texts must be resolved first.
            identity = (record["prompt_id"], record["text"], record["model"])
            if record["id"] in seen:
                if seen[record["id"]] != identity:
                    raise ValueError(f"Conflicting sample ID {record['id']!r} in {path}")
                continue
            label_status = status if source == "original" else record.get("label_status") or status
            if not isinstance(label_status, str) or not label_status.strip():
                raise ValueError(f"Invalid label_status for {record['id']!r} in {path}")
            if record.get("text_sha256") and record["text_sha256"] != text_hash(record["text"]):
                raise ValueError(f"Text hash mismatch for {record['id']!r} in {path}")
            seen[record["id"]] = identity
            rows.append({**{column: record[column] for column in SAMPLE_COLUMNS},
                         "source": source, "batch_id": batch, "label_status": label_status,
                         "source_file": path.relative_to(root).as_posix()})

    # Validate all inputs before replacing the old catalog, then publish atomically.
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=destination.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Catalog path, relative to the project root")
    args = parser.parse_args()
    destination, rows = build_dataset(output=args.output)
    counts = {}
    for row in rows:
        key = (row["source"], row["batch_id"])
        counts[key] = counts.get(key, 0) + 1
    print(f"Saved {destination}: {len(rows)} labeled samples")
    for (source, batch), count in counts.items():
        print(f"  {source}/{batch}: {count}")
