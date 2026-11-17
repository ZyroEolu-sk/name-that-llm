"""Track genuine model completions and export only a balanced augmentation batch.

No network calls. Provider metadata is supplied by the collector, not independently
authenticated here. Never label a paraphrase with the model that wrote its source.
"""
import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import ROOT

TARGET = 200


def text_hash(text):
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()


# Versioned prompt plans. "v1" is the historical plan (seven topics, including
# earth science); "v2" is the batch prepared on 2026-10-23 with six topics and no
# earth-science prompts. Each plan keeps its own prefix so IDs never collide.
PROMPT_PLANS = {
    "v1": {"topics_file": "config/prompt_topics.json", "prefix": "aug_v1",
           "prompts_file": "data/augmentation/prompts.csv"},
    "v2": {"topics_file": "config/prompt_topics_v2.json", "prefix": "aug_v2",
           "prompts_file": "data/augmentation/prompts_v2.csv"},
}

PROMPT_SUFFIX = ("Write one self-contained paragraph in English of approximately {words} words. "
                 "Return only the paragraph, without a title or introductory remarks.")


def _topics_path(plan, root):
    # Fixture roots (tests) usually lack config/; fall back to the project's plan.
    candidate = Path(root) / plan["topics_file"]
    return candidate if candidate.is_file() else ROOT / plan["topics_file"]


def make_prompts(version="v1", root=ROOT):
    plan = PROMPT_PLANS[version]
    topics = json.loads(_topics_path(plan, root).read_text())
    lengths = [50, 75, 100, 150, 200] * 10 + [125]
    random.Random(42).shuffle(lengths)
    assert len(topics) == len(lengths) == 51
    return pd.DataFrame([
        {"prompt_id": f"{plan['prefix']}_{i:03d}", "topic": topic,
         "target_words": words,
         "prompt": f"{task} " + PROMPT_SUFFIX.format(words=words)}
        for i, ((topic, task), words) in enumerate(zip(topics, lengths), 1)
    ])


def all_prompt_lookup(root=ROOT):
    """prompt_id -> exact prompt text across every versioned plan whose topics exist."""
    lookup = {}
    for version, plan in PROMPT_PLANS.items():
        if _topics_path(plan, root).is_file():
            frame = make_prompts(version, root)
            lookup.update(zip(frame.prompt_id, frame.prompt))
    return lookup


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_record(record, labels, prompts, seen_hashes, seen_pairs):
    required = ["id", "model", "response_model", "provider", "response_id",
                "generated_at", "generation_parameters", "prompt_id", "prompt", "text"]
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"Missing provenance fields: {missing}")
    if record["model"] not in labels or record["response_model"] != record["model"]:
        raise ValueError("Unknown label or returned model differs from the requested label")
    if record["prompt_id"] not in prompts:
        raise ValueError("Prompt not in the independently prepared augmentation plan")
    if record["prompt"] != prompts[record["prompt_id"]]:
        raise ValueError("Request prompt differs from the stored generation plan")
    if not isinstance(record["generation_parameters"], dict):
        raise ValueError("generation_parameters must retain the actual request parameters")
    for key in required:
        if key != "generation_parameters" and (not isinstance(record[key], str) or not record[key].strip()):
            raise ValueError(f"Empty or invalid field: {key}")
    timestamp = datetime.fromisoformat(record["generated_at"].replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("generated_at must specify a timezone")
    if not 40 <= len(record["text"].split()) <= 250:
        raise ValueError("Expected a completion of 40–250 whitespace-separated words")
    digest = text_hash(record["text"])
    pair = (record["model"], record["prompt_id"])
    if digest in seen_hashes or pair in seen_pairs:
        raise ValueError("Duplicate text or model/prompt pair")
    seen_hashes.add(digest)
    seen_pairs.add(pair)
    return {**record, "text_sha256": digest, "source": "external_completion"}


def refresh(root=ROOT, incoming=None):
    root = Path(root)
    train = pd.read_csv(root / "data/train.csv")
    test = pd.read_csv(root / "data/test.csv")
    assert train.id.is_unique and train.notna().all().all()
    labels = sorted(train.model.unique())
    originals = train.groupby("model").size().reindex(labels)
    prompts = make_prompts("v1")
    prompt_lookup = all_prompt_lookup(root)
    assert set(prompt_lookup).isdisjoint(train.prompt_id)
    storage = root / "data/augmentation"
    reports = root / "reports/registry"
    storage.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    prompts.to_csv(storage / "prompts.csv", index=False)
    # Later plans are written to their own files; the historical v1 file is unchanged.
    for version, plan in PROMPT_PLANS.items():
        if version != "v1" and _topics_path(plan, root).is_file():
            make_prompts(version, root).to_csv(root / plan["prompts_file"], index=False)
    accepted_path = storage / "accepted.jsonl"
    hashes = {text_hash(t) for t in pd.concat([train.text, test.text])}
    pairs, ids = set(), set(train.id) | set(test.id)
    accepted, rejected = [], read_jsonl(storage / "rejected.jsonl")
    # Revalidate the entire collection on every run; corruption cannot silently
    # enter an exported training file.
    for record in read_jsonl(accepted_path):
        if record["id"] in ids:
            raise ValueError("Duplicate sample ID in accepted collection")
        accepted.append(check_record(record, labels, prompt_lookup, hashes, pairs))
        ids.add(record["id"])
    if incoming:
        for record in read_jsonl(Path(incoming)):
            try:
                if record.get("id") in ids:
                    raise ValueError("Duplicate sample ID")
                checked = check_record(record, labels, prompt_lookup, hashes, pairs)
                accepted.append(checked)
                ids.add(checked["id"])
            except (ValueError, TypeError) as error:
                rejected.append({"id": record.get("id"), "model": record.get("model"),
                                 "reason": str(error), "input_file": str(incoming)})
    for path, records in [(accepted_path, accepted), (storage / "rejected.jsonl", rejected)]:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    counts = pd.Series([r["model"] for r in accepted], dtype="str").value_counts().reindex(labels, fill_value=0)
    totals = originals + counts
    # Retain every official example. Extra examples are released only when all
    # classes can reach the same total, and never beyond the current pilot cap.
    balanced_total = min(TARGET, int(totals.min()))
    selected = []
    for label in labels:
        quota = max(0, balanced_total - int(originals[label]))
        candidates = sorted((r for r in accepted if r["model"] == label), key=lambda r: r["prompt_id"])
        selected.extend(candidates[:quota])
    selected_counts = pd.Series([r["model"] for r in selected], dtype="str").value_counts().reindex(labels, fill_value=0)
    rejected_counts = pd.Series([r.get("model") for r in rejected], dtype="str").value_counts().reindex(labels, fill_value=0)
    inventory = pd.DataFrame({"original": originals, "accepted_new": counts,
                              "rejected_records": rejected_counts,
                              "selected_new": selected_counts,
                              "waiting_for_balance": counts - selected_counts,
                              "training_total": originals + selected_counts,
                              "target": TARGET,
                              "remaining_to_target": (TARGET - totals).clip(lower=0)})
    inventory.index.name = "model"
    inventory.to_csv(reports / "class_counts.csv")
    pd.DataFrame(selected, columns=["id", "prompt_id", "text", "model"]).to_csv(storage / "train_extra.csv", index=False)
    jobs = []
    for label in labels:
        for row in prompts.iloc[:max(0, TARGET - int(originals[label]))].to_dict("records"):
            jobs.append({"model": label, **row, "status": "received" if (label, row["prompt_id"]) in pairs else "pending"})
    pd.DataFrame(jobs).to_csv(reports / "generation_jobs.csv", index=False)
    snapshot = {"counts": inventory.reset_index().to_dict("records"),
                "original_sha256": hashlib.sha256((root / "data/train.csv").read_bytes()).hexdigest(),
                "collection_sha256": hashlib.sha256(accepted_path.read_bytes()).hexdigest()}
    history_path = reports / "count_history.jsonl"
    history = read_jsonl(history_path)
    signature = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    if not history or history[-1]["signature"] != signature:
        with history_path.open("a") as f:
            f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                                "signature": signature, **snapshot}) + "\n")
    print(inventory.to_string())
    print(f"\nOriginal: {len(train)}; accepted new: {len(accepted)}; selected new: {len(selected)}")
    print(f"Pilot target: {TARGET * len(labels)}; still needed: {int(inventory.remaining_to_target.sum())}")
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingest", type=Path, help="JSONL with completions and actual provider metadata")
    args = parser.parse_args()
    refresh(incoming=args.ingest)
