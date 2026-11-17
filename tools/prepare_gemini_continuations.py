"""Prepare uniform same-model continuation jobs; never modifies training data."""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-3.1-pro-preview"


def split_text(text):
    words = list(re.finditer(r"\S+", text))
    candidates = [m.end() for m in re.finditer(r'[.!?][\"”’\']?(?=\s)', text)]
    candidates = [p for p in candidates if 0.30 <= len(text[:p].split()) / len(words) <= 0.70]
    if candidates:
        pos = min(candidates, key=lambda p: abs(len(text[:p].split()) / len(words) - 0.5))
        return text[:pos].strip(), text[pos:].strip(), "sentence"
    pos = words[len(words) // 2].start()
    return text[:pos].strip(), text[pos:].strip(), "word"


def make_plan(rows, samples=20, variants=2, seed=42):
    if samples < 5 or samples % 5 or variants < 1:
        raise ValueError("Use a positive multiple of 5 sources and at least one variant.")
    # Only prompts present in every original class: reusable for balanced later batches.
    models = {r["model"] for r in rows}
    groups = {}
    for row in rows:
        groups.setdefault(row["prompt_id"], set()).add(row["model"])
    eligible = sorted((r for r in rows if r["model"] == MODEL
                       and groups[r["prompt_id"]] == models),
                      key=lambda r: (len(r["text"].split()), r["id"]))
    if len({r["prompt_id"] for r in eligible}) != len(eligible):
        raise ValueError("Expected one source per model and prompt.")
    if len(eligible) < samples:
        raise ValueError("Insufficient shared source prompts.")
    rng = random.Random(seed)
    jobs = []
    for band in range(5):
        pool = eligible[len(eligible) * band // 5:len(eligible) * (band + 1) // 5]
        for row in rng.sample(pool, samples // 5):
            prefix, suffix, boundary = split_text(row["text"])
            target = len(suffix.split())
            prompt = (
                "Continue the following unfinished passage naturally, preserving its language, "
                "topic, tone and format. Return only the continuation, without repeating the "
                "passage or adding commentary. Aim for approximately "
                + str(target) + " words. Do not use tools.\n\n<passage>\n"
                + prefix + "\n</passage>"
            )
            for variant in range(1, variants + 1):
                jobs.append({
                    "id": f"gemini_cont_v001_{row['id']}_{variant}",
                    "parent_id": row["id"], "prompt_id": row["prompt_id"],
                    "model": MODEL, "variant": variant, "length_quintile": band + 1,
                    "source_words": len(row["text"].split()), "prefix": prefix,
                    "prefix_words": len(prefix.split()), "target_words": target,
                    "cut_boundary": boundary, "prompt": prompt,
                    "parent_sha256": hashlib.sha256(row["text"].encode()).hexdigest()
                })
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/augmentation/gemini_continuation_v001")
    args = parser.parse_args()
    train = ROOT / "data/train.csv"
    with train.open() as f:
        rows = list(csv.DictReader(f))
    jobs = make_plan(rows, args.samples, args.variants, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = args.output / "jobs.jsonl"
    content = "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    if plan.exists() and plan.read_text() != content:
        raise SystemExit("Plan differs: use a new output directory.")
    plan.write_text(content)
    summary = {
        "model": MODEL, "sources": args.samples, "variants_per_source": args.variants,
        "jobs": len(jobs), "seed": args.seed, "sources_per_length_quintile": args.samples // 5,
        "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
        "status": "planned_not_generated",
        "balance": "Gemini-only pilot. Do not append to the multiclass training set.",
        "validation": "Keep original prompt_id; exclude derivatives of validation prompts from fitting.",
        "identity": "Require exact model access; never relabel a newer model as this version.",
        "integration": "For strict class balance, generate matching prompt/variant cells for all classes and retain only complete cells."
    }
    (args.output / "plan.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
