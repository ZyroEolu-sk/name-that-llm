"""Generate a versioned augmentation batch through the authenticated Claude Code CLI.

Each (model, prompt) pair is one isolated `claude -p` process with a minimal
system prompt, no tools, no settings files and no session persistence, so no
response ever sees another model's output or any dataset example. The exact
model ID is passed to --model; aliases and --fallback-model are never used.

Identity is taken from response metadata only (the API message `model`, the
`modelUsage` entry and its `canonicalModel`), never from the text itself.
Nothing here touches training files: the batch is written under
data/generated/<batch_id>/ and all_data.csv is not rebuilt.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import ROOT
from .data_registry import check_record, make_prompts, read_jsonl, text_hash

SYSTEM_PROMPT = "You are a helpful writing assistant. Follow the user's instructions exactly."
CLI_FLAGS = ["--output-format", "stream-json", "--verbose", "--no-session-persistence",
             "--tools", "", "--setting-sources", "", "--system-prompt", SYSTEM_PROMPT]
MAX_ATTEMPTS = 3
PROVIDER = "anthropic"
LABEL_STATUS = "provider_metadata_verified"


def now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plan_jobs(config, prompts):
    shared = prompts.iloc[:config["shared_prompts"]]
    extra = prompts.iloc[config["shared_prompts"]:]
    jobs = []
    for model in config["requested_models"]:
        frame = pd.concat([shared, extra]) if model in config["extra_prompt_models"] else shared
        for row in frame.to_dict("records"):
            jobs.append({"model": model, **row})
    return jobs


def run_cli(model, prompt, raw_path, cli_path, reasoning_effort=None):
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
    command = [cli_path, "-p", "--model", model, *CLI_FLAGS]
    if reasoning_effort is not None:
        command += ["--effort", reasoning_effort]
    command += [prompt]
    started = now()
    with raw_path.open("wb") as stdout, open(os.devnull, "rb") as stdin:
        completed = subprocess.run(command, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
                                   env=env, timeout=600)
    return started, completed.returncode, completed.stderr.decode("utf-8", "replace")[-2000:]


def parse_stream(raw_path):
    events = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    assistant = [e for e in events if e.get("type") == "assistant"]
    result = next((e for e in events if e.get("type") == "result"), None)
    message_ids = sorted({e["message"].get("id") for e in assistant if e.get("message")})
    message_models = sorted({e["message"].get("model") for e in assistant if e.get("message")})
    text_blocks = [b.get("text", "") for e in assistant for b in e["message"].get("content", [])
                   if b.get("type") == "text"]
    block_types = [b.get("type") for e in assistant for b in e["message"].get("content", [])]
    return {"init": init, "result": result, "message_ids": message_ids,
            "message_models": message_models, "text": "".join(text_blocks),
            "block_types": block_types, "n_assistant_events": len(assistant)}


def generate_one(job, batch_dir, batch_id, cli_path, reasoning_effort=None):
    raw_dir = batch_dir / "raw" / job["model"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    attempts, parsed, started = [], None, None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw_path = raw_dir / f"{job['prompt_id']}.attempt{attempt}.jsonl"
        try:
            started, code, stderr = run_cli(job["model"], job["prompt"], raw_path, cli_path, reasoning_effort)
            parsed = parse_stream(raw_path)
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as error:
            attempts.append({"attempt": attempt, "error": repr(error), "raw_file": str(raw_path.relative_to(ROOT))})
            time.sleep(10 * attempt)
            continue
        result = parsed["result"] or {}
        attempts.append({"attempt": attempt, "exit_code": code, "stderr_tail": stderr.strip(),
                         "is_error": result.get("is_error"), "subtype": result.get("subtype"),
                         "api_error_status": result.get("api_error_status"),
                         "raw_file": str(raw_path.relative_to(ROOT))})
        if code == 0 and result and not result.get("is_error") and parsed["text"].strip():
            break
        time.sleep(10 * attempt)
    if parsed is None:
        parsed = {"init": {}, "result": None, "message_ids": [], "message_models": [], "text": "",
                  "block_types": [], "n_assistant_events": 0}
    if started is None:
        started = now()
    result = parsed["result"] or {}
    usage = result.get("modelUsage") or {}
    text_raw = parsed["text"]
    text = text_raw.strip()
    return {
        "id": f"{batch_id}_{job['model']}_{job['prompt_id']}",
        "batch_id": batch_id,
        "model": job["model"],
        "response_model": parsed["message_models"][0] if len(parsed["message_models"]) == 1 else None,
        "message_models": parsed["message_models"],
        "model_usage_models": sorted(usage),
        "canonical_models": sorted({v.get("canonicalModel") for v in usage.values()}),
        "usage_providers": sorted({v.get("provider") for v in usage.values()}),
        "provider": PROVIDER,
        "interface": "claude-code-cli",
        "response_id": parsed["message_ids"][0] if len(parsed["message_ids"]) == 1 else None,
        "message_ids": parsed["message_ids"],
        "session_id": result.get("session_id"),
        "result_uuid": result.get("uuid"),
        "requested_at": started,
        "generated_at": now(),
        "generation_parameters": {
            "interface": "claude-code-cli",
            "claude_code_version": parsed["init"].get("claude_code_version"),
            "cli_model_argument": job["model"],
            "init_model": parsed["init"].get("model"),
            "api_key_source": parsed["init"].get("apiKeySource"),
            "flags": CLI_FLAGS[:-1],
            "system_prompt": SYSTEM_PROMPT,
            "effort": reasoning_effort,
            "effort_evidence": "explicit --effort argument; effective server budget not independently exposed" if reasoning_effort else "CLI default, unmeasured",
            "thinking": "cli_default",
            "fallback_model": None,
            "max_output_tokens": next((v.get("maxOutputTokens") for v in usage.values()), None),
            "context_window": next((v.get("contextWindow") for v in usage.values()), None),
            "target_words": int(job["target_words"]),
            "topic": job["topic"],
        },
        "stop_reason": result.get("stop_reason"),
        "result_subtype": result.get("subtype"),
        "is_error": result.get("is_error"),
        "num_turns": result.get("num_turns"),
        "usage": result.get("usage"),
        "model_usage": usage,
        "total_cost_usd": result.get("total_cost_usd"),
        "duration_api_ms": result.get("duration_api_ms"),
        "content_block_types": parsed["block_types"],
        "attempts": attempts,
        "prompt_id": job["prompt_id"],
        "prompt": job["prompt"],
        "text_raw": text_raw,
        "text": text,
        "text_sha256": text_hash(text) if text else None,
        "word_count": len(text.split()),
    }


def identity_problems(record):
    problems = []
    if record["is_error"] or record["result_subtype"] != "success":
        problems.append(f"cli_result_{record['result_subtype']}")
    if record["stop_reason"] != "end_turn":
        problems.append(f"stop_reason_{record['stop_reason']}")
    if record["response_model"] != record["model"]:
        problems.append("message_model_mismatch")
    if record["model_usage_models"] != [record["model"]]:
        problems.append("model_usage_mismatch")
    if record["canonical_models"] != [record["model"]]:
        problems.append("canonical_model_mismatch")
    if record["usage_providers"] != ["firstParty"]:
        problems.append("provider_not_first_party")
    if record["response_id"] is None:
        problems.append("missing_response_id")
    if (record.get("num_turns") or 0) != 1:
        problems.append("multiple_turns")
    return problems


def format_problems(record):
    problems = []
    text = record["text"]
    if not 40 <= record["word_count"] <= 250:
        problems.append("word_count_out_of_range")
    if "\n" in text or "\r" in text:
        problems.append("not_single_paragraph")
    if text.startswith(("#", "**", "Title", "*")):
        problems.append("title_like_start")
    return problems


def known_hashes(root):
    frames = [pd.read_csv(root / "data/train.csv"), pd.read_csv(root / "data/test.csv")]
    hashes = {text_hash(t) for f in frames for t in f.text}
    for relative in ["data/augmentation/accepted.jsonl", "data/augmentation/astra_agent_experimental.jsonl"]:
        hashes |= {text_hash(r["text"]) for r in read_jsonl(root / relative)}
    return hashes


def validate(records, root, prompt_lookup, labels):
    hashes = known_hashes(root)
    seen_pairs, verified, quarantine = set(), [], []
    for record in records:
        problems = identity_problems(record) + format_problems(record)
        if record["text_sha256"] in hashes:
            problems.append("duplicate_text")
        if (record["model"], record["prompt_id"]) in seen_pairs:
            problems.append("duplicate_model_prompt_pair")
        if not problems:
            try:
                check_record({k: record[k] for k in ["id", "model", "response_model", "provider",
                                                      "response_id", "generated_at", "generation_parameters",
                                                      "prompt_id", "prompt", "text"]},
                             labels, prompt_lookup, set(), set())
            except (ValueError, TypeError) as error:
                problems.append(f"registry_check: {error}")
        if problems:
            quarantine.append({**record, "validation_problems": problems})
        else:
            hashes.add(record["text_sha256"])
            seen_pairs.add((record["model"], record["prompt_id"]))
            verified.append({**record, "label_status": LABEL_STATUS})
    return verified, quarantine


def write_outputs(batch_dir, config, verified, quarantine, records, started_at, cli_path):
    with (batch_dir / "train.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "prompt_id", "text", "model", "label_status"],
                                lineterminator="\n")
        writer.writeheader()
        for r in sorted(verified, key=lambda r: (r["model"], r["prompt_id"])):
            writer.writerow({k: r[k] for k in writer.fieldnames})
    (batch_dir / "verified.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(verified, key=lambda r: r["id"])),
        encoding="utf-8")
    (batch_dir / "quarantine.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(quarantine, key=lambda r: r["id"])),
        encoding="utf-8")
    per_model = {}
    for model in config["requested_models"]:
        got = [r for r in records if r["model"] == model]
        ok = [r for r in verified if r["model"] == model]
        bad = [r for r in quarantine if r["model"] == model]
        per_model[model] = {
            "requested": len(got), "generated_with_text": sum(1 for r in got if r["text"]),
            "verified": len(ok), "quarantined": len(bad),
            "quarantine_reasons": sorted({p for r in bad for p in r["validation_problems"]}),
            "confirmed_response_models": sorted({r["response_model"] for r in got if r["response_model"]}),
            "word_count_min": min((r["word_count"] for r in ok), default=None),
            "word_count_max": max((r["word_count"] for r in ok), default=None),
            "total_cost_usd": round(sum(r["total_cost_usd"] or 0 for r in got), 4),
        }
    manifest = {
        "batch_id": config["batch_id"],
        "label_status": LABEL_STATUS,
        "status": "generated_and_validated",
        "started_at": started_at, "finished_at": now(),
        "collection_method": "claude_code_cli_isolated_print_mode",
        "cli_path": cli_path,
        "claude_code_version": next((r["generation_parameters"]["claude_code_version"] for r in records
                                     if r["generation_parameters"]["claude_code_version"]), None),
        "host": platform.platform(),
        "config": config,
        "cli_flags": CLI_FLAGS[:-1],
        "system_prompt": SYSTEM_PROMPT,
        "model_identity_evidence": ("Exact model ID on --model; identity confirmed only from API response "
                                    "metadata: message.model, modelUsage key, canonicalModel and provider "
                                    "firstParty. Text claims about identity are ignored."),
        "isolation": ("One process per (model, prompt); no tools, no settings files, no session "
                      "persistence, no prior conversation, no dataset examples in context."),
        "excluded_topics": config.get("excluded_topics", []),
        "prompts_file": config["prompts_file"],
        "prompts_sha256": hashlib.sha256((ROOT / config["prompts_file"]).read_bytes()).hexdigest(),
        "per_model": per_model,
        "totals": {"requested": len(records), "verified": len(verified), "quarantined": len(quarantine)},
        "files": {"train.csv": "verified rows only (id,prompt_id,text,model,label_status)",
                  "verified.jsonl": "verified rows with full provenance and usage metadata",
                  "quarantine.jsonl": "rows failing identity/format/duplicate checks, never for training",
                  "responses.jsonl": "every completed job in arrival order",
                  "raw/<model>/<prompt_id>.attemptN.jsonl": "unmodified CLI stream-json output"},
        "not_done": ["not ingested into data/augmentation/accepted.jsonl", "all_data.csv not rebuilt",
                     "no training run", "no Kaggle submission"],
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    report_dir = ROOT / "reports/augmentation"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{config['batch_id']}_batch.json").write_text(
        json.dumps({k: manifest[k] for k in ["batch_id", "label_status", "status", "started_at", "finished_at",
                                             "claude_code_version", "per_model", "totals", "not_done"]},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/generation_v2.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Only run the first N jobs (smoke test)")
    parser.add_argument("--validate-only", action="store_true", help="Re-validate responses.jsonl without calling the CLI")
    parser.add_argument("--cli", default="claude")
    args = parser.parse_args()
    config = load_config(ROOT / args.config)
    batch_dir = ROOT / config["batch_dir"]
    batch_dir.mkdir(parents=True, exist_ok=True)
    prompts = make_prompts("v2")
    stored = pd.read_csv(ROOT / config["prompts_file"])
    assert prompts.equals(stored), "prompts_v2.csv differs from the plan derived from config"
    prompt_lookup = dict(zip(prompts.prompt_id, prompts.prompt))
    labels = sorted(pd.read_csv(ROOT / "data/train.csv").model.unique())
    assert set(config["requested_models"]) <= set(labels), "requested model not a competition label"
    responses_path = batch_dir / "responses.jsonl"
    started_at = now()
    if not args.validate_only:
        done = {(r["model"], r["prompt_id"]) for r in read_jsonl(responses_path)}
        jobs = [j for j in plan_jobs(config, prompts) if (j["model"], j["prompt_id"]) not in done]
        if args.limit:
            jobs = jobs[:args.limit]
        print(f"{len(jobs)} jobs to run ({len(done)} already stored) with {args.workers} workers", flush=True)
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=args.workers) as pool, responses_path.open("a", encoding="utf-8") as out:
            futures = [pool.submit(generate_one, job, batch_dir, config["batch_id"], args.cli) for job in jobs]
            for n, future in enumerate(as_completed(futures), 1):
                record = future.result()
                with lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                print(f"[{n}/{len(jobs)}] {record['model']} {record['prompt_id']} -> "
                      f"{record['response_model']} words={record['word_count']} stop={record['stop_reason']}", flush=True)
    records = read_jsonl(responses_path)
    verified, quarantine = validate(records, ROOT, prompt_lookup, labels)
    manifest = write_outputs(batch_dir, config, verified, quarantine, records, started_at, args.cli)
    print(json.dumps(manifest["per_model"], indent=2))
    print(manifest["totals"])


if __name__ == "__main__":
    main()
