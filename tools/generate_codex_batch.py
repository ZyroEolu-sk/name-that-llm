"""Generate an OpenAI augmentation batch through the authenticated Codex CLI.

Each (model, prompt) pair is one isolated `codex exec` process: exact model ID on
-m, Codex's base instructions replaced by a minimal system prompt, read-only
sandbox, no prior conversation and no dataset examples. Codex still injects some
of its own developer instructions (skills, permissions, multi-agent, environment
context); the exact injected messages are preserved in the copied rollout file.

Identity evidence is weaker than for the Claude batch: Codex exposes the model it
was configured with (thread settings / turn context) and server-side item IDs,
but not a server-returned model name. Rows are therefore labelled
`experimental_configured_model`, like the historical Astra batch.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import ROOT
from .data_registry import make_prompts, read_jsonl, text_hash
from .generate_claude_batch import SYSTEM_PROMPT, format_problems, known_hashes, now

CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
MAX_ATTEMPTS = 3
LABEL_STATUS = "experimental_configured_model"
FEATURE_FLAGS = ["features.plugins=false", "features.apps=false", "features.memories=false", "features.goals=false"]


def cli_command(cli_path, model, prompt, instructions_file, reasoning_effort=None):
    command = [cli_path, "exec", "--json", "-m", model, "--skip-git-repo-check", "-s", "read-only",
               "-c", f"model_instructions_file={instructions_file}", "-c", 'developer_instructions=""']
    for flag in FEATURE_FLAGS:
        command += ["-c", flag]
    if reasoning_effort is not None:
        command += ["-c", f'model_reasoning_effort="{reasoning_effort}"']
    return command + [prompt]


def parse_events(raw_path):
    events = []
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"type": "unparsed", "raw": line})
    thread_id = next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None)
    texts = [e["item"].get("text", "") for e in events
             if e.get("type") == "item.completed" and e.get("item", {}).get("type") == "agent_message"]
    errors = [e for e in events if e.get("type") in ("error", "turn.failed")
              or (e.get("type") == "item.completed" and e.get("item", {}).get("type") == "error")]
    completed = next((e for e in events if e.get("type") == "turn.completed"), None)
    return {"thread_id": thread_id, "texts": texts, "errors": errors, "completed": completed}


def find_rollout(thread_id):
    if not thread_id:
        return None
    matches = sorted((CODEX_HOME / "sessions").rglob(f"rollout-*{thread_id}.jsonl"))
    return matches[-1] if matches else None


def parse_rollout(path):
    info = {"configured_models": set(), "configured_efforts": set(), "provider_ids": set(), "assistant_message_ids": [],
            "reasoning_ids": [], "developer_messages": [], "assistant_texts": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        p = d.get("payload") or {}
        if d.get("type") == "turn_context" and p.get("model"):
            info["configured_models"].add(p["model"])
            effort = p.get("effort", p.get("reasoning_effort"))
            if effort is not None:
                info["configured_efforts"].add(effort)
        if d.get("type") == "event_msg" and p.get("type") == "thread_settings_applied":
            ts = p.get("thread_settings", {})
            if ts.get("model"):
                info["configured_models"].add(ts["model"])
            if ts.get("model_provider_id"):
                info["provider_ids"].add(ts["model_provider_id"])
        if d.get("type") == "response_item":
            if p.get("type") == "message" and p.get("role") == "assistant":
                info["assistant_message_ids"].append(p.get("id"))
                info["assistant_texts"].extend(c.get("text", "") for c in p.get("content", []) if c.get("type") == "output_text")
            elif p.get("type") == "message" and p.get("role") == "developer":
                info["developer_messages"].append("".join(c.get("text", "") for c in p.get("content", []))[:80])
            elif p.get("type") == "reasoning":
                info["reasoning_ids"].append(p.get("id"))
    info["configured_models"] = sorted(info["configured_models"])
    info["configured_efforts"] = sorted(info["configured_efforts"])
    info["provider_ids"] = sorted(info["provider_ids"])
    return info


def generate_one(job, batch_dir, batch_id, cli_path, instructions_file, reasoning_effort=None):
    raw_dir = batch_dir / "raw" / job["model"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")}
    attempts, parsed, rollout_info, rollout_copy, started = [], None, None, None, None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw_path = raw_dir / f"{job['prompt_id']}.attempt{attempt}.jsonl"
        started = now()
        try:
            with raw_path.open("wb") as stdout, open(os.devnull, "rb") as stdin:
                done = subprocess.run(cli_command(cli_path, job["model"], job["prompt"], instructions_file, reasoning_effort),
                                      stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, env=env,
                                      cwd=batch_dir / "workdir", timeout=600)
            code, stderr = done.returncode, done.stderr.decode("utf-8", "replace")[-1500:]
        except (subprocess.TimeoutExpired, OSError) as error:
            attempts.append({"attempt": attempt, "error": repr(error), "raw_file": str(raw_path.relative_to(ROOT))})
            time.sleep(15 * attempt)
            continue
        parsed = parse_events(raw_path)
        rollout = find_rollout(parsed["thread_id"])
        if rollout:
            rollout_copy = raw_dir / f"{job['prompt_id']}.attempt{attempt}.rollout.jsonl"
            shutil.copyfile(rollout, rollout_copy)
            rollout_info = parse_rollout(rollout_copy)
        attempts.append({"attempt": attempt, "exit_code": code, "stderr_tail": stderr.strip(),
                         "errors": [json.dumps(e)[:300] for e in parsed["errors"]],
                         "raw_file": str(raw_path.relative_to(ROOT))})
        if code == 0 and parsed["completed"] and not parsed["errors"] and "".join(parsed["texts"]).strip():
            break
        time.sleep(15 * attempt)
    parsed = parsed or {"thread_id": None, "texts": [], "errors": [], "completed": None}
    rollout_info = rollout_info or {"configured_models": [], "configured_efforts": [], "provider_ids": [],
                                                                "assistant_message_ids": [], "reasoning_ids": [],
                                                                "developer_messages": [], "assistant_texts": []}
    text_raw = "\n\n".join(parsed["texts"])
    text = text_raw.strip()
    usage = (parsed["completed"] or {}).get("usage")
    return {
        "id": f"{batch_id}_{job['model']}_{job['prompt_id']}",
        "batch_id": batch_id,
        "model": job["model"],
        "configured_models": rollout_info["configured_models"],
        "configured_efforts": rollout_info["configured_efforts"],
        "provider_ids": rollout_info["provider_ids"],
        "response_model": None,
        "provider": "openai",
        "interface": "codex-cli",
        "response_id": rollout_info["assistant_message_ids"][-1] if rollout_info["assistant_message_ids"] else None,
        "assistant_message_ids": rollout_info["assistant_message_ids"],
        "reasoning_ids": rollout_info["reasoning_ids"],
        "thread_id": parsed["thread_id"],
        "rollout_file": str(rollout_copy.relative_to(ROOT)) if rollout_copy else None,
        "injected_developer_messages": rollout_info["developer_messages"],
        "requested_at": started,
        "generated_at": now(),
        "generation_parameters": {
            "interface": "codex-cli",
            "cli_model_argument": job["model"],
            "command": cli_command(cli_path, job["model"], "<prompt>", instructions_file, reasoning_effort),
            "system_prompt": SYSTEM_PROMPT,
            "requested_reasoning_effort": reasoning_effort,
            "model_reasoning_effort": (rollout_info["configured_efforts"][0]
                                       if len(rollout_info["configured_efforts"]) == 1 else None),
            "sandbox": "read-only",
            "target_words": int(job["target_words"]),
            "topic": job["topic"],
        },
        "turn_completed": parsed["completed"] is not None,
        "n_agent_messages": len(parsed["texts"]),
        "usage": usage,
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
    if not record["turn_completed"]:
        problems.append("turn_not_completed")
    if record["n_agent_messages"] != 1:
        problems.append(f"agent_messages_{record['n_agent_messages']}")
    if record["configured_models"] != [record["model"]]:
        problems.append("configured_model_mismatch")
    if record["provider_ids"] != ["openai"]:
        problems.append("provider_not_openai")
    if record["response_id"] is None:
        problems.append("missing_response_id")
    requested = record.get("generation_parameters", {}).get("requested_reasoning_effort")
    if requested is not None and record.get("configured_efforts") != [requested]:
        problems.append("reasoning_effort_mismatch")
    return problems


def validate(records, root):
    hashes = known_hashes(root)
    for relative in ["data/generated/claude_code_v002/verified.jsonl"]:
        hashes |= {r["text_sha256"] for r in read_jsonl(root / relative)}
    seen_pairs, verified, quarantine = set(), [], []
    for record in records:
        problems = identity_problems(record) + format_problems(record)
        if record["text_sha256"] in hashes:
            problems.append("duplicate_text")
        if (record["model"], record["prompt_id"]) in seen_pairs:
            problems.append("duplicate_model_prompt_pair")
        if problems:
            quarantine.append({**record, "validation_problems": problems})
        else:
            hashes.add(record["text_sha256"])
            seen_pairs.add((record["model"], record["prompt_id"]))
            verified.append({**record, "label_status": LABEL_STATUS})
    return verified, quarantine


def write_outputs(batch_dir, config, verified, quarantine, records, started_at, cli_version, instructions_file):
    with (batch_dir / "train.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "prompt_id", "text", "model", "label_status"], lineterminator="\n")
        writer.writeheader()
        for r in sorted(verified, key=lambda r: (r["model"], r["prompt_id"])):
            writer.writerow({k: r[k] for k in writer.fieldnames})
    for name, rows in [("verified.jsonl", verified), ("quarantine.jsonl", quarantine)]:
        (batch_dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows, key=lambda r: r["id"])), encoding="utf-8")
    per_model = {}
    for model in config["requested_models"]:
        got = [r for r in records if r["model"] == model]
        ok = [r for r in verified if r["model"] == model]
        bad = [r for r in quarantine if r["model"] == model]
        per_model[model] = {"requested": len(got), "generated_with_text": sum(1 for r in got if r["text"]),
                            "accepted": len(ok), "quarantined": len(bad),
                            "quarantine_reasons": sorted({p for r in bad for p in r["validation_problems"]}),
                            "configured_models_seen": sorted({m for r in got for m in r["configured_models"]}),
                            "word_count_min": min((r["word_count"] for r in ok), default=None),
                            "word_count_max": max((r["word_count"] for r in ok), default=None)}
    manifest = {
        "batch_id": config["batch_id"], "label_status": LABEL_STATUS, "status": "generated_and_validated",
        "started_at": started_at, "finished_at": now(), "collection_method": "codex_cli_isolated_exec",
        "codex_version": cli_version, "host": platform.platform(), "config": config,
        "system_prompt": SYSTEM_PROMPT, "instructions_file": str(instructions_file),
        "model_identity_evidence": ("Exact model ID on `codex exec -m`; Codex rollout records the configured model "
                                    "(thread_settings, turn_context) and server item IDs (msg_/rs_), but no "
                                    "server-returned model name. Not verified by provider metadata."),
        "isolation": ("One process per (model, prompt); Codex base instructions replaced by a minimal system "
                      "prompt; read-only sandbox; no prior conversation and no dataset examples. Codex still "
                      "injects its own developer messages (skills, permissions, multi-agent, environment "
                      "context); they are preserved in each copied rollout file."),
        "unavailable_models": config.get("unavailable_models", {}),
        "prompts_sha256": hashlib.sha256((ROOT / config["prompts_file"]).read_bytes()).hexdigest(),
        "per_model": per_model,
        "totals": {"requested": len(records), "accepted": len(verified), "quarantined": len(quarantine)},
        "not_done": ["not ingested into data/augmentation/accepted.jsonl", "all_data.csv not rebuilt",
                     "no Kaggle submission"],
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "reports/augmentation" / f"{config['batch_id']}_batch.json").write_text(
        json.dumps({k: manifest[k] for k in ["batch_id", "label_status", "status", "started_at", "finished_at",
                                             "codex_version", "model_identity_evidence", "unavailable_models",
                                             "per_model", "totals", "not_done"]}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/generation_v2_codex.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--cli", default="codex")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    batch_dir = ROOT / config["batch_dir"]
    (batch_dir / "workdir").mkdir(parents=True, exist_ok=True)
    instructions_file = batch_dir / "system_prompt.md"
    instructions_file.write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    prompts = make_prompts("v2")
    assert prompts.equals(pd.read_csv(ROOT / config["prompts_file"]))
    labels = sorted(pd.read_csv(ROOT / "data/train.csv").model.unique())
    assert set(config["requested_models"]) <= set(labels)
    cli_version = subprocess.run([args.cli, "--version"], capture_output=True, text=True).stdout.strip()
    responses_path = batch_dir / "responses.jsonl"
    started_at = now()
    if not args.validate_only:
        done = {(r["model"], r["prompt_id"]) for r in read_jsonl(responses_path)}
        shared = prompts.iloc[:config["shared_prompts"]].to_dict("records")
        jobs = [{"model": m, **row} for m in config["requested_models"] for row in shared if (m, row["prompt_id"]) not in done]
        if args.limit:
            jobs = jobs[:args.limit]
        print(f"{len(jobs)} jobs ({len(done)} stored), {args.workers} workers, {cli_version}", flush=True)
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=args.workers) as pool, responses_path.open("a", encoding="utf-8") as out:
            futures = [pool.submit(generate_one, job, batch_dir, config["batch_id"], args.cli, instructions_file) for job in jobs]
            for n, future in enumerate(as_completed(futures), 1):
                record = future.result()
                with lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                print(f"[{n}/{len(jobs)}] {record['model']} {record['prompt_id']} configured={record['configured_models']} "
                      f"words={record['word_count']} id={record['response_id']}", flush=True)
    records = read_jsonl(responses_path)
    verified, quarantine = validate(records, ROOT)
    manifest = write_outputs(batch_dir, config, verified, quarantine, records, started_at, cli_version, instructions_file)
    print(json.dumps(manifest["per_model"], indent=2))
    print(manifest["totals"])


if __name__ == "__main__":
    main()
