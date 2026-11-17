"""Collect an isolated augmentation pilot; originals and historical batches stay immutable."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
import tempfile
from pathlib import Path
import subprocess

import pandas as pd
from . import ROOT
from .data_registry import text_hash

OUT = ROOT / "data/augmentation/pilot_v003"
PROMPT_PREFIX = "aug_v3"
ORIGIN_GROUPS = [""] * 10
REQUEST_MODELS = None
PER_MODEL = 10
SOURCES = ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra")
COLUMNS = ["id", "prompt_id", "source_prompt_group", "topic", "target_words", "text", "model", "training_target", "label_status", "source_label_status", "text_sha256", "evidence_file"]
TASKS = [
    ("physics", "Explain why a bicycle is easier to balance while moving than while standing still."),
    ("biology", "Explain how a seed can stay dormant and later begin growing when conditions improve."),
    ("mathematics", "Explain why a negative number multiplied by another negative number gives a positive result."),
    ("computing", "Explain why a database uses transactions when several people update the same records."),
    ("philosophy", "Discuss whether a promise should always be kept when circumstances change unexpectedly."),
    ("creative", "Describe a violin repairer discovering a handwritten letter inside an old instrument."),
    ("physics", "Explain why a metal bench feels colder than a wooden bench at the same temperature."),
    ("biology", "Explain how a chameleon changes its skin color without replacing its skin cells."),
    ("computing", "Explain why a computer can appear frozen while it is waiting for a network response."),
    ("creative", "Describe a lighthouse keeper watching the first ship arrive after a week of storms."),
]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def write_frame(path, frame):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        frame.to_csv(f, index=False)
    os.replace(f.name, path)


def prepare():
    labels = sorted(pd.read_csv(ROOT / "data/train.csv").model.unique())
    prompts = [{"prompt_id": f"{PROMPT_PREFIX}_{i:03d}", "topic": topic, "target_words": words,
                "prompt": task + f" Write one self-contained paragraph in English of approximately {words} words. Return only the paragraph, without a title or introductory remarks."}
               for i, ((topic, task), words) in enumerate(zip(TASKS, ([50, 75, 100, 150, 200] * ((len(TASKS) + 4) // 5))[:len(TASKS)]), 1)]
    for prompt, origin in zip(prompts, ORIGIN_GROUPS):
        prompt["source_prompt_group"] = origin
    jobs = []
    for target in labels:
        for i, prompt in enumerate(prompts):
            model = SOURCES[i % len(SOURCES)] if target == "gpt-5.5" else target
            jobs.append({**prompt, "model": model, "training_target": target,
                         "id": f"{model}__{prompt['prompt_id']}__as_{target}"})
    plan = {"batch_id": OUT.name, "purpose": "New augmentation only; training deferred by user",
            "target_per_class": PER_MODEL, "classes": labels, "jobs": jobs,
            "proxy_mapping": {"gpt-5.5": list(SOURCES)},
            "general_domains": ["physics", "biology", "mathematics", "computing", "philosophy", "creative"],
            "theme_provenance": "Competition-topic variants retain source_prompt_group; exclude derivatives whenever their source group is held out in future validation.",
            "identity_limitation": "Configured model or browser selection unless provider metadata is available. GPT-5.5 targets are explicit experimental surrogates, not genuine GPT-5.5 responses.",
            "reference_submission": "kai0806dr/name-that-llm-reliable-private-ensemble, submission 57711301, public score 0.632"}
    path = OUT / "plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != plan:
            previous_jobs = {j["id"]: j for j in old["jobs"]}
            new_jobs = {j["id"]: j for j in jobs}
            if (old["target_per_class"] > PER_MODEL or old["classes"] != labels
                    or any(new_jobs.get(key) != job for key, job in previous_jobs.items())):
                raise ValueError("Existing plan differs beyond an authorized size extension")
            history = OUT / "plan_history" / f"{old['target_per_class']}_per_class.json"
            if not history.exists():
                save(history, old)
            save(path, plan)
    else:
        save(path, plan)
    write_frame(OUT / "prompts.csv", pd.DataFrame(prompts))
    for name in ("responses", "requests", "raw", "blocked"):
        (OUT / name).mkdir(exist_ok=True)
    export()
    return plan


def validate_rows(rows, forbidden):
    seen = set(forbidden)
    ids, pairs = set(), set()
    for r in rows:
        if r["id"] in ids or (r["training_target"], r["prompt_id"]) in pairs:
            raise ValueError("Duplicate sample ID or target/prompt pair")
        digest = text_hash(r["text"])
        if digest in seen:
            raise ValueError("Duplicate or held-out text")
        if r["text_sha256"] != digest:
            raise ValueError("Text hash mismatch")
        if r["model"] != r["training_target"]:
            if (r["training_target"] != "gpt-5.5" or r["model"] not in SOURCES
                    or r["label_status"] != "experimental_surrogate"):
                raise ValueError("Undeclared surrogate mapping")
        elif r["label_status"] == "experimental_surrogate":
            raise ValueError("Unexpected surrogate status")
        ids.add(r["id"])
        pairs.add((r["training_target"], r["prompt_id"]))
        seen.add(digest)


def forbidden_hashes():
    files = [ROOT / "data/train.csv", ROOT / "data/test.csv",
             ROOT / "data/augmentation/train_extra_astra_experimental.csv"]
    files.extend((ROOT / "data/generated").glob("*/train.csv"))
    files.extend(p for p in (ROOT / "data/augmentation").glob("pilot_*/samples.csv") if p.parent != OUT)
    return {text_hash(t) for p in files if p.exists() for t in pd.read_csv(p).text}


def select_balanced(rows, classes, per_class=50):
    """Keep exactly the same sample count for every sufficiently covered target."""
    selected = []
    bridge_ids = {f"aug_v4_{i:03d}" for i in range(51, 57)}
    for label in classes:
        candidates = [r for r in rows if r["training_target"] == label]
        if len(candidates) >= per_class:
            selected.extend(sorted(candidates, key=lambda r: (r["prompt_id"] not in bridge_ids,
                                                              r["prompt_id"], r["id"]))[:per_class])
    return selected


def export():
    plan = json.loads((OUT / "plan.json").read_text())
    jobs = {j["id"]: j for j in plan["jobs"]}
    rows, outcomes = [], []
    for path in sorted((OUT / "responses").glob("*.json")):
        r = json.loads(path.read_text())
        j = jobs[r["id"]]
        for key in ("model", "training_target", "prompt_id", "prompt", "source_prompt_group", "topic", "target_words"):
            if r[key] != j[key]:
                raise ValueError(f"Saved response differs from plan: {key}")
        outcomes.append(r)
        if r["disposition"] != "accepted":
            continue
        if not 40 <= len(r["text"].split()) <= 250 or "\n" in r["text"] or "\r" in r["text"]:
            raise ValueError("Invalid accepted response format")
        rows.append({**r, "id": plan["batch_id"] + "_" + r["id"],
                     "evidence_file": str(path.relative_to(ROOT))})
    validate_rows(rows, forbidden_hashes())
    write_frame(OUT / "samples.csv", pd.DataFrame(rows, columns=COLUMNS))
    balanced = select_balanced(rows, plan["classes"])
    write_frame(OUT / "balanced_50_available.csv", pd.DataFrame(balanced, columns=COLUMNS))
    counts = []
    for label in plan["classes"]:
        own = [r for r in rows if r["training_target"] == label]
        blocked = OUT / "blocked" / (label + ".json")
        counts.append({"model": label, "planned": plan["target_per_class"], "added": len(own),
                       "direct_target_rows": sum(r["model"] == label for r in own),
                       "surrogate_rows": sum(r["model"] != label for r in own),
                       "missing_to_minimum": max((50 if plan["target_per_class"] >= 50 else plan["target_per_class"]) - len(own), 0),
                       "six_domain_bridge_rows": sum(r["prompt_id"] in {f"aug_v4_{i:03d}" for i in range(51, 57)} for r in own),
                       "blocked": json.loads(blocked.read_text()).get("reason", "") if blocked.exists() else ""})
    write_frame(OUT / "counts.csv", pd.DataFrame(counts))
    manifest = {k: v for k, v in plan.items() if k != "jobs"}
    manifest.update({"updated_at": datetime.now(timezone.utc).isoformat(), "accepted_rows": len(rows),
                     "outcomes": len(outcomes), "counts": counts, "training_run": False,
                     "balanced_50_available": {"rows": len(balanced), "classes": sorted({r["training_target"] for r in balanced}),
                         "excluded_below_50": [r["model"] for r in counts if r["added"] < 50],
                         "limitation": "Balanced by training target; completed prompt sets can differ across targets. Source model and proxy status are preserved."},
                     "minimum_complete_classes": sum(r["missing_to_minimum"] == 0 for r in counts),
                     "minimum_complete_all_classes": all(r["missing_to_minimum"] == 0 for r in counts),
                     "rejected_rows": sum(r["disposition"] == "rejected" for r in outcomes),
                     "minimum_per_class": 50 if plan["target_per_class"] >= 50 else plan["target_per_class"],
                     "pending_requests": [j["id"] for j in plan["jobs"] if (OUT / "requests" / (j["id"] + ".json")).exists() and not (OUT / "responses" / (j["id"] + ".json")).exists()],
                     "source_counts": pd.Series([r["model"] for r in rows], dtype=str).value_counts().to_dict(),
                     "source_hashes": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in ("data/train.csv", "data/test.csv")}})
    save(OUT / "manifest.json", manifest)
    print(f"Saved {len(rows)} accepted samples in {OUT.relative_to(ROOT)}", flush=True)
    return rows


def run_cli():
    if (OUT / 'DELETED_CLI_GENERATIONS.json').exists():
        raise ValueError('CLI generations in this collection were deleted at user request. Use tools.regenerate_low_reasoning for their replacement.')
    from . import generate_codex_batch as codex
    from . import generate_claude_batch as claude
    # One attempt per planned request. Capacity/authentication failures are not retried blindly.
    codex.MAX_ATTEMPTS = claude.MAX_ATTEMPTS = 1
    plan = prepare()
    status = subprocess.run(["claude", "auth", "status"], capture_output=True, text=True)
    try:
        logged_in = json.loads(status.stdout).get("loggedIn", False)
    except ValueError:
        logged_in = False
    for label in plan["classes"]:
        if label.startswith("claude-") and logged_in:
            (OUT / "blocked" / (label + ".json")).unlink(missing_ok=True)
        if label.startswith("claude-") and not logged_in:
            save(OUT / "blocked" / (label + ".json"), {"reason": "Claude Code authentication unavailable", "requests_sent": 0})
    instructions = OUT / "system_prompt.md"
    instructions.write_text(claude.SYSTEM_PROMPT + "\n")
    (OUT / "workdir").mkdir(exist_ok=True)
    jobs = [j for j in plan["jobs"] if (j["model"].startswith("gpt-") or (logged_in and j["model"].startswith("claude-")))
            and not (OUT / "responses" / (j["id"] + ".json")).exists()]
    if REQUEST_MODELS is not None:
        jobs = [j for j in jobs if j["model"] in REQUEST_MODELS]
    for j in jobs:
        if (OUT / "requests" / (j["id"] + ".json")).exists():
            raise ValueError("Pending request requires inspection: " + j["id"])
    def collect(j):
        request = {**j, "requested_at": datetime.now(timezone.utc).isoformat()}
        save(OUT / "requests" / (j["id"] + ".json"), request)
        # Proxy completions have separate raw paths and never duplicate a real-label sample.
        generation_job = {**j, "prompt_id": j["prompt_id"] + ("_proxy" if j["model"] != j["training_target"] else "")}
        if j["model"].startswith("gpt-"):
            record = codex.generate_one(generation_job, OUT, plan["batch_id"], "codex", instructions)
            reasons = codex.identity_problems(record) + claude.format_problems(record)
            source_status = codex.LABEL_STATUS
        else:
            record = claude.generate_one(generation_job, OUT, plan["batch_id"], "claude")
            source_status = claude.LABEL_STATUS
            # Apply the full provider metadata validation against the exact request.
            try:
                from .data_registry import check_record
                check_record(record, plan["classes"], {generation_job["prompt_id"]: j["prompt"]}, set(), set())
                reasons = claude.identity_problems(record) + claude.format_problems(record)
            except (ValueError, KeyError) as e:
                reasons = [str(e)]
        raw = OUT / "raw" / (j["id"] + ".json")
        save(raw, record)
        return {**record, **j, "text_sha256": text_hash(record["text"]),
                "source_label_status": source_status,
                "label_status": "experimental_surrogate" if j["model"] != j["training_target"] else source_status,
                "disposition": "rejected" if reasons else "accepted", "reasons": reasons,
                "raw_record": str(raw.relative_to(ROOT))}
    seen = forbidden_hashes()
    seen.update(r["text_sha256"] for r in export())
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(collect, j) for j in jobs]):
            r = future.result()
            if r["text_sha256"] in seen:
                r["disposition"] = "rejected"
                r["reasons"].append("duplicate_text")
            if r["disposition"] == "accepted":
                seen.add(r["text_sha256"])
            save(OUT / "responses" / (r["id"] + ".json"), r)
            print(f"{r['disposition']} {r['id']}: {r['word_count']} words {r['reasons']}", flush=True)
            export()
    export()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "cli", "export"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--competition-topics", action="store_true")
    parser.add_argument("--per-model", type=int, choices=[10, 50, 56], default=10)
    parser.add_argument("--models", help="Comma-separated configured source models")
    args = parser.parse_args()
    OUT = args.out.resolve()
    REQUEST_MODELS = args.models.split(",") if args.models else None
    PER_MODEL = args.per_model
    if args.competition_topics:
        PROMPT_PREFIX = "aug_v4"
        ORIGIN_GROUPS = ["p003", "p073", "p081", "p097", "p120"] * 2
        TASKS = [
            ("game_theory", "Explain Nash equilibrium through a tense standoff between two competing rivals. Make the strategic reasoning accessible."),
            ("data_science", "Explain why communities and collaboration matter for people learning and practicing data science."),
            ("language_cosmos", "Reflect poetically on the unique ways of understanding the cosmos that vanish when a language dies."),
            ("vestibular_system", "Describe vividly how the semicircular canals of the inner ear help a person maintain balance."),
            ("heat_death", "Write an evocative poetic description of the heat death of the universe."),
            ("game_theory", "Use an example of strategic rivalry to explain why neither side can benefit from changing its choice alone at a Nash equilibrium."),
            ("data_science", "Describe the value of shared knowledge, mentoring, and open collaboration in a data science community."),
            ("language_cosmos", "Write a lyrical reflection on the star stories and ways of seeing the universe that disappear with an endangered language."),
            ("vestibular_system", "Explain with vivid imagery how fluid in the inner ear senses a turning head and helps keep us balanced."),
            ("heat_death", "Imagine the distant universe after its last stars fade, and describe its approach to thermal equilibrium in poetic prose."),
        ]
    if PER_MODEL >= 50:
        if not args.competition_topics:
            raise ValueError("The 50-row plan requires --competition-topics")
        variants = [
            ("Explain a Nash equilibrium using two rival firms that must choose their prices without consulting each other.",
             "Explain how data science communities make reproducible research and reliable shared tools easier.",
             "Write a poetic reflection on how the disappearance of a language erases distinctive names and stories for the night sky.",
             "Explain vividly how the semicircular canals detect rotation while someone turns their head.",
             "Describe the heat death of the universe as a lyrical vision of fading starlight and vanishing temperature differences."),
            ("Describe a strategic standoff between two rivals and explain why a unilateral change cannot help either at equilibrium.",
             "Explain why peer feedback and mentoring make data science communities valuable to both novices and experts.",
             "Reflect poetically on the cosmological knowledge that an endangered language carries through its metaphors.",
             "Explain how fluid motion, sensory hair cells, and the brain work together to maintain balance.",
             "Write poetic prose about the final ages of a universe where no usable energy gradient remains."),
            ("Explain why a Nash equilibrium need not be the best collective outcome, using a rivalry as an example.",
             "Discuss how open collaboration in data science helps people recognize errors and avoid repeating them.",
             "Describe lyrically how humanity's view of the cosmos becomes smaller when one of its languages falls silent.",
             "Describe the inner ear's response to a dancer spinning and then suddenly stopping.",
             "Describe the imagined silence of a universe approaching thermal equilibrium in an evocative paragraph."),
            ("Explain the difference between a stable strategic choice and a jointly beneficial choice in a two-player standoff.",
             "Explain how a community connects practical experience, domain knowledge, and statistical skills in data science.",
             "Reflect in poetic language on the loss of ancestral constellations and sky stories as a language disappears.",
             "Explain vividly why the sensation of spinning can continue after the body stops moving.",
             "Write a lyrical account of the universe after the last luminous stars have exhausted their fuel."),
            ("Use two competing negotiators to explain what it means for a pair of strategies to be a Nash equilibrium.",
             "Describe why knowledge sharing and supportive peer networks matter for responsible data science.",
             "Describe poetically how a dying language takes with it a particular relationship between people and the stars.",
             "Describe how the vestibular system helps a person stay oriented while walking and turning.",
             "Imagine the distant end of cosmic activity and describe the role of entropy in poetic prose."),
            ("Explain the reasoning behind Nash equilibrium through a dramatic but accessible example of competing rivals.",
             "Discuss how diverse data science communities improve the questions people ask of their data.",
             "Write a lyrical meditation on the worlds of meaning that vanish when the last speaker of a language dies.",
             "Explain with sensory imagery how tiny structures in the inner ear tell the brain that the head is moving.",
             "Describe heat death as the gradual disappearance of the differences that once powered stars and life."),
            ("Describe why each side in a strategic rivalry might keep its current choice even when cooperation could help both.",
             "Explain why collaboration and shared standards help data science knowledge outlast individual projects.",
             "Reflect poetically on the untranslatable ways of naming the moon, darkness, and distant stars that language extinction destroys.",
             "Explain how the semicircular canals and other senses cooperate to keep a person's gaze and posture stable.",
             "Write an evocative paragraph contrasting the universe's former brilliance with its eventual thermal equilibrium."),
            ("Explain to a general reader how changing only one player's strategy can test whether a standoff is at Nash equilibrium.",
             "Describe how belonging to a data science community can turn isolated trial and error into collective learning.",
             "Write poetic prose about the silence left in humanity's understanding of the cosmos when an ancient language is lost.",
             "Describe vividly how the inner ear translates the movement of fluid into a sense of balance.",
             "Imagine the final twilight of cosmic history and describe the heat death of the universe in lyrical prose."),
        ]
        topics = [topic for topic, _ in TASKS[:5]]
        groups = ORIGIN_GROUPS[:5]
        for round_index, tasks in enumerate(variants):
            # Rotate the order so every topic receives several requested lengths.
            order = [(i + round_index) % 5 for i in range(5)]
            TASKS.extend((topics[i], tasks[i]) for i in order)
            ORIGIN_GROUPS.extend(groups[i] for i in order)
        assert len(TASKS) == len(ORIGIN_GROUPS) == 50
    if PER_MODEL == 56:
        TASKS.extend([
            ("physics", "Explain vividly how electrons can form Cooper pairs in a superconductor and why electrical resistance disappears."),
            ("biology", "Describe vividly how a ribosome reads messenger RNA and builds a protein from amino acids."),
            ("mathematics", "Explain why imaginary numbers provide a useful language for rotations and oscillations in the physical world."),
            ("computing", "Explain how Conway's Game of Life produces complex behavior from simple local rules."),
            ("philosophy", "Discuss Hume's problem of induction and why repeated observations do not logically guarantee the next outcome."),
            ("creative", "Describe a quiet morning aboard a generation ship whose passengers have never seen the world their ancestors left."),
        ])
        ORIGIN_GROUPS.extend(["p138", "p067", "p074", "p148", "p099", "p109"])
    {"prepare": prepare, "cli": run_cli, "export": export}[args.action]()
