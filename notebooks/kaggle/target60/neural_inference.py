"""Run the five public neural members for Name That LLM, including small samples.

Adapted from the public inference recipes by Nishant Dahal, Nuri Dudak, and
Pickle Rick:
https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two
https://www.kaggle.com/code/nuridudak/0-626-when-llm-decoders-meet-bert-encodersv2
https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1

The cited scores belong to those authors, not to this execution. These are
final-fit checkpoints that have seen the official training set; their outputs
on training rows must NEVER be described as held-out validation predictions.
The checkpoint datasets retain their upstream licenses (CC BY-SA 4.0 for
NTL handwriting blend; see each attached dataset for its own terms), separate
from the Apache-2.0 Qwen and MIT DeBERTa base model licenses.

Output: one NPZ per member, neural_scores.npz containing the weighted sum of
log probabilities (no SVC, no Sinkhorn), and neural_report.json. Row IDs and
class names accompany every array. Failure of any member stops the worker.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd


LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "claude-fable-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
LORAS = {
    "lora_qwen3_14b": {
        "weight": 0.4, "twin_weight": 0.1, "batch_size": 8,
        "base": {"model_type": "qwen3", "hidden_size": 5120, "num_hidden_layers": 40},
    },
    "lora_qwen25_14b": {
        "weight": 0.2, "twin_weight": 0.1, "batch_size": 8,
        "base": {"model_type": "qwen2", "hidden_size": 5120, "num_hidden_layers": 48},
    },
}
ENCODER_WEIGHTS = {"deberta": 0.25, "modernbert": 0.30, "desklib": 0.05}
SOURCES = [
    "nishantdahal/two-stage-lora-part-two",
    "nuridudak/0-626-when-llm-decoders-meet-bert-encodersv2",
    "mrpicklerick/ntl-0-627-encoder-ratio-6-to-1",
]


def unique_file(root: Path, pattern: str) -> Path:
    hits = sorted(set(p.resolve() for p in root.glob("**/" + pattern) if p.is_file()))
    if len(hits) != 1:
        raise RuntimeError(f"Expected one {pattern!r} under {root}; found {hits}")
    return hits[0]


def read_json(path: Path):
    return json.loads(path.read_text())


def load_tokenizer(directory: Path):
    """Read newer tokenizer metadata with Transformers 4.57 without retokenizing.

    Transformers 5 serializes extra_special_tokens as a list, while 4.57
    expects a mapping. In the public DeBERTa checkpoint the list only repeats
    its already named PAD/CLS/SEP tokens. Overriding that redundant list with
    an empty mapping leaves tokenizer.json and all token IDs unchanged.
    """
    from transformers import AutoTokenizer

    config = read_json(directory / "tokenizer_config.json")
    extras = config.get("extra_special_tokens")
    overrides = {}
    if isinstance(extras, list):
        named = {
            value if isinstance(value, str) else value.get("content")
            for key, value in config.items()
            if key.endswith("_token") and isinstance(value, (str, dict))
        }
        if any(not isinstance(token, str) or token not in named for token in extras):
            raise ValueError("Cannot safely adapt nonredundant extra_special_tokens")
        overrides["extra_special_tokens"] = {}
        print(f"Adapted redundant special-token metadata for {directory.name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, **overrides)
    if overrides:
        from tokenizers import Tokenizer

        original = Tokenizer.from_file(str(directory / "tokenizer.json"))
        if tokenizer.get_vocab() != original.get_vocab():
            raise ValueError("Tokenizer compatibility adaptation changed the vocabulary")
        for token in extras:
            if tokenizer.convert_tokens_to_ids(token) != original.token_to_id(token):
                raise ValueError(f"Special token ID changed: {token}")
    return tokenizer


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def softmax(logits: np.ndarray) -> np.ndarray:
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    values = np.exp(logits - logits.max(axis=1, keepdims=True))
    values /= values.sum(axis=1, keepdims=True)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite probabilities")
    return values


def checked_logits(values, nrows: int) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (nrows, len(LABELS)) or not np.isfinite(values).all():
        raise ValueError(f"Invalid logits: shape {values.shape}, expected {(nrows, len(LABELS))}")
    return values


def load_resumed_member(directory, manifest, name, ids, groups, twin_rows):
    """Load only a hash-certified member with exact row/class/group alignment."""
    if manifest is None or name not in manifest["members"]:
        return None
    path = directory / f"{name}.npz"
    expected_hash = manifest["members"][name]
    if not isinstance(expected_hash, str) or sha256(path) != expected_hash:
        raise ValueError(f"Resume member SHA256 mismatch: {name}")
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    if not np.array_equal(result.get("ids"), ids):
        raise ValueError(f"Resume row IDs differ: {name}")
    if not np.array_equal(result.get("labels"), np.array(LABELS, dtype=str)):
        raise ValueError(f"Resume label order differs: {name}")
    checked_logits(result["logits"], len(ids))
    if name in LORAS:
        checked_logits(result["twin_logits"], len(ids))
        if not np.array_equal(result.get("groups"), groups):
            raise ValueError(f"Resume topic groups differ: {name}")
        if not np.array_equal(result.get("twin_rows"), twin_rows):
            raise ValueError(f"Resume twin mask differs: {name}")
        if np.any(result["twin_logits"][~twin_rows] != 0):
            raise ValueError(f"Resume contains twin scores outside its mask: {name}")
    return result


def find_base(root: Path, specification: dict) -> Path:
    matches = []
    for config in root.glob("**/config.json"):
        try:
            values = read_json(config)
        except (OSError, ValueError):
            continue
        if all(values.get(key) == value for key, value in specification.items()):
            matches.append(config.parent.resolve())
    matches = sorted(set(matches))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one base {specification}; found {matches}")
    return matches[0]


def topic_groups(texts: list[str], enabled: bool = True):
    """Unlabelled topic clustering from the public recipe; never force uniqueness."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.feature_extraction.text import TfidfVectorizer

    groups = np.arange(1, len(texts) + 1, dtype=np.int64)
    if enabled and len(texts) >= 2:
        try:
            features = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            print("No content vocabulary: no topic twins can be inferred", flush=True)
        else:
            distances = np.clip(1 - (features @ features.T).toarray(), 0, None)
            np.fill_diagonal(distances, 0)
            groups = fcluster(
                linkage(squareform(distances, checks=False), method="average"),
                0.85, criterion="distance",
            )
    sizes = np.bincount(groups)[groups]
    rows = (sizes >= 2) & (sizes <= 18) & enabled
    return groups, rows


def release_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def load_trunk(base_dir: Path, keep: int, dtype):
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    config.num_hidden_layers, config.use_cache = keep, False
    if getattr(config, "layer_types", None) is not None:
        config.layer_types = config.layer_types[:keep]
    hidden, intermediate, vocab = config.hidden_size, config.intermediate_size, config.vocab_size
    head_dim = getattr(config, "head_dim", hidden // config.num_attention_heads)
    query = config.num_attention_heads * head_dim
    key_value = config.num_key_value_heads * head_dim
    gib = 2 * (vocab * hidden + keep * (
        2 * hidden * query + 2 * hidden * key_value + 3 * hidden * intermediate
    )) / 2 ** 30
    kwargs = dict(config=config, dtype=dtype, local_files_only=True)
    if gib > 13 and torch.cuda.device_count() > 1:
        kwargs.update(device_map="auto", max_memory={i: "13GiB" for i in range(torch.cuda.device_count())})
        model = AutoModel.from_pretrained(base_dir, **kwargs).eval()
        if any(str(device) in {"cpu", "disk"} for device in getattr(model, "hf_device_map", {}).values()):
            raise RuntimeError("Decoder offloaded to CPU/disk; expected both T4 GPUs")
    else:
        model = AutoModel.from_pretrained(base_dir, **kwargs).to("cuda:0").eval()
    model.norm = nn.Identity()
    print(f"Loaded {keep} decoder layers ({gib:.1f} GiB estimated weights)", flush=True)
    return model


def merge_lora(model, directory: Path):
    from safetensors.torch import load_file

    config = read_json(directory / "adapter_config.json")
    scale = config["lora_alpha"] / config["r"]
    state = load_file(str(directory / "adapter_model.safetensors"))
    modules = dict(model.named_modules())
    merged = 0
    for key, matrix_a in state.items():
        if ".lora_A." not in key:
            continue
        name = key.split(".lora_A.")[0]
        layer = modules[name[name.index("layers."):]]
        matrix_b = state[key.replace(".lora_A.", ".lora_B.")]
        delta = (matrix_b.float().to(layer.weight.device) @ matrix_a.float().to(layer.weight.device)) * scale
        if not torch.isfinite(delta).all():
            raise ValueError(f"Non-finite adapter delta: {name}")
        layer.weight.add_(delta.to(layer.weight.dtype))
        merged += 1
    if not merged:
        raise ValueError("Adapter did not contain any LoRA A/B matrices")
    print(f"Merged {merged} adapter matrices", flush=True)


def lora_features(checkpoint: Path, base: Path, texts: list[str], batch_size: int):
    from safetensors.torch import load_file

    metadata = read_json(checkpoint / "meta.json")
    if metadata["labels"] != LABELS:
        raise ValueError(f"Checkpoint labels differ: {checkpoint}")
    config = metadata["cfg"]
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tokenizer = load_tokenizer(base)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_trunk(base, config["keep"], dtype)
    merge_lora(model, checkpoint / "adapter")
    heads = load_file(str(checkpoint / "heads.safetensors"))
    layers, hidden = config["layers"], model.config.hidden_size
    norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in layers]).to("cuda:0").float().eval()
    norms.load_state_dict({key[len("norms."):]: value for key, value in heads.items() if key.startswith("norms.")})
    tokens = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=config["max_len"])["input_ids"]
    eos_id = config.get("eos_id", tokenizer.eos_token_id)
    print(f"Checkpoint EOS {eos_id}; mounted tokenizer EOS {tokenizer.eos_token_id}", flush=True)
    tokens = [ids + [eos_id] for ids in tokens]
    order = np.argsort([len(ids) for ids in tokens], kind="stable")
    features = np.zeros((len(texts), hidden * len(layers)), np.float32)
    retries = {"fp16_overflow": 0, "out_of_memory": 0}

    def embed(indices):
        batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt")
        batch = batch.to(model.embed_tokens.weight.device)
        states = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
        if not all(torch.isfinite(states[layer]).all() for layer in layers):
            retries["fp16_overflow"] += 1
            del states
            model.to(torch.bfloat16)
            try:
                states = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
            finally:
                model.to(dtype)
        if not all(torch.isfinite(states[layer]).all() for layer in layers):
            raise FloatingPointError("Non-finite decoder states after bf16 retry")
        mask = batch["attention_mask"].unsqueeze(-1).float().to("cuda:0")
        mask[:, 0] = 0
        denominator = mask.sum(1).clamp(min=1)
        pooled = torch.cat([
            norm((states[layer].to("cuda:0").float() * mask).sum(1) / denominator)
            for layer, norm in zip(layers, norms)
        ], dim=-1)
        features[indices] = pooled.cpu().numpy()

    try:
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            retry_singletons = False
            try:
                embed(indices)
            except torch.cuda.OutOfMemoryError:
                retries["out_of_memory"] += 1
                retry_singletons = True
            if retry_singletons:
                release_gpu()  # Outside except: the failed batch traceback is gone.
                for index in indices:
                    embed([index])
            if start % (batch_size * 50) == 0:
                print(f"{checkpoint.name}: {min(start + batch_size, len(order))}/{len(order)} rows", flush=True)
        if not np.isfinite(features).all():
            raise FloatingPointError("Non-finite pooled decoder features")
        weights = {key: value.float().numpy() for key, value in heads.items() if not key.startswith("norms.")}
        return features, weights, {"eos_id": eos_id, "retries": retries, "config": config}
    finally:
        del model, norms
        release_gpu()


def deberta_logits(checkpoint: Path, texts: list[str]):
    from safetensors.torch import load_file
    from transformers import AutoModel

    metadata = read_json(checkpoint / "meta.json")
    if metadata["labels"] != LABELS:
        raise ValueError("DeBERTa checkpoint labels differ")
    # A sequential copy avoids slow small reads from the Kaggle input mount.
    with tempfile.TemporaryDirectory(prefix="ntl_deberta_") as cache:
        local = Path(cache) / "checkpoint"
        shutil.copytree(checkpoint, local)
        tokenizer = load_tokenizer(local / "encoder")
        model = AutoModel.from_pretrained(local / "encoder", dtype=torch.float32, local_files_only=True).to("cuda:0").eval()
        head = load_file(str(local / "head.safetensors"))
        tokens = tokenizer(texts, truncation=True, max_length=metadata["max_len"])["input_ids"]
        order = np.argsort([len(ids) for ids in tokens], kind="stable")
        features = np.zeros((len(texts), model.config.hidden_size), np.float32)

        def embed(indices):
            batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt").to("cuda:0")
            mask = batch["attention_mask"].unsqueeze(-1).float()
            features[indices] = ((model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()

        try:
            for start in range(0, len(order), 32):
                indices = order[start:start + 32]
                retry_singletons = False
                try:
                    embed(indices)
                except torch.cuda.OutOfMemoryError:
                    retry_singletons = True
                if retry_singletons:
                    release_gpu()
                    for index in indices:
                        embed([index])
            logits = features @ head["weight"].float().numpy().T + head["bias"].float().numpy()
            return checked_logits(logits, len(texts))
        finally:
            del model
            release_gpu()


def sequence_encoder_logits(directory: Path, texts: list[str]):
    from transformers import AutoModelForSequenceClassification

    # Sequential copying avoids repeated small reads from the Kaggle mount.
    # The temporary copy preserves every checkpoint/tokenizer file byte for byte.
    with tempfile.TemporaryDirectory(prefix=f"ntl_{directory.name}_") as cache:
        local = Path(cache) / "checkpoint"
        copied_at = time.monotonic()
        shutil.copytree(directory, local)
        print(f"Copied {directory.name} checkpoint locally in {time.monotonic() - copied_at:.1f}s", flush=True)
        model = None
        try:
            tokenizer = load_tokenizer(local)
            model = AutoModelForSequenceClassification.from_pretrained(local, dtype=torch.float32, local_files_only=True).to("cuda:0").eval()
            source_labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
            if len(source_labels) != len(LABELS) or set(source_labels) != set(LABELS):
                raise ValueError(f"Encoder class mapping differs: {directory}")
            permutation = [source_labels.index(label) for label in LABELS]
            tokens = tokenizer(texts, truncation=True, max_length=512)["input_ids"]
            order = np.argsort([len(ids) for ids in tokens])
            logits = np.zeros((len(texts), len(LABELS)), np.float32)
            retries = {"fp16_overflow": 0, "out_of_memory": 0}

            def predict(indices):
                batch = tokenizer.pad({"input_ids": [tokens[i] for i in indices]}, return_tensors="pt").to("cuda:0")
                with torch.autocast("cuda", dtype=torch.float16):
                    values = model(**batch).logits.float()
                if not torch.isfinite(values).all():
                    values = model(**batch).logits.float()
                    retries["fp16_overflow"] += 1
                if not torch.isfinite(values).all():
                    raise FloatingPointError(f"Non-finite {directory.name} logits after fp32 retry")
                logits[indices] = values[:, permutation].cpu().numpy()

            for start in range(0, len(order), 64):
                indices = order[start:start + 64]
                retry_singletons = False
                try:
                    predict(indices)
                except torch.cuda.OutOfMemoryError:
                    retries["out_of_memory"] += 1
                    retry_singletons = True
                if retry_singletons:
                    release_gpu()
                    for index in indices:
                        predict([index])
            return checked_logits(logits, len(texts)), retries
        finally:
            del model
            release_gpu()


def main():
    global torch, nn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--texts-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-twin", action="store_true", help="Disable unlabelled topic-centred readouts")
    parser.add_argument("--resume-dir", type=Path, help="Previously saved members with a resume_manifest.json")
    args = parser.parse_args()
    import torch
    from torch import nn

    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU inference requires CUDA; use the Kaggle T4 x2 accelerator")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    data = pd.read_csv(args.texts_csv, dtype={"id": str})
    if not {"id", "text"}.issubset(data.columns) or not len(data):
        raise ValueError("Input CSV must contain nonempty id and text columns")
    if data["id"].isna().any() or data["id"].duplicated().any():
        raise ValueError("Every input row must have a unique nonnull id")
    texts = data["text"].fillna("").astype(str).tolist()
    ids = data["id"].to_numpy(dtype=str)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    groups, twin_rows = topic_groups(texts, enabled=not args.no_twin)
    scores = np.zeros((len(texts), len(LABELS)), dtype=np.float64)
    report = {
        "sources": SOURCES, "rows": len(texts), "labels": LABELS,
        "input_sha256": sha256(args.texts_csv), "members": {},
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "twin_rows": int(twin_rows.sum()), "is_held_out_validation": False,
        "warning": "Public neural checkpoints are final-fit and have seen official training rows.",
        "score_claim": None,
    }
    resume_manifest = None
    if args.resume_dir is not None:
        sidecar = args.resume_dir / "resume_manifest.json"
        candidate = read_json(sidecar)
        if candidate.get("schema") != "ntl-neural-resume-v1":
            raise ValueError("Unknown neural resume manifest schema")
        if candidate.get("input_sha256") != report["input_sha256"]:
            report["resume_status"] = "Input CSV differs; every neural member will be recomputed"
            print(report["resume_status"], flush=True)
        else:
            known_members = set(LORAS) | set(ENCODER_WEIGHTS)
            if not isinstance(candidate.get("members"), dict) or not set(candidate["members"]).issubset(known_members):
                raise ValueError("Invalid member list in neural resume manifest")
            if not isinstance(candidate.get("source"), str) or not candidate["source"]:
                raise ValueError("Resume manifest must identify its source execution")
            resume_manifest = candidate
            report["resume_manifest"] = {"path": str(sidecar), "sha256": sha256(sidecar), "source": candidate["source"]}

    def resumed(name):
        values = load_resumed_member(args.resume_dir, resume_manifest, name, ids, groups, twin_rows)
        if values is not None:
            print(f"Resuming certified {name} from {resume_manifest['source']}", flush=True)
        return values

    def resumed_detail(name):
        return {"resumed": True, "source": resume_manifest["source"], "artifact_sha256": resume_manifest["members"][name]}

    def save(name, logits, weight, **extra):
        checked_logits(logits, len(texts))
        np.savez_compressed(args.output_dir / f"{name}.npz", ids=ids, labels=np.array(LABELS, dtype=str), logits=logits, **extra)
        # The upstream complementary encoders use float64 softmax; the original
        # LoRA/DeBERTa branches compute probabilities in their float32 arrays.
        probabilities = softmax(logits.astype(np.float64) if name in {"modernbert", "desklib"} else logits)
        scores[:] += weight * np.log(np.clip(probabilities, 1e-9, 1))
        print(f"Completed {name}; {time.monotonic() - started:.1f}s elapsed", flush=True)

    for name, spec in LORAS.items():
        member_started = time.monotonic()
        cached = resumed(name)
        if cached is not None:
            if twin_rows.any():
                scores[twin_rows] += spec["twin_weight"] * np.log(np.clip(softmax(cached["twin_logits"][twin_rows]), 1e-9, 1))
            save(name, cached["logits"], spec["weight"], twin_logits=cached["twin_logits"], twin_rows=twin_rows, groups=groups)
            report["members"][name] = {"weight": spec["weight"], "twin_weight": spec["twin_weight"], "seconds": time.monotonic() - member_started, **resumed_detail(name)}
            continue
        checkpoint = unique_file(args.input_dir, f"{name}/meta.json").parent
        base = find_base(args.input_dir, spec["base"])
        with torch.inference_mode():
            features, heads, detail = lora_features(checkpoint, base, texts, spec["batch_size"])
        logits = checked_logits(features @ heads["plain.weight"].T + heads["plain.bias"], len(texts))
        twin_logits = np.zeros_like(logits)
        if twin_rows.any():
            centered = features.copy()
            for group in np.unique(groups[twin_rows]):
                centered[groups == group] -= centered[groups == group].mean(0)
            twin_logits[twin_rows] = centered[twin_rows] @ heads["centered.weight"].T + heads["centered.bias"]
            checked_logits(twin_logits, len(texts))
            scores[twin_rows] += spec["twin_weight"] * np.log(np.clip(softmax(twin_logits[twin_rows]), 1e-9, 1))
        save(name, logits, spec["weight"], twin_logits=twin_logits, twin_rows=twin_rows, groups=groups)
        report["members"][name] = {
            "weight": spec["weight"], "twin_weight": spec["twin_weight"],
            "checkpoint": str(checkpoint), "base": str(base), **detail,
            "seconds": time.monotonic() - member_started,
        }
        del features, heads
        gc.collect()

    member_started = time.monotonic()
    cached = resumed("deberta")
    if cached is None:
        checkpoint = unique_file(args.input_dir, "deberta_v3_large/meta.json").parent
        with torch.inference_mode():
            logits = deberta_logits(checkpoint, texts)
        detail = {"checkpoint": str(checkpoint)}
    else:
        logits, detail = cached["logits"], resumed_detail("deberta")
    save("deberta", logits, ENCODER_WEIGHTS["deberta"])
    report["members"]["deberta"] = {"weight": ENCODER_WEIGHTS["deberta"], "seconds": time.monotonic() - member_started, **detail}
    for name in ("modernbert", "desklib"):
        member_started = time.monotonic()
        cached = resumed(name)
        if cached is None:
            encoder_root = unique_file(args.input_dir, "light_members.npz").parent
            with torch.inference_mode():
                logits, retries = sequence_encoder_logits(encoder_root / name, texts)
            detail = {"checkpoint": str(encoder_root / name), "retries": retries}
        else:
            logits, detail = cached["logits"], resumed_detail(name)
        save(name, logits, ENCODER_WEIGHTS[name])
        report["members"][name] = {"weight": ENCODER_WEIGHTS[name], "seconds": time.monotonic() - member_started, **detail}

    checked_logits(scores, len(texts))
    np.savez_compressed(args.output_dir / "neural_scores.npz", log_scores=scores, ids=ids, labels=np.array(LABELS, dtype=str), groups=groups, twin_rows=twin_rows)
    report["seconds"] = time.monotonic() - started
    (args.output_dir / "neural_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"members": list(report["members"]), "rows": len(texts), "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
