# These definitions are embedded into the self-contained Qwen PCA notebook.
import random
import bitsandbytes as bnb
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoConfig, BitsAndBytesConfig
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

LORA_SPEC = dict(
    seed=44,
    rank=16,
    alpha=32,
    dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    microbatch=2,
    accumulation=8,
    effective_batch=16,
    adapter_lr=5e-5,
    head_lr=5e-4,
    weight_decay=0.01,
    warmup_steps=20,
    max_steps=600,
    minimum_steps=180,
    evaluation_steps=60,
    patience_evaluations=4,
    minimum_delta=0.002,
    checkpoint_steps=15,
    max_length=384,
    readout="masked mean of final-normalized block 27 -> FC 128/64/18",
    loss="frequency-weighted categorical cross entropy",
    selection="development BA then CE; plateau monitored with 0.2 pp minimum gain",
    optimizer="PagedAdamW8bit",
    training_ids="only 1727 fit IDs",
    prior_task_adapters=False,
)
BASE_PATH = ROOT / "outputs/augmentation_v004/base_qwen3_14b_nf4_27layers"
ENCODER_PATH = OUT / "encoder"


class ExactDualPCA:
    """Exact PCA via the smaller sample Gram, for 5,120/20,480-dimensional means."""

    def __init__(self, n_components, svd_solver="full"):
        assert svd_solver == "full"
        self.n_components = n_components

    def fit(self, x):
        with threadpool_limits(limits=2):
            x = np.asarray(x, dtype=np.float64)
            self.mean_ = x.mean(0)
            centered = x - self.mean_
            n, d = centered.shape
            assert self.n_components < min(n, d)
            gram = centered @ centered.T / (n - 1)
            eigen, u = eigh(
                gram, subset_by_index=(n - self.n_components, n - 1), driver="evr"
            )
            eigen, u = eigen[::-1], u[:, ::-1]
            assert eigen[-1] > eigen[0] * 1e-12
            components = (centered.T @ u / np.sqrt((n - 1) * eigen)).T
            signs = np.sign(
                components[
                    np.arange(len(components)), np.argmax(np.abs(components), axis=1)
                ]
            )
            self.components_ = components * signs[:, None]
            self.explained_variance_ = eigen
            np.testing.assert_allclose(
                self.components_ @ self.components_.T,
                np.eye(self.n_components),
                atol=1e-6,
            )
        return self

    def transform(self, x):
        with threadpool_limits(limits=2):
            return (np.asarray(x, dtype=np.float64) - self.mean_) @ self.components_.T


# Identical mathematical PCA, avoiding a huge full SVD on Qwen's concatenated layers.
PCA = ExactDualPCA


class FrozenCPUEmbedding(nn.Embedding):
    def forward(self, ids):
        return nn.functional.embedding(ids.cpu(), self.weight, self.padding_idx).to(
            ids.device
        )


def qwen_base():
    config = AutoConfig.from_pretrained(BASE_PATH, local_files_only=True)
    assert (
        config.model_type == "qwen3"
        and config.num_hidden_layers == 27
        and config.hidden_size == 5120
    )
    config.use_cache = False
    model, loading = AutoModel.from_pretrained(
        BASE_PATH,
        config=config,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert all(
        not loading.get(k)
        for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
    ), loading
    assert len(model.layers) == 27
    emb = model.embed_tokens
    model.embed_tokens = FrozenCPUEmbedding(
        emb.num_embeddings,
        emb.embedding_dim,
        padding_idx=emb.padding_idx,
        _weight=emb.weight.detach().cpu(),
        _freeze=True,
    )
    del emb
    torch.cuda.empty_cache()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(BASE_PATH, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def seed_qwen():
    torch.use_deterministic_algorithms(True)
    random.seed(LORA_SPEC["seed"])
    np.random.seed(LORA_SPEC["seed"])
    torch.manual_seed(LORA_SPEC["seed"])
    torch.cuda.manual_seed_all(LORA_SPEC["seed"])


def new_lora(training):
    seed_qwen()
    base, tokenizer = qwen_base()
    if training:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base.enable_input_require_grads()
    model = get_peft_model(
        base,
        LoraConfig(
            r=LORA_SPEC["rank"],
            lora_alpha=LORA_SPEC["alpha"],
            lora_dropout=LORA_SPEC["dropout"],
            bias="none",
            target_modules=LORA_SPEC["target_modules"],
        ),
    )
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert "lora_" in name, name
            parameter.data = parameter.data.float()
    if not training:
        model.requires_grad_(False).eval()
    head = Head(5120).to("cuda")
    return model, head, tokenizer


def tokenize_qwen(ctx, tokenizer):
    tokens = tokenizer(
        ctx["frame"].text.tolist(),
        add_special_tokens=False,
        truncation=True,
        max_length=SPEC["max_length"],
    )["input_ids"]
    assert all(len(x) >= 8 for x in tokens)
    return tokens


def qwen_batch(tokens, indices, tokenizer):
    batch = tokenizer.pad(
        {"input_ids": [tokens[int(i)] for i in indices]},
        return_tensors="pt",
        padding=True,
    ).to("cuda")
    valid = batch["attention_mask"].bool()
    for special in tokenizer.all_special_ids:
        valid &= batch["input_ids"] != special
    assert valid.sum(1).min() >= 8
    return batch, valid


def qwen_readout(model, head, tokens, indices, tokenizer):
    batch, valid = qwen_batch(tokens, indices, tokenizer)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model(
            **batch, use_cache=False, output_hidden_states=False
        ).last_hidden_state
    mean = (hidden.float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
    return head(mean)


def adapter_state(model):
    return {
        k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
    }


def optimizer_qwen(model, head):
    return bnb.optim.PagedAdamW8bit(
        [
            dict(
                params=[p for p in model.parameters() if p.requires_grad],
                lr=LORA_SPEC["adapter_lr"],
            ),
            dict(params=head.parameters(), lr=LORA_SPEC["head_lr"]),
        ],
        weight_decay=LORA_SPEC["weight_decay"],
    )


def lora_preflight(ctx):
    assert torch.cuda.is_available()
    free, _ = torch.cuda.mem_get_info()
    assert free >= 6 * 1024**3, "Qwen preflight requires at least 6 GiB free."
    model, head, tokenizer = new_lora(training=True)
    tokens = tokenize_qwen(ctx, tokenizer)
    fit = ctx["splits"]["fit"]
    longest = sorted(fit, key=lambda i: len(tokens[i]), reverse=True)[:2]
    model.train()
    head.train()
    before = adapter_state(model)
    opt = optimizer_qwen(model, head)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    logits = qwen_readout(model, head, tokens, longest, tokenizer)
    loss = nn.functional.cross_entropy(
        logits, torch.tensor(ctx["y"][longest], device="cuda")
    )
    loss.backward()
    gradients = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad] + list(head.parameters()),
        1.0,
        error_if_nonfinite=True,
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    after = adapter_state(model)
    assert any(not torch.equal(before[k], after[k]) for k in before)
    # Verify an actual CUDA LoRA/8-bit-optimizer restart, including dropout RNG.
    resume_test = OUT / "preflight_resume.pt"
    save_torch(
        resume_test,
        dict(
            adapter=after,
            head={k: v.detach().cpu() for k, v in head.state_dict().items()},
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
        ),
    )

    def state_digest(value):
        h = hashlib.sha256()

        def walk(item):
            if isinstance(item, torch.Tensor):
                h.update(str(item.dtype).encode())
                h.update(item.detach().cpu().contiguous().numpy().tobytes())
            elif isinstance(item, dict):
                for k in sorted(item, key=str):
                    h.update(str(k).encode())
                    walk(item[k])
            elif isinstance(item, (tuple, list)):
                for v in item:
                    walk(v)
            else:
                h.update(repr(item).encode())

        walk(value)
        return h.hexdigest()

    optimizer_before = state_digest(opt.state_dict())
    head_before = state_digest(head.state_dict())

    def next_update():
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)
        predicted = qwen_readout(model, head, tokens, longest, tokenizer)
        objective = nn.functional.cross_entropy(
            predicted, torch.tensor(ctx["y"][longest], device="cuda")
        )
        objective.backward()
        probe = torch.cat(
            [
                p.grad.detach().flatten()[:64].cpu()
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
        )
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad]
            + list(head.parameters()),
            1.0,
        )
        opt.step()
        opt.zero_grad(set_to_none=True)
        return objective.item(), probe

    expected_loss, expected_probe = next_update()
    expected_adapter = adapter_state(model)
    saved = torch.load(resume_test, map_location="cpu", weights_only=False)
    set_peft_model_state_dict(model, saved["adapter"])
    head.load_state_dict(saved["head"])
    opt.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state_all(saved["cuda_rng"])
    restored_optimizer = state_digest(opt.state_dict())
    restored_head = state_digest(head.state_dict())
    assert (
        optimizer_before == restored_optimizer
    ), "Optimizer state values changed on load"
    assert head_before == restored_head, "Head changed on load"
    resumed_loss, resumed_probe = next_update()
    actual_adapter = adapter_state(model)
    assert abs(expected_loss - resumed_loss) < 1e-5
    max_resume_difference = max(
        float((expected_adapter[k] - actual_adapter[k]).abs().max())
        for k in expected_adapter
    )
    discrepancies = sorted(
        [
            (
                k,
                float((expected_adapter[k] - actual_adapter[k]).abs().max()),
                float((expected_adapter[k] - actual_adapter[k]).abs().mean()),
            )
            for k in expected_adapter
        ],
        key=lambda x: -x[1],
    )[:8]
    save_json(
        OUT / "resume_diagnostic.json",
        dict(
            expected_loss=expected_loss,
            resumed_loss=resumed_loss,
            gradient_probe_max_difference=float(
                (expected_probe - resumed_probe).abs().max()
            ),
            optimizer_restored_exactly=optimizer_before == restored_optimizer,
            head_restored_exactly=head_before == restored_head,
            maximum_parameter_difference=max_resume_difference,
            largest=discrepancies,
        ),
    )
    assert max_resume_difference < 1e-5, max_resume_difference
    del saved, expected_adapter, actual_adapter
    resume_test.unlink()

    assert not model.get_base_model().embed_tokens.weight.requires_grad
    model.eval()
    head.eval()
    with torch.inference_mode():
        together = qwen_readout(model, head, tokens, longest, tokenizer)
        alone = torch.cat(
            [qwen_readout(model, head, tokens, [i], tokenizer) for i in longest]
        )
    assert torch.allclose(
        together, alone, atol=0.08, rtol=0.03
    ), "Unexpected padding/batch dependence."
    report = dict(
        passed=True,
        gpu=torch.cuda.get_device_name(0),
        backward=True,
        lora_optimizer_rng_resume=True,
        maximum_resume_weight_difference=max_resume_difference,
        optimizer_update_discarded=True,
        frozen_embedding=True,
        sample_ids=ctx["frame"].id.iloc[longest].tolist(),
        microbatch=2,
        max_tokens=max(len(tokens[i]) for i in longest),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        seconds=time.monotonic() - started,
        trainable_adapter_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        protocol_sha256=ctx["protocol_sha256"],
    )
    save_json(OUT / "lora_preflight.json", report)
    del model, head, opt, before, after, logits, loss, gradients
    gc.collect()
    torch.cuda.empty_cache()
    return report


def sampler_indices(ctx, step):
    fit = ctx["splits"]["fit"]
    start = step * LORA_SPEC["effective_batch"]
    result = []
    for position in range(start, start + LORA_SPEC["effective_batch"]):
        epoch, offset = divmod(position, len(fit))
        order = np.random.default_rng(LORA_SPEC["seed"] + epoch).permutation(fit)
        result.append(int(order[offset]))
    return np.array(result)


def evaluate_encoder_dev(ctx, model, head, tokenizer, tokens):
    indices = ctx["splits"]["dev"]
    model.eval()
    head.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(indices), 2):
            output.append(
                qwen_readout(model, head, tokens, indices[start : start + 2], tokenizer)
                .softmax(1)
                .cpu()
                .numpy()
            )
    return np.concatenate(output)


def train_encoder(ctx):
    ENCODER_PATH.mkdir(exist_ok=True)
    completed = ENCODER_PATH / "complete.json"
    if completed.exists():
        record = json.loads(completed.read_text())
        assert record["protocol_sha256"] == ctx["protocol_sha256"]
        assert digest(ENCODER_PATH / "selected.pt") == record["checkpoint_sha256"]
        return record
    model, head, tokenizer = new_lora(training=True)
    tokens = tokenize_qwen(ctx, tokenizer)
    optimizer = optimizer_qwen(model, head)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(
        head.parameters()
    )
    counts = np.bincount(ctx["y"][ctx["splits"]["fit"]], minlength=18)
    weights = torch.tensor(
        len(ctx["splits"]["fit"]) / (18 * counts), device="cuda", dtype=torch.float32
    )
    observed = np.zeros(len(ctx["frame"]), dtype=np.int64)
    first = 0
    history = []
    best_key = (-math.inf, -math.inf)
    best_step = 0
    anchor = -math.inf
    stale = 0
    resume = ENCODER_PATH / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["protocol_sha256"] == ctx["protocol_sha256"]
        set_peft_model_state_dict(model, saved["adapter"])
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["step"]
        history = saved["history"]
        best_key = tuple(saved["best_key"])
        best_step = saved["best_step"]
        anchor = saved["anchor"]
        stale = saved["stale"]
        observed = saved["observed"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved

    def checkpoint(step):
        save_torch(
            resume,
            dict(
                adapter=adapter_state(model),
                head={k: v.detach().cpu() for k, v in head.state_dict().items()},
                optimizer=optimizer.state_dict(),
                step=step,
                history=history,
                best_key=best_key,
                best_step=best_step,
                anchor=anchor,
                stale=stale,
                observed=observed,
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
                protocol_sha256=ctx["protocol_sha256"],
            ),
        )

    started = time.monotonic()
    stop_reason = "max_budget_not_converged"
    current = first
    for step in range(first, LORA_SPEC["max_steps"]):
        if (
            step >= LORA_SPEC["minimum_steps"]
            and stale >= LORA_SPEC["patience_evaluations"]
        ):
            stop_reason = "development_plateau"
            break
        model.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        factor = min((step + 1) / LORA_SPEC["warmup_steps"], 1.0)
        for group, lr in zip(
            optimizer.param_groups, [LORA_SPEC["adapter_lr"], LORA_SPEC["head_lr"]]
        ):
            group["lr"] = lr * factor
        indices = sampler_indices(ctx, step)
        loss_value = 0.0
        assert set(indices) <= set(ctx["splits"]["fit"])
        for j in range(0, len(indices), LORA_SPEC["microbatch"]):
            ix = indices[j : j + LORA_SPEC["microbatch"]]
            logits = qwen_readout(model, head, tokens, ix, tokenizer)
            loss = nn.functional.cross_entropy(
                logits, torch.tensor(ctx["y"][ix], device="cuda"), weight=weights
            )
            assert torch.isfinite(loss)
            (loss / LORA_SPEC["accumulation"]).backward()
            loss_value += loss.item() / LORA_SPEC["accumulation"]
            np.add.at(observed, ix, 1)
        nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        current = step + 1
        if current % 5 == 0 or current == 1:
            status(
                "lora_training",
                step=current,
                max_steps=LORA_SPEC["max_steps"],
                loss=loss_value,
                session_seconds=time.monotonic() - started,
                peak_gib=torch.cuda.max_memory_allocated() / 1024**3,
            )
        if (
            current % LORA_SPEC["evaluation_steps"] == 0
            or current == LORA_SPEC["max_steps"]
        ):
            status("lora_development", step=current, rows=len(ctx["splits"]["dev"]))
            probabilities = evaluate_encoder_dev(ctx, model, head, tokenizer, tokens)
            score = metrics(ctx["y"][ctx["splits"]["dev"]], probabilities)
            key = (score["balanced_accuracy"], -score["cross_entropy"])
            if key > best_key:
                best_key = key
                best_step = current
                save_torch(
                    ENCODER_PATH / "selected.pt",
                    dict(
                        adapter=adapter_state(model),
                        head={
                            k: v.detach().cpu() for k, v in head.state_dict().items()
                        },
                        step=current,
                        protocol_sha256=ctx["protocol_sha256"],
                        labels=ctx["labels"],
                    ),
                )
                save_npz(
                    ENCODER_PATH / "development.npz",
                    probabilities=probabilities,
                    ids=ctx["frame"].id.iloc[ctx["splits"]["dev"]].to_numpy(dtype=str),
                    targets=ctx["y"][ctx["splits"]["dev"]],
                )
            if score["balanced_accuracy"] > anchor + LORA_SPEC["minimum_delta"]:
                anchor = score["balanced_accuracy"]
                stale = 0
            else:
                stale += 1
            history.append(dict(step=current, loss=loss_value, **score, stale=stale))
            save_json(ENCODER_PATH / "history.json", history)
            status("lora_evaluation", **history[-1])
        if (
            current % LORA_SPEC["checkpoint_steps"] == 0
            or current == LORA_SPEC["max_steps"]
        ):
            checkpoint(current)
    else:
        current = LORA_SPEC["max_steps"]
    if (
        stale >= LORA_SPEC["patience_evaluations"]
        and current >= LORA_SPEC["minimum_steps"]
    ):
        stop_reason = "development_plateau"
    assert (
        not observed[ctx["splits"]["dev"]].any()
        and not observed[ctx["splits"]["holdout"]].any()
    )
    save_npz(
        ENCODER_PATH / "training_exposure.npz",
        counts=observed,
        ids=ctx["frame"].id.to_numpy(dtype=str),
    )
    record = dict(
        status="complete",
        protocol_sha256=ctx["protocol_sha256"],
        selected_step=best_step,
        optimizer_steps=current,
        stop_reason=stop_reason,
        best_development_ba=best_key[0],
        training_rows=len(ctx["splits"]["fit"]),
        training_examples_seen=int(observed.sum()),
        dev_training_exposures=0,
        holdout_training_exposures=0,
        checkpoint_sha256=digest(ENCODER_PATH / "selected.pt"),
        historical_adapters_used=False,
    )
    save_json(completed, record)
    del model, head, optimizer, trainable, logits, loss
    gc.collect()
    torch.cuda.empty_cache()
    return record
