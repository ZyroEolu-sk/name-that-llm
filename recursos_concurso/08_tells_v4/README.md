# NTL tells_v4: exact-identity passages from "tells" prompts plus host-style prompts

Reference passages for Kaggle **Name That LLM**. Prompts are built to draw out each model's stylistic tells: openers, hedges, signature phrases, rhythm and punctuation. A share of host-style prompts is kept to match the competition distribution. Every row records `kind` = `tells` | `host` and its `genre`.

## Prompt bank (`prompts_v4.parquet`, 1,080 prompts, our own, deterministic)
- 180 everyday/science/history/opinion topics.
- 20 tells genres: explain, eli5, opinion, advice, story, product, compare, persuade, casual, casual2, fun, reflect, letter, critic, debate, teacher, myth, pitch, summary, why.
- 8 host templates: describe, explain, reflect, lyrical, argue, story, history, metaphor.
- Part 1 (order 0-539) gives each topic 2 tells prompts and 1 host prompt. Part 2 (order 540-1079) gives the same topics unused genres.
- The length clause " (about N words)" is appended, with N in 40-250.

## Generation protocol (same host protocol as v3)
- User prompt only: no system prompt, provider defaults, raw output kept.
- **Kaggle Benchmarks Model Proxy (free credits)** for the 12 proxy labels. Tasks are `nl-tells4-w1/w2/w3`, run with `kaggle b t run -m <slug>`.
  - The returned `model` must contain the label, and it did for 100% of rows.
  - Labels: claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5, gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.8-flash, gpt-5.5, gpt-5.6-luna/sol/terra, gpt-6-astra.
- **Modal** for glm-5.3-flash: UD-IQ3_XXS GGUF from volume `nl-glmflash`, llama.cpp server, 2xH100.
  - Settings: temperature 1.0, top_p 0.95, thinking off.
  - These rows are tier `local_quant` (provider `modal_llamacpp_UD-IQ3_XXS`). They are **not** API-route exact and should be weighted below exact.
- **OpenRouter (paid, pinned IDs, same v3 host protocol):** 6,086 calls. A row is written only if the returned model matches the pinned ID (0 mismatches written). `usage.cost` is ledgered in `gen/or/ledger.jsonl`.
  - Completed the 1,080-prompt bank: glm-5.3, kimi-k3, claude-sonnet-5, gpt-5.6-luna.
  - Partial: gpt-5.5 648, claude-fable-5 340, gpt-5.6-terra 318 (host-heavy), gemini-3.7-flash 300, claude-opus-5 160.
  - Tells prompts with even `md5(prompt_id)` originally got a plain-prose instruction (`variant=plain`). Later fills used `PLAIN=0` (orig only), because the plain variant lowered tell agreement.
  - 20 fable tells were pinned to official Anthropic (`PROVIDER=Anthropic`, no fallbacks) to match v3. The earlier 320 fable rows used the default `Claude Platform on AWS`.
- **Not generated:** qwen3.8-max (not reproducible in the v3 pilot). gemini-3.7-flash was not filled further: OpenRouter outputs still show the v3 route mismatch (em-dashes in 44% of rows vs 0.7% in competition train).

## Post-filter (`postfilter_v4.py`, same steps as v3)
1. ID match.
2. Markdown rule: rows with markdown are dropped. Plain multi-paragraph prose is joined with single spaces (`setting=host_join`).
3. Truncated rows (`finish=length`) are dropped, as are rows outside 25-300 words.
4. Host-leak: a row is dropped if its stopword-removed TF-IDF cosine is >= 0.30 against any competition train passage.
5. Discriminator gate per (label, kind):
   - The gate model is a char 1-5 + word 1-2 TF-IDF LinearSVC trained on competition train only.
   - A cell passes if family agreement is >= 0.85x and exact agreement is >= 0.6x that label's train-OOF accuracy.
   - Cells with fewer than 15 rows are judged at label level.
   - Failing cells are **kept** with `discriminator_pass=False`.

**Only `discriminator_pass==True` rows from `tells_v4_pass.parquet` should enter training unions.** Gate results per cell are in `gate_cells.csv`.

## Files
- `tells_v4_all.parquet`: every generated row (8,515), including `raw_text` and `drop_reason`.
- `tells_v4_filtered.parquet`: rows passing steps 1-4 (5,962).
- `tells_v4_pass.parquet`: rows that also pass the gate (4,834).
- `counts.csv`, `label_summary.csv`: per-label totals and pass counts by kind, v3 verified counts, route, and estimated calls/$ to 500.
- `teacher_input.csv`: (id, text) for all filtered rows, in the format read by `nl-flash-run.py` (FL_MODE=test) and the Kimi tokenize step.
  - `teacher_input_labels.csv` holds the labels.
  - `teacher_input_pairs.csv` holds only the rows for the pair-specialist labels.
- Scripts: `build_prompts.py`, `extend_prompts.py`, `gen/or_gen.py` (resumable OpenRouter), `gen/make_task_resume.py` + `gen/task_template.py` (resumable proxy waves), `modal/gen_flash_modal.py` (resumable Modal run), `postfilter_v4.py`, `summarize.py`, `make_teacher_inputs.py`.

Columns: `id, prompt_id, text, model, source, setting, n_words, prompt_key, tier, discriminator_pass, provider, kind, genre, tw, prompt, topic, host_leak_cos, gate_pred, drop_reason, finish, ptok, ctok`.

## Resume
- **OpenRouter:** `cd gen && PLAIN=0 python or_gen.py <label> <n_new> <or_ceiling>`. Skips prompt_ids already in `or/<label>.jsonl` or attempted in `or/ledger.jsonl`. Optional: `KIND=tells|host`, `PROVIDER=Anthropic` (official route; fable default otherwise is Claude Platform on AWS). The $25 cash cap is exhausted (~$0.21 leftover); do not run more paid calls without a new cap.
- Leftover prompts: fable 740, gemini-3.7 780, opus-5 920, gpt-5.5 432, terra 762 (mostly tells).
- **Proxy:** `cd gen && python make_task_resume.py w4 120 1080 && kaggle b t push nl-tells4-w4 -f task_w4.py`, then `kaggle b t run nl-tells4-w4 -m <slug>` **one model at a time**. Concurrent runs 403 on the quota reservation.
- **Modal flash:** `modal run modal/gen_flash_modal.py`. It skips prompt ids already in `/vol/out/tells4_flash.jsonl`, so add prompts to the bank first.
- Then re-run `postfilter_v4.py`, `summarize.py`, and `make_teacher_inputs.py`.

## Gate notes (2026-11-16 evening fill)
- Official gate is unchanged: v3pool when that label has ≥500 v3 verified rows, else train-only. Failing cells stay in `tells_v4_all.parquet` / `_filtered.parquet` with `discriminator_pass=False`.
- **claude-fable-5:** 340 raw, 232 pass steps 1-4, **0 gated**. The used v3pool cell fails family (0.25–0.29 vs need 0.326). The unused train-only gate would pass all 232. Official Anthropic vs AWS did not close the v3pool family gap on a 20-row probe.
- **gemini-3.7-flash:** 300 raw, 271 pass steps 1-4, **0 gated** (exact 0.01–0.11 vs need 0.224). Same em-dash route mismatch as v3.
- Labels at or above 500 gated: luna 1,078, kimi 843, gpt-5.5 716, glm-5.3-flash 675, glm-5.3 637. Also over 100: terra 354 (host only), sonnet 209 (tells orig only), opus-5 166, astra 106.

## License / rules
Competition rules (§6) require external data to be public before it is used in training. This dataset is created **private**; publish it before any training use.
