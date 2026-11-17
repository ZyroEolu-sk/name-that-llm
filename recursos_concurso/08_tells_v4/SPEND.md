# tells_v4 spend (job cap: $25 total across Modal + OpenRouter; no retries of failed paid jobs)

Final checkpoint: 2026-11-16 7:25 PM MST (America/Denver)

| Provider | What | Calls | $ (cash) | Source of number |
|---|---|---:|---:|---|
| Modal | GLM-5.3-flash UD-IQ3_XXS on 2xH100, llama.cpp server, part 1 (prompts 0-539) | 540 | 2.62 | `modal billing report` app ap-EXoUTNhnL18iJbroUQdXZL ($0.6945 + $1.9278) |
| Modal | same, part 2 (prompts 540-1079) | 540 | 2.92 | `modal billing report` app ap-l8HysF3X1f84oPy6GLtxAz (Nov 17 UTC bucket; may add a few cents on refresh) |
| **Modal subtotal** | | **1,080** | **≈ $5.54** | |
| OpenRouter | claude-fable-5 (`anthropic/claude-fable-5`) | 340 | 5.3967 | ledger.jsonl `usage.cost` |
| OpenRouter | claude-opus-5 (`anthropic/claude-opus-5`) | 160 | 1.6658 | ledger.jsonl |
| OpenRouter | claude-sonnet-5 (`anthropic/claude-sonnet-5`) | 1,080 | 3.1563 | ledger.jsonl |
| OpenRouter | gemini-3.7-flash (`google/gemini-3.7-flash`, fallbacks off) | 300 | 0.8253 | ledger.jsonl |
| OpenRouter | glm-5.3 (`z-ai/glm-5.3`) | 1,080 | 0.5142 | ledger.jsonl |
| OpenRouter | gpt-5.5 (`openai/gpt-5.5`) | 648 | 3.8863 | ledger.jsonl |
| OpenRouter | gpt-5.6-luna (`openai/gpt-5.6-luna`) | 1,080 | 0.4692 | ledger.jsonl |
| OpenRouter | gpt-5.6-terra (`openai/gpt-5.6-terra`) | 318 | 0.8644 | ledger.jsonl |
| OpenRouter | kimi-k3 (`moonshotai/kimi-k3`) | 1,080 | 2.4680 | ledger.jsonl |
| **OpenRouter subtotal** | | **6,086** | **$19.2461 ledger / $19.1072 billed** | ledger is slightly conservative vs OpenRouter `/api/v1/key` usage $19.107153572 |
| **Cash total** | | | **$24.79 ledger / $24.65 billed of $25** | Modal ≈$5.54 + OpenRouter |
| Kaggle Benchmarks Model Proxy (free credits, not cash) | 12 closed labels, waves w1-w3 | 1,349 | quota $9.20 of $10 daily used (Nov 16 MST); monthly $65 left, refills 2026-11-25 | `kaggle benchmarks quota` |

Notes
- No failed paid job was retried. Both Modal runs completed 540/540. OpenRouter skips prompt_ids already written in `or/<label>.jsonl` or attempted in `or/ledger.jsonl`.
- The last gpt-5.5 batch hit the $19.20 OpenRouter ceiling with 8 in-flight threads and overshot to $19.246 ledger ($0.046). Cash total stayed under $25 ($0.21 ledger buffer, $0.35 billed buffer). Generation stopped there.
- A claude-opus-5 top-up of 500 was stopped after 60 new writes so remaining cash could follow the fill order. Later remainder after fable/kimi/glm went to sonnet and gpt-5.5.
- 20 claude-fable-5 tells were pinned to official Anthropic (v3 route). The other 320 fable rows used the default `Claude Platform on AWS`. Anthropic pin worked (20/20, 0 rejects) but did not lift v3pool family enough for the cell to pass.
- gemini-3.7-flash was not given further spend: em-dash rate 0.437 vs competition-train 0.007, same OpenRouter route mismatch documented in v3.
- Remaining leftover prompts (not generated, budget exhausted): fable 740, gemini-3.7 780, opus-5 920, gpt-5.5 432, terra 762. Completed 1,080/1,080: glm-5.3, kimi-k3, sonnet-5, luna.
