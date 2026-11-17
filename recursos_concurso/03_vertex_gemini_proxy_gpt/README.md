# NTL Vertex Gemini + proxy GPT generations

Extra training passages for the **Name That LLM** competition, generated in October 2026 and released publicly
(CC BY 4.0) so that every participant has the same access, as the competition rules on external data (§2.6) require.
**No competition passage, label, id or prompt text is included.**

## Contents
| file | content |
|---|---|
| `ntl_alp_generations.csv` | one row per passage: `label, prompt_id, route, setting, target_words, user_message, text, finish_reason, returned_model, timestamp` |
| `prompts.csv` | the prompts used (`prompt_id, domain, task_type, topic, prompt` with the length suffix, `target_words`) |
| `code/` | `vertex_gen.py` (Vertex AI generator), `build_release.py`, an example Kaggle Benchmarks task for the GPT labels |

Labels covered: `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` (route `vertex`) and
`gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` (route `kaggle_proxy`). `returned_model` is the id
the API echoed back; it matched the requested model on every row.

**Version 2 (2026-10-18): 3,929 passages.**

| route | label | rows |
|---|---|---|
| vertex | gemini-3.1-pro-preview | 399 |
| vertex | gemini-3.6-flash / 3.7-flash / 3.8-flash | 840 each |
| kaggle_proxy | gpt-5.5 / gpt-5.6-terra | 180 each |
| kaggle_proxy | gpt-5.6-luna / gpt-5.6-sol / gpt-6-astra | 345 / 191 / 114 |

The three flash labels answer the same 840 prompts (fully paired); 3.1-pro covers 399 of them (rate limits).

## Protocol
- **Prompts:** the public prompt bank of [seyitkaangunes/ntl-extra-api-passages](https://www.kaggle.com/datasets/seyitkaangunes/ntl-extra-api-passages)
  (CC BY 4.0), restricted to the prompts that had no Gemini passages in other public datasets.
- **Request:** one user message, `{prompt} Write a single paragraph of about N words, with no title or headings.`, no system
  prompt, one fresh call per passage. `N` is drawn once per prompt from the word counts of the competition training
  passages (numbers only) and shared by all labels, so every label answers the identical request (paired design).
- **Gemini:** Vertex AI `generateContent`, global endpoint, provider defaults (default thinking, default temperature),
  `maxOutputTokens` 16000. Thought parts are dropped; the visible answer is kept unchanged except for outer whitespace.
- **GPT:** Kaggle Benchmarks Model Proxy, raw OpenAI-compatible call with provider defaults (`max_tokens` 16000),
  using the task template of [abdullah1afify/ntl-generations](https://www.kaggle.com/datasets/abdullah1afify/ntl-generations) (CC BY 4.0).

## Fidelity notes
- Gemini passages here contain em dashes in about 20–40% of rows; the competition's Gemini training passages contain
  almost none. We tested default, low thinking, JSON output, a plain-text system prompt and temperature 0.7 on 16
  reconstructed training prompts: none removed the em dashes. Within-Gemini version separability of these passages is close
  to that of real training passages. Consider dropping or down-weighting rows with "—" for family-level models.
- No classifier-based filtering was applied.
- Our own check (grouped 5-fold CV on the training data, extra rows on the fit side only): adding these Gemini rows on top
  of the other public Gemini extra data did **not** further improve a within-Gemini stylometric classifier (+0.000
  balanced accuracy, bootstrap CI about ±0.005). Treat them as more of the same, not as a fix for the style gap.

## Licence and credits
CC BY 4.0. Prompts: seyitkaangunes (CC BY 4.0). GPT task template: abdullah1afify (CC BY 4.0). Upstream model providers'
output terms apply to the generated text; the licence is a best-effort statement.
