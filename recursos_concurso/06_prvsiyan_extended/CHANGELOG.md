# Changelog: prvsiyan's Extended Name That LLM Dataset

Row ids are stable across versions; `dataset_version_added` in the passage files says when a row first appeared.

## Version 13 (2026-11-11)

Adds split `train_regen_w1`: 1,726 passages answering 135 reconstructed competition train prompts with the paragraph protocol w1 ('Write a single paragraph of about N words, with no title or headings.'), from all 18 labels through first-party or provider-pinned APIs (no Kaggle Benchmarks proxy), kept by a label-purity, conformance, duplicate and host-likeness filter. The same rows form the dataset prvsiyan/the-paragraph-without-a-signature, whose card states the measured discriminator AUCs. New file `w1_filter_scores.csv` holds each row's filter score. Every earlier file and row is unchanged. The 81 `gemini-3.7-flash` rows of this split came through OpenRouter's Vertex endpoint and their model version is not verified (`model_version_verified` = False). Versions 6 to 8 hold rows generated through the Kaggle Benchmarks Model Proxy (2026-11-05 and 2026-11-06, before Kaggle staff said the proxy is not meant for training data); they stay in place and are marked by `provider_route` = kaggle_proxy.

- Rows: 15226 in passages.csv (1726 new in this version); passages_clean.csv unchanged.
- Rows per split: new 5400, new2 4210, train_regen 2700, train_regen_w1 1726, proxy_v1 720, new_kimi_nothink 300, pilot_range 170.
- Removed row ids: 0.

| model | rows_added |
|---|---|
| claude-fable-5 | 102 |
| claude-opus-4-6 | 109 |
| claude-opus-4-8 | 86 |
| claude-opus-5 | 112 |
| claude-sonnet-5 | 112 |
| gemini-3.1-pro-preview | 89 |
| gemini-3.6-flash | 81 |
| gemini-3.7-flash | 81 |
| gemini-3.8-flash | 96 |
| glm-5.3 | 96 |
| glm-5.3-flash | 116 |
| gpt-5.5 | 97 |
| gpt-5.6-luna | 97 |
| gpt-5.6-sol | 87 |
| gpt-5.6-terra | 90 |
| gpt-6-astra | 82 |
| kimi-k3 | 106 |
| qwen3.8-max | 87 |

## Version 12 (2026-11-08)

Adds `column_dictionary.csv`, a machine-readable 145-row dictionary of field names, declared types and descriptions for all six CSV tables. No passage, prompt, provenance record, table, or starter-notebook content changed.

## Documentation update (2026-11-08; no data rows changed)

Adds ordered per-column descriptions for all six CSV files in Kaggle resource metadata and the README. All tabular and notebook data files are otherwise byte-identical to the current version.

## Version 8 (2026-11-06)

Adds 288 passages for prompts m265 to m300 from eight proxy-routed models

- Rows: 13500 in passages.csv (288 new in this version); 5070 in passages_clean.csv.
- Rows per split: new 5400, new2 4210, train_regen 2700, proxy_v1 720, new_kimi_nothink 300, pilot_range 170.
- Complete clean blocks: new 231, proxy_v1 43, train_regen 14, new2 8.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 641 | 0 |
| claude-opus-4-6 | 701 | 0 |
| claude-opus-4-8 | 701 | 0 |
| claude-opus-5 | 701 | 0 |
| claude-sonnet-5 | 701 | 0 |
| gemini-3.1-pro-preview | 820 | 36 |
| gemini-3.6-flash | 820 | 36 |
| gemini-3.7-flash | 631 | 0 |
| gemini-3.8-flash | 820 | 36 |
| glm-5.3 | 641 | 0 |
| glm-5.3-flash | 641 | 0 |
| gpt-5.5 | 820 | 36 |
| gpt-5.6-luna | 820 | 36 |
| gpt-5.6-sol | 820 | 36 |
| gpt-5.6-terra | 820 | 36 |
| gpt-6-astra | 820 | 36 |
| kimi-k3 | 941 | 0 |
| qwen3.8-max | 641 | 0 |

## Version 7 (2026-11-05)

Version 7: 144 passages added from prompts m247-m264 across 8 proxy-routed labels.

- Rows: 13212 in passages.csv (144 new in this version); 5070 in passages_clean.csv.
- Rows per split: new 5400, new2 3922, train_regen 2700, proxy_v1 720, new_kimi_nothink 300, pilot_range 170.
- Complete clean blocks: new 231, proxy_v1 43, train_regen 14, new2 8.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 641 | 0 |
| claude-opus-4-6 | 701 | 0 |
| claude-opus-4-8 | 701 | 0 |
| claude-opus-5 | 701 | 0 |
| claude-sonnet-5 | 701 | 0 |
| gemini-3.1-pro-preview | 784 | 18 |
| gemini-3.6-flash | 784 | 18 |
| gemini-3.7-flash | 631 | 0 |
| gemini-3.8-flash | 784 | 18 |
| glm-5.3 | 641 | 0 |
| glm-5.3-flash | 641 | 0 |
| gpt-5.5 | 784 | 18 |
| gpt-5.6-luna | 784 | 18 |
| gpt-5.6-sol | 784 | 18 |
| gpt-5.6-terra | 784 | 18 |
| gpt-6-astra | 784 | 18 |
| kimi-k3 | 941 | 0 |
| qwen3.8-max | 641 | 0 |

## Version 6 (2026-11-05)

Adds split new2: 65 more prompts (m182-m246, previously unused) answered by the 8 proxy-routed labels (GPT-5.5, GPT-5.6 luna/sol/terra, GPT-6 astra, Gemini 3.1 pro, 3.6 flash, 3.8 flash) through the Kaggle Model Proxy on the daily quota (2026-11-05). 520 new passages.

- Rows: 13068 in passages.csv (520 new in this version); 5070 in passages_clean.csv.
- Rows per split: new 5400, new2 3778, train_regen 2700, proxy_v1 720, new_kimi_nothink 300, pilot_range 170.
- Complete clean blocks: new 231, proxy_v1 43, train_regen 14, new2 8.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 641 | 0 |
| claude-opus-4-6 | 701 | 0 |
| claude-opus-4-8 | 701 | 0 |
| claude-opus-5 | 701 | 0 |
| claude-sonnet-5 | 701 | 0 |
| gemini-3.1-pro-preview | 766 | 65 |
| gemini-3.6-flash | 766 | 65 |
| gemini-3.7-flash | 631 | 0 |
| gemini-3.8-flash | 766 | 65 |
| glm-5.3 | 641 | 0 |
| glm-5.3-flash | 641 | 0 |
| gpt-5.5 | 766 | 65 |
| gpt-5.6-luna | 766 | 65 |
| gpt-5.6-sol | 766 | 65 |
| gpt-5.6-terra | 766 | 65 |
| gpt-6-astra | 766 | 65 |
| kimi-k3 | 941 | 0 |
| qwen3.8-max | 641 | 0 |

## Version 5 (2026-10-23)

Adds split new2: 181 prompts from the register-matched bank (300 prompts written by Claude Opus 5.5 in the reconstructions' register; style-only audit AUC 0.76 vs held-out reconstructions) answered by all 18 models as complete blocks, in prompt order, as far as the OpenRouter credit reached; the remaining new2 prompts are listed in prompts.csv for later versions.

- Rows: 12548 in passages.csv (3258 new in this version); 5070 in passages_clean.csv.
- Rows per split: new 5400, new2 3258, train_regen 2700, proxy_v1 720, new_kimi_nothink 300, pilot_range 170.
- Complete clean blocks: new 231, proxy_v1 43, train_regen 14, new2 8.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 641 | 181 |
| claude-opus-4-6 | 701 | 181 |
| claude-opus-4-8 | 701 | 181 |
| claude-opus-5 | 701 | 181 |
| claude-sonnet-5 | 701 | 181 |
| gemini-3.1-pro-preview | 701 | 181 |
| gemini-3.6-flash | 701 | 181 |
| gemini-3.7-flash | 631 | 181 |
| gemini-3.8-flash | 701 | 181 |
| glm-5.3 | 641 | 181 |
| glm-5.3-flash | 641 | 181 |
| gpt-5.5 | 701 | 181 |
| gpt-5.6-luna | 701 | 181 |
| gpt-5.6-sol | 701 | 181 |
| gpt-5.6-terra | 701 | 181 |
| gpt-6-astra | 701 | 181 |
| kimi-k3 | 941 | 181 |
| qwen3.8-max | 641 | 181 |

## Version 4 (2026-10-19)

Adds split train_regen: the 150 community-reconstructed competition train prompts (pjmathematician/ntl-train-prompts-reconstructed, CC BY-SA 4.0, so the dataset licence is now CC BY-SA 4.0) answered by all 18 models with per-generation targets (Claude x5 Anthropic; GPT x5 and Gemini 3.1/3.6/3.8 via the Kaggle proxy; gemini-3.7 Vertex; GLM x2, Qwen and Kimi (Alibaba host, reasoning off) via OpenRouter), and completes split new_kimi_nothink (kimi-k3 no-think on all 300 new prompts). Gemini remainder of split new via the Kaggle proxy.

- Rows: 9290 in passages.csv (2830 new in this version); 4926 in passages_clean.csv.
- Rows per split: new 5400, train_regen 2700, proxy_v1 720, new_kimi_nothink 300, pilot_range 170.
- Complete clean blocks: new 231, proxy_v1 43, train_regen 14.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 460 | 150 |
| claude-opus-4-6 | 520 | 150 |
| claude-opus-4-8 | 520 | 150 |
| claude-opus-5 | 520 | 150 |
| claude-sonnet-5 | 520 | 150 |
| gemini-3.1-pro-preview | 520 | 155 |
| gemini-3.6-flash | 520 | 154 |
| gemini-3.7-flash | 450 | 150 |
| gemini-3.8-flash | 520 | 154 |
| glm-5.3 | 460 | 150 |
| glm-5.3-flash | 460 | 150 |
| gpt-5.5 | 520 | 150 |
| gpt-5.6-luna | 520 | 150 |
| gpt-5.6-sol | 520 | 150 |
| gpt-5.6-terra | 520 | 150 |
| gpt-6-astra | 520 | 150 |
| kimi-k3 | 760 | 267 |
| qwen3.8-max | 460 | 150 |

## Version 3 (2026-10-17)

Adds split new_kimi_nothink: kimi-k3 on the first 183 'new' prompts (same per-generation targets), served by Alibaba via OpenRouter with reasoning disabled; the remaining prompts follow after an OpenRouter top-up. Card: prompt-register caveat; Gemini thinking-level probe result.

- Rows: 6460 in passages.csv (183 new in this version); 4584 in passages_clean.csv.
- Rows per split: new 5387, proxy_v1 720, new_kimi_nothink 183, pilot_range 170.
- Complete clean blocks: new 226, proxy_v1 43.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 310 | 0 |
| claude-opus-4-6 | 370 | 0 |
| claude-opus-4-8 | 370 | 0 |
| claude-opus-5 | 370 | 0 |
| claude-sonnet-5 | 370 | 0 |
| gemini-3.1-pro-preview | 365 | 0 |
| gemini-3.6-flash | 366 | 0 |
| gemini-3.7-flash | 300 | 0 |
| gemini-3.8-flash | 366 | 0 |
| glm-5.3 | 310 | 0 |
| glm-5.3-flash | 310 | 0 |
| gpt-5.5 | 370 | 0 |
| gpt-5.6-luna | 370 | 0 |
| gpt-5.6-sol | 370 | 0 |
| gpt-5.6-terra | 370 | 0 |
| gpt-6-astra | 370 | 0 |
| kimi-k3 | 493 | 183 |
| qwen3.8-max | 310 | 0 |

## Version 2 (2026-10-17)

GPT x5 and Gemini 3.1/3.6/3.8 remainder of split new through the Kaggle Benchmarks Model Proxy (same per-generation target prompts), Gemini tail via OpenRouter (Google AI Studio pinned).

- Rows: 6277 in passages.csv (765 new in this version); 4584 in passages_clean.csv.
- Rows per split: new 5387, proxy_v1 720, pilot_range 170.
- Complete clean blocks: new 226, proxy_v1 43.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 310 | 0 |
| claude-opus-4-6 | 370 | 0 |
| claude-opus-4-8 | 370 | 0 |
| claude-opus-5 | 370 | 0 |
| claude-sonnet-5 | 370 | 0 |
| gemini-3.1-pro-preview | 365 | 80 |
| gemini-3.6-flash | 366 | 80 |
| gemini-3.7-flash | 300 | 0 |
| gemini-3.8-flash | 366 | 80 |
| glm-5.3 | 310 | 0 |
| glm-5.3-flash | 310 | 0 |
| gpt-5.5 | 370 | 105 |
| gpt-5.6-luna | 370 | 105 |
| gpt-5.6-sol | 370 | 105 |
| gpt-5.6-terra | 370 | 105 |
| gpt-6-astra | 370 | 105 |
| kimi-k3 | 310 | 0 |
| qwen3.8-max | 310 | 0 |

## Version 1 (2026-10-17)

First release: split new (300 prompts; Claude x5, gemini-3.7-flash, GLM x2, Kimi, Qwen complete; GPT x5 for 195 prompts, Gemini 3.1/3.6/3.8 for about 215; the rest follows through the Kaggle proxy), proxy_v1 (720) and pilot_range (170).

- Rows: 5512 in passages.csv (5512 new in this version); 3216 in passages_clean.csv.
- Rows per split: new 4622, proxy_v1 720, pilot_range 170.
- Complete clean blocks: new 150, proxy_v1 43.
- Removed row ids: 0.

| model | rows (total) | rows added in this version |
|---|---|---|
| claude-fable-5 | 310 | 310 |
| claude-opus-4-6 | 370 | 370 |
| claude-opus-4-8 | 370 | 370 |
| claude-opus-5 | 370 | 370 |
| claude-sonnet-5 | 370 | 370 |
| gemini-3.1-pro-preview | 285 | 285 |
| gemini-3.6-flash | 286 | 286 |
| gemini-3.7-flash | 300 | 300 |
| gemini-3.8-flash | 286 | 286 |
| glm-5.3 | 310 | 310 |
| glm-5.3-flash | 310 | 310 |
| gpt-5.5 | 265 | 265 |
| gpt-5.6-luna | 265 | 265 |
| gpt-5.6-sol | 265 | 265 |
| gpt-5.6-terra | 265 | 265 |
| gpt-6-astra | 265 | 265 |
| kimi-k3 | 310 | 310 |
| qwen3.8-max | 310 | 310 |

