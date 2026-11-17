# NTL 18-label external training candidates

Curated from the Name That LLM Open Pool v15, Kaggle API dataset version 17, originally by Carrot Production: https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool . The original dataset is licensed CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/ . The upstream 8 source datasets selected here declare CC BY 4.0. Source attribution is retained per row. See source list below and counts_by_source_model.csv.

This is a training candidate set with source-reported labels, not a certification of model identity. Served-model matching compares the upstream metadata field against the official label after removing the provider namespace. It does not verify the original API response. It excludes Kaggle proxy-flagged rows, known routing/official-prompt flags, missing prompt evidence, unknown models, obvious empty/refusal entries, lengths outside 40–250 words, exact conflicting or duplicate texts, exact official text and character-TFIDF near copies of official train text (cosine >= 0.90). The upstream pool already applies its own cleaning. No full semantic overlap check was performed. Prompt canon and evidence are not guaranteed ground truth. Group external samples with shared prompts and remove overlap with each validation prompt before training. The upstream pool's selection used competition training statistics, so validation independence is limited. No gain or leaderboard score is guaranteed.

Files: train_external.parquet (id, text, model, source/provenance, prompt metadata), counts_by_model.csv, counts_by_source_model.csv, sources_per_model.csv, audit.json. Model labels match the competition labels. There is no official train text in this dataset.

Sources, all marked CC BY 4.0 by their current Kaggle metadata:
- NTL Vertex Gemini + proxy GPT generations — https://www.kaggle.com/datasets/alperen5252525/ntl-vertex-gemini-proxy-gpt-generations
- Name That LLM: same-prompt generations v1 — https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v1
- Name That LLM: same-prompt generations v2 — https://www.kaggle.com/datasets/arxitekton/ntl-claude-gen-v2
- NTL synthetic generations v1 (13 labels) — https://www.kaggle.com/datasets/lxdlxdlxd/ntl-synth-generations-v1
- prvsiyan's Extended Name That LLM Dataset — https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset
- NTL claude-fable-5 generations (GEN-001) — https://www.kaggle.com/datasets/tadeuhayashida/ntl-claude-fable-5-generations
- Name That LLM OpenRouter Harvest — https://www.kaggle.com/datasets/willrice/name-that-llm-openrouter-harvest
- NTL own exact-route generations — https://www.kaggle.com/datasets/zeminglii/ntl-own-exact-route-generations

## Balanced sentence subset, version 2

balanced_20k_sentences.parquet contains exactly 20,000 target sentences across 18 labels (1,111 or 1,112 each), split with spaCy 3.8.11 blank English sentencizer, matching the existing experiment's splitting method. It provides previous and next sentences from the original article even when the target selection cuts an article. balanced_20k_articles.parquet contains the corresponding original articles, balanced_20k_counts.csv the class distribution, and balanced_20k_audit.json the protocol and limitations. For training, use the sentence file directly or honor its target indices; splitting every article afresh can yield a different and unbalanced count. Group by prompt and article before any evaluation split.

For Qwen, the official label list states qwen3.8-max and does not specify the dated snapshot. The subset includes independently checked source logs for qwen/qwen3.8-max-0902, tagged dated_snapshot_0902_official_snapshot_unknown. The source logs' HTTP status, requested/served IDs and text match were checked, but equality with the official competition's underlying model snapshot is unknown. The extra source is prvsiyan's Extended Name That LLM Dataset, https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset , CC BY 4.0. Only new/new2 prompt splits were included; official-prompt regeneration splits were excluded. Among selected extra Qwen articles, maximum character-TFIDF cosine similarity to the official training texts was 0.2792 (threshold 0.90). This is not a semantic leakage guarantee.

The balanced sample retains 18 distinct model labels and does not certify the identity or setting of the original API calls. Compare variants on held-out prompts, including a Qwen version ablation where feasible.
