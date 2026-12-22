# Data Layout

- `schema1115_two_stage/` — Active Schema 1115 two-stage training releases (`STAGE_RELEASE.json` manifests are tracked; large `*.jsonl` datasets and raw GPT-6.2 annotations are gitignored). See [schema1115_two_stage/README.md](schema1115_two_stage/README.md).
  - `merged_with_gpt62_1000/`: Primary NPU training release (16,299 entity rows / 15,328 relation rows).
  - `base/`: Frozen baseline release before merging GPT-6.2 1,000-article annotations.
  - `gpt62_1000/`: Selected candidates and GPT-6.2-sol annotations (local untracked).
- `treatment_related_articles/` — Local screened mental-health literature corpus (`articles.json` and `filtering/*.json` are local untracked; `screening_review_40/review_articles_original.json` is kept for deduplication in `scripts/schema1115_gpt62/select_articles_1000.py`).
- `MedicalNER_Training_and_DeepSeek_Data_20261130.zip` — Local untracked archive containing baseline training data and upstream DeepSeek corpora.

KG-40 evaluation datasets and adjudicated gold files live under [../benchmarks/](../benchmarks/README.md).
