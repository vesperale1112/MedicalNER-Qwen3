# Schema 1115 Two-Stage Training Datasets

Organized workspace for Schema 1115 (`medical-kg-extraction-schema1115`, LF-normalized `ontology_sha256`: `496a2208a235563d8f5346d182a15212d54df05010950f68904c9d4af4d6200f`) two-stage (entity extraction → relation extraction) training data (`3200/600` sliding window, `cutoff_len=5600`, exact Qwen3 BPE token audit passed, `0` truncated targets). Authority schema files live in `schemas/1115/schema1115.xlsx` and `schemas/1115/ontology.json` (mirrored at `agent/kg_agent/ontology.json`).

## Directory Layout

### `base/` (Frozen Baseline)
Frozen baseline two-stage dataset extracted from `data/MedicalNER_Training_and_DeepSeek_Data_20261130.zip` (`01_training_data/`):

- `train_entities.jsonl` — 14,033 entity-stage rows (`short_source_complete_windows`, 126,826 positive annotations, 5,687 source groups, longest `2,444` tokens, total `14,337,589` tokens/pass).
- `train_relations.jsonl` — 12,997 relation-stage rows (`short_canonical`, 65,925 positive annotations, 702 empty rows, 5,438 source groups, longest `5,369` tokens, total `23,019,377` tokens/pass).
- `smoke_entities.jsonl` — 2-row entity smoke-test fixture.
- `smoke_relations.jsonl` — 3-row relation smoke-test fixture.
- `STAGE_RELEASE.json` — Release manifest with dataset mix statistics, coverage (`18/18` entity types, `118/124` directed relation signatures), and authoritative SHA256 checksums.
- `existing_schema1026_articles_dedup.json` — Compact deduplication index of all 5,754 upstream `research_article` records (5,179 `train` + 575 `dev`, with `{index, sample_id, split, doi, title, abstract_sha256}`) verified to cover 100% of `research_article` `source_sample_id`s in `base/`.

### `gpt62_1000/` (Completed — 1,000 Native Schema 1115 Articles)
Newly annotated 1,000-article mental-health corpus labeled natively in Schema 1115 via `gpt-6.2-sol` (`scripts/schema1115_gpt62/annotate_gpt62_schema1115.py`), deduplicated against `base/existing_schema1026_articles_dedup.json` and `benchmarks/datasets/kg_40/dhy_pilot.json` (0 overlap on IDs, DOIs, titles, and abstracts):

- `selected_candidates.json` — Stratified candidate pool + reserves selected across Cochrane, Embase, and PubMed.
- `gpt62_annotation_checkpoint.jsonl` — Durable per-article annotation checkpoint (`1,010` attempts → `1,000` valid grounded articles).
- `annotated_1000.json` — Final 1,000 validated grounded articles (`16` Cochrane, `492` Embase, `492` PubMed; `12,941` entities / `12.94` avg, `8,920` relations / `8.92` avg; `18/18` entity types and `99/124` directed relation signatures).

### `merged_with_gpt62_1000/` (Active Training Release)
Combined two-stage training dataset compiled and merged by `scripts/schema1115_gpt62/compile_and_merge_gpt62_1000.py` (`seed=20261203`), preserving 100% of `base/` untouched and adding the 1,000 `gpt-6.2-sol` articles compiled with exact `build_v2_dataset.py` logic (`3200/600` windowing, `metadata["source_type"] = "research_article"`, 2× upsampling, 40% source-absent distractor injection [`440` rows], 12% endpoint dropout [`121` partial + `13` empty], ~3% verified empty-relation windows [`33` rows], exact Qwen3 BPE `<=5600` token audit dropping `4` over-budget relation rows from 2 ultra-dense windows):

- `train_entities.jsonl` — **16,299** entity-stage rows (`14,033` base + `2,266` GPT-6.2 [`1,133 × 2`]; `154,488` positive annotations; `0` empty rows; `6,687` source groups; longest `2,444` tokens, median `1,051`, total `16,786,573` tokens/pass).
  - SHA256: `089bf43a298267b56305571c34fe07b6328ce0af7f8e4bfa5e0888a776a43c3d`
- `train_relations.jsonl` — **15,328** relation-stage rows (`12,997` base + `2,331` GPT-6.2 [`1,084` active + `1,084` `:gpt62_up1` + `134` `:epdrop` + `33` empty − `4` over-budget]; `85,032` positive annotations; `748` empty rows; `6,424` source groups; longest `5,369` tokens, median `1,757`, total `27,713,999` tokens/pass).
  - SHA256: `0ca2ab1f31b2597a6329e31059fd2256536d5c66aa8564c9408de2b964765a36`
- `smoke_entities.jsonl` — 2-row entity smoke-test fixture (SHA256: `24e46584359ab5cccce773826848fbf71677a993412727b926908c4f789f8ff3`).
- `smoke_relations.jsonl` — 3-row relation smoke-test fixture (SHA256: `938b2e721385850f14bb74eca9d3802c3fc2b7ba636e99fbd1c06af96789f381`).
- `STAGE_RELEASE.json` — Authoritative release manifest (`token_length_audit_passed: true`, `token_length_audit_mode: "exact_qwen3_bpe:base-model-reference"`, `ent_unsorted: 0`, `rel_unsorted: 0`, `ent_dup_ids: 0`, `rel_dup_ids: 0`).

## Coverage Improvement (`base/` → `merged_with_gpt62_1000/`)

| Metric | `base/` | `merged_with_gpt62_1000/` | Delta |
| --- | ---: | ---: | ---: |
| Entity-stage rows (`train_entities.jsonl`) | 14,033 | 16,299 | +2,266 |
| Entity positive annotations | 126,826 | 154,488 | +27,662 |
| Relation-stage rows (`train_relations.jsonl`) | 12,997 | 15,328 | +2,331 |
| Relation positive annotations | 65,925 | 85,032 | +19,107 |
| Entity types covered (of 18) | 18 | 18 | 0 (all 18 boosted) |
| Directed relation signatures covered (of 124) | 118 | 120 | +2 newly covered (`99/124` boosted) |
| Previously rare signatures (`<20` base groups, 64 total) boosted | — | 48 / 64 | 75.0% boosted |

Notable long-tail entity & signature gains (source groups, `base` → `merged`):
- Entities: `Prognosis` `21 → 292` (+271), `Predisposing Factor` `16 → 142` (+126), `Communication Strategy` `21 → 35` (+14), `Patient` `1,826 → 2,704` (+878), `Evidence` `2,551 → 3,474` (+923).
- Newly covered directed signatures (`0 → >0`): `Predisposing Factor --[affects_patient]--> Patient` (`0 → 28` groups, `83` annotations) and `Etiology --[associated_with_prognosis]--> Prognosis` (`0 → 5` groups, `12` annotations).
- Top boosted previously rare (`<20` base groups) signatures: `Patient --[diagnosed_with]--> Disease` (`5 → 541`), `Assessment Dimension --[improved_by]--> Treatment` (`2 → 146`), `Disease --[associated_with_prognosis]--> Prognosis` (`5 → 124`), `Symptom --[relieved_by]--> Treatment` (`7 → 113`), `Treatment --[associated_with_prognosis]--> Prognosis` (`2 → 87`), `Predisposing Factor --[increases_probability_of]--> Disease` (`5 → 75`), `Assessment Dimension --[improved_by]--> Medication` (`5 → 70`), `Symptom --[relieved_by]--> Medication` (`7 → 62`), `Symptom --[associated_with_prognosis]--> Prognosis` (`5 → 58`), `Medication --[associated_with_prognosis]--> Prognosis` (`2 → 54`).

## Git Tracking Policy

- **Ignored:** `data/MedicalNER_Training_and_DeepSeek_Data_20261130.zip`, `data/schema1115_two_stage/**/*.jsonl`, and large raw JSON corpora under `data/schema1115_two_stage/gpt62_1000/` (`annotated_1000.json`, `selected_candidates.json`, `pilot_annotated.json`).
- **Tracked:** `STAGE_RELEASE.json`, compact deduplication/release manifests (`base/existing_schema1026_articles_dedup.json`), and `README.md`.
