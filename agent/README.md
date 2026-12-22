# Two-Stage Semantic Medical KG Core (`agent/`)

Core `semantic-text-v1` protocol, Stage 1.5 deterministic canonicalization, runtime verification, and SFT utilities shared by NPU training (`experiments/qwen*_schema1115_two_stage/`), unified NPU/CUDA inference (`benchmarks/inference/`), and single-document CLI (`agent/run_semantic_pipeline.py`).

## Module Map

- `semantic/protocol.py` — Two-stage TSV prompt builders & strict/tolerant parsers (`entities`: `full_type<TAB>source_mention<TAB>full_name`; `relations`: `source_type<TAB>source_name<TAB>relation_label<TAB>target_type<TAB>target_name<TAB>evidence_text`).
- `semantic/canonicalize.py` — Stage 1.5 deterministic entity canonicalization and secondary-language abstract filtering before Stage 2 relation extraction.
- `semantic/data.py` — Windowing (`source_windows`), row validation, and tokenized SFT encoding (`encode_row`).
- `semantic/runtime.py` — Adapter contract checks (`check_adapter_contract`), two-stage document orchestration, and `SemanticGenerator`.
- `semantic/train.py` — GPU semantic SFT trainer (used by `experiments/robo_lakeside_schema1115_two_stage/`).
- `kg_agent/` — Schema 1115 `ontology.json`, `contracts.py`, `source.py` (`SourceRouter` / ICD parser), `assemble.py`, and `choice_backend.py` (`adapter_files_digest`, `base_input_digest`).
- `generative/` — `chat.py` (`render_prompt` with `enable_thinking=False`) and `train.py` (`adapter_fingerprint`).
- `data_repair/text_normalization.py` — Conservative Unicode/offset normalization and `find_mentions`.
- `train_sft.py` — Shared `CausalCollator`.
- `run_semantic_pipeline.py` — Single-document CLI entry point invoked by `benchmarks/framework/semantic.py`.

## Single-Document CLI Example

```bash
PYTHONPATH=agent python3 agent/run_semantic_pipeline.py \
  --source-file /path/to/source.txt \
  --base-model /path/to/base_model \
  --entity-adapter /path/to/entities \
  --relation-adapter /path/to/relations \
  --entity-variant short_source --short-chars 3200 \
  --variant short_canonical \
  --output /path/to/prediction.json
```

Structured ICD JSON inputs are handled deterministically via `SourceRouter` + `parse_icd_graph` without loading model weights.

## Unit Tests

```bash
pytest agent/tests -q
```
