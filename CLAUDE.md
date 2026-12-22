# CLAUDE.md

Guidance for coding agents working in `MedicalNER-Qwen3`.

## Project Overview

Two-stage medical knowledge graph extraction (**Schema 1115**: 18 entity types, 55 relation labels, 124 legal signatures; evaluated on **KG-40** under Schema v3.1.0 and Schema 1115) targeting **Huawei Ascend 910B NPU** training, multi-architecture inference, and benchmark evaluation.

- **Stage 1 (`entities`)**: `full_type<TAB>source_mention<TAB>full_name`
- **Stage 1.5 (`canonicalize`)**: Deterministic entity canonicalization and secondary-language filtering (`agent/semantic/canonicalize.py`)
- **Stage 2 (`relations`)**: `source_type<TAB>source_name<TAB>relation_label<TAB>target_type<TAB>target_name<TAB>evidence_text`
- **Output contract**: `semantic-text-v1` (non-thinking `enable_thinking=False`, Python assembles graph JSON; models never emit JSON).

## Repository Layout

- `agent/` — Core runtime & protocol imported on `sys.path` by trainers, inference, and benchmarks:
  - `agent/semantic/{protocol,data,canonicalize,runtime,train}.py`
  - `agent/kg_agent/{ontology.json,contracts,assemble,source,choice_backend}.py`
  - `agent/generative/{chat,train}.py` (`render_prompt`, `adapter_fingerprint`)
  - `agent/data_repair/text_normalization.py` (`find_mentions`, `normalize_with_offsets`)
  - `agent/train_sft.py` (`CausalCollator`), `agent/run_semantic_pipeline.py` (single-doc CLI)
- `experiments/` — Two-stage training suites:
  - `qwen38_27b_schema1115_two_stage/` (4× 910B, `:v3.0`, `npu_gated_delta_rule.py`)
  - `qwen4_35b_schema1115_two_stage/` (4×/8× 910B, `:v4.0`, FSDP2 + PLE CPU offload + `qwen4_encoding.py`)
  - `robo_lakeside_schema1115_two_stage/` (4090 GPU reference scripts for Qwen3-8B v2_fixed and Qwen3.5-9B)
- `benchmarks/` — KG-40 scoring engine (`framework/`), unified multi-profile NPU/CUDA inference (`inference/`), KG-40 human annotations (`datasets/kg_40/`), adjudicated gold (`examples/`), predictions (`predictions/`), and active `rule_20261221` results (`result/`).
- `docker/` & `scripts/build_medicalner_qwen{3,4}_npu_image.sh` — Ascend NPU Dockerfiles (`:v3.0`, `:v4.0`), `requirements-npu*.txt`, and `npu_flash_attn.py`.
- `scripts/schema1115_gpt62/` — GPT-6.2-sol 1,000-article selection, annotation, and merge scripts for `data/schema1115_two_stage/merged_with_gpt62_1000/`.
- `schemas/` — `1115/` (authoritative Schema 1115), `v3.1.0/schema1026.xlsx` (KG-40 default), `v3.2.0/schema1115.xlsx`.
- `outputs/` & `models/` — Gitignored trained adapters (`outputs/qwen38_*`, `outputs/qwen4_*`, `outputs/qwen35_9b_*`, `outputs/qwen3_8b_*`, `models/medicalner-lora/`).

## Key Invariants & Guardrails

1. **Ontology SHA-256**: `agent/kg_agent/ontology.json` must remain LF-SHA256-matched to `data/schema1115_two_stage/merged_with_gpt62_1000/STAGE_RELEASE.json` (`496a2208a235563d8f5346d182a15212d54df05010950f68904c9d4af4d6200f`) and identical to `schemas/1115/ontology.json`.
2. **Adapter Contract Verification**: Never edit `adapter_config.json` inside trained adapters; `npu_generator.check_adapter_manifest()` verifies `adapter_files_digest` + `adapter_final_sha256` against `training_manifest.json`.
3. **NPU Server Untracked Paths**: Preserve `.gitignore` coverage and paths listed in `docs/untracked_files.md` (`outputs/*`, `models/medicalner-lora/`, `data/schema1115_two_stage/**/*.jsonl`, `benchmarks/predictions/*_run/`, `logs/`, `.cache/`, `kernel_meta/`).
4. **Cross-Module Runtime Imports**: `benchmarks/inference/npu_generator.py` imports `docker/npu_flash_attn.py`, `experiments/qwen38_27b_schema1115_two_stage/scripts/npu_gated_delta_rule.py`, and `experiments/qwen4_35b_schema1115_two_stage/scripts/{qwen4_encoding.py,train_qwen4_npu.py}`.

## Running Tests (CPU-only, no weights needed)

```bash
pytest -q
python3 -m unittest discover -s benchmarks/tests -p 'test_*.py' -v
python3 -m unittest discover -s benchmarks/inference -p 'test_*.py' -v
```
