# 未被 Git 跟踪的文件清单

> 快照日期：2026-12-22，服务器端仓库工作目录。
> 检查方式：`git status --porcelain --ignored`、`git ls-files --others --exclude-standard`。
> 当前工作区没有未跟踪但非忽略的文件（`--exclude-standard` 输出为空），以下全部是被 `.gitignore` 忽略的文件/目录，共约 **8.8 GB**。**请保留这些文件在仓库中的原有位置，不要随意移动或删除。**

## 1. 模型 Adapter 与训练产物

| 路径 | 大小 | 说明 |
| --- | --- | --- |
| `models/adapters/qwen3-8b-cot-pro858/adapter_model.safetensors` | 84M | Qwen3-8B CoT LoRA 权重（同目录的配置、tokenizer、指标等文件已被跟踪） |
| `models/adapters/qwen3-8b-cot-pro858/checkpoint-{20,40,...,291}/` | 15 × 266M | 该 LoRA 训练的 15 个中间 checkpoint（含 optimizer/scheduler 状态） |
| `models/adapters/qwen3-8b-cot-pro858/training_args.bin` | 8K | 训练参数快照 |
| `models/medicalner-lora/` | 1.1G | 整个目录被 `/models/medicalner-lora` 规则忽略，包含：<br>• `adapters/entity_short_complete_lr1e4_r16_e2/`（adapter 167M + `checkpoint-171`、`checkpoint-342` 各 167M）<br>• `adapters/relation_short_canonical_complete_lr1e4_r16_e2/`（adapter 167M + `checkpoint-125`、`checkpoint-250` 各 167M）<br>• `base-model-reference/`（16M，tokenizer/config 等参考文件）<br>• `evidence/`、校验/打包文件（`SHA256SUMS`、`verification.json`、`remote-manifest.*.json` 等） |
| `outputs/qwen38_27b_schema1115_two_stage/` | 2.5G | Qwen3.8-27B 两阶段训练产物：<br>• `entities/`（`adapter_model.safetensors` 416M + `checkpoint-2038`、`checkpoint-4076` 各 416M）<br>• `relations/`（`adapter_model.safetensors` 416M + `checkpoint-1916`、`checkpoint-3832` 各 416M）<br>• `relations_failed_ep050/`（仅 progress/manifest）<br>• `preflight_report.json` |
| `outputs/qwen4_35b_schema1115_two_stage/` | 581M | Qwen4-35B 两阶段训练产物：<br>• `entities/`（adapter 81M + `checkpoint-2038`、`checkpoint-4076` 各 81M）<br>• `relations/`（adapter 81M + `checkpoint-1916`、`checkpoint-3832` 各 81M）<br>• `smoke_relations/`（adapter 81M）<br>• `preflight_report.json` |

## 2. 数据集

| 路径 | 大小 | 说明 |
| --- | --- | --- |
| `data/schema1115_two_stage/merged_with_gpt62_1000/train_entities.jsonl` | 203M（16,299 行） | schema1115 两阶段实体训练集；同目录的 `STAGE_RELEASE.json` 已跟踪 |
| `data/schema1115_two_stage/merged_with_gpt62_1000/train_relations.jsonl` | 316M（15,328 行） | 关系训练集 |
| `data/schema1115_two_stage/merged_with_gpt62_1000/smoke_entities.jsonl` | 48K（2 行） | 冒烟测试集 |
| `data/schema1115_two_stage/merged_with_gpt62_1000/smoke_relations.jsonl` | 80K（3 行） | 冒烟测试集 |

## 3. Benchmark 推理中间产物

均为 `*_run/` 目录（含 `predictions.json`、`progress.json`、`records/`、`sources/`、`traces/`）；对应的合并后 `benchmarks/predictions/*.json` 已跟踪。

| 路径 | 大小 |
| --- | --- |
| `benchmarks/kg40_qwen38_27b_pilot/predictions/kg40_qwen38_27b_ent_lora_rel_base_run/` | 19M |
| `benchmarks/predictions/kg40_medicalner_lora_run/` | 14M |
| `benchmarks/predictions/kg40_medicalner_lora_run2_run/` | 13M |
| `benchmarks/predictions/kg40_medicalner_lora_run3_run/` | 13M |
| `benchmarks/predictions/kg40_qwen38_27b_base_run/` | 30M |
| `benchmarks/predictions/kg40_qwen38_27b_two_stage_lora_run/` | 18M |
| `benchmarks/predictions/kg40_qwen4_35b_base_run/` | 23M |
| `benchmarks/predictions/kg40_qwen4_35b_two_stage_lora_run/` | 17M |
| `benchmarks/kg40_qwen38_27b_pilot/logs/` | 32K（1 个 `.log` + 1 个 `.sh` 提交脚本） |

## 4. 运行日志与临时文件

| 路径 | 大小 | 说明 |
| --- | --- | --- |
| `logs/` | 1.2M | 53 个文件：26 个运行日志（`.log`）和 27 个提交脚本（`.sh`），如 `kg40_infer_*`、`qwen38_27b_*`、`qwen4_35b_*`、`kgtest20_predict_npu.*` 等 |
| `.cache/` | 68M | HuggingFace 缓存（`huggingface/`）、matplotlib 缓存、`py_shadow` 缓存，可重建 |
| `kernel_meta/` | 16K | 3 个空的 Ascend NPU `kernel_meta_temp_*` 目录 |
| 12 个 `__pycache__/` 目录 | <1M | `agent/`（含 `data_repair`、`generative`、`kg_agent`、`semantic`）、`benchmarks/`（`framework`、`inference`、`kg40_qwen38_27b_pilot`）、`docker/`、`experiments/qwen38_27b_schema1115_two_stage/scripts/`、`experiments/qwen4_35b_schema1115_two_stage/scripts/`、`tests/`，可重建 |

## 备注

- `outputs/` 下除 `.gitkeep` 外全部被 `outputs/*` 忽略；`models/adapters/qwen3-8b-cot-pro858/` 的权重与 checkpoint 被 `*.safetensors` / `checkpoint-*/` / `*.bin` 规则忽略，其余元数据文件被跟踪。
- 以上文件均不参与版本控制；如果迁移到本地，需要单独拷贝或通过模型/数据集发布渠道获取。
