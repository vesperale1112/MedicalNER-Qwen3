# MedicalNER-Qwen3

精神疾病医学知识图谱两阶段抽取项目（**Schema 1115**），聚焦 **华为昇腾 Ascend 910B NPU** 上的两阶段 LoRA 训练（Stage 1 实体抽取 → Stage 1.5 确定性规范化对齐 → Stage 2 关系抽取）、多模型统一推理与 **KG-40 Benchmark** 评测。

> 早期单阶段 LLaMA-Factory CoT、Schema v2 清洗与 Round 1–3 探索代码已从工作区移除，必要时均可通过 Git 历史追溯。

## 仓库目录结构

```text
MedicalNER-Qwen3/
├── agent/                                        # 核心两阶段 semantic-text-v1 协议、Stage 1.5 规范化与运行时
│   ├── semantic/                                 # protocol / data / canonicalize / runtime / train
│   ├── kg_agent/                                 # ontology.json (Schema 1115)、contracts、source、assemble
│   ├── generative/                               # chat.py (非思考模板)、train.py (adapter_fingerprint)
│   ├── data_repair/                              # text_normalization.py (find_mentions / 字符规范化)
│   ├── train_sft.py                              # CausalCollator
│   ├── run_semantic_pipeline.py                  # 单文档两阶段推理 CLI
│   └── tests/                                    # 核心协议与 Stage 1.5 单元测试
├── experiments/                                  # 两阶段训练工程
│   ├── qwen38_27b_schema1115_two_stage/          # Qwen3.8-27B (4× 910B, v3.0, DeltaNet 补丁 + DeepSpeed/FSDP)
│   ├── qwen4_35b_schema1115_two_stage/           # Qwen4-35B-A3B (4×/8× 910B, v4.0, FSDP2 + PLE CPU 卸载 + grouped_mm)
│   └── robo_lakeside_schema1115_two_stage/       # 4090 GPU 参考实验（Qwen3-8B v2_fixed / Qwen3.5-9B）
├── benchmarks/                                   # KG-40 评测框架、多模型 NPU 推理与评测结果
│   ├── benchmark.py & framework/                 # L1 硬匹配 / L2 实体对齐 / L3 本体闭包评分引擎
│   ├── inference/                                # 统一多模型 NPU/CUDA 推理、单模型评测、跨模型对比与 HTML 病例页
│   ├── datasets/kg_40/                           # 40 篇三人工标注基准集（DHY / 尤雅 / 标注员）
│   ├── examples/                                 # 裁决金标 v3.1、Codex v3.1 银标与单元测试样例
│   ├── predictions/                              # 各模型 KG-40 预测结果（*_run/ 中间产物已忽略）
│   ├── result/                                   # rule_20261221/ 正式评测与 kg40_qwen38_qwen4_final_cases.html
│   └── tests/                                    # Benchmark 框架单元测试
├── docker/                                       # Ascend NPU 镜像构建定义（v3.0 / v4.0）与 npu_flash_attn.py
├── scripts/
│   ├── build_medicalner_qwen3_npu_image.sh       # 构建 :v3.0（Qwen3-8B v2 / Qwen3.5-9B / Qwen3.8-27B）
│   ├── build_medicalner_qwen4_npu_image.sh       # 构建 :v4.0（Qwen4-35B-A3B）
│   └── schema1115_gpt62/                         # 1,000 篇 GPT-6.2 标注挑选、编译与合并脚本
├── schemas/
│   ├── 1115/                                     # Schema 1115 源工作簿与编译后 ontology.json
│   ├── v3.1.0/schema1026.xlsx                    # KG-40 评测默认 v3.1.0 Schema
│   └── v3.2.0/schema1115.xlsx                    # v3.2.0 (=1115) 工作簿
├── data/
│   └── schema1115_two_stage/                     # 两阶段训练集（STAGE_RELEASE.json 已追踪，*.jsonl 本地/服务器未追踪）
├── docs/                                         # 运维文档（NPU 镜像防踩坑、服务器未追踪文件清单）与论文/进展材料
├── models/                                       # 本地/服务器未追踪模型权重（如 medicalner-lora/）
├── outputs/                                      # 未追踪训练产物与导入权重（qwen38_*/qwen4_*/imported_adapters/）
├── src/kg_lora/workbook_schema.py                # Excel Schema 编译辅助模块
└── tests/                                        # NPU 两阶段训练流水线测试（Qwen3.8-27B / Qwen4-35B）
```

## 快速开始

### 1. NPU 镜像构建（交大昇腾集群）

```bash
# v3.0 镜像：Qwen3.8-27B / Qwen3.5-9B / Qwen3-8B v2_fixed
bash scripts/build_medicalner_qwen3_npu_image.sh

# v4.0 镜像：Qwen4-35B-A3B
bash scripts/build_medicalner_qwen4_npu_image.sh
```

镜像标签缓存注意事项见 [docs/npu_image_tag_pitfall.md](docs/npu_image_tag_pitfall.md)。

### 2. NPU 两阶段训练

数据位于 `data/schema1115_two_stage/merged_with_gpt62_1000/`（实体 16,299 行 / 关系 15,328 行，详见 [data/schema1115_two_stage/README.md](data/schema1115_two_stage/README.md)）：

- **Qwen3.8-27B**：见 [experiments/qwen38_27b_schema1115_two_stage/README.md](experiments/qwen38_27b_schema1115_two_stage/README.md)
  ```bash
  bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --dry-run
  ```
- **Qwen4-35B-A3B**：见 [experiments/qwen4_35b_schema1115_two_stage/README.md](experiments/qwen4_35b_schema1115_two_stage/README.md)
  ```bash
  bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --dry-run
  ```

### 3. KG-40 多模型 NPU 推理与 Benchmark 评测

详见 [benchmarks/inference/README.md](benchmarks/inference/README.md)。支持以下 `--profile`：

| Profile | 底座模型 | 镜像 | 默认卡数 | 权重位置 |
| :--- | :--- | :---: | :---: | :--- |
| `qwen4-35b` | `Qwen4-35B-A3B` | `v4.0` | 2× 910B | `outputs/qwen4_35b_schema1115_two_stage/{entities,relations}` |
| `qwen38-27b` | `Qwen3.8-27B` | `v3.0` | 2× 910B | `outputs/qwen38_27b_schema1115_two_stage/{entities,relations}` |
| `qwen35-9b-ep1` / `qwen35-9b-ep2` | `Qwen3.5-9B` | `v3.0` | 1× 910B | `outputs/imported_adapters/qwen35_9b_schema1115_v2_ep{1,2}/{entities,relations}` |
| `qwen3-8b-v2-ep1` / `qwen3-8b-v2-ep2` | `Qwen3-8B` | `v3.0` | 1× 910B | `outputs/imported_adapters/qwen3_8b_schema1115_v2_fixed_ep{1,2}/{entities,relations}` |
| `qwen3-8b` | `Qwen3-8B` | `v2.0` | 1× 910B | `models/medicalner-lora/adapters/...` |

```bash
# dry-run 检查提交命令
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen35-9b-ep1 --dry-run
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen3-8b-v2-ep2 --dry-run

# 仅跑纯 CPU 评测与跨模型对比
python3 benchmarks/inference/compare_kg40_models.py
```

### 4. 本地无权重单元测试

```bash
pytest -q
python3 -m unittest discover -s benchmarks/tests -p 'test_*.py' -v
python3 -m unittest discover -s benchmarks/inference -p 'test_*.py' -v
```

## 服务器未追踪文件说明

NPU 服务器上约 8.8 GB 的未追踪/忽略文件（训练集 JSONL、模型权重、推理中间产物与日志）记录在 [docs/untracked_files.md](docs/untracked_files.md)。
