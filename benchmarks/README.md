# KG-40 Benchmark

本目录集中维护精神疾病知识图谱抽取的 **KG-40 Benchmark** 评测框架、多模型 NPU/CUDA 推理流水线、三人工试标与裁决金标、模型预测以及正式对比结果。

## 核心入口

- [多模型 NPU 推理与评测说明](inference/README.md)：统一支持 `qwen4-35b`、`qwen38-27b`、`qwen35-9b-ep1/ep2`、`qwen3-8b-v2-ep1/ep2`、`qwen3-8b`，含 Stage 1.5 实体对齐与 LoRA/Base 串跑。
- [Benchmark 评分框架说明](framework/README.md)：L1 硬匹配、L2 实体对齐、L3 本体闭包指标及人工复核格式。
- [KG-40 数据集说明](datasets/kg_40/README.md) 与 [标准样例/金标索引](examples/README.md)。
- [设计文档](docs/benchmark_review.md)、[对齐调研](docs/entity_relation_alignment_survey.md)、[历史训练路线梳理](docs/repo_training_review.md)。

## 目录结构

| 目录 / 文件 | 说明 |
| :--- | :--- |
| `benchmark.py` | 评分框架 CLI 入口 |
| `framework/` | L1 / L2 / L3 对齐与 Micro F1 评分核心引擎 |
| `inference/` | 多模型 NPU/CUDA 推理（`run_semantic.py`、`model_profiles.py`、`npu_generator.py`）、单模型评测（`evaluate_kg40.py`）、横向对比（`compare_kg40_models.py`）与交互式病例 HTML 生成（`build_kg40_final_cases_html.py`） |
| `datasets/kg_40/` | 40 篇三人工标注（DHY / 尤雅 / 标注员）及原始导出 |
| `examples/` | 裁决金标 `kg40_adjudicated_gold_v3.1.json`、Codex 银标 `kg40_codex_v3.1.json` 与单元测试样例 |
| `predictions/` | 各模型 KG-40 合并预测 JSON（`*_run/` 中间产物已 `.gitignore`） |
| `result/` | 现行规则 `rule_20261221/` 正式评分结果与交互式病例对比页 `kg40_qwen38_qwen4_final_cases.html` |
| `tests/` | Benchmark 框架单元测试 |

## 常用命令

```bash
# 重新生成多模型横向对比总表（纯 CPU）
python3 benchmarks/inference/compare_kg40_models.py

# 重新生成交互式病例 HTML 页面（纯 CPU）
python3 benchmarks/inference/build_kg40_final_cases_html.py

# 运行 Benchmark 与推理单元测试
python3 -m unittest discover -s benchmarks/tests -p 'test_*.py' -v
python3 -m unittest discover -s benchmarks/inference -p 'test_*.py' -v
```
