# Qwen3.5-9B (Two-Stage LoRA, Schema 1115 v2 ep1) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:41  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen35_9b_schema1115_v2_ep1.json`  
> 底座模型：`Qwen3.5-9B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/robo_lakeside_schema1115_two_stage_v2_qwen35/entities/checkpoint-1755`，`relations`: `outputs/robo_lakeside_schema1115_two_stage_v2_qwen35/relations/checkpoint-1625`）  
> 推理 Schema：`schema1115`（来源：`agent/kg_agent/ontology.json`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：39 / 40 篇 complete，失败 1 篇，共抽取 598 个实体、364 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.4806 (44.5% / 52.3%) | **0.6057 (57.1% / 64.4%)** | 0.2002 (27.2% / 15.8%) | 0.3155 (44.3% / 24.5%) | **0.3510 (48.5% / 27.5%)** | `99 → 153 → 166` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4735 (42.6% / 53.2%) | **0.5812 (53.3% / 63.9%)** | 0.2029 (23.1% / 18.1%) | 0.3115 (36.5% / 27.2%) | **0.3524 (41.4% / 30.7%)** | `84 → 126 → 142` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.4073 (31.8% / 56.7%) | **0.5369 (42.5% / 72.8%)** | 0.1297 (11.8% / 14.4%) | 0.2453 (22.9% / 26.4%) | **0.3219 (30.1% / 34.6%)** | `43 → 79 → 103` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3759 (32.3% / 45.0%) | **0.4925 (43.0% / 57.6%)** | 0.1333 (16.5% / 11.2%) | 0.2111 (27.0% / 17.4%) | **0.2503 (31.6% / 20.7%)** | `60 → 93 → 108` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4300 (32.1% / 65.1%) | **0.5109 (38.7% / 75.3%)** | 0.1882 (14.8% / 25.7%) | 0.2775 (22.3% / 36.7%) | **0.3218 (25.9% / 42.5%)** | `54 → 77 → 88` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.5464 (58.1% / 51.6%) | **0.6565 (72.0% / 60.3%)** | 0.0766 (10.0% / 6.2%) | 0.1316 (18.1% / 10.3%) | **0.1921 (26.2% / 15.2%)** | `18 → 30 → 44` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'cuda', 'device_count': 2, 'gpu': 'NVIDIA GeForce RTX 4090'}`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen35_9b_schema1115_v2_ep1_eval/kg40_qwen35_9b_schema1115_v2_ep1_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen35_9b_schema1115_v2_ep1_eval/kg40_qwen35_9b_schema1115_v2_ep1_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen35_9b_schema1115_v2_ep1_eval/kg40_qwen35_9b_schema1115_v2_ep1_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen35_9b_schema1115_v2_ep1_eval/kg40_qwen35_9b_schema1115_v2_ep1_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen35_9b_schema1115_v2_ep1_eval/kg40_qwen35_9b_schema1115_v2_ep1_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen35_9b_schema1115_v2_ep1_eval/kg40_qwen35_9b_schema1115_v2_ep1_vs_gpt61sol_20.json`
