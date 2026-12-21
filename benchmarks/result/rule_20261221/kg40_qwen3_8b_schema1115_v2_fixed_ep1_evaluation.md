# Qwen3-8B (Two-Stage LoRA, Schema 1115 v2 ep1) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:36  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen3_8b_schema1115_v2_fixed_ep1.json`  
> 底座模型：`Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/robo_lakeside_schema1115_two_stage_v2_fixed/entities/checkpoint-1755`，`relations`: `outputs/robo_lakeside_schema1115_two_stage_v2_fixed/relations/checkpoint-1625`）  
> 推理 Schema：`schema1115`（来源：`agent/kg_agent/ontology.json`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇，共抽取 594 个实体、348 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.4950 (46.0% / 53.6%) | **0.6221 (59.0% / 65.8%)** | 0.1788 (25.0% / 13.9%) | 0.2947 (42.5% / 22.6%) | **0.3351 (47.4% / 25.9%)** | `87 → 141 → 156` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4772 (43.1% / 53.4%) | **0.5960 (54.9% / 65.1%)** | 0.1650 (19.3% / 14.4%) | 0.2889 (34.6% / 24.8%) | **0.3232 (39.0% / 27.6%)** | `67 → 115 → 128` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.4004 (31.3% / 55.5%) | **0.5537 (44.0% / 74.6%)** | 0.1360 (12.6% / 14.7%) | 0.2599 (24.7% / 27.4%) | **0.3052 (29.3% / 31.9%)** | `44 → 82 → 96` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3754 (32.3% / 44.8%) | **0.5095 (44.7% / 59.2%)** | 0.1154 (14.7% / 9.5%) | 0.2051 (26.8% / 16.6%) | **0.2536 (32.7% / 20.7%)** | `51 → 89 → 107` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4252 (31.8% / 64.1%) | **0.5145 (39.1% / 75.3%)** | 0.1541 (12.4% / 20.5%) | 0.2583 (21.1% / 33.3%) | **0.3140 (25.6% / 40.6%)** | `43 → 70 → 84` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.4748 (49.5% / 45.6%) | **0.5983 (64.7% / 55.6%)** | 0.0573 (7.9% / 4.5%) | 0.1219 (17.6% / 9.3%) | **0.1625 (23.5% / 12.4%)** | `13 → 27 → 36` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'cuda', 'device_count': 2, 'gpu': 'NVIDIA GeForce RTX 4090'}`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep1_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep1_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep1_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep1_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep1_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep1_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep1_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep1_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep1_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep1_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep1_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep1_vs_gpt61sol_20.json`
