# Qwen3-8B (Two-Stage LoRA, Schema 1115 v2 ep2) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:11:22  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen3_8b_schema1115_v2_fixed_ep2.json`  
> 底座模型：`Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/robo_lakeside_schema1115_two_stage_v2_fixed/entities`，`relations`: `outputs/robo_lakeside_schema1115_two_stage_v2_fixed/relations`）  
> 推理 Schema：`schema1115`（来源：`agent/kg_agent/ontology.json`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇，共抽取 547 个实体、301 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.5398 (52.1% / 56.0%) | **0.6378 (62.4% / 65.2%)** | 0.2203 (33.9% / 16.3%) | 0.3062 (47.6% / 22.6%) | **0.3082 (47.6% / 22.8%)** | `102 → 141 → 141` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4873 (45.7% / 52.2%) | **0.6034 (57.3% / 63.7%)** | 0.1935 (24.6% / 15.9%) | 0.2737 (35.1% / 22.4%) | **0.2853 (36.8% / 23.3%)** | `74 → 104 → 109` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.4172 (33.6% / 54.9%) | **0.5467 (44.5% / 70.7%)** | 0.1633 (16.3% / 16.4%) | 0.2353 (23.6% / 23.4%) | **0.2756 (27.7% / 27.4%)** | `49 → 70 → 82` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3709 (33.1% / 42.2%) | **0.4974 (44.9% / 55.7%)** | 0.1147 (15.9% / 9.0%) | 0.1827 (25.7% / 14.2%) | **0.1889 (26.4% / 14.7%)** | `48 → 76 → 78` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4774 (36.7% / 68.1%) | **0.5296 (41.2% / 74.2%)** | 0.2153 (18.3% / 26.2%) | 0.2609 (22.3% / 31.4%) | **0.2609 (22.3% / 31.4%)** | `55 → 66 → 66` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.5033 (53.9% / 47.2%) | **0.5966 (65.2% / 55.0%)** | 0.0920 (13.8% / 6.9%) | 0.1299 (19.9% / 9.7%) | **0.1299 (19.9% / 9.7%)** | `20 → 28 → 28` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'cuda', 'device_count': 2, 'gpu': 'NVIDIA GeForce RTX 4090'}`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep2_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep2_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep2_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep2_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep2_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep2_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep2_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep2_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep2_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep2_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen3_8b_schema1115_v2_fixed_ep2_eval/kg40_qwen3_8b_schema1115_v2_fixed_ep2_vs_gpt61sol_20.json`
