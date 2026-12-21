# Qwen3.5-9B (Two-Stage LoRA, Schema 1115 v2 ep1) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:11:23  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen35_9b_schema1115_v2_ep1.json`  
> 底座模型：`Qwen3.5-9B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/robo_lakeside_schema1115_two_stage_v2_qwen35/entities/checkpoint-1755`，`relations`: `outputs/robo_lakeside_schema1115_two_stage_v2_qwen35/relations/checkpoint-1625`）  
> 推理 Schema：`schema1115`（来源：`agent/kg_agent/ontology.json`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：39 / 40 篇 complete，失败 1 篇，共抽取 598 个实体、364 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.4806 (44.5% / 52.3%) | **0.5945 (55.8% / 63.7%)** | 0.2002 (27.2% / 15.8%) | 0.3085 (42.7% / 24.2%) | **0.3128 (43.1% / 24.6%)** | `99 → 151 → 152` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4735 (42.6% / 53.2%) | **0.5547 (50.6% / 61.4%)** | 0.2029 (23.1% / 18.1%) | 0.2738 (31.6% / 24.1%) | **0.2875 (33.4% / 25.2%)** | `84 → 112 → 118` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.4073 (31.8% / 56.7%) | **0.5000 (39.4% / 68.4%)** | 0.1297 (11.8% / 14.4%) | 0.2113 (19.5% / 23.1%) | **0.2546 (23.5% / 27.8%)** | `43 → 69 → 83` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3759 (32.3% / 45.0%) | **0.4673 (40.6% / 55.0%)** | 0.1333 (16.5% / 11.2%) | 0.1865 (23.4% / 15.5%) | **0.1948 (24.4% / 16.2%)** | `60 → 83 → 86` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4300 (32.1% / 65.1%) | **0.4886 (36.8% / 72.5%)** | 0.1882 (14.8% / 25.7%) | 0.2447 (19.5% / 32.9%) | **0.2487 (19.8% / 33.3%)** | `54 → 69 → 70` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.5464 (58.1% / 51.6%) | **0.6138 (66.7% / 56.9%)** | 0.0766 (10.0% / 6.2%) | 0.1082 (14.5% / 8.6%) | **0.1085 (14.6% / 8.6%)** | `18 → 25 → 25` |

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
