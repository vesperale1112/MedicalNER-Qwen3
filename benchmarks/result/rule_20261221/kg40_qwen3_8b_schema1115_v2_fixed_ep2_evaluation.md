# Qwen3-8B (Two-Stage LoRA, Schema 1115 v2 ep2) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:39  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen3_8b_schema1115_v2_fixed_ep2.json`  
> 底座模型：`Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/robo_lakeside_schema1115_two_stage_v2_fixed/entities`，`relations`: `outputs/robo_lakeside_schema1115_two_stage_v2_fixed/relations`）  
> 推理 Schema：`schema1115`（来源：`agent/kg_agent/ontology.json`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇，共抽取 547 个实体、301 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.5398 (52.1% / 56.0%) | **0.6429 (63.2% / 65.4%)** | 0.2203 (33.9% / 16.3%) | 0.3149 (49.0% / 23.2%) | **0.3515 (53.6% / 26.2%)** | `102 → 145 → 158` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4873 (45.7% / 52.2%) | **0.6243 (59.6% / 65.6%)** | 0.1935 (24.6% / 15.9%) | 0.3079 (39.5% / 25.2%) | **0.3448 (44.2% / 28.3%)** | `74 → 117 → 130` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.4172 (33.6% / 54.9%) | **0.5847 (47.8% / 75.2%)** | 0.1633 (16.3% / 16.4%) | 0.2723 (27.4% / 27.1%) | **0.3277 (33.0% / 32.6%)** | `49 → 81 → 97` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3709 (33.1% / 42.2%) | **0.5209 (47.2% / 58.0%)** | 0.1147 (15.9% / 9.0%) | 0.2187 (30.7% / 17.0%) | **0.2626 (36.1% / 20.6%)** | `48 → 91 → 107` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4774 (36.7% / 68.1%) | **0.5474 (42.7% / 76.3%)** | 0.2153 (18.3% / 26.2%) | 0.3043 (26.0% / 36.7%) | **0.3527 (30.1% / 42.5%)** | `55 → 77 → 88` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.5033 (53.9% / 47.2%) | **0.6325 (69.8% / 57.8%)** | 0.0920 (13.8% / 6.9%) | 0.1346 (20.6% / 10.0%) | **0.1717 (26.2% / 12.8%)** | `20 → 29 → 37` |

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
