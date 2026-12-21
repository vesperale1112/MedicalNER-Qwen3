# Qwen3-8B (LoRA, Schema 1019) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:27  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen3_8b_schema1019.json`  
> 底座模型：`Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/medicalner-lora-20261019_unpacked/medicalner-lora-20261019/adapters/entity_short_complete_lr1e4_r16_e2`，`relations`: `outputs/medicalner-lora-20261019_unpacked/medicalner-lora-20261019/adapters/relation_short_canonical_complete_lr1e4_r16_e2`）  
> 推理 Schema：`schema1019`（来源：`schema1019`，prompt_style=`legacy`，切窗：`2400/400`）  
> 完成情况：22 / 40 篇 complete，失败 18 篇，共抽取 206 个实体、172 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.2462 (42.7% / 17.3%) | **0.2620 (46.3% / 18.3%)** | 0.0527 (12.2% / 3.4%) | 0.0578 (13.5% / 3.7%) | **0.0590 (13.7% / 3.8%)** | `21 → 23 → 23` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.1985 (33.0% / 14.2%) | **0.2735 (46.3% / 19.4%)** | 0.0377 (7.0% / 2.6%) | 0.0756 (14.0% / 5.2%) | **0.0754 (14.3% / 5.1%)** | `12 → 24 → 24` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.1294 (17.0% / 10.4%) | **0.2201 (29.4% / 17.6%)** | 0.0340 (4.7% / 2.7%) | 0.0596 (8.2% / 4.7%) | **0.0769 (10.7% / 6.0%)** | `8 → 14 → 18` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.1638 (25.2% / 12.1%) | **0.2413 (37.8% / 17.7%)** | 0.0452 (9.3% / 3.0%) | 0.0622 (12.9% / 4.1%) | **0.0636 (13.1% / 4.2%)** | `16 → 22 → 22` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.2715 (33.0% / 23.1%) | **0.2782 (34.3% / 23.4%)** | 0.0628 (7.0% / 5.7%) | 0.0630 (7.0% / 5.7%) | **0.0640 (7.1% / 5.8%)** | `12 → 12 → 12` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.2098 (47.8% / 13.4%) | **0.2667 (63.5% / 16.9%)** | 0.0280 (7.5% / 1.7%) | 0.0449 (12.1% / 2.8%) | **0.0452 (12.5% / 2.8%)** | `5 → 8 → 8` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'cuda', 'device_count': 2, 'gpu': 'NVIDIA GeForce RTX 4090'}`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1019_eval/kg40_qwen3_8b_schema1019_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1019_eval/kg40_qwen3_8b_schema1019_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1019_eval/kg40_qwen3_8b_schema1019_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1019_eval/kg40_qwen3_8b_schema1019_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen3_8b_schema1019_eval/kg40_qwen3_8b_schema1019_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen3_8b_schema1019_eval/kg40_qwen3_8b_schema1019_vs_gpt61sol_20.json`
