# MedicalNER-Qwen3 LoRA KG40 推理与一致性评测报告

> 生成时间：2026-12-22 13:08:22  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_medicalner_lora.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2`，`relations`: `models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`legacy`，切窗：`2400`）  
> 完成情况：36 / 40 篇 complete，失败 4 篇，共抽取 294 个实体、294 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.3661 (50.0% / 28.9%) | **0.4035 (55.7% / 31.6%)** | 0.1219 (19.0% / 9.0%) | 0.1421 (22.4% / 10.4%) | **0.1491 (23.9% / 10.8%)** | `56 → 65 → 67` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.3208 (42.2% / 25.9%) | **0.4115 (54.7% / 33.0%)** | 0.1029 (13.3% / 8.4%) | 0.1618 (21.0% / 13.1%) | **0.1704 (22.6% / 13.7%)** | `39 → 61 → 64` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.2957 (31.6% / 27.8%) | **0.4038 (43.6% / 37.6%)** | 0.0573 (5.8% / 5.7%) | 0.1053 (10.7% / 10.4%) | **0.1451 (15.0% / 14.0%)** | `17 → 31 → 42` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.2960 (36.4% / 24.9%) | **0.3844 (47.8% / 32.2%)** | 0.0795 (11.2% / 6.2%) | 0.1138 (16.2% / 8.8%) | **0.1230 (17.7% / 9.4%)** | `33 → 47 → 50` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.3531 (35.4% / 35.3%) | **0.3801 (38.4% / 37.6%)** | 0.0754 (6.5% / 9.0%) | 0.0960 (8.3% / 11.4%) | **0.0974 (8.5% / 11.4%)** | `19 → 24 → 24` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.3221 (56.7% / 22.5%) | **0.3702 (66.7% / 25.6%)** | 0.0553 (10.2% / 3.8%) | 0.0863 (16.3% / 5.9%) | **0.0863 (16.3% / 5.9%)** | `11 → 17 → 17` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**35**（按阶段：`{'relations': 35}`）
- 按原因分布：`{'relations:unknown_or_wrong_source_relation': 11, 'relations:unknown_entity_reference': 24}`
- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{'Disease::therapeutically_indicated_for': 5, 'Treatment::differentiates_from': 2, 'Symptom::preceded_by': 2, 'Medication::combined_with': 1, 'Disease::is_symptom_of': 1}`

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.6.0+cpu', 'torch_npu_version': '2.6.0', 'device_count': 1, 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B', 'base_input_sha256_check': 'disabled', 'attn_implementation': 'sdpa'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_medicalner_lora_eval/kg40_medicalner_lora_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_eval/kg40_medicalner_lora_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_eval/kg40_medicalner_lora_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_eval/kg40_medicalner_lora_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_medicalner_lora_eval/kg40_medicalner_lora_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_medicalner_lora_eval/kg40_medicalner_lora_vs_gpt61sol_20.json`
