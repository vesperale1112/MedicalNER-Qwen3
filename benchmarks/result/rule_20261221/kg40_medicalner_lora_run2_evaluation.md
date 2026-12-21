# MedicalNER-Qwen3 LoRA KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:24  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_medicalner_lora_run2.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2`，`relations`: `models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`legacy`，切窗：`2400`）  
> 完成情况：38 / 40 篇 complete，失败 2 篇，共抽取 297 个实体、337 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.3275 (44.4% / 25.9%) | **0.3537 (48.3% / 27.9%)** | 0.0873 (12.5% / 6.7%) | 0.0916 (13.1% / 7.0%) | **0.1081 (15.2% / 8.4%)** | `42 → 44 → 51` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.2912 (38.0% / 23.6%) | **0.3571 (46.9% / 28.8%)** | 0.0849 (10.1% / 7.3%) | 0.1000 (11.9% / 8.6%) | **0.1169 (14.0% / 10.0%)** | `34 → 40 → 47` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.2690 (28.6% / 25.4%) | **0.3529 (37.8% / 33.1%)** | 0.0535 (5.0% / 5.7%) | 0.0724 (6.8% / 7.7%) | **0.1165 (11.0% / 12.3%)** | `17 → 23 → 37` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.2700 (33.0% / 22.8%) | **0.3430 (42.2% / 28.9%)** | 0.0687 (8.9% / 5.6%) | 0.0757 (9.8% / 6.2%) | **0.0914 (11.7% / 7.5%)** | `30 → 33 → 39` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.3412 (34.0% / 34.2%) | **0.3565 (35.7% / 35.6%)** | 0.0622 (5.0% / 8.1%) | 0.0623 (5.1% / 8.1%) | **0.0705 (5.7% / 9.2%)** | `17 → 17 → 19` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.3107 (51.8% / 22.2%) | **0.3568 (60.4% / 25.3%)** | 0.0496 (8.8% / 3.4%) | 0.0647 (11.6% / 4.5%) | **0.0647 (11.6% / 4.5%)** | `10 → 13 → 13` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**67**（按阶段：`{'relations': 67}`）
- 按原因分布：`{'relations:unknown_entity_reference': 57, 'relations:unknown_or_wrong_source_relation': 10}`
- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{'Disease::therapeutically_indicated_for': 7, 'Disease::is_symptom_of': 2, 'Medication::combined_with': 1}`

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.6.0+cpu', 'torch_npu_version': '2.6.0', 'device_count': 1, 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B', 'base_input_sha256_check': 'disabled', 'decoding': {'do_sample': True, 'temperature': 0.6, 'top_p': 0.9, 'seed': 102}, 'attn_implementation': 'sdpa'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run2_eval/kg40_medicalner_lora_run2_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run2_eval/kg40_medicalner_lora_run2_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run2_eval/kg40_medicalner_lora_run2_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run2_eval/kg40_medicalner_lora_run2_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run2_eval/kg40_medicalner_lora_run2_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_medicalner_lora_run2_eval/kg40_medicalner_lora_run2_vs_gpt61sol_20.json`
