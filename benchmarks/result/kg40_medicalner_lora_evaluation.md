# MedicalNER-Qwen3 LoRA KG40 推理与一致性评测报告

> 生成时间：2026-12-15 20:33:01  
> 预测文件：`/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_medicalner_lora.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2`，`relations`: `models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`legacy`，切窗：`2400`）  
> 完成情况：36 / 40 篇 complete，失败 4 篇，共抽取 294 个实体、294 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.3661 (50.0% / 28.9%) | **0.3975 (54.6% / 31.2%)** | 0.1219 (19.0% / 9.0%) | 0.1396 (21.9% / 10.2%) | **0.1460 (23.2% / 10.7%)** | `56 → 64 → 66` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.3208 (42.2% / 25.9%) | **0.4052 (53.6% / 32.6%)** | 0.1029 (13.3% / 8.4%) | 0.1587 (20.5% / 12.9%) | **0.1673 (22.1% / 13.5%)** | `39 → 60 → 63` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.2957 (31.6% / 27.8%) | **0.3994 (43.0% / 37.3%)** | 0.0573 (5.8% / 5.7%) | 0.1049 (10.6% / 10.4%) | **0.1336 (13.7% / 13.0%)** | `17 → 31 → 39` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.2960 (36.4% / 24.9%) | **0.3778 (46.7% / 31.7%)** | 0.0795 (11.2% / 6.2%) | 0.1087 (15.4% / 8.4%) | **0.1178 (16.8% / 9.1%)** | `33 → 45 → 48` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.3531 (35.4% / 35.3%) | **0.3754 (37.8% / 37.3%)** | 0.0754 (6.5% / 9.0%) | 0.0916 (7.9% / 11.0%) | **0.0929 (8.1% / 11.0%)** | `19 → 23 → 23` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.3221 (56.7% / 22.5%) | **0.3685 (65.6% / 25.6%)** | 0.0553 (10.2% / 3.8%) | 0.0859 (16.0% / 5.9%) | **0.0859 (16.0% / 5.9%)** | `11 → 17 → 17` |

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
