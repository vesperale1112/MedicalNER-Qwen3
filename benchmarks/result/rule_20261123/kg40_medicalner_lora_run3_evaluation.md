# MedicalNER-Qwen3 LoRA 40 篇推理与一致性评测报告

> 生成时间：2026-11-30 01:44:26  
> 预测文件：`benchmarks/predictions/kg40_medicalner_lora_run3.json`  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`）  
> 完成情况：38 / 40 篇 complete，失败 2 篇，共抽取 313 个实体、231 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.3139 (41.2% / 25.3%) | **0.3488 (46.0% / 28.1%)** | 0.0818 (15.2% / 5.6%) | 0.0937 (17.5% / 6.4%) | **0.0974 (18.4% / 6.6%)** | `35 → 40 → 41` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.2601 (32.9% / 21.5%) | **0.3443 (43.7% / 28.4%)** | 0.0777 (11.7% / 5.8%) | 0.1039 (15.7% / 7.8%) | **0.1187 (18.4% / 8.8%)** | `27 → 36 → 41` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.2716 (28.1% / 26.3%) | **0.3622 (37.6% / 34.9%)** | 0.0491 (5.6% / 4.3%) | 0.0682 (7.9% / 6.0%) | **0.1149 (13.5% / 10.0%)** | `13 → 18 → 30` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.2534 (30.0% / 21.9%) | **0.3351 (39.9% / 28.9%)** | 0.0626 (10.4% / 4.5%) | 0.0758 (12.7% / 5.4%) | **0.0823 (13.9% / 5.8%)** | `24 → 29 → 31` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.3487 (33.9% / 35.9%) | **0.3663 (35.7% / 37.6%)** | 0.0726 (6.9% / 7.6%) | 0.0820 (7.9% / 8.6%) | **0.0878 (8.5% / 9.0%)** | `16 → 18 → 19` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.2696 (44.3% / 19.4%) | **0.3100 (51.4% / 22.2%)** | 0.0515 (10.2% / 3.4%) | 0.0570 (11.5% / 3.8%) | **0.0574 (11.8% / 3.8%)** | `10 → 11 → 11` |

## 2. 跨 Schema（v3.0 训练 LoRA → v3.1.0 推理 Prompt）被过滤记录诊断

- 被丢弃的非法/超纲行总数：**79**（按阶段：`{'relations': 79}`）
- 按原因分布：`{'relations:unknown_or_wrong_source_relation': 36, 'relations:unknown_entity_reference': 43}`
- 尝试输出的超纲/旧版关系标签（Top 20）：`{'Disease::therapeutically_indicated_for': 16, 'Disease::is_symptom_of': 8, 'Medication::relates_to': 4, 'Assessment Scale::used_in': 4, 'Medication::used_in': 2, 'Disease::relates_to': 1, 'Disease::causes_side_effect': 1}`

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.6.0+cpu', 'torch_npu_version': '2.6.0', 'device_count': 1, 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B', 'base_input_sha256_check': 'disabled', 'decoding': {'do_sample': True, 'temperature': 0.6, 'top_p': 0.9, 'seed': 203}, 'attn_implementation': 'sdpa'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run3_eval/kg40_medicalner_lora_run3_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run3_eval/kg40_medicalner_lora_run3_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run3_eval/kg40_medicalner_lora_run3_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run3_eval/kg40_medicalner_lora_run3_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_medicalner_lora_run3_eval/kg40_medicalner_lora_run3_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_medicalner_lora_run3_eval/kg40_medicalner_lora_run3_vs_gpt61sol_20.json`
