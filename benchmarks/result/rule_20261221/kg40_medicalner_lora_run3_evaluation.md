# MedicalNER-Qwen3 LoRA KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:25  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_medicalner_lora_run3.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B`  
> 推理模式：两阶段 LoRA（`entities`: `models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2`，`relations`: `models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`legacy`，切窗：`2400`）  
> 完成情况：38 / 40 篇 complete，失败 2 篇，共抽取 313 个实体、231 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.3139 (41.2% / 25.3%) | **0.3512 (46.3% / 28.3%)** | 0.0818 (15.2% / 5.6%) | 0.0937 (17.5% / 6.4%) | **0.1078 (20.2% / 7.4%)** | `35 → 40 → 45` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.2601 (32.9% / 21.5%) | **0.3519 (44.7% / 29.0%)** | 0.0777 (11.7% / 5.8%) | 0.1068 (16.2% / 8.0%) | **0.1248 (19.3% / 9.2%)** | `27 → 37 → 43` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.2716 (28.1% / 26.3%) | **0.3808 (39.5% / 36.7%)** | 0.0491 (5.6% / 4.3%) | 0.0682 (7.9% / 6.0%) | **0.1377 (16.1% / 12.0%)** | `13 → 18 → 36` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.2534 (30.0% / 21.9%) | **0.3459 (41.2% / 29.8%)** | 0.0626 (10.4% / 4.5%) | 0.0810 (13.5% / 5.8%) | **0.0910 (15.2% / 6.5%)** | `24 → 31 → 34` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.3487 (33.9% / 35.9%) | **0.3729 (36.3% / 38.3%)** | 0.0726 (6.9% / 7.6%) | 0.0820 (7.9% / 8.6%) | **0.0930 (9.0% / 9.7%)** | `16 → 18 → 20` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.2696 (44.3% / 19.4%) | **0.3275 (54.3% / 23.4%)** | 0.0515 (10.2% / 3.4%) | 0.0570 (11.5% / 3.8%) | **0.0574 (11.8% / 3.8%)** | `10 → 11 → 11` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**79**（按阶段：`{'relations': 79}`）
- 按原因分布：`{'relations:unknown_or_wrong_source_relation': 36, 'relations:unknown_entity_reference': 43}`
- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{'Disease::therapeutically_indicated_for': 16, 'Disease::is_symptom_of': 8, 'Medication::relates_to': 4, 'Assessment Scale::used_in': 4, 'Medication::used_in': 2, 'Disease::relates_to': 1, 'Disease::causes_side_effect': 1}`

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
