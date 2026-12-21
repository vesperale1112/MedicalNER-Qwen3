# Qwen3.8-27B (Base) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:49  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/kg40_qwen38_27b_pilot/predictions/kg40_qwen38_27b_ent_lora_rel_base.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/qwen38_27b_schema1115_two_stage/entities`，`relations`: `None`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`legacy`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇（实体完成 40 篇，关系状态 `{'complete': 40}`），共抽取 590 个实体、324 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.5314 (49.5% / 57.4%) | **0.6518 (61.8% / 69.0%)** | 0.1939 (28.4% / 14.7%) | 0.2848 (43.7% / 21.1%) | **0.3282 (49.5% / 24.5%)** | `92 → 132 → 148` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4715 (42.7% / 52.6%) | **0.6132 (56.5% / 67.0%)** | 0.1218 (14.8% / 10.3%) | 0.2585 (32.8% / 21.3%) | **0.3101 (39.5% / 25.5%)** | `48 → 99 → 118` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.3914 (30.7% / 54.0%) | **0.5537 (44.0% / 74.6%)** | 0.0931 (9.0% / 9.7%) | 0.1631 (16.2% / 16.4%) | **0.2308 (23.0% / 23.2%)** | `29 → 49 → 69` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3729 (32.2% / 44.3%) | **0.5135 (45.1% / 59.7%)** | 0.1093 (14.5% / 8.8%) | 0.1981 (27.5% / 15.5%) | **0.2326 (31.7% / 18.4%)** | `47 → 83 → 95` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4655 (34.9% / 69.8%) | **0.5353 (40.7% / 78.3%)** | 0.1835 (15.1% / 23.3%) | 0.2578 (21.9% / 31.4%) | **0.2880 (24.4% / 35.1%)** | `49 → 66 → 73` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.5140 (54.4% / 48.8%) | **0.6374 (69.2% / 59.1%)** | 0.0473 (7.5% / 3.4%) | 0.0574 (9.4% / 4.1%) | **0.0861 (14.1% / 6.2%)** | `10 → 12 → 18` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**201**（按阶段：`{'relations': 201}`）
- 按原因分布：`{'relations:invalid_record': 65, 'relations:unknown_or_wrong_source_relation': 25, 'relations:unknown_entity_reference': 111}`
- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{'Risk::associated_with_risk': 6, 'Medication::relieved_by': 4, 'Treatment Plan::relieved_by': 4, 'Disease::associated_with': 2, 'Medication::exacerbates': 2, 'Assessment::measures': 2, 'Disease::Disease: progresses_to': 2, 'Treatment::Treatment: therapeutically_indicated_for': 2, 'Disease::Disease: associated_with_risk': 1}`
- 纯基模输出格式清洗汇总：`{'windows_modified': 66, 'prefix_lines_removed': 1}`

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.6.0+cpu', 'torch_npu_version': '2.6.0', 'device_count': 2, 'devices': [{'index': 0, 'free_memory_gb': 60.61, 'total_memory_gb': 60.96}, {'index': 1, 'free_memory_gb': 60.61, 'total_memory_gb': 60.96}], 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B', 'stage2_mode': 'base', 'base_input_sha256_check': 'disabled', 'transformers_version': '5.20.2', 'decoding': {'do_sample': False, 'temperature': None, 'top_p': None, 'seed': None}, 'attn_implementation': 'sdpa', 'load_strategy': 'balanced_multi_device', 'max_memory': {'0': 53687091200, '1': 53687091200, 'cpu': 128849018880}, 'device_map_summary': {'sharded': True, 'devices': {'0': 33, '1': 35}, 'offloaded_to_cpu': False}, 'input_device': 'npu:0'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`
- NPU Gated DeltaNet 补丁：`patched=True`, `bound_layers=0`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen38_27b_ent_lora_rel_base_eval/kg40_qwen38_27b_ent_lora_rel_base_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_ent_lora_rel_base_eval/kg40_qwen38_27b_ent_lora_rel_base_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_ent_lora_rel_base_eval/kg40_qwen38_27b_ent_lora_rel_base_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_ent_lora_rel_base_eval/kg40_qwen38_27b_ent_lora_rel_base_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen38_27b_ent_lora_rel_base_eval/kg40_qwen38_27b_ent_lora_rel_base_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen38_27b_ent_lora_rel_base_eval/kg40_qwen38_27b_ent_lora_rel_base_vs_gpt61sol_20.json`
