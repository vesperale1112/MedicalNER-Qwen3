# Qwen3.8-27B (Base) KG40 推理与一致性评测报告

> 生成时间：2026-12-15 20:33:04  
> 预测文件：`/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen38_27b_base.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B`  
> 推理模式：纯基模无 Adapter（`enable_thinking=False`，与 LoRA 逐字一致 Prompt）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇（实体完成 40 篇，关系状态 `{'complete': 39, 'partial': 1}`），共抽取 1134 个实体、508 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.2946 (21.3% / 47.5%) | **0.3988 (29.2% / 63.1%)** | 0.1165 (13.0% / 10.6%) | 0.1982 (22.2% / 17.9%) | **0.1995 (22.2% / 18.1%)** | `66 → 112 → 112` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.3224 (22.9% / 54.3%) | **0.3582 (25.7% / 59.1%)** | 0.1152 (11.0% / 12.1%) | 0.1507 (14.5% / 15.7%) | **0.1605 (15.5% / 16.7%)** | `56 → 73 → 78` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.2723 (17.6% / 59.7%) | **0.3078 (20.1% / 66.0%)** | 0.0719 (5.7% / 9.7%) | 0.0821 (6.5% / 11.0%) | **0.0996 (7.9% / 13.4%)** | `29 → 33 → 40` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.2713 (18.7% / 49.4%) | **0.3137 (21.8% / 55.9%)** | 0.1034 (10.6% / 10.1%) | 0.1287 (13.3% / 12.5%) | **0.1354 (13.9% / 13.2%)** | `54 → 67 → 70` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.2435 (15.3% / 59.0%) | **0.2908 (18.4% / 68.8%)** | 0.0780 (5.5% / 13.3%) | 0.1035 (7.3% / 17.6%) | **0.1036 (7.3% / 17.6%)** | `28 → 37 → 37` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.3749 (29.9% / 50.3%) | **0.4296 (34.7% / 56.2%)** | 0.0610 (6.0% / 6.2%) | 0.0681 (6.7% / 6.9%) | **0.0681 (6.7% / 6.9%)** | `18 → 20 → 20` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**352**（按阶段：`{'relations': 350, 'entities': 2}`）
- 按原因分布：`{'relations:invalid_record': 198, 'relations:unknown_entity_reference': 134, 'relations:unknown_or_wrong_source_relation': 18, 'entities:invalid_record': 2}`
- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{'Treatment::relieved_by': 13, 'Medication::relieved_by': 2, 'Disease::causes_side_effect': 1, 'Assessment Scale::assesses_for': 1, 'Examination::assesses_for': 1}`
- 纯基模输出格式清洗汇总：`{'windows_modified': 131}`
- 纯基模输出格式清洗（分阶段）：`{'entities': {'windows_modified': 66}, 'relations': {'windows_modified': 65}}`

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.6.0+cpu', 'torch_npu_version': '2.6.0', 'device_count': 2, 'devices': [{'index': 0, 'free_memory_gb': 60.59, 'total_memory_gb': 60.96}, {'index': 1, 'free_memory_gb': 60.6, 'total_memory_gb': 60.96}], 'profile': 'qwen38-27b', 'model_type': 'qwen3_5', 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B', 'load_adapters': True, 'base_input_sha256_check': 'disabled', 'transformers_version': '5.20.2', 'trust_remote_code': False, 'ple_cpu_offload_requested': False, 'experts_implementation_requested': 'auto', 'decoding': {'do_sample': False, 'temperature': None, 'top_p': None, 'seed': None, 'use_model_defaults_supported': False}, 'attn_implementation': 'sdpa', 'load_strategy': 'balanced_multi_device', 'max_memory': {'0': 53687091200, '1': 53687091200, 'cpu': 128849018880}, 'device_map_summary': {'sharded': True, 'devices': {'0': 33, '1': 35}, 'offloaded_to_cpu': False}, 'input_device': 'npu:0'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`
- NPU Gated DeltaNet 补丁：`patched=True`, `bound_layers=0`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen38_27b_base_eval/kg40_qwen38_27b_base_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_base_eval/kg40_qwen38_27b_base_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_base_eval/kg40_qwen38_27b_base_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_base_eval/kg40_qwen38_27b_base_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen38_27b_base_eval/kg40_qwen38_27b_base_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen38_27b_base_eval/kg40_qwen38_27b_base_vs_gpt61sol_20.json`
