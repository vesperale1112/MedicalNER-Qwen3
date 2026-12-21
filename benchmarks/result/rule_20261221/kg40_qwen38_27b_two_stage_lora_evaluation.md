# Qwen3.8-27B (LoRA) KG40 推理与一致性评测报告

> 生成时间：2026-12-21 20:29:51  
> 预测文件：`/mnt/g/Projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen38_27b_two_stage_lora.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/qwen38_27b_schema1115_two_stage/entities`，`relations`: `outputs/qwen38_27b_schema1115_two_stage/relations`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇（实体完成 40 篇，关系状态 `{'complete': 40}`），共抽取 590 个实体、328 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.5314 (49.5% / 57.4%) | **0.6518 (61.8% / 69.0%)** | 0.2162 (31.4% / 16.5%) | 0.3507 (52.2% / 26.4%) | **0.3934 (57.2% / 30.0%)** | `103 → 165 → 179` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.4715 (42.7% / 52.6%) | **0.6132 (56.5% / 67.0%)** | 0.1490 (18.0% / 12.7%) | 0.3179 (39.2% / 26.7%) | **0.3613 (44.7% / 30.3%)** | `59 → 124 → 140` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.3914 (30.7% / 54.0%) | **0.5537 (44.0% / 74.6%)** | 0.1212 (11.6% / 12.7%) | 0.2894 (28.2% / 29.8%) | **0.3284 (32.2% / 33.6%)** | `38 → 89 → 100` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3729 (32.2% / 44.3%) | **0.5135 (45.1% / 59.7%)** | 0.1157 (15.2% / 9.3%) | 0.2582 (34.8% / 20.5%) | **0.2947 (38.9% / 23.7%)** | `50 → 110 → 122` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4655 (34.9% / 69.8%) | **0.5353 (40.7% / 78.3%)** | 0.2416 (19.8% / 31.0%) | 0.3574 (29.7% / 44.8%) | **0.4008 (33.3% / 50.2%)** | `65 → 94 → 104` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.5140 (54.4% / 48.8%) | **0.6374 (69.2% / 59.1%)** | 0.0871 (11.8% / 6.9%) | 0.1381 (19.5% / 10.7%) | **0.1741 (24.7% / 13.4%)** | `20 → 31 → 39` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.6.0+cpu', 'torch_npu_version': '2.6.0', 'device_count': 2, 'devices': [{'index': 0, 'free_memory_gb': 60.59, 'total_memory_gb': 60.96}, {'index': 1, 'free_memory_gb': 60.6, 'total_memory_gb': 60.96}], 'profile': 'qwen38-27b', 'model_type': 'qwen3_5', 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B', 'load_adapters': True, 'base_input_sha256_check': 'disabled', 'transformers_version': '5.20.2', 'trust_remote_code': False, 'ple_cpu_offload_requested': False, 'experts_implementation_requested': 'auto', 'decoding': {'do_sample': False, 'temperature': None, 'top_p': None, 'seed': None, 'use_model_defaults_supported': False}, 'attn_implementation': 'sdpa', 'load_strategy': 'balanced_multi_device', 'max_memory': {'0': 53687091200, '1': 53687091200, 'cpu': 128849018880}, 'device_map_summary': {'sharded': True, 'devices': {'0': 33, '1': 35}, 'offloaded_to_cpu': False}, 'input_device': 'npu:0'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`
- NPU Gated DeltaNet 补丁：`patched=True`, `bound_layers=0`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen38_27b_two_stage_lora_eval/kg40_qwen38_27b_two_stage_lora_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_two_stage_lora_eval/kg40_qwen38_27b_two_stage_lora_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_two_stage_lora_eval/kg40_qwen38_27b_two_stage_lora_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen38_27b_two_stage_lora_eval/kg40_qwen38_27b_two_stage_lora_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen38_27b_two_stage_lora_eval/kg40_qwen38_27b_two_stage_lora_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen38_27b_two_stage_lora_eval/kg40_qwen38_27b_two_stage_lora_vs_gpt61sol_20.json`
