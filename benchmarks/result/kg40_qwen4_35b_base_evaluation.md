# Qwen4-35B-A3B (Base) KG40 推理与一致性评测报告

> 生成时间：2026-12-15 20:33:10  
> 预测文件：`/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen4_35b_base.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B`  
> 推理模式：纯基模无 Adapter（`enable_thinking=False`，与 LoRA 逐字一致 Prompt）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇（实体完成 40 篇，关系状态 `{'complete': 39, 'partial': 1}`），共抽取 917 个实体、237 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.3212 (25.0% / 45.0%) | **0.4661 (36.8% / 63.5%)** | 0.0418 (7.6% / 2.9%) | 0.1050 (19.4% / 7.2%) | **0.1058 (19.4% / 7.3%)** | `18 → 45 → 45` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.3811 (29.0% / 55.5%) | **0.4233 (32.7% / 59.9%)** | 0.0456 (6.8% / 3.4%) | 0.0603 (9.1% / 4.5%) | **0.0600 (9.1% / 4.5%)** | `16 → 21 → 21` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.3259 (22.2% / 60.9%) | **0.3696 (25.5% / 66.9%)** | 0.0187 (2.1% / 1.7%) | 0.0377 (4.3% / 3.3%) | **0.0377 (4.3% / 3.3%)** | `5 → 10 → 10` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.3224 (23.7% / 50.6%) | **0.3691 (27.5% / 56.2%)** | 0.0388 (6.3% / 2.8%) | 0.0521 (8.6% / 3.7%) | **0.0525 (8.6% / 3.8%)** | `15 → 20 → 20` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.2640 (17.4% / 54.2%) | **0.3464 (23.1% / 68.8%)** | 0.0224 (2.1% / 2.4%) | 0.0633 (6.0% / 6.7%) | **0.0633 (6.0% / 6.7%)** | `5 → 14 → 14` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.3520 (30.2% / 42.2%) | **0.4375 (38.7% / 50.3%)** | 0.0162 (3.7% / 1.0%) | 0.0327 (7.8% / 2.1%) | **0.0327 (7.8% / 2.1%)** | `3 → 6 → 6` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**490**（按阶段：`{'relations': 465, 'entities': 25}`）
- 按原因分布：`{'relations:unknown_entity_reference': 315, 'relations:invalid_record': 149, 'entities:invalid_record': 24, 'entities:unknown_entity_type': 1, 'relations:unknown_or_wrong_source_relation': 1}`
- 尝试输出的超纲实体类型：`{'Assessment Criterion': 1}`
- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{'Disease::associated_with': 1}`
- 纯基模输出格式清洗汇总：`{'windows_modified': 131, 'header_lines_removed': 29}`
- 纯基模输出格式清洗（分阶段）：`{'entities': {'windows_modified': 66}, 'relations': {'windows_modified': 65, 'header_lines_removed': 29}}`

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.10.0+cpu', 'torch_npu_version': '2.10.0.post4', 'device_count': 2, 'devices': [{'index': 0, 'free_memory_gb': 60.59, 'total_memory_gb': 60.96}, {'index': 1, 'free_memory_gb': 60.6, 'total_memory_gb': 60.96}], 'profile': 'qwen4-35b', 'model_type': 'qwen4_moe', 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B', 'load_adapters': True, 'base_input_sha256_check': 'disabled', 'transformers_version': '5.27.0', 'trust_remote_code': True, 'ple_cpu_offload_requested': True, 'experts_implementation_requested': 'grouped_mm', 'decoding': {'do_sample': False, 'temperature': None, 'top_p': None, 'seed': None, 'use_model_defaults_supported': False}, 'attn_implementation': 'sdpa', 'prompt_encoding': {'mode': 'direct_chat_template', 'eos_token': '<|im_end|>', 'eos_token_id': 248046, 'pad_token': '<|endoftext|>', 'pad_token_id': 248044, 'ends_with_close_think': True, 'anti_injection_mismatches': 4}, 'ple_offload': {'offloaded': True, 'module_count': 1, 'offloaded_params': 20480458752, 'offloaded_gb': 38.15, 'sample_modules': ['model.layers.1.ple.ple_embedding.ngram_embedding']}, 'load_strategy': 'cpu_ple_offload_then_balanced_dispatch', 'dispatch_meta': {'backbone_param_gb': 65.26, 'no_split_module_classes': ['Qwen4MoeTextDecoderLayer'], 'balanced_max_memory': {'0': 37580963840, '1': 37580963840, 'cpu': 171798691840}}, 'device_map_summary': {'sharded': True, 'devices': {'0': 21, '1': 23}, 'offloaded_to_cpu': False}, 'input_device': 'npu:0'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`
- Qwen4 PLE CPU 卸载：`offloaded=True`, `offloaded_gb=38.15`, `modules=['model.layers.1.ple.ple_embedding.ngram_embedding']`
- Qwen4 防注入编码：`{'mode': 'direct_chat_template', 'eos_token': '<|im_end|>', 'eos_token_id': 248046, 'pad_token': '<|endoftext|>', 'pad_token_id': 248044, 'ends_with_close_think': True, 'anti_injection_mismatches': 4}`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen4_35b_base_eval/kg40_qwen4_35b_base_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen4_35b_base_eval/kg40_qwen4_35b_base_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen4_35b_base_eval/kg40_qwen4_35b_base_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen4_35b_base_eval/kg40_qwen4_35b_base_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen4_35b_base_eval/kg40_qwen4_35b_base_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen4_35b_base_eval/kg40_qwen4_35b_base_vs_gpt61sol_20.json`
