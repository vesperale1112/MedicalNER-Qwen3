# Qwen4-35B-A3B (LoRA) KG40 推理与一致性评测报告

> 生成时间：2026-12-12 22:30:50  
> 预测文件：`/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/qwen4_35b_schema1115_two_stage/entities`，`relations`: `outputs/qwen4_35b_schema1115_two_stage/relations`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：0 / 40 篇 complete，失败 40 篇（实体完成 0 篇，关系状态 `{'skipped_entity_failed': 40}`），共抽取 0 个实体、0 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | 0.0000 (0.0% / 0.0%) | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | `0 → 0 → 0` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | 0.0000 (0.0% / 0.0%) | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | `0 → 0 → 0` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | 0.0000 (0.0% / 0.0%) | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | `0 → 0 → 0` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | 0.0000 (0.0% / 0.0%) | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | `0 → 0 → 0` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | 0.0000 (0.0% / 0.0%) | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | `0 → 0 → 0` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | 0.0000 (0.0% / 0.0%) | 0.0000 (0.0% / 0.0%) | **0.0000 (0.0% / 0.0%)** | `0 → 0 → 0` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.10.0+cpu', 'torch_npu_version': '2.10.0.post4', 'device_count': 2, 'devices': [{'index': 0, 'free_memory_gb': 60.59, 'total_memory_gb': 60.96}, {'index': 1, 'free_memory_gb': 60.6, 'total_memory_gb': 60.96}], 'profile': 'qwen4-35b', 'model_type': 'qwen4_moe', 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B', 'load_adapters': True, 'base_input_sha256_check': 'disabled', 'transformers_version': '5.27.0', 'trust_remote_code': True, 'ple_cpu_offload_requested': True, 'experts_implementation_requested': 'grouped_mm', 'decoding': {'do_sample': False, 'temperature': None, 'top_p': None, 'seed': None}, 'attn_implementation': 'sdpa', 'prompt_encoding': {'mode': 'direct_chat_template', 'eos_token': '<|im_end|>', 'eos_token_id': 248046, 'pad_token': '<|endoftext|>', 'pad_token_id': 248044, 'ends_with_close_think': True, 'anti_injection_mismatches': 4}, 'ple_offload': {'offloaded': True, 'module_count': 1, 'offloaded_params': 20480458752, 'offloaded_gb': 38.15, 'sample_modules': ['model.layers.1.ple.ple_embedding.ngram_embedding']}, 'load_strategy': 'cpu_ple_offload_then_balanced_dispatch', 'dispatch_meta': {'backbone_param_gb': 65.26, 'no_split_module_classes': ['Qwen4MoeTextDecoderLayer'], 'balanced_max_memory': {'0': 37580963840, '1': 37580963840, 'cpu': 171798691840}}, 'device_map_summary': {'sharded': True, 'devices': {'0': 21, '1': 23}, 'offloaded_to_cpu': False}, 'input_device': 'npu:0'}`
- NPU SDPA 自检：`recommended=sdpa`, `patched=False`, `bool_mode=native`, `gqa_mode=native`
- Qwen4 PLE CPU 卸载：`offloaded=True`, `offloaded_gb=38.15`, `modules=['model.layers.1.ple.ple_embedding.ngram_embedding']`
- Qwen4 防注入编码：`{'mode': 'direct_chat_template', 'eos_token': '<|im_end|>', 'eos_token_id': 248046, 'pad_token': '<|endoftext|>', 'pad_token_id': 248044, 'ends_with_close_think': True, 'anti_injection_mismatches': 4}`

## 4. 详细评测 JSON 文件

- 裁决金标 (v3.1.0, 40篇)：`kg40_qwen4_35b_two_stage_lora_eval/kg40_qwen4_35b_two_stage_lora_vs_gold_v3.1.json`
- DHY 人工试标 (v3.1.0, 40篇)：`kg40_qwen4_35b_two_stage_lora_eval/kg40_qwen4_35b_two_stage_lora_vs_dhy.json`
- 尤雅 人工试标 (v3.1.0, 40篇)：`kg40_qwen4_35b_two_stage_lora_eval/kg40_qwen4_35b_two_stage_lora_vs_youya.json`
- 标注员 人工试标 (v3.1.0, 40篇)：`kg40_qwen4_35b_two_stage_lora_eval/kg40_qwen4_35b_two_stage_lora_vs_annotator.json`
- Codex/GPT 银标 (v3.1.0, 40篇)：`kg40_qwen4_35b_two_stage_lora_eval/kg40_qwen4_35b_two_stage_lora_vs_codex_v3.1.json`
- GPT-6.1-sol 银标 (v3.0.0, 前20篇)：`kg40_qwen4_35b_two_stage_lora_eval/kg40_qwen4_35b_two_stage_lora_vs_gpt61sol_20.json`
