# Qwen4-35B-A3B (LoRA) KG40 推理与一致性评测报告

> 生成时间：2026-12-15 20:33:12  
> 预测文件：`/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json`  
> 底座模型：`/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B`  
> 推理模式：两阶段 LoRA（`entities`: `outputs/qwen4_35b_schema1115_two_stage/entities`，`relations`: `outputs/qwen4_35b_schema1115_two_stage/relations`）  
> 推理 Schema：`v3.1.0`（来源：`schemas/v3.1.0/schema1026.xlsx`，prompt_style=`schema1115`，切窗：`3200/600`）  
> 完成情况：40 / 40 篇 complete，失败 0 篇（实体完成 40 篇，关系状态 `{'complete': 40}`），共抽取 567 个实体、336 条关系。

## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）

| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 裁决金标 (v3.1.0, 40篇) | 40 | 0.5186 (49.2% / 54.8%) | **0.6604 (63.7% / 68.6%)** | 0.2144 (30.7% / 16.5%) | 0.3680 (53.7% / 28.0%) | **0.3708 (53.8% / 28.3%)** | `103 → 175 → 175` |
| DHY 人工试标 (v3.1.0, 40篇) | 40 | 0.5086 (46.9% / 55.5%) | **0.6018 (56.4% / 64.5%)** | 0.2100 (25.0% / 18.1%) | 0.2937 (35.6% / 25.0%) | **0.3102 (37.8% / 26.3%)** | `84 → 116 → 123` |
| 尤雅 人工试标 (v3.1.0, 40篇) | 40 | 0.4302 (34.2% / 57.9%) | **0.5345 (43.1% / 70.4%)** | 0.1291 (12.2% / 13.7%) | 0.2176 (20.9% / 22.7%) | **0.2628 (25.2% / 27.4%)** | `41 → 68 → 82` |
| 标注员 人工试标 (v3.1.0, 40篇) | 40 | 0.4076 (35.8% / 47.3%) | **0.5077 (45.3% / 57.8%)** | 0.1651 (21.4% / 13.4%) | 0.2251 (29.8% / 18.1%) | **0.2292 (30.2% / 18.5%)** | `72 → 97 → 98` |
| Codex/GPT 银标 (v3.1.0, 40篇) | 40 | 0.4571 (34.7% / 66.8%) | **0.5314 (40.9% / 75.9%)** | 0.2088 (17.0% / 27.1%) | 0.2836 (23.3% / 36.2%) | **0.2841 (23.4% / 36.2%)** | `57 → 76 → 76` |
| GPT-6.1-sol 银标 (v3.0.0, 前20篇) | 20 | 0.4949 (53.6% / 45.9%) | **0.5769 (64.5% / 52.2%)** | 0.0759 (10.8% / 5.9%) | 0.1222 (17.8% / 9.3%) | **0.1222 (17.8% / 9.3%)** | `17 → 27 → 27` |

## 2. 被过滤记录与格式清洗诊断

- 被丢弃的非法/超纲行总数：**0**（按阶段：`{}`）

## 3. 硬件与推理环境记录

- Device：`{'device': 'npu', 'torch_version': '2.10.0+cpu', 'torch_npu_version': '2.10.0.post4', 'device_count': 2, 'devices': [{'index': 0, 'free_memory_gb': 60.59, 'total_memory_gb': 60.96}, {'index': 1, 'free_memory_gb': 60.6, 'total_memory_gb': 60.96}], 'profile': 'qwen4-35b', 'model_type': 'qwen4_moe', 'base_model': '/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B', 'load_adapters': True, 'base_input_sha256_check': 'disabled', 'transformers_version': '5.27.0', 'trust_remote_code': True, 'ple_cpu_offload_requested': True, 'experts_implementation_requested': 'grouped_mm', 'decoding': {'do_sample': False, 'temperature': None, 'top_p': None, 'seed': None, 'use_model_defaults_supported': False}, 'attn_implementation': 'sdpa', 'prompt_encoding': {'mode': 'direct_chat_template', 'eos_token': '<|im_end|>', 'eos_token_id': 248046, 'pad_token': '<|endoftext|>', 'pad_token_id': 248044, 'ends_with_close_think': True, 'anti_injection_mismatches': 4}, 'ple_offload': {'offloaded': True, 'module_count': 1, 'offloaded_params': 20480458752, 'offloaded_gb': 38.15, 'sample_modules': ['model.layers.1.ple.ple_embedding.ngram_embedding']}, 'load_strategy': 'cpu_ple_offload_then_balanced_dispatch', 'dispatch_meta': {'backbone_param_gb': 65.26, 'no_split_module_classes': ['Qwen4MoeTextDecoderLayer'], 'balanced_max_memory': {'0': 37580963840, '1': 37580963840, 'cpu': 171798691840}}, 'device_map_summary': {'sharded': True, 'devices': {'0': 21, '1': 23}, 'offloaded_to_cpu': False}, 'input_device': 'npu:0'}`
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
