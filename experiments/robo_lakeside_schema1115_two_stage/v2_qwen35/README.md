# Qwen3.5-9B 独立环境与 Schema 1115 `v2_qwen35` 代际对比准备

本目录用于在与 `Qwen3-8B (v2_fixed)` **完全相同的数据与评测口径**下进行纯代际模型对比，所有代码与虚拟环境均独立隔离，不改动原有 `.venv`、`Qwen3-8B` 及历史实验产物。

## 环境与底座

- 独立虚拟环境：`/home/lakeside/Documents/Qwen/.venv_qwen35`（激活脚本：`/home/lakeside/Documents/Qwen/activate_qwen35.sh`）
- 关键依赖（详见 `/home/lakeside/Documents/Qwen/requirements-qwen35-installed.txt`）：
  - `Python 3.11.18` / `PyTorch 2.9.1+cu128`
  - `transformers 5.24.1`（支持 `Qwen3_5ForCausalLM`，加载纯文本主干自动忽略视觉塔与 MTP，BF16 仅占 17.91 GB）
  - `peft 0.22.0` / `accelerate 1.16.0` / `bitsandbytes 0.50.2`
  - `flash-linear-attention 0.6.0`（CUDA Triton Gated DeltaNet 内核已验证通过）
  - `liger-kernel 0.8.5`（已接入 `apply_liger_kernel_to_qwen3_5`，融合线性交叉熵避免 248,320 词表显存爆炸）
- 本地权重：`/home/lakeside/Documents/Qwen/models/Qwen3.5-9B`（17 个文件、4 个 safetensors 分片、19.33 GB，加载校验 `missing_keys=0`）
- 复用数据：直接复用冻结的 `../v2_fixed/data/{train_entities,train_relations,smoke_entities,smoke_relations}.jsonl`（已用 Qwen3.5-9B tokenizer 全量核验：`entities` 最大 2,452 token、`relations` 最大 5,387 token，全部 `<= 5600` 无截断、`eos_in_tgt = 0`）

## 已完成的 Qwen3.5 代码适配

- `implementation/agent/semantic/train.py`：
  - 按 `model_type` 自动分发 `apply_liger_kernel_to_qwen3_5(fused_linear_cross_entropy=True, cross_entropy=False)`；
  - LoRA `target_modules` 完整覆盖全部 32 层（全注意力 `q/k/v/o_proj` + Gated DeltaNet 线性注意力 `in_proj_qkv/in_proj_z/out_proj` + MLP `gate/up/down_proj`，共 40.1M 可训练参数，占比 0.45%）；
  - 保留纯 BF16 LoRA、`--no-group-by-length` 及每个 epoch 的 checkpoint manifest 自动写入。
- `implementation/agent/semantic/runtime.py`：兼容 `Qwen3_5Config.text_config.max_position_embeddings`，保留单实体短路和 `3200/600` 窗口推理。

## 启动命令（当前尚未运行）

```bash
# 1. 仅冒烟验证（双卡 BF16，验证最长 5,387 token 与空关系样本显存）
/home/lakeside/Documents/Qwen/.venv_qwen35/bin/python \
  /home/lakeside/Documents/Qwen/MedicalNER-Qwen3/experiments/robo_lakeside_schema1115_two_stage/v2_qwen35/scripts/run_qwen35_training.py --smoke-only

# 2. 正式双卡训练（纯 BF16 LoRA，2 epochs，lr=1e-4，ga=8）
/home/lakeside/Documents/Qwen/.venv_qwen35/bin/python \
  /home/lakeside/Documents/Qwen/MedicalNER-Qwen3/experiments/robo_lakeside_schema1115_two_stage/v2_qwen35/scripts/run_qwen35_training.py \
  --quantization-bit 0 --epochs 2 --learning-rate 0.0001 --gradient-accumulation 8

# 3. 96 条冻结集双卡评测（自动与 Qwen3-8B v2_fixed 同表对比）
/home/lakeside/Documents/Qwen/.venv_qwen35/bin/python \
  /home/lakeside/Documents/Qwen/MedicalNER-Qwen3/experiments/robo_lakeside_schema1115_two_stage/v2_qwen35/scripts/eval_qwen35.py --tag final
```
