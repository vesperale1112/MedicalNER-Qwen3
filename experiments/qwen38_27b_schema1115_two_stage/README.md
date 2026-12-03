# Qwen3.8-27B Schema 1115 两阶段 BF16 LoRA 分布式训练（4× Ascend 910B 64GB）

本目录是面向交大昇腾超算（`szaic-hpc-debug-0003` + `vc submit -p pdgpu-sjtu-ai`）的 **独立实验目录**，用于将最新合并的 Schema 1115 两阶段训练集（含 GPT-6.2 1,000 篇增补文献）迁移至 **`Qwen3.8-27B`**（`qwen3_5` 混合 Gated DeltaNet + Gated Attention 架构）在 **4× Ascend 910B (64 GB HBM)** 上进行分布式纯 BF16 LoRA 训练。

> [!NOTE]
> 本目录完全独立于 `experiments/robo_lakeside_schema1115_two_stage/`，未修改其中任何文件。

## 配置总览

| 维度 | 配置 |
| --- | --- |
| 底座模型 | `Qwen3.8-27B`（默认服务器路径 `/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B`，约 54–56 GB BF16，词表 ~248K） |
| 镜像版本 | `hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v3.0`（全新 tag，不复用 `v2.0`） |
| 硬件配比 | 严格遵循交大昇腾 `1:20:120` 比例：**`-g 4 -c 80 -m 480G`** |
| 分布式策略 | 默认 **DeepSpeed ZeRO-3 BF16**（`configs/ds_zero3_bf16.json`，权重分片后约 13.5 GB/NPU）；可选 `--ds-offload`（CPU optimizer offload）或 `--strategy fsdp`（PyTorch FSDP `FULL_SHARD`） |
| 数据集 | `data/schema1115_two_stage/merged_with_gpt62_1000/`（`entities`: 16,299 条，`relations`: 15,328 条，`cutoff_len`: 5,600，LF 规范化 `ontology_sha256`: `496a2208...`） |
| 两阶段超参 | 纯 BF16 LoRA（`quantization_bit=0`），`epochs=2`，`lr=5e-5`，`lora_rank=16`，`lora_alpha=32`，`dropout=0.05`，`warmup_ratio=0.05`，`weight_decay=0.01`，`cosine`，`max_length=5600`，`--no-group-by-length`，`seed=42`，`save_strategy=epoch`，gradient checkpointing (`use_reentrant=False`) |
| 全局有效 Batch | **`8`**（4 NPUs × `batch_size=1` × `gradient_accumulation=2`；若修改 `--npu-count` 会自动重算 `grad_accum`） |
| LoRA 动态模块发现 | 启动时扫描加载后模型的 `nn.Linear` 叶子名，自动匹配 `q/k/v/o_proj`、`in_proj_qkv/in_proj_z/in_proj_qkvz/in_proj_ba/out_proj`、`gate/up/down_proj`，100% 覆盖全注意力 + Gated DeltaNet + MLP，排除 `lm_head` / `visual.*` |

## 文件结构

```text
experiments/qwen38_27b_schema1115_two_stage/
├── configs/
│   ├── ds_zero3_bf16.json           # 默认：DeepSpeed ZeRO-3 纯 BF16
│   ├── ds_zero3_offload_bf16.json   # 兜底：ZeRO-3 + CPU 优化器卸载（禁用 CUDA C++ CPUAdam 强制要求）
│   └── fsdp_full_shard_bf16.json    # 可选：PyTorch FSDP FULL_SHARD（use_orig_params=true 适配 BF16 LoRA）
├── scripts/
│   ├── train_qwen38_npu.py          # 4× Ascend NPU / CUDA 分布式 BF16 LoRA 训练器
│   ├── preflight_qwen38_npu.py      # 快速预检（环境/NPU/模板/SHA256/全量 tokenizer 长度审计）
│   ├── run_qwen38_27b_npu.sh        # 容器内训练入口（torchrun + 缓存/HCCL 环境 + manifest 校验）
│   └── submit_qwen38_27b_npu.sh     # 一键 vc submit 提交脚本
└── README.md
```

---

## 服务器端部署与训练步骤

以下步骤在交大昇腾公共调试机 **`szaic-hpc-debug-0003`** 的仓库根目录（如 `/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3`）执行。

### 1. 构建并推送 `v3.0` 昇腾镜像

依据 [`docs/npu_image_tag_pitfall.md`](../../docs/npu_image_tag_pitfall.md)，**严禁覆盖旧 tag `v2.0`**，必须使用全新 tag `v3.0`：

```bash
IMAGE_TAG=v3.0 bash scripts/build_medicalner_qwen3_npu_image.sh --push
```

构建过程会自动：
- 锁定基础镜像自带的 `torch` / `torch_npu` / `apex` / `numpy` 版本；
- 以纯 Python/NPU 模式（`DS_BUILD_OPS=0`）安装 Python 3.10 兼容的 `transformers>=5.3.0,<6.0.0`（5.20.x）、`peft>=0.18.0,<0.22.0`（0.21.x）、`accelerate>=1.10.0,<1.16.0`（1.15.x）、`deepspeed>=0.16.0`；
- 在 `docker build` 阶段直接验证 `from transformers import AutoModelForCausalLM, Qwen3_5ForCausalLM` 与 `npu_flash_attn.py`。

### 2. 下载 `Qwen3.8-27B` 权重到共享存储

将完整模型权重下载至默认路径 `/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B`（若放其他路径，提交时传 `--base-model /your/path`）：

```bash
mkdir -p /aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B
# 示例（使用 hf-mirror 或 modelscope，按模型实际仓库 ID 替换）：
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3.8-27B \
    --local-dir /aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B
```

### 3. 同步合并后的 Schema 1115 数据集（`.jsonl` 被 `.gitignore` 忽略）

由于 `data/schema1115_two_stage/**/*.jsonl` 在 `.gitignore` 中，需手动同步 4 个 JSONL 文件及 `STAGE_RELEASE.json` 到服务器对应目录（约 519 MB）：

```bash
# 在本地机器执行（替换 <debug-host> 与远端项目目录）：
rsync -avP data/schema1115_two_stage/merged_with_gpt62_1000/ \
    <debug-host>:/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/data/schema1115_two_stage/merged_with_gpt62_1000/
```

### 4. 一键预检（强烈建议先跑）

不加载 54 GB 权重，几秒内验证 `v3.0` 镜像环境、4 张 910B NPU、Qwen3.8 非思考模板（`</think>`）、4 个 JSONL SHA256、以及全部 16,299 + 15,328 条样本在 Qwen3.8 tokenizer 下的精确 token 长度（`<= 5600`、`eos_in_completion == 0`）：

```bash
# 先 dry-run 确认资源与参数
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --preflight-only --dry-run

# 提交预检作业
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --preflight-only
```

预检报告输出到 `outputs/qwen38_27b_schema1115_two_stage/preflight_report.json`。

### 5. 4 卡冒烟测试（验证 ZeRO-3 切分、前反向与权重点对点落盘校验）

```bash
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --smoke-only
```

### 6. 启动正式训练

- **方式 A（单作业串行跑完两阶段）**：
  ```bash
  bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage both --skip-smoke
  ```
- **方式 B（推荐：两个 4 卡作业并行训练 `entities` 和 `relations`）**：
  ```bash
  bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage entities --skip-smoke
  bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage relations --skip-smoke
  ```
  > 两个阶段输出到互不干扰的子目录 `outputs/qwen38_27b_schema1115_two_stage/entities/` 与 `.../relations/`，可安全并行。

### 7. 中断断点续训

每个 epoch 结束会自动保存 `checkpoint-<step>/` 及完整校验的 `training_manifest.json`；如遇队列超时或中断，加 `--resume` 自动定位最新已验证 checkpoint 续训：

```bash
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage relations --resume
```

### 8. 显存兜底与可选策略

4× 64 GB 910B 上 ZeRO-3 纯 BF16（权重 13.5 GB/卡）理论峰值约 33–39 GB/卡，留有充足余量。若极端长序列（5,369 tokens + 248K 词表）触发 HBM 紧张，按优先级启用以下兜底参数：

```bash
# 兜底 1：开启纯 PyTorch 分块 LM-Head Cross-Entropy（将 FP32 CE 峰值从 ~11 GB 降至 ~0.5 GB，数学完全等价）
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh \
    --stage relations --skip-smoke --loss-chunk-size 512

# 兜底 2：同时开启 DeepSpeed ZeRO-3 CPU 优化器卸载（ds_zero3_offload_bf16.json）
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh \
    --stage relations --skip-smoke --ds-offload --loss-chunk-size 512

# 兜底 3：切换为 PyTorch 原生 FSDP FULL_SHARD（fsdp_full_shard_bf16.json，use_orig_params=true 适配 BF16 LoRA 混合 requires_grad）
bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh \
    --stage relations --skip-smoke --strategy fsdp --loss-chunk-size 512
```

### 9. 作业监控

```bash
vc list
tail -f logs/qwen38_27b_<stage>_<timestamp>.1.log
vc describe -j <JOBID>
```
