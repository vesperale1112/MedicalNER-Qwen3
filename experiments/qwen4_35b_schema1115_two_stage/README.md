# Qwen4-35B-A3B Schema 1115 两阶段 BF16 LoRA 分布式训练（Ascend 910B 64GB）

本目录是面向交大昇腾超算（`szaic-hpc-debug-0003` + `vc submit -p pdgpu-sjtu-ai`）的 **独立实验目录**，用于基于最新发布的 **`Qwen/Qwen4-35B-A3B`**（`qwen4_moe` 混合 Gated DeltaNet + Qwen Sparse Attention + 256-expert MoE + Layer-2 PLE N-gram + 4-stream Hyper-Connection 架构）进行 Schema 1115 两阶段分布式纯 BF16 LoRA 训练。

> [!NOTE]
> 本目录及 `v4.0` 镜像与现有 `experiments/qwen38_27b_schema1115_two_stage/`、`docker/Dockerfile`（`v3.0`）完全隔离，不影响正在运行的 Qwen3.8-27B `relations` 训练任务。

---

## 配置总览

| 维度 | 配置 |
| --- | --- |
| 底座模型 | `/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B`（33 shards，105.84 GB 总权重；直接通过 `AutoModelForCausalLM` 加载纯文本 `Qwen4MoeForCausalLM`，自动跳过 333 个 `visual.*` 与 31 个 `mtp.*` 张量） |
| 镜像版本 | `hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v4.0`（基于 `quay.io/ascend/verl:latest-vllm-910b-ubuntu`，Python 3.12.13 / CANN 9.1.0 / `torch 2.10.0` / `torch_npu 2.10.0.post4` / `transformers 5.27.0` / `peft 0.22.0` / `accelerate 1.16.0` / `tiktoken`） |
| 硬件配比 | 严格遵循交大昇腾 `1:20:120` 比例：默认 4 卡 **`-g 4 -c 80 -m 480G`**（可选 `--npu-count 8` 扩容至 `-g 8 -c 160 -m 960G`） |
| 分布式策略 | 默认 **PyTorch FSDP2 `FULL_SHARD` BF16 + PLE CPU 卸载**（`configs/fsdp_full_shard_bf16.json`，自动校验/wrap `Qwen4MoeTextDecoderLayer`，默认将 Layer-2 38.15 GiB 冻结 PLE 查表通过 `_CpuOffloadedEmbedding` 常驻 480 GB 主机内存，NPU 仅分片 65.3 GiB MoE ≈ 16.3 GiB/卡）；8 卡可加 `--no-ple-cpu-offload`，另保留 `--fsdp-offload` 或 `--strategy deepspeed` 兜底 |
| 显存与缓存优化 | 默认启用 `--loss-chunk-size 512` 纯 PyTorch 分块移位交叉熵（通过原生 `compute_loss_func` 将 248,320 词表 FP32 CE 峰值从 ~10.6 GB 压到 ~0.5 GB）；每个 rank 独立将 `TRITON_HOME`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` 隔离在容器本地 `/tmp`，避免 `fla` Triton-Ascend 反向编译在共享存储 `/aistor` 上产生 `.npubin` 竞态 |
| Tokenizer 与防注入编码 | `trust_remote_code=True` 加载自定义 `Qwen4Tokenizer`；保留 `eos_token="<\|im_end\|>"` (`248046`) 监督并与 `pad_token="<\|endoftext\|>"` (`248044`) 区分；训练固定采用防注入原生 `apply_chat_template(..., tokenize=True, enable_thinking=False)`，并在 preflight 中全量校验其与 `tokenize=False -> encode()` 的差异 |
| LoRA 目标与排除 | 覆盖 **30 层 GDN**（`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`）+ **10 层 QSA**（`q/k/v/o_proj`）+ **40 层 Shared Expert**（`gate/up/down_proj`）；通过 PEFT `exclude_modules` 正则 + 包装后参数断言严格排除 `visual.*`, `mtp.*`, `*_hyper_connection.*`, PLE/N-gram, `mlp.experts.*`, `mlp.gate`, `mlp.shared_expert_gate`, `self_attn.indexer.*`, `lm_head`, `embed_tokens` |
| 两阶段超参 | 纯 BF16 LoRA，`epochs=2`，`lr=5e-5`，`lora_rank=16`，`lora_alpha=32`（支持 `--lora-rank 32 --lora-alpha 64` 覆盖），`dropout=0.05`，`warmup_ratio=0.05`，`weight_decay=0.01`，`cosine`，`max_length=5600`，`--no-group-by-length`，`seed=42`，有效全局 Batch = **`8`** |

---

## 目录结构

```text
experiments/qwen4_35b_schema1115_two_stage/
├── configs/
│   ├── fsdp_full_shard_bf16.json        # 默认：FSDP2 FULL_SHARD（wrap Qwen4MoeTextDecoderLayer）
│   ├── ds_zero3_bf16.json               # 备选：DeepSpeed ZeRO-3 纯 BF16
│   ├── ds_zero3_offload_bf16.json       # 备选：ZeRO-3 + CPU 优化器卸载
│   └── ds_zero3_param_offload_bf16.json # 备选：ZeRO-3 + CPU 参数/优化器双卸载
├── scripts/
│   ├── qwen4_encoding.py                # 防注入编码器 & tokenize=True vs roundtrip 一致性检查
│   ├── preflight_qwen4_npu.py           # 零权重加载全量预检（环境/算子/权重分布/防注入/长度）
│   ├── train_qwen4_npu.py               # 4×/8× Ascend NPU BF16 LoRA 分布式训练器
│   ├── run_qwen4_35b_npu.sh             # 容器内执行入口
│   └── submit_qwen4_35b_npu.sh          # 一键 vc submit 提交脚本
└── README.md
```

---

## 服务器端部署与训练步骤

以下步骤均在交大昇腾公共调试机 **`szaic-hpc-debug-0003`** 的仓库根目录执行。

### 1. 构建并推送 `v4.0` 镜像（绝不覆盖 `v3.0`）

```bash
IMAGE_TAG=v4.0 bash scripts/build_medicalner_qwen4_npu_image.sh --push
```

> 若首选基础镜像出现任何环境问题，可一键切备选镜像（Python 3.11.14 / CANN 8.5.1 / `torch_npu 2.9.0.post1`）并推送新 tag：
> ```bash
> IMAGE_TAG=v4.0-cann851 bash scripts/build_medicalner_qwen4_npu_image.sh \
>     --base-image hub.szaic.com/sjtu/sjtu_wumengyue-shotawatanabe:qwen-vllm-ascend-0.18.0 --push
> ```

### 2. 一键预检（强烈建议先跑）

不加载 105.84 GB 权重，快速校验 `v4.0` 镜像、4× 910B、`Qwen4Moe` 类及 decoder layer 名、`torch._grouped_mm` 可用性、`Qwen4Tokenizer` 防注入一致性以及全部 16,299 + 15,328 条样本在 Qwen4 tokenizer 下的精确 token 长度：

```bash
# 先 dry-run 核对资源与参数
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --preflight-only --dry-run

# 提交预检作业
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --preflight-only
```

预检报告输出到 `outputs/qwen4_35b_schema1115_two_stage/preflight_report.json`。

### 3. 4 卡冒烟测试（验证模型加载、LoRA 排除断言、前反向显存与落盘指纹）

默认已启用 FSDP2 `FULL_SHARD` + Layer-2 PLE CPU 卸载 + `--loss-chunk-size 512` + per-rank 本地 `/tmp` Triton 缓存隔离：

```bash
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --smoke-only --skip-preflight
```

- 如果需要规避 `grouped_mm` 算子问题，可加 `--experts-impl eager`；
- 重点在冒烟日志中核对 `[qwen4-npu] LoRA targets=... trainable=...`、5,399-token `smoke_relations` HBM 峰值以及 FSDP2 落盘校验结果。

### 4. 并行启动正式训练

```bash
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --stage entities --skip-preflight --skip-smoke
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --stage relations --skip-preflight --skip-smoke
```

> 若因只训 Attention + Shared Expert 希望增大 LoRA 容量，可通过 `--lora-rank 32 --lora-alpha 64 --suffix r32` 开启独立对照实验。

### 5. 显存与算子兜底梯度（按推荐优先级）

```bash
# 兜底 1：若 CANN/NPU 上 MoE grouped_mm 或 QSA SDPA 长序列触发异常，分别切 eager
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh \
    --stage relations --skip-preflight --skip-smoke --experts-impl eager --attn-impl eager

# 兜底 2：FSDP 全量 CPU 参数卸载
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh \
    --stage relations --skip-preflight --skip-smoke --fsdp-offload

# 兜底 3：切换 DeepSpeed ZeRO-3（含 CPU 优化器卸载或参数+优化器双卸载）
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh \
    --stage relations --skip-preflight --skip-smoke --strategy deepspeed --ds-offload

# 兜底 4：扩容到 8× 910B（严格按 1:20:120 自动申请 -g 8 -c 160 -m 960G，grad_accum 自动降为 1 维持有效 batch=8；可加 --no-ple-cpu-offload）
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh \
    --npu-count 8 --no-ple-cpu-offload --stage relations --skip-preflight --skip-smoke
```

### 6. 中断断点续训与监控

```bash
# 断点续训
bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --stage relations --resume

# 监控
vc list
tail -f logs/qwen4_35b_<stage>_<timestamp>.1.log
vc describe -j <JOBID>
```
