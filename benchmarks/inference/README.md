# KG40 多模型两阶段推理与一致性评测（Qwen3-8B / Qwen3.5-9B / Qwen3.8-27B / Qwen4-35B-A3B）

本目录提供统一的两阶段 KG 抽取推理与评测流水线，原生兼容 **昇腾 NPU（`torch_npu`）** 与 **CUDA**，通过 `--profile` 适配多套模型架构与镜像，并支持 **同作业串跑 LoRA + 纯基模（`--mode both`）**——底座模型仅加载一次，LoRA 跑完后通过 `model.disable_adapter()` 零显存切换为纯基模，使用 **逐字完全一致的 Prompt（`enable_thinking=False`）** 完成公平对照。

## 模型 Profile 总览

| Profile | 底座模型 | 镜像 Tag | 默认资源 (1:20:120) | 默认模式 | 架构适配特性 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `qwen4-35b` | `Qwen4-35B-A3B` | `v4.0` | **2× 910B** (`-g 2 -c 40 -m 240G`，可 `--npu-count 4`) | `both` (`lora` + `base`) | `trust_remote_code=True`、`qwen4_encoding.py` 防注入直编、Layer-2 38.15 GiB PLE CPU 卸载 + 均匀多卡分发、`grouped_mm`、本地 `/tmp` Triton 缓存隔离 |
| `qwen38-27b` | `Qwen3.8-27B` | `v3.0` | **2× 910B** (`-g 2 -c 40 -m 240G`) | `both` (`lora` + `base`) | `device_map="balanced"`、`npu_flash_attn.py` SDPA 自检、`npu_gated_delta_rule.py` 线性注意力补丁 |
| `qwen35-9b-ep1` / `qwen35-9b-ep2` | `Qwen3.5-9B` | `v3.0` | **1× 910B** (`-g 1 -c 20 -m 120G`) | `lora` | `qwen3_5` 混合注意力架构 + `npu_gated_delta_rule.py` 补丁、Schema 1115 `3200/600` 切窗、权重位于 `outputs/qwen35_9b_schema1115_v2_ep{1,2}/` |
| `qwen3-8b-v2-ep1` / `qwen3-8b-v2-ep2` | `Qwen3-8B` | `v3.0` | **1× 910B** (`-g 1 -c 20 -m 120G`) | `lora` | Schema 1115 `v2_fixed` 纯 BF16 LoRA、`3200/600` 切窗、权重位于 `outputs/qwen3_8b_schema1115_v2_fixed_ep{1,2}/` |
| `qwen3-8b` | `Qwen3-8B` | `v2.0` | **1× 910B** (`-g 1 -c 20 -m 120G`) | `lora` | 向后兼容旧版 MedicalNER-Qwen3 LoRA（`legacy` prompt、`2400/400` 切窗） |

- `qwen38-27b` 与 `qwen4-35b` 默认均采用：**Schema 1115 训练 Prompt 头部 + `3200/600` 切窗 + Schema v3.1.0 实体/关系词表约束**（自动过滤并审计超纲行；支持 `--schema schema1115` 切换），**贪心确定性解码（`do_sample=False`）**，**`enable_thinking=False`（无思维链）**。
- 纯基模（`base`）与 LoRA 使用**完全一致的 Prompt**，并在 Stage 1（实体）和 Stage 2（关系）均开启可审计的轻量格式清洗（剥离 markdown 代码块、空行、表头、`NONE` 等）与单行容错，清洗统计全部写入 trace 和评测报告。

## 目录结构

| 文件 | 作用 |
|---|---|
| `model_profiles.py` | 统一注册 `qwen3-8b` / `qwen38-27b` / `qwen4-35b` 的默认路径、镜像、卡数、切窗与运行时选项 |
| `run_semantic.py` | 批推理主入口：支持 `--profile`、`--mode lora\|base\|both`、`--schema v3.1.0\|schema1115`、`--resume` 断点续跑、`--limit N` 冒烟 |
| `schema_protocol.py` | 构造 `semantic-text-v1` 两阶段 Prompt（支持 `legacy` / `schema1115` 风格）、解析校验与纯基模双阶段格式清洗 |
| `npu_generator.py` | 昇腾 NPU / CUDA 多架构推理加载器（Qwen3 / Qwen3.8 / Qwen4 PLE CPU offload + 均匀多卡分发 + LoRA SHA256 精确校验 + `disable_adapter()` 零重载切换） |
| `run_kg40_npu.sh` | 昇腾容器内一键运行脚本（自动 CANN 环境兜底 + 推理 + 自动评测 + 刷新横向对比表） |
| `submit_kg40_npu.sh` | 调试机一键 `vc submit` 提交脚本（队列 `pdgpu-sjtu-ai`，严格按 `1:20:120` 申请资源） |
| `evaluate_kg40.py` | 单模型评测：调用 `benchmarks/framework/evaluate.py` 对标裁决金标 v3.1 + 3 份人工试标 + Codex v3.1 + GPT-6.1-sol（L1 / L2 / L3） |
| `compare_kg40_models.py` | 多模型横向对比脚本：汇总所有已完成的模型成绩及 LoRA 相对 Base 的 ΔF1 收益 |
| `test_run_semantic.py` | 无权重本地单元测试 |

## 输出路径约定

- 4 组主预测文件（标准 `medicalner-benchmark-v1` JSON，无思维链）：
  - `benchmarks/predictions/kg40_qwen38_27b_two_stage_lora.json`
  - `benchmarks/predictions/kg40_qwen38_27b_base.json`
  - `benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json`
  - `benchmarks/predictions/kg40_qwen4_35b_base.json`
- 断点与审计中间产物：`benchmarks/predictions/*_run/`（已在 `.gitignore` 中忽略）
- 单模型评测结果：`benchmarks/result/<stem>_eval/*.json` 与 `benchmarks/result/<stem>_evaluation.md`
- 跨模型横向对比：`benchmarks/result/kg40_model_comparison.md` 与 `benchmarks/result/kg40_model_comparison.json`

---

## 在交大昇腾调试机（`szaic-hpc-debug-0003`）提交运行

进入仓库根目录：

```bash
cd /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3
```

### 1. 先 dry-run 核对完整 `vc submit` 命令

```bash
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --dry-run
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen38-27b --dry-run
```

### 2. 建议先跑 2 篇 Smoke Test（验证 2 卡显存、LoRA 指纹与 `disable_adapter()` 切换）

```bash
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --limit 2
```

> 若 Qwen4 在 2× 910B 上出现显存不足，只需加 `--npu-count 4`（自动按 1:20:120 申请 `-g 4 -c 80 -m 480G`）：
> ```bash
> bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --npu-count 4
> ```

### 3. 正式提交两套模型全量推理（各 1 个作业串跑 LoRA + Base，共 2×80 = 160 篇次）

```bash
# 提交 Qwen4-35B-A3B（v4.0 镜像，2 卡，LoRA 40篇 + Base 40篇 + 自动评测）
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b

# 提交 Qwen3.8-27B（v3.0 镜像，2 卡，LoRA 40篇 + Base 40篇 + 自动评测）
bash benchmarks/inference/submit_kg40_npu.sh --profile qwen38-27b
```

如任务中途中断，重新执行相同提交命令即可通过 `--resume` 自动跳过已完成的篇目（甚至若 `lora` 已全部完成，续跑时只加载底座继续跑 `base`）。

### 4. 查看队列与日志

```bash
vc list
tail -f logs/kg40_qwen4_35b_both_*.1.log
tail -f logs/kg40_qwen38_27b_both_*.1.log
vc describe -j <JOBID>
```

### 5. 单独重跑纯 CPU 评测与跨模型横向对比

```bash
# 重跑单个模型评测
python3 benchmarks/inference/evaluate_kg40.py --profile qwen4-35b --mode lora
python3 benchmarks/inference/evaluate_kg40.py --profile qwen4-35b --mode base

# 生成跨模型横向对比总表（支持 --include-pilot 纳入早期 pilot 结果）
python3 benchmarks/inference/compare_kg40_models.py --include-pilot
```

## 本地无权重单元测试

```bash
python3 -m unittest discover -s benchmarks/inference -p 'test_*.py' -v
```
