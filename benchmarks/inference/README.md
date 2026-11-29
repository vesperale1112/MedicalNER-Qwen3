# 用 MedicalNER-Qwen3 LoRA 在 40 篇 KG 数据上做推理（昇腾 NPU / CUDA）

本目录提供两阶段抽取模型（实体 LoRA → 实体表 → 关系 LoRA → 程序校验和组装图）的统一推理与评测入口，原生兼容 **昇腾 NPU（`torch_npu`）** 与 **CUDA**，默认使用 **Schema v3.1.0（`schemas/v3.1.0/schema1026.xlsx`）** 的 prompt 与规则校验，并支持断点续跑。

## 目录结构

| 文件 | 作用 |
|---|---|
| `run_semantic.py` | 批推理主入口：单进程加载底座和双 LoRA，支持 `--schema v3.1.0\|trained`、`--device auto\|npu\|cuda`、`--resume` 断点续跑、`--limit N` 试跑 |
| `schema_protocol.py` | 从 `schemas/v3.1.0/schema1026.xlsx` 动态读取 16 类实体 / 60 条关系规则（103 个合法三元组），构造与训练格式一致的 `semantic-text-v1` TAB prompt 并校验解析 |
| `npu_generator.py` | 昇腾 NPU / CUDA 通用推理加载器：自动调用 `docker/npu_flash_attn.py` 做 NPU SDPA 数学自检、跳过无意义的 `base_input_sha256` 校验、保留 LoRA 权重指纹校验和 OOM 拆批重试 |
| `run_kg40_npu.sh` | 昇腾容器内一键运行脚本（推理 40 篇 + 自动跑一致性评测） |
| `submit_kg40_npu.sh` | 调试机一键 `vc submit` 提交脚本（队列 `pdgpu-sjtu-ai`，`1 NPU / 20 CPU / 120G MEM`） |
| `evaluate_kg40.py` | 推理后一键对比 40 篇裁决金标、三位人工标注、Codex v3.1 与前 20 篇 GPT-6.1-sol（L1 / L2 / L3） |
| `test_run_semantic.py` | 无权重本地单元测试 |

## 输出路径约定（默认方案 A）

- 主预测文件：`benchmarks/predictions/kg40_medicalner_lora.json`（`medicalner-benchmark-v1` 格式，可直接喂给 `benchmarks/benchmark.py evaluate`）
- 运行中间产物与断点目录：`benchmarks/predictions/kg40_medicalner_lora_run/`（包含 `sources/`、`traces/`、`records/`、`progress.json` 与镜像 `predictions.json`）
- 一致性评测汇总：`benchmarks/result/kg40_medicalner_lora_evaluation.md` 及 `benchmarks/result/kg40_medicalner_lora_eval/`

> 默认在 `v3.1.0` 模式下：如果单窗生成正常结束（含 EOS），仅丢弃并审计个别超纲/旧版标签行，保留该窗其余合法 v3.1.0 记录，并在预测文件的 `dropped_schema_records_summary` 和 `traces/` 中完整统计被丢弃标签；如果希望单行出错即判整窗失败，可加 `--strict-records`。

---

## 第一步：在调试机重建并推送 NPU 镜像（`v2.0`）

登录交大公共调试机 `szaic-hpc-debug-0003`，进入仓库根目录：

```bash
cd /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3
IMAGE_TAG=v2.0 bash scripts/build_medicalner_qwen3_npu_image.sh --push
```

> 关键改动：
> 1. `docker/requirements-npu.txt` 固定对齐训练栈 `transformers==4.56.2` + `peft==0.17.1` + `accelerate>=1.10.0`（移除与 py3.10 / peft 0.17 冲突的旧版 `llamafactory==0.9.3`），并在 `Dockerfile` 里通过 constraints 锁定基础镜像的 `torch` / `torch_npu` / `numpy` 防止被覆盖。
> 2. `docker/npu_flash_attn.py` 改为独立版并内置启动期 **NPU SDPA 数学自检**（解决此前 KV-cache `attn_mask=None` 崩溃、`enable_gqa` 缺失、`bool` mask 反转/不兼容等问题），构建脚本不再用公共目录旧 patch 覆盖它。
> 3. 使用全新 tag `v2.0`（避开计算节点对 `v1.0` / `v1.0-fix` 的缓存坑）。

---

## 第二步：运行 40 篇推理（二选一）

### 方式 1（推荐）：调试机直接一键 `vc submit` 到计算节点

```bash
cd /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3

# 可先 dry-run 看完整提交命令
bash benchmarks/inference/submit_kg40_npu.sh --dry-run

# 正式提交 1 张 NPU（40 篇推理 + 自动生成一致性评测报告）
bash benchmarks/inference/submit_kg40_npu.sh

# 提交第 2 / 第 3 次独立对比推理（通过 --suffix 自动区分预测、run_dir、评测报告和日志文件名）
# 方式 A：贪心复现对照（同参数验证确定性）
bash benchmarks/inference/submit_kg40_npu.sh --suffix run2
bash benchmarks/inference/submit_kg40_npu.sh --suffix run3

# 方式 B：开启轻度采样 + 不同随机种子（评估模型多次抽样稳定性 / 自一致性）
bash benchmarks/inference/submit_kg40_npu.sh --suffix run2 --do-sample --temperature 0.6 --top-p 0.9 --seed 102
bash benchmarks/inference/submit_kg40_npu.sh --suffix run3 --do-sample --temperature 0.6 --top-p 0.9 --seed 203
```

查看状态与日志：

```bash
vc list
tail -f /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/logs/kg40_infer_*.1.log
```

如果任务中途被中断，直接重新执行 `bash benchmarks/inference/submit_kg40_npu.sh` 即可自动 `--resume` 续跑已完成的篇目。

### 方式 2：在调试机起交互式 NPU 容器先做 2 篇 smoke test 或直接跑完

```bash
# 启动常驻调试容器（只申请 1 张 NPU，容器名不写 ai_<username>_ 前缀）
docker run -dit \
  --name medicalner-infer \
  --ipc=host \
  --net=host \
  -e ASCEND_VISIBLE_DEVICES=0 \
  hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v2.0 \
  sleep infinity

# 进入容器
docker ps | grep medicalner-infer
docker exec -it <容器ID> bash

# 在容器内先跑 2 篇 smoke test（输出到 kg40_medicalner_lora_smoke.json）
cd /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3
LIMIT=2 bash benchmarks/inference/run_kg40_npu.sh

# 确认无误后跑全量 40 篇 + 自动评测
bash benchmarks/inference/run_kg40_npu.sh
```

---

## 常用参数与排障

- 强制使用 `eager` 注意力（若某版 CANN 内核异常）：`ATTN_IMPL=eager bash benchmarks/inference/run_kg40_npu.sh`
- 调整单篇窗口批大小：`BATCH_SIZE=2 bash benchmarks/inference/run_kg40_npu.sh`
- 改用原始训练 schema 对照跑一次：
  ```bash
  python3 benchmarks/inference/run_semantic.py \
    --schema trained \
    --output benchmarks/predictions/kg40_medicalner_lora_trained.json \
    --device npu --resume
  ```
- 单独重跑一致性评测（纯 CPU，不需 NPU）：
  ```bash
  python3 benchmarks/inference/evaluate_kg40.py
  ```

## 本地无权重单元测试

```bash
python3 -m unittest discover -s benchmarks/inference -p 'test_*.py' -v
python3 -m unittest discover -s benchmarks/tests -v
```
