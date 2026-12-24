# 大规模文献语料（~7 万篇）Schema 1115 两阶段知识图谱抽取指南

本目录面向 **华为昇腾 Ascend 910B NPU（交大超算 `pdgpu-sjtu-ai` 队列，配额 8 卡）**，提供从 `articles.json + treatment_article_rescreen.json` 合并去重到大规模并行推理、断点续跑与结果汇总的完整流水线。

## 核心设计

| 项目 | 配置 |
| :--- | :--- |
| 推理 Schema | **Schema 1115**（`agent/kg_agent/ontology.json`，18 类实体 / 55 种关系标签 / 124 条合法签名） |
| Prompt 与输入格式 | 训练版 Schema 1115 两阶段 Prompt（`semantic-text-v1`，`enable_thinking=False`，`3200/600` 切窗，Stage 1 `short_source` → Stage 1.5 `canonicalize` → Stage 2 `short_canonical`），单篇文本采用 KG-40 简洁格式 `title\n\nabstract` |
| 小模型（4 卡并行） | **`Qwen3-8B (Schema 1115 v2_fixed ep2)`**（`qwen3-8b-v2-ep2`），**4 个独立 1 卡作业**（每个 `-g 1 -c 20 -m 120G`），按 `index % 4` 均衡分片；vLLM 模式（推荐，动态 LoRA + ACLGraph，已验证 16/16 通过）使用 **`v4.1`** 镜像，HF 模式使用 **`v3.0`** 镜像 |
| 大模型（4 卡单作业） | **`Qwen4-35B-A3B`**（`qwen4-35b`），**1 个 4 卡作业**（`-g 4 -c 80 -m 480G`，严格 1:20:120）：vLLM 模式（推荐，默认 **`v4.2`** 镜像）采用 **Safetensors 分片增量合并 + 两轮 `--vllm-lora-mode merged`**（Stage 1 `entities_only` → Stage 2 `relations_only`，绕开 AscendC `sgmv_expand` 对 GDN `in_proj_a`/`in_proj_b` 在 TP=4 下的窄切片校验，同时获得每卡 34.8 GiB KV Cache 与完整 `FULL_AND_PIECEWISE` ACLGraph）；HF 兜底模式使用 **`v4.1`** 镜像并默认关闭 PLE CPU 卸载（`--no-ple-cpu-offload`） |
| 吞吐与容错 | 跨文档宏批次（`--chunk-docs`）按长度排序批推理 + 单实体自动跳过 Stage 2 + O(1) 追加式 JSONL 分片落盘 + 崩溃断尾自动修复与 `--resume` + 容器本地 `VLLM_CACHE_ROOT` 隔离防并发锁冲突 |

## 文件清单

- `build_rescreen_corpus.py`：流式合并 `treatment_article_rescreen.json`（`KEEP + REVIEW`）与 `articles.json`，执行带会议特刊共享 DOI 防误合并保护的跨库去重，输出 `data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json` 与 `*_summary.json`。
- `run_corpus_inference.py`：核心双后端（`--backend hf` / `--backend vllm`）跨文档批推理与分片 JSONL 引擎。
- `probe_vllm_ascend.py`：在 `v4.1` 镜像中一键探测 `vllm` / `vllm-ascend` 版本、架构支持（Qwen3 / Qwen4）与动态 LoRA 实测吞吐。
- `merge_lora_weights.py`：支持 `safetensors` 分片级 FP32 增量合并（`qwen4-35b` 默认，未修改分片自动 symlink 零拷贝，内置 100% 键名映射断言与代表层前向数值抽查）及传统 `peft` 合并，产物供 `--vllm-lora-mode merged` + `--stage-mode entities_only|relations_only` 使用。
- `compare_kg40_vllm_baseline.py`：将 vLLM merged 两阶段输出与 HF+PEFT 基线（`benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json`）、纯基模参考和裁决金标逐篇对比，重点核验 Stage 2 关系微调效果是否完整保留。
- `merge_corpus_outputs.py`：合并全部分片 JSONL，去重并统计实体/关系分布、完成率与唯一三元组数。
- `run_corpus_npu.sh` / `submit_corpus_npu.sh`：昇腾容器内执行入口与调试机 `vc submit` 一键提交脚本。

---

## 服务器端操作步骤（交大调试机 `szaic-hpc-debug-0003`）

### 0. 同步合并后的输入语料与 `Qwen3-8B v2 ep2` Adapter（如服务器尚未同步）

```bash
# 在本地机器执行（替换 <debug-host>）
rsync -avP data/treatment_related_articles/filtering/rescreen_keep_review_dedup*.json \
    <debug-host>:/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/data/treatment_related_articles/filtering/

rsync -avP outputs/qwen3_8b_schema1115_v2_fixed_ep2/ \
    <debug-host>:/aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3/outputs/qwen3_8b_schema1115_v2_fixed_ep2/
```

登录调试机并进入仓库目录：
```bash
cd /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3
git pull
```

### 1. 第一步：构建并推送镜像（切勿覆盖已有 `v4.0` / `v4.1`）

- `v4.1`（Qwen3-8B vLLM / Qwen4 HF）：在 `docker/Dockerfile.qwen4` 末尾导出 `vllm-ascend` 的 `custom_transformer` 算子包路径与 `VLLM_WORKER_MULTIPROC_METHOD=spawn`（详见 [`docs/vllm_ascend_v4.1_changelog.md`](../../docs/vllm_ascend_v4.1_changelog.md)）：
  ```bash
  IMAGE_TAG=v4.1 bash scripts/build_medicalner_qwen4_npu_image.sh --push
  ```
- `v4.2`（Qwen4-35B-A3B vLLM-Ascend 专用，基于 `quay.m.daocloud.io/ascend/vllm-ascend:qwen4-35b-a3b` 仅追加 `custom_transformer` 与 `spawn`，构建仅需几秒）：
  ```bash
  IMAGE_TAG=v4.2 bash scripts/build_medicalner_qwen4_vllm_npu_image.sh --push
  ```

### 2. 第二步：Qwen4-35B-A3B（vLLM Safetensors 增量合并 → KG-40 `v3.1.0` 对照验证 → `schema1115` 全量推理）

> `run_corpus_npu.sh` 已内置自动前置 `/usr/local/python3.12.13/bin` 到 `PATH`（防止 `vc submit` 注入的 `/usr/bin/python3` 抢占）并自动将 `OMP_NUM_THREADS` 压至 `8`，直接执行以下命令即可，无需再手写 `PATH=...` 前缀。

#### 2A. 离线 Safetensors 分片增量合并（轻量 1 卡 `1:20:120` 作业，约 1–2 分钟）

未触碰的分片（38.15 GiB PLE 表、`visual.*`、`mtp.*` 等）自动 symlink 指向原底座，原样保留 `Qwen4MoeForConditionalGeneration` 架构，并在 `merge_manifest.json` 中记录 100% 键名映射与代表层（GDN `in_proj_a`/`in_proj_qkv`、QSA `q_proj`、`shared_expert.gate_proj` 等）前向数值抽查结果：

```bash
# 合并 Stage 1 (entities) 与 Stage 2 (relations) LoRA 权重
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --merge-lora --profile qwen4-35b --merge-stage entities \
    --merge-output-dir outputs/merged_models/qwen4_35b_entities

bash scripts/corpus_inference/submit_corpus_npu.sh \
    --merge-lora --profile qwen4-35b --merge-stage relations \
    --merge-output-dir outputs/merged_models/qwen4_35b_relations

# 合并完成后核对数值抽查摘要（确认 numerical_spotcheck.passed == true 且 nonzero_updated_tensors > 0）
cat outputs/merged_models/qwen4_35b_entities/merge_manifest.json
cat outputs/merged_models/qwen4_35b_relations/merge_manifest.json
```

#### 2B. KG-40 `v3.1.0` 对照验证（独立输出目录，对齐 `kg40_qwen4_35b_two_stage_lora.json` 配置）

在 `benchmarks/datasets/kg_40/dhy_pilot.json` 全量 40 篇（可先加 `--limit 8` 做快速子集冒烟）上用 `--schema v3.1.0 --prompt-style schema1115 --drop-invalid-records` 跑完两阶段，再与 HF+PEFT 基线逐篇比对：

```bash
# Stage 1 (entities_only) -> 输出到独立对照目录
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen4-35b --backend vllm --vllm-lora-mode merged \
    --stage-mode entities_only \
    --base-model outputs/merged_models/qwen4_35b_entities \
    --schema v3.1.0 --prompt-style schema1115 --drop-invalid-records \
    --input benchmarks/datasets/kg_40/dhy_pilot.json \
    --output-dir outputs/corpus_kg_extraction/kg40_qwen4_35b_v3_1_0_vllm_merged \
    --vllm-tp 4 --vllm-max-model-len 12288 --vllm-max-num-seqs 32

# Stage 2 (relations_only，待 Stage 1 完成后提交；完成后自动生成 merged_predictions.jsonl)
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen4-35b --backend vllm --vllm-lora-mode merged \
    --stage-mode relations_only \
    --base-model outputs/merged_models/qwen4_35b_relations \
    --schema v3.1.0 --prompt-style schema1115 --drop-invalid-records \
    --input benchmarks/datasets/kg_40/dhy_pilot.json \
    --output-dir outputs/corpus_kg_extraction/kg40_qwen4_35b_v3_1_0_vllm_merged \
    --vllm-tp 4 --vllm-max-model-len 12288 --vllm-max-num-seqs 32

# 逐篇对比 HF+PEFT LoRA 基线、纯 Base 参考及裁决金标 L1/L2/L3（纯 CPU 秒级完成）
python3 scripts/corpus_inference/compare_kg40_vllm_baseline.py \
    --candidate outputs/corpus_kg_extraction/kg40_qwen4_35b_v3_1_0_vllm_merged \
    --baseline benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json \
    --base-reference benchmarks/predictions/kg40_qwen4_35b_base.json \
    --gold benchmarks/examples/kg40_adjudicated_gold_v3.1.json \
    --export-benchmark-json outputs/corpus_kg_extraction/kg40_qwen4_35b_v3_1_0_vllm_merged/kg40_qwen4_35b_vllm_merged.json \
    --output-json outputs/corpus_kg_extraction/kg40_qwen4_35b_v3_1_0_vllm_merged/compare_vs_hf_lora.json \
    --output-md outputs/corpus_kg_extraction/kg40_qwen4_35b_v3_1_0_vllm_merged/compare_vs_hf_lora.md
```

#### 2C. 正式提交 `schema1115` 全量语料（两轮 `merged`，输出到独立目录 `qwen4_35b_schema1115_vllm/`）

确认 2B 对照验证通过后，再按最新版 `schema1115` + `prompt_style=schema1115` 跑 7 万篇全量（4× 910B KV Cache 达 34.8 GiB，建议 `--vllm-max-num-seqs 64 --chunk-docs 256` 拉满吞吐）：

```bash
# Stage 1 (entities_only，输出 shards/shard_0000_of_0001.stage1.jsonl)
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen4-35b --backend vllm --vllm-lora-mode merged \
    --stage-mode entities_only \
    --base-model outputs/merged_models/qwen4_35b_entities \
    --schema schema1115 --prompt-style schema1115 \
    --output-dir outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm \
    --vllm-tp 4 --vllm-max-model-len 12288 --vllm-max-num-seqs 64 --chunk-docs 256

# Stage 2 (relations_only，待 Stage 1 完成后提交；完成后自动生成 merged_predictions.jsonl 与 merged_summary.json)
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen4-35b --backend vllm --vllm-lora-mode merged \
    --stage-mode relations_only \
    --base-model outputs/merged_models/qwen4_35b_relations \
    --schema schema1115 --prompt-style schema1115 \
    --output-dir outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm \
    --vllm-tp 4 --vllm-max-model-len 12288 --vllm-max-num-seqs 64 --chunk-docs 256
```

> 如需节省磁盘空间，可在 Stage 1 跑完后删除 `outputs/merged_models/qwen4_35b_entities`，再执行 Stage 2 的合并与推理。

### 3. 第三步：满额 8 卡并行跑全量

**方式 A（推荐）：单作业占满 8 卡队列，容器内 8 路数据并行跑 `Qwen3-8B`（vLLM 动态 LoRA + ACLGraph，不启用 Eager）**
```bash
# 先 dry-run 核对：1 个 8 卡作业（-g 8 -c 160 -m 960G），内部起 8 个独立 1 卡 worker（shard 0..7/8）
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen3-8b-v2-ep2 --backend vllm --dp-workers 8 --dry-run

# 正式提交（全部 8 路完成后自动执行 merge_corpus_outputs.py 生成 merged_predictions.jsonl）
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen3-8b-v2-ep2 --backend vllm --dp-workers 8
```

**方式 B：4×1 卡 `Qwen3-8B` + 1×4 卡 `Qwen4-35B-A3B` 混合并行**
```bash
# Qwen3-8B：提交 4 个独立 1 卡 vLLM 作业（总计 4 卡，各跑 1/4 分片，v4.1 镜像，各自隔离容器本地 VLLM_CACHE_ROOT）
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen3-8b-v2-ep2 --backend vllm --num-shards 4 --submit-all-shards --dry-run

bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen3-8b-v2-ep2 --backend vllm --num-shards 4 --submit-all-shards

# Qwen4-35B-A3B：提交 1 个 4 卡 HF 作业（总计 4 卡，v4.1 镜像，关闭 PLE CPU 卸载）
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen4-35b --dry-run

bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen4-35b
```

> 若队列中途中断或某个分片需要续跑，重新执行同一条提交命令即可（默认已启用 `--resume`，自动跳过已完成篇目）；如只需续跑某一个分片（例如 2 号分片）：
> ```bash
> bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen3-8b-v2-ep2 --num-shards 4 --shard-id 2
> ```

### 4. 监控与合并最终结果

```bash
vc list
tail -f logs/corpus_qwen3_8b_v2_ep2_*_s0of4_*.1.log
tail -f logs/corpus_qwen4_35b_*_s0of1_*.1.log

# 实时看各分片进度与 ETA
cat outputs/corpus_kg_extraction/*/shards/*.progress.json

# 全部分片完成后合并生成统一 JSONL 与图谱统计摘要
python3 scripts/corpus_inference/merge_corpus_outputs.py \
    --run-dir outputs/corpus_kg_extraction/qwen3_8b_v2_ep2_schema1115_hf

python3 scripts/corpus_inference/merge_corpus_outputs.py \
    --run-dir outputs/corpus_kg_extraction/qwen4_35b_schema1115_hf
```
