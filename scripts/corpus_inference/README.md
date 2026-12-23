# 大规模文献语料（~7 万篇）Schema 1115 两阶段知识图谱抽取指南

本目录面向 **华为昇腾 Ascend 910B NPU（交大超算 `pdgpu-sjtu-ai` 队列，配额 8 卡）**，提供从 `articles.json + treatment_article_rescreen.json` 合并去重到大规模并行推理、断点续跑与结果汇总的完整流水线。

## 核心设计

| 项目 | 配置 |
| :--- | :--- |
| 推理 Schema | **Schema 1115**（`agent/kg_agent/ontology.json`，18 类实体 / 55 种关系标签 / 124 条合法签名） |
| Prompt 与输入格式 | 训练版 Schema 1115 两阶段 Prompt（`semantic-text-v1`，`enable_thinking=False`，`3200/600` 切窗，Stage 1 `short_source` → Stage 1.5 `canonicalize` → Stage 2 `short_canonical`），单篇文本采用 KG-40 简洁格式 `title\n\nabstract` |
| 小模型（4 卡并行） | **`Qwen3-8B (Schema 1115 v2_fixed ep2)`**（`qwen3-8b-v2-ep2`），**4 个独立 1 卡作业**（每个 `-g 1 -c 20 -m 120G`），按 `index % 4` 均衡分片；vLLM 模式（推荐，动态 LoRA + ACLGraph，已验证 16/16 通过）使用 **`v4.1`** 镜像，HF 模式使用 **`v3.0`** 镜像 |
| 大模型（4 卡单作业） | **`Qwen4-35B-A3B`**（`qwen4-35b`），**1 个 4 卡作业**（`-g 4 -c 80 -m 480G`，严格 1:20:120）：vLLM 模式（推荐，动态 LoRA，默认 **`v4.2`** 镜像，基于 `quay.m.daocloud.io/ascend/vllm-ascend:qwen4-35b-a3b` 固化自定义算子路径与 `spawn`，输出到独立的 `qwen4_35b_schema1115_vllm/`，完成后自动 merge）；HF 兜底模式使用 **`v4.1`** 镜像并默认关闭 PLE CPU 卸载（`--no-ple-cpu-offload`） |
| 吞吐与容错 | 跨文档宏批次（`--chunk-docs`）按长度排序批推理 + 单实体自动跳过 Stage 2 + O(1) 追加式 JSONL 分片落盘 + 崩溃断尾自动修复与 `--resume` + 容器本地 `VLLM_CACHE_ROOT` 隔离防并发锁冲突 |

## 文件清单

- `build_rescreen_corpus.py`：流式合并 `treatment_article_rescreen.json`（`KEEP + REVIEW`）与 `articles.json`，执行带会议特刊共享 DOI 防误合并保护的跨库去重，输出 `data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json` 与 `*_summary.json`。
- `run_corpus_inference.py`：核心双后端（`--backend hf` / `--backend vllm`）跨文档批推理与分片 JSONL 引擎。
- `probe_vllm_ascend.py`：在 `v4.1` 镜像中一键探测 `vllm` / `vllm-ascend` 版本、架构支持（Qwen3 / Qwen4）与动态 LoRA 实测吞吐。
- `merge_lora_weights.py`：若某架构在 vLLM 中不支持动态 LoRA，可将校验通过的 `entities` / `relations` LoRA 安全合并为 BF16 独立权重（供 `--vllm-lora-mode merged` + `--stage-mode entities_only|relations_only` 使用）。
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

### 2. 第二步：Qwen4-35B-A3B 4 卡串行全量（vLLM 后端，独立输出目录，不覆盖 Qwen3-8B）

```bash
# 100 篇小规模冒烟与测速（输出到 qwen4_35b_schema1115_vllm_smoke100/）
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm --limit 100 --dry-run
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm --limit 100

# 正式提交 4 卡串行全量（-g 4 -c 80 -m 480G，v4.2 镜像，输出到 qwen4_35b_schema1115_vllm/，完成后自动 merge）
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm --dry-run
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm
```

> 如 BF16 权重加载时遇到 HBM 紧张，可加 `--vllm-engram-cpu-offload`（将 38.15 GiB PLE/Engram 卸载到 480G 主机内存）或 `--vllm-enable-expert-parallel`；如图捕获异常可加 `--vllm-compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 或 `--vllm-enforce-eager`。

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
