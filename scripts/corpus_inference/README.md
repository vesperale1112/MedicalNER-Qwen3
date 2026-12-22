# 大规模文献语料（~7 万篇）Schema 1115 两阶段知识图谱抽取指南

本目录面向 **华为昇腾 Ascend 910B NPU（交大超算 `pdgpu-sjtu-ai` 队列，配额 8 卡）**，提供从 `articles.json + treatment_article_rescreen.json` 合并去重到大规模并行推理、断点续跑与结果汇总的完整流水线。

## 核心设计

| 项目 | 配置 |
| :--- | :--- |
| 推理 Schema | **Schema 1115**（`agent/kg_agent/ontology.json`，18 类实体 / 55 种关系标签 / 124 条合法签名） |
| Prompt 与输入格式 | 训练版 Schema 1115 两阶段 Prompt（`semantic-text-v1`，`enable_thinking=False`，`3200/600` 切窗，Stage 1 `short_source` → Stage 1.5 `canonicalize` → Stage 2 `short_canonical`），单篇文本采用 KG-40 简洁格式 `title\n\nabstract` |
| 小模型（4 卡并行） | **`Qwen3-8B (Schema 1115 v2_fixed ep2)`**（`qwen3-8b-v2-ep2`），**4 个独立 1 卡作业**（每个 `-g 1 -c 20 -m 120G`），按 `index % 4` 均衡分片；HF 模式用已有 **`v3.0`** 镜像，vLLM 模式用已有 **`v4.0`** 镜像 |
| 大模型（4 卡单作业） | **`Qwen4-35B-A3B`**（`qwen4-35b`），**1 个 4 卡作业**（`-g 4 -c 80 -m 480G`），使用 **`v4.0`** 镜像并默认 **关闭 PLE CPU 卸载（`--no-ple-cpu-offload`）**，103.4 GiB 权重全量常驻 4×910B HBM（卡 0 装 `embed + layers.0..1` ~43 GiB，卡 1–3 均分 `layers.2..39` ~21 GiB/卡） |
| 吞吐与容错 | 跨文档宏批次（`--chunk-docs`）按长度排序批推理 + 单实体自动跳过 Stage 2 + O(1) 追加式 JSONL 分片落盘 + 崩溃断尾自动修复与 `--resume` |

## 文件清单

- `build_rescreen_corpus.py`：流式合并 `treatment_article_rescreen.json`（`KEEP + REVIEW`）与 `articles.json`，执行带会议特刊共享 DOI 防误合并保护的跨库去重，输出 `data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json` 与 `*_summary.json`。
- `run_corpus_inference.py`：核心双后端（`--backend hf` / `--backend vllm`）跨文档批推理与分片 JSONL 引擎。
- `probe_vllm_ascend.py`：在 `v4.0` 镜像中一键探测 `vllm` / `vllm-ascend` 版本、架构支持（Qwen3 / Qwen4）与动态 LoRA 实测吞吐。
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

### 1. 第一步：探测 `v4.0` 镜像里的 vLLM-Ascend（强烈推荐先跑，仅需 2–3 分钟）

```bash
# 先 dry-run 核对提交命令
bash scripts/corpus_inference/submit_corpus_npu.sh --probe-vllm --profile qwen3-8b-v2-ep2 --dry-run
bash scripts/corpus_inference/submit_corpus_npu.sh --probe-vllm --profile qwen4-35b --dry-run

# 实际提交探测作业（Qwen3-8B 占 1 卡；Qwen4-35B 占 4 卡）
bash scripts/corpus_inference/submit_corpus_npu.sh --probe-vllm --profile qwen3-8b-v2-ep2
bash scripts/corpus_inference/submit_corpus_npu.sh --probe-vllm --profile qwen4-35b
```

查看结果报告：
- `outputs/corpus_kg_extraction/vllm_probes/vllm_probe_qwen3_8b_v2_ep2.json`
- `outputs/corpus_kg_extraction/vllm_probes/vllm_probe_qwen4_35b.json`

### 2. 第二步：100 篇小规模冒烟与测速（校验两阶段输出质量与全量 ETA）

**方案 A：HF 后端（最稳妥，直接复现 KG-40 逻辑）**
```bash
# Qwen3-8B (1卡, v3.0 镜像, bs=16, chunk=64)
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen3-8b-v2-ep2 --limit 100

# Qwen4-35B-A3B (4卡, v4.0 镜像, 关闭 PLE CPU 卸载, bs=8, chunk=32)
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --limit 100
```

**方案 B：若步骤 1 探测通过，直接走 vLLM-Ascend 后端（自动使用 `v4.0` 镜像）**
```bash
# Qwen3-8B + vLLM 动态 LoRA (1卡, v4.0 镜像)
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen3-8b-v2-ep2 --backend vllm --limit 100

# Qwen4-35B-A3B + vLLM (4卡 TP=4, v4.0 镜像)
bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm --limit 100
```

### 3. 第三步：满额 8 卡并行跑全量（4×1 卡 Qwen3-8B + 1×4 卡 Qwen4-35B-A3B）

```bash
# Qwen3-8B：提交 4 个独立 1 卡作业（总计 4 卡，各跑 1/4 分片）
# 若 vLLM 探测通过，加 --backend vllm；否则默认 --backend hf（用 v3.0 镜像）
bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen3-8b-v2-ep2 --num-shards 4 --submit-all-shards --dry-run

bash scripts/corpus_inference/submit_corpus_npu.sh \
    --profile qwen3-8b-v2-ep2 --num-shards 4 --submit-all-shards

# Qwen4-35B-A3B：提交 1 个 4 卡作业（总计 4 卡，v4.0 镜像，关闭 PLE CPU 卸载）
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
