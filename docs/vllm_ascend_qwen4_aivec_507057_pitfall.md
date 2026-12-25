# Qwen4-35B-A3B vLLM-Ascend 推理 `507057`（`aivec error 0x800000`）排障与续跑记录

> 记录日期：2026-12-25  
> 当前状态：**已提交带规避参数的 4 卡续跑作业（待观察是否顺利跨过 chunk 138 并完成 Stage 1 + Stage 2）**

---

## 1. 事故概况（2026-12-24）

* **运行环境**：节点 `szaic-mlops-npu-0007`，4× Ascend 910B4-1（64 GiB HBM，`TP=4`），镜像 `v4.2`（CANN `9.3.0`、`torch_npu 2.10.0.post7`、`vllm 0.1.dev1+g65ada0c40`、`vllm-ascend 0.1.dev7496+g1557e5b95`）。
* **执行任务**：全量语料 73,714 篇 `schema1115` 两阶段 merged 推理（Stage 1 `entities_only`，`BASE_MODEL=outputs/merged_models/qwen4_35b_entities`，`OUTPUT_DIR=outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm`，`DROP_INVALID_RECORDS=1`，`BATCH_SIZE=64`，`CHUNK_DOCS=256`，`VLLM_MAX_MODEL_LEN=12288`，`VLLM_MAX_NUM_SEQS=64`，`VLLM_GPU_MEM_UTIL=0.90`）。
* **原始日志**：`logs/corpus_qwen4_35b_schema1115_vllm_20261224_173327.1.log`（本地副本见仓库根目录 `corpus_qwen4_35b_schema1115_vllm_20261224_173327.1.log`）。
* **崩溃前进度**：稳定运行约 **7 小时 53 分钟**（UTC `10:43:52` → `18:36:37`），完成 **35,072 / 73,714 篇**（137 个 chunk，`ok=35,043`、`fail=29`、`ent=407,916`，均速 `1.202 doc/s`、`214.7 tok/s`），在第 138 个 chunk 中途报错退出。

---

## 2. 报错现象与根因分析

### 2.1 核心报错

`Worker_TP0`（PID 244，Device 0）在异步取输出执行 `aclrtSynchronizeEvent` 时崩溃：

```text
RuntimeError: synchronizeEvent:../torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp:231
NPU function error: aclrtSynchronizeEvent(npu_event), error code is 507057
EZ9999: An error occurs on the device(chipId:0, dieId:0), the error is aivec error,
core id is 1/44/2/6/7/45/46, error code = 0x800000,
dump info: pc start: 0x12c09e277a9c, current: 0x12c09e2781c8
errorStr: MTE accesses an invalid GM address or the cross-device memory access times out.
The GM address accessed by scalar exceeds 48 bits.
```

### 2.2 根因定位

1. **排除业务脚本 bug、显存 OOM 或单次随机硬件故障**：
   * 当时 KV 缓存余量充足（34.80 GiB/NPU，`12,288` 长度下最大并发 `180.93x`）；
   * Device 0 上 **7 个 AI Vector Core**（`core id 1, 2, 6, 7, 44, 45, 46`）全部停在**完全相同的指令地址**（`pc start: 0x12c09e277a9c` → `current: 0x12c09e2781c8`），这是典型的 `vllm-ascend` + CANN 9.3.0 算子/图执行在特定边界算出非法全局内存（GM）指针的内核 bug。
2. **精确触发现场（`dump_input.py:93`）**：
   ```text
   SchedulerOutput(
     scheduled_new_reqs=[],
     scheduled_cached_reqs=CachedRequestData(
       req_ids=['46439-9d961fd3'],
       new_block_ids=[([], [373], [47], [4305], [1667], [4993])],
       num_computed_tokens=[640],
       num_output_tokens=[0]
     ),
     num_scheduled_tokens={46439-9d961fd3: 57},
     total_num_scheduled_tokens=57,
     new_block_ids_to_zero=[373],
     ...
   )
   ```
   三个罕见调度边界同时撞在一起：
   * 默认开启 `enable_prefix_caching=True` + `enable_chunked_prefill=True`，单条请求命中前 `640` token 缓存后仅剩 `57` 个 prefill token 待续算；
   * Qwen4 的 6 组混合 KV 缓存（block size 为 `(4, 640, 640, 640, 640, 640)`）出现非对称分配：第 0 组无新 block（`[]`），第 1 组分配新 block `373` 且需清零（`new_block_ids_to_zero=[373]`）；
   * 默认 `cudagraph_mode=FULL_AND_PIECEWISE` 且 `max_prefill_cudagraph_capture_tokens=64`，使该 `57 ≤ 64` token 的纯 cached prefill 刚好落入 **PIECEWISE prefill ACLGraph** 路径（前 35,072 篇绝大多数 batch 的 prefill token 数 `> 64`，走了 eager 路径）。

---

## 3. 断点续跑机制确认

* [`scripts/corpus_inference/run_corpus_inference.py`](../scripts/corpus_inference/run_corpus_inference.py) 每完成一个 256 篇 macro-chunk 即追加写入 `outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm/shards/shard_0000_of_0001.stage1.jsonl` 并执行 `flush() + os.fsync()`。
* 保持 `RESUME=1`（`--resume`）重启后，`_load_existing_jsonl_state()` 会自动截断修复可能残缺的尾行，跳过已 `complete` 的 **35,043 篇**，仅重跑 **29 篇 `fail` + 38,642 篇未处理文档**（共 38,671 篇，若需跳过此前失败文档可额外加 `SKIP_FAILED=1`）。
* Stage 1 完成后通过 `&&` 自动进入 Stage 2（`relations_only`）；若 Stage 2 中途中断，重跑同一命令会自动跳过已完成的 Stage 1 并续跑 Stage 2。

---

## 4. 规避措施与续跑命令（2026-12-25 已提交）

在保持 `OUTPUT_DIR`、`SCHEMA`、`PROMPT_STYLE`、`DROP_INVALID_RECORDS=1` 与前次完全一致的前提下，新增两项已原生支持的稳定化参数：

1. `VLLM_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY"}'`：关闭 `PIECEWISE` prefill ACLGraph（所有 prefill / mixed batch 改走 eager，直接绕开 `≤ 64` token prefill 图边界），同时保留 `FULL` decode ACLGraph，几乎不影响生成吞吐，且启动少捕约 2 分钟 PIECEWISE 图。
2. `VLLM_GPU_MEM_UTIL=0.85`：KV 并发余量极大，从 `0.90` 降到 `0.85` 对吞吐无感，同时多预留 ~3 GiB 显存余量。

已提交命令：

```bash
vc submit \
  -p pdgpu-sjtu-ai \
  -i hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v4.2 \
  -g 4 -c 80 -m 480G \
  "JOB=1:1" "$PWD/logs/corpus_qwen4_35b_schema1115_vllm_resume_$(date +%Y%m%d_%H%M%S).JOB.log" \
  --cmd "set -euo pipefail; \
    TASK_ACTION=infer PROFILE=qwen4-35b BACKEND=vllm VLLM_LORA_MODE=merged STAGE_MODE=entities_only \
      BASE_MODEL=outputs/merged_models/qwen4_35b_entities \
      SCHEMA=schema1115 PROMPT_STYLE=schema1115 DROP_INVALID_RECORDS=1 RESUME=1 \
      OUTPUT_DIR=outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm \
      BATCH_SIZE=64 CHUNK_DOCS=256 VLLM_TP=4 VLLM_MAX_MODEL_LEN=12288 VLLM_MAX_NUM_SEQS=64 \
      VLLM_GPU_MEM_UTIL=0.85 VLLM_COMPILATION_CONFIG='{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' \
      bash scripts/corpus_inference/run_corpus_npu.sh && \
    TASK_ACTION=infer PROFILE=qwen4-35b BACKEND=vllm VLLM_LORA_MODE=merged STAGE_MODE=relations_only \
      BASE_MODEL=outputs/merged_models/qwen4_35b_relations \
      SCHEMA=schema1115 PROMPT_STYLE=schema1115 DROP_INVALID_RECORDS=1 RESUME=1 \
      OUTPUT_DIR=outputs/corpus_kg_extraction/qwen4_35b_schema1115_vllm \
      BATCH_SIZE=64 CHUNK_DOCS=256 VLLM_TP=4 VLLM_MAX_MODEL_LEN=12288 VLLM_MAX_NUM_SEQS=64 \
      VLLM_GPU_MEM_UTIL=0.85 VLLM_COMPILATION_CONFIG='{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' \
      bash scripts/corpus_inference/run_corpus_npu.sh"
```

---

## 5. 兜底预案（若 `FULL_DECODE_ONLY` 仍在首 chunk 复现）

如果续跑启动后在**第一个 chunk**（对应原 chunk 138）再次报相同的 `507057` / `aivec error 0x800000`，说明问题不在 PIECEWISE prefill 图，而在 **Prefix Caching + Qwen4 混合缓存算子本身**（`num_computed_tokens=640` + `new_block_ids_to_zero` 路径）。届时采取以下兜底之一：

1. 在 `scripts/corpus_inference/run_corpus_inference.py` 与 `run_corpus_npu.sh` 中补齐 `--vllm-disable-prefix-caching`（向 `LLM(...)` 透传 `enable_prefix_caching=False`），从根源消除缓存截断续算场景；
2. 临时启用 `VLLM_ENFORCE_EAGER=1` 验证是否可完全绕过 ACLGraph 越界。
