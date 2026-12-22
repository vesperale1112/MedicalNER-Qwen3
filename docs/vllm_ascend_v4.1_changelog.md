# Ascend NPU 镜像 `v4.1` 变更记录：修复 vllm-ascend `aclnnAddRmsNormBias` 缺失与多进程上下文问题

## 现象

在基于 `quay.io/ascend/verl:latest-vllm-910b-ubuntu` 构建的 `v4.0` 镜像中，使用 `vllm`（`0.23.0`）+ `vllm-ascend`（`0.23.1.dev23`）加载 `Qwen3-8B` 时，无论是否开启 `enforce_eager`，都会在 EngineCore 初始化 `profile_run()` 阶段报错退出：

- 图编译模式（`enforce_eager=False`）：在 `vllm_ascend/compilation/passes/norm_quant_fusion_pass.py:61`（`AddRMSNormQuantFusionPass`）触发；
- Eager 模式（`enforce_eager=True`）：在 `vllm_ascend/ops/layernorm.py:73`（`AscendRMSNorm.forward_oot`）触发；

报错一致：

```text
RuntimeError: aclnnAddRmsNormBias or aclnnAddRmsNormBiasGetWorkspaceSize not in libopapi.so, or libopapi.so not found.
```

## 根因

1. `vllm-ascend` 的自定义算子 `torch.ops._C_ascend.npu_add_rms_norm_bias` 依赖符号 `aclnnAddRmsNormBias`，该符号不在系统 CANN 9.1.0 自带的 `/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libopapi.so` 中，而是在 `vllm-ascend` 源码编译产物目录的自定义算子包中：
   ```text
   /vllm-ascend/csrc/build/_CPack_Packages/Linux/External/cann-ops-transformer-custom_linux-aarch64.run/packages/vendors/custom_transformer/op_api/lib/libcust_opapi.so
   ```
2. 基础镜像 `quay.io/ascend/verl:latest-vllm-910b-ubuntu` 虽然已经编好了该 `custom_transformer` 算子包，但未导出 `ASCEND_CUSTOM_OPP_PATH`，也未将其 `op_api/lib` 加入 `LD_LIBRARY_PATH`，导致 CANN 运行时无法发现 `libcust_opapi.so` 与配套自定义算子 kernel。
3. 昇腾 NPU 上 vLLM 多进程默认为 `fork`，若父进程或扩展提前触碰过 CANN/NPU 上下文会触发 `Cannot re-initialize NPU in forked subprocess`，因此一并在镜像中固化 `VLLM_WORKER_MULTIPROC_METHOD=spawn`。

## 修复内容

1. **[`docker/Dockerfile.qwen4`](../docker/Dockerfile.qwen4)**（置于末尾 `WORKDIR /workspace` 之前，100% 命中前置 apt/pip/transformers 构建缓存）：
   - 单独一行导出 `ENV VLLM_ASCEND_CUSTOM_OPP=...`，再在下一条 `ENV` 中引用它（兼容调试机 legacy docker builder 变量展开）；
   - 以**追加方式**导出 `ASCEND_CUSTOM_OPP_PATH` 与 `LD_LIBRARY_PATH`（不覆盖基础镜像原有路径），并固化 `VLLM_WORKER_MULTIPROC_METHOD=spawn`；
   - 增加构建期纯静态校验（不导入 `torch_npu`，避免依赖宿主机 `libascend_hal.so`）：验证环境变量展开无残留字符，且当 `/vllm-ascend` 存在时 `libcust_opapi.so` 包含符号 `aclnnAddRmsNormBias`。
2. **[`scripts/corpus_inference/submit_corpus_npu.sh`](../scripts/corpus_inference/submit_corpus_npu.sh)**：
   - 将 `qwen4-35b`、`--backend vllm` 与 `--probe-vllm` 的默认镜像 tag 从 `v4.0` 切换为 `v4.1`。
3. **[`scripts/corpus_inference/run_corpus_npu.sh`](../scripts/corpus_inference/run_corpus_npu.sh)**：
   - 将 `VLLM_CACHE_ROOT` 默认指向容器本地 `${TMPDIR}/corpus_vllm_${JOB_SCOPE}`（防止 4 卡并行作业同时写共享 `.cache` 导致文件锁冲突）；
   - 保留 `ASCEND_CUSTOM_OPP_PATH` / `LD_LIBRARY_PATH` 的幂等运行时兜底（兼顾旧 `v4.0` 镜像及防止 `set_env.sh` 覆盖）。

## 验证结果

导出 `ASCEND_CUSTOM_OPP_PATH` 指向 `custom_transformer` 目录并将 `${VLLM_ASCEND_CUSTOM_OPP}/op_api/lib` 追加到 `LD_LIBRARY_PATH` 后，在昇腾 910B 上使用 `Qwen3-8B` + 动态 LoRA，**Eager 模式**与**完整 `torch.compile` + ACLGraph（`FULL_AND_PIECEWISE`）模式**均一次性通过 16 条真实 Schema 1115 样例验证（16/16 complete）。

## 构建与推送（切勿覆盖 `v4.0`）

由于计算节点会按 tag 缓存历史镜像（详见 [`npu_image_tag_pitfall.md`](./npu_image_tag_pitfall.md)），严禁覆盖 `v4.0`，使用新 tag `v4.1` 构建并推送：

```bash
IMAGE_TAG=v4.1 bash scripts/build_medicalner_qwen4_npu_image.sh --push
```
