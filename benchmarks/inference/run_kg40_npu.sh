#!/usr/bin/env bash
# 在昇腾 NPU 容器内部运行 40 篇 MedicalNER-Qwen3 两阶段推理（Schema v3.1.0）。
# 既可以在调试机容器（docker exec）里直接运行，也可以由 submit_kg40_npu.sh 通过 vc submit 调度执行。
#
# 常用环境变量（均有默认值，按需覆盖）：
#   BASE_MODEL=/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B
#   SCHEMA=v3.1.0                  # 可切 trained
#   BATCH_SIZE=4                   # 64GB NPU 默认 4；遇显存紧张可降为 2 或 1
#   ATTN_IMPL=auto                 # auto（先跑 NPU SDPA 数学自检）| sdpa | eager
#   RESUME=1                       # 默认开启断点续跑（首次运行与中断恢复均适用）
#   LIMIT=2                        # 可选：只跑前 N 篇做 smoke test（自动输出到 *_smoke.json）
#   RUN_EVAL=1                     # 全部 40 篇完成后自动跑人工/金标/Codex/GPT 一致性评测
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${PROJECT_DIR}"

# 缓存放共享存储，TMPDIR 保持在容器本地 /tmp（避开共享存储 .__dpc* 清理冲突）
KG_CACHE_ROOT="${KG_CACHE_ROOT:-${PROJECT_DIR}/.cache}"
export HF_HOME="${HF_HOME:-${KG_CACHE_ROOT}/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${KG_CACHE_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${KG_CACHE_ROOT}/matplotlib}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONNOUSERSITE=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${MPLCONFIGDIR}"
mkdir -p "${TMPDIR}" 2>/dev/null || true

BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2}"
RELATION_ADAPTER="${RELATION_ADAPTER:-models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2}"
INPUT_JSON="${INPUT_JSON:-benchmarks/datasets/kg_40/dhy_pilot.json}"
SCHEMA="${SCHEMA:-v3.1.0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
DEVICE="${DEVICE:-npu}"
RESUME="${RESUME:-1}"
LIMIT="${LIMIT:-}"
RUN_EVAL="${RUN_EVAL:-1}"

if [[ -n "${LIMIT}" ]]; then
    OUTPUT_JSON="${OUTPUT_JSON:-benchmarks/predictions/kg40_medicalner_lora_smoke.json}"
    RUN_DIR="${RUN_DIR:-benchmarks/predictions/kg40_medicalner_lora_smoke_run}"
else
    OUTPUT_JSON="${OUTPUT_JSON:-benchmarks/predictions/kg40_medicalner_lora.json}"
    RUN_DIR="${RUN_DIR:-benchmarks/predictions/kg40_medicalner_lora_run}"
fi

echo "===== Runtime Info ====="
hostname
date
echo "PROJECT_DIR      : ${PROJECT_DIR}"
echo "BASE_MODEL       : ${BASE_MODEL}"
echo "ENTITY_ADAPTER   : ${ENTITY_ADAPTER}"
echo "RELATION_ADAPTER : ${RELATION_ADAPTER}"
echo "INPUT_JSON       : ${INPUT_JSON}"
echo "OUTPUT_JSON      : ${OUTPUT_JSON}"
echo "RUN_DIR          : ${RUN_DIR}"
echo "SCHEMA           : ${SCHEMA}"
echo "DEVICE / ATTN    : ${DEVICE} / ${ATTN_IMPL}"
echo "BATCH_SIZE       : ${BATCH_SIZE}"
echo "RESUME / LIMIT   : ${RESUME} / ${LIMIT:-<all>}"
echo "ASCEND_VISIBLE_DEVICES    = ${ASCEND_VISIBLE_DEVICES:-<unset>}"
echo "ASCEND_RT_VISIBLE_DEVICES = ${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
which python3
npu-smi info || true

echo "===== Python / NPU / Package Check ====="
python3 - <<'PY'
import importlib.metadata as md
import torch

print("torch:", torch.__version__)
try:
    import torch_npu
    print("torch_npu:", getattr(torch_npu, "__version__", "unknown"))
    print("torch_npu.npu.device_count():", torch_npu.npu.device_count())
except Exception as exc:
    print("torch_npu import failed:", exc)
if hasattr(torch, "npu"):
    print("torch.npu.is_available():", torch.npu.is_available())
    print("torch.npu.device_count():", torch.npu.device_count())
for pkg in ("transformers", "peft", "accelerate", "safetensors", "tokenizers"):
    try:
        print(f"{pkg}: {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg}: <not installed>")
PY

for path_check in "${BASE_MODEL}/config.json" "${ENTITY_ADAPTER}/adapter_model.safetensors" "${RELATION_ADAPTER}/adapter_model.safetensors" "${INPUT_JSON}"; do
    if [[ ! -f "${path_check}" ]]; then
        echo "[ERROR] Required file not found: ${path_check}" >&2
        exit 1
    fi
done

CMD=(
    python3 benchmarks/inference/run_semantic.py
    --input "${INPUT_JSON}"
    --output "${OUTPUT_JSON}"
    --run-dir "${RUN_DIR}"
    --base-model "${BASE_MODEL}"
    --entity-adapter "${ENTITY_ADAPTER}"
    --relation-adapter "${RELATION_ADAPTER}"
    --schema "${SCHEMA}"
    --entity-variant short_source
    --variant short_canonical
    --short-chars 2400
    --max-input-tokens 8192
    --max-new-tokens 4096
    --batch-size "${BATCH_SIZE}"
    --device "${DEVICE}"
    --attn-implementation "${ATTN_IMPL}"
)

if [[ "${RESUME}" == "1" ]]; then
    CMD+=(--resume)
fi
if [[ -n "${LIMIT}" ]]; then
    CMD+=(--limit "${LIMIT}")
fi

echo "===== Start Inference ====="
printf ' %q' "${CMD[@]}"
echo
"${CMD[@]}"

echo "===== Inference Finished ====="
date

if [[ -z "${LIMIT}" && "${RUN_EVAL}" == "1" ]]; then
    echo "===== Start Consistency Evaluation (Human / Gold / Codex / GPT) ====="
    python3 benchmarks/inference/evaluate_kg40.py \
        --predictions "${OUTPUT_JSON}" \
        --out-dir benchmarks/result/kg40_medicalner_lora_eval \
        --summary-md benchmarks/result/kg40_medicalner_lora_evaluation.md
    echo "===== Evaluation Finished ====="
    date
fi
