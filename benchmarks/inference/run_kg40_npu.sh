#!/usr/bin/env bash
# 在昇腾 NPU 容器内部运行 40 篇 MedicalNER-Qwen3 两阶段推理（Schema v3.1.0）。
# 既可以在调试机容器（docker exec）里直接运行，也可以由 submit_kg40_npu.sh 通过 vc submit 调度执行。
#
# 支持一键区分多轮推理后缀（环境变量 RUN_SUFFIX 或命令行 --suffix）：
#   RUN_SUFFIX=run2 bash benchmarks/inference/run_kg40_npu.sh
#   bash benchmarks/inference/run_kg40_npu.sh --suffix run2
#   RUN_SUFFIX=run2 DO_SAMPLE=1 TEMPERATURE=0.6 TOP_P=0.9 SEED=102 bash benchmarks/inference/run_kg40_npu.sh
#
# 常用环境变量（均有默认值，按需覆盖）：
#   RUN_SUFFIX=""                  # 输出后缀（如 run2 / run3），自动区分 predictions、run_dir、result
#   BASE_MODEL=/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B
#   SCHEMA=v3.1.0                  # 可切 trained
#   BATCH_SIZE=4                   # 64GB NPU 默认 4；遇显存紧张可降为 2 或 1
#   ATTN_IMPL=auto                 # auto（先跑 NPU SDPA 数学自检）| sdpa | eager
#   DO_SAMPLE=0                    # 0=贪心解码（确定性）；1=开启随机采样用于多轮稳定性对比
#   TEMPERATURE=0.6                # DO_SAMPLE=1 时生效
#   TOP_P=0.9                      # DO_SAMPLE=1 时生效
#   SEED=""                        # 可选随机种子（如 102、203）
#   RESUME=1                       # 默认开启断点续跑（首次运行与中断恢复均适用）
#   LIMIT=""                       # 可选：只跑前 N 篇做 smoke test（自动追加 _smoke 后缀）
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

RUN_SUFFIX="${RUN_SUFFIX:-}"
BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2}"
RELATION_ADAPTER="${RELATION_ADAPTER:-models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2}"
INPUT_JSON="${INPUT_JSON:-benchmarks/datasets/kg_40/dhy_pilot.json}"
SCHEMA="${SCHEMA:-v3.1.0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
DEVICE="${DEVICE:-npu}"
DO_SAMPLE="${DO_SAMPLE:-0}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.9}"
SEED="${SEED:-}"
RESUME="${RESUME:-1}"
LIMIT="${LIMIT:-}"
RUN_EVAL="${RUN_EVAL:-1}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --suffix|--run-suffix)
            RUN_SUFFIX="${2:?missing value for $1}"
            shift 2
            ;;
        --do-sample)
            DO_SAMPLE=1
            shift
            ;;
        --temperature)
            TEMPERATURE="${2:?missing value for $1}"
            shift 2
            ;;
        --top-p)
            TOP_P="${2:?missing value for $1}"
            shift 2
            ;;
        --seed)
            SEED="${2:?missing value for $1}"
            shift 2
            ;;
        --limit)
            LIMIT="${2:?missing value for $1}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,24p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# 规范化后缀（去掉前导 _ 或 -）
CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi
if [[ -n "${LIMIT}" ]]; then
    TAG="${TAG}_smoke"
fi

OUTPUT_JSON="${OUTPUT_JSON:-benchmarks/predictions/kg40_medicalner_lora${TAG}.json}"
RUN_DIR="${RUN_DIR:-benchmarks/predictions/kg40_medicalner_lora${TAG}_run}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-benchmarks/result/kg40_medicalner_lora${TAG}_eval}"
EVAL_SUMMARY_MD="${EVAL_SUMMARY_MD:-benchmarks/result/kg40_medicalner_lora${TAG}_evaluation.md}"

echo "===== Runtime Info ====="
hostname
date
echo "PROJECT_DIR      : ${PROJECT_DIR}"
echo "RUN_SUFFIX       : ${CLEAN_SUFFIX:-<default>}"
echo "BASE_MODEL       : ${BASE_MODEL}"
echo "ENTITY_ADAPTER   : ${ENTITY_ADAPTER}"
echo "RELATION_ADAPTER : ${RELATION_ADAPTER}"
echo "INPUT_JSON       : ${INPUT_JSON}"
echo "OUTPUT_JSON      : ${OUTPUT_JSON}"
echo "RUN_DIR          : ${RUN_DIR}"
echo "EVAL_SUMMARY_MD  : ${EVAL_SUMMARY_MD}"
echo "SCHEMA           : ${SCHEMA}"
echo "DEVICE / ATTN    : ${DEVICE} / ${ATTN_IMPL}"
echo "BATCH_SIZE       : ${BATCH_SIZE}"
echo "DECODING         : do_sample=${DO_SAMPLE} temp=${TEMPERATURE} top_p=${TOP_P} seed=${SEED:-<unset>}"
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

if [[ -n "${CLEAN_SUFFIX}" ]]; then
    CMD+=(--run-suffix "${CLEAN_SUFFIX}")
fi
if [[ "${DO_SAMPLE}" == "1" ]]; then
    CMD+=(--do-sample --temperature "${TEMPERATURE}" --top-p "${TOP_P}")
fi
if [[ -n "${SEED}" ]]; then
    CMD+=(--seed "${SEED}")
fi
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
        --out-dir "${EVAL_OUT_DIR}" \
        --summary-md "${EVAL_SUMMARY_MD}"
    echo "===== Evaluation Finished ====="
    date
fi
