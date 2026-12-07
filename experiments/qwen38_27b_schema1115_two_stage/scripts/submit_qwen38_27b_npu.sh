#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 队列提交
# Qwen3.8-27B Schema 1115 两阶段 4× 910B（64GB HBM）BF16 LoRA 分布式训练任务。
#
# 用法示例：
#   # 1. 仅打印 vc submit 命令（不实际提交）
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --dry-run
#
#   # 2. 快速预检（环境、Qwen3.8 模板、SHA256、全量 tokenizer 长度审计）
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --preflight-only
#
#   # 3. 4 卡冒烟测试（entities + relations 各 2 steps）
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --smoke-only
#
#   # 4. 正式串行训练两阶段（默认 DeepSpeed ZeRO-3 BF16, lr=5e-5, epochs=2, eff_batch=8）
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage both
#
#   # 5. 分开并行提交 entities 与 relations 两个独立 4 卡作业
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage entities --skip-smoke
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --stage relations --skip-smoke
#
#   # 6. 显存兜底选项（ZeRO-3 CPU optimizer offload / chunked CE / FSDP）
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --ds-offload --loss-chunk-size 512
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh --strategy fsdp
#
#   # 7. 长序列稳定训练（推荐 relations 等含 >2048 token 样本的阶段加上 --attn-impl eager）
#   #    原因：CANN 8.2rc1 的 FlashAttentionScoreGrad (head_dim=256, GQA, sparse_mode=2) 在 >2048
#   #    非对齐长序列 + expandable_segments:True 下可能触发 AICore MTE 地址越界（0x800000 / 507015）。
#   #    Qwen3.8-27B 仅 16/64 层是 Full Attention（其余 48 层为 Gated DeltaNet 不受影响），
#   #    切 --attn-impl eager 数学完全等价、额外开销很小，配合 --loss-chunk-size 512 显存也更稳：
#   bash experiments/qwen38_27b_schema1115_two_stage/scripts/submit_qwen38_27b_npu.sh \
#       --stage relations --skip-preflight --skip-smoke --attn-impl eager --loss-chunk-size 512
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${EXP_DIR}/../.." && pwd)}"

QUEUE="${QUEUE:-pdgpu-sjtu-ai}"
TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v3.0}"
IMAGE_FULL="${IMAGE_FULL:-}"

# 严格遵循交大昇腾队列 1:20:120 资源配比（默认 4 卡 -> -g 4 -c 80 -m 480G）
NPU_COUNT="${NPU_COUNT:-4}"
CPU_COUNT="${CPU_COUNT:-}"
MEM_LIMIT="${MEM_LIMIT:-}"

BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B}"
DATA_DIR="${DATA_DIR:-data/schema1115_two_stage/merged_with_gpt62_1000}"
STAGE="${STAGE:-both}"
STRATEGY="${STRATEGY:-deepspeed}"
DS_OFFLOAD="${DS_OFFLOAD:-0}"
LR="${LR:-5e-5}"
EPOCHS="${EPOCHS:-2}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-}"
MAX_LENGTH="${MAX_LENGTH:-5600}"
LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-0}"
# 注意：含 >2048 token 长样本（如 relations）建议传 --attn-impl eager 避开 CANN 8.2rc1 FlashAttentionScoreGrad 0x800000 越界
ATTN_IMPL="${ATTN_IMPL:-auto}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
RESUME="${RESUME:-0}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage)
            STAGE="${2:?missing value for $1}"
            shift 2
            ;;
        --smoke-only)
            SMOKE_ONLY=1
            shift
            ;;
        --skip-smoke)
            SKIP_SMOKE=1
            shift
            ;;
        --preflight-only)
            PREFLIGHT_ONLY=1
            shift
            ;;
        --skip-preflight)
            SKIP_PREFLIGHT=1
            shift
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --strategy)
            STRATEGY="${2:?missing value for $1}"
            shift 2
            ;;
        --ds-offload)
            DS_OFFLOAD=1
            shift
            ;;
        --npu-count)
            NPU_COUNT="${2:?missing value for $1}"
            shift 2
            ;;
        --lr|--learning-rate)
            LR="${2:?missing value for $1}"
            shift 2
            ;;
        --epochs)
            EPOCHS="${2:?missing value for $1}"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="${2:?missing value for $1}"
            shift 2
            ;;
        --grad-accum|--gradient-accumulation)
            GRAD_ACCUM="${2:?missing value for $1}"
            shift 2
            ;;
        --max-length)
            MAX_LENGTH="${2:?missing value for $1}"
            shift 2
            ;;
        --loss-chunk-size)
            LOSS_CHUNK_SIZE="${2:?missing value for $1}"
            shift 2
            ;;
        --attn-impl|--attn-implementation)
            ATTN_IMPL="${2:?missing value for $1}"
            shift 2
            ;;
        --base-model)
            BASE_MODEL="${2:?missing value for $1}"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="${2:?missing value for $1}"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="${2:?missing value for $1}"
            shift 2
            ;;
        --image-tag)
            IMAGE_TAG="${2:?missing value for $1}"
            shift 2
            ;;
        --suffix|--run-suffix)
            RUN_SUFFIX="${2:?missing value for $1}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,32p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${STAGE}" in
    both|entities|relations) ;;
    *)
        echo "ERROR: invalid --stage '${STAGE}' (expected both|entities|relations)" >&2
        exit 1
        ;;
esac

case "${STRATEGY}" in
    deepspeed|fsdp) ;;
    *)
        echo "ERROR: invalid --strategy '${STRATEGY}' (expected deepspeed|fsdp)" >&2
        exit 1
        ;;
esac

if ! [[ "${NPU_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --npu-count must be a positive integer, got '${NPU_COUNT}'" >&2
    exit 1
fi
if ! [[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --batch-size must be a positive integer, got '${BATCH_SIZE}'" >&2
    exit 1
fi

if [[ -z "${IMAGE_FULL}" ]]; then
    IMAGE_FULL="hub.szaic.com/sjtu/sjtu_${TEAM}-${IMAGE_NAME}:${IMAGE_TAG}"
fi
if [[ -z "${CPU_COUNT}" ]]; then
    CPU_COUNT=$((NPU_COUNT * 20))
fi
if [[ -z "${MEM_LIMIT}" ]]; then
    MEM_LIMIT="$((NPU_COUNT * 120))G"
fi
if [[ -z "${GRAD_ACCUM}" ]]; then
    DENOM=$((NPU_COUNT * BATCH_SIZE))
    GRAD_ACCUM=$((8 / DENOM))
    if [[ "${GRAD_ACCUM}" -lt 1 ]]; then
        GRAD_ACCUM=1
    fi
fi
EFFECTIVE_BATCH=$((NPU_COUNT * BATCH_SIZE * GRAD_ACCUM))

CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi
MODE_TAG=""
if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
    MODE_TAG="_preflight"
elif [[ "${SMOKE_ONLY}" == "1" ]]; then
    MODE_TAG="_smoke"
elif [[ "${RESUME}" == "1" ]]; then
    MODE_TAG="_resume"
fi
RESOLVED_OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/qwen38_27b_schema1115_two_stage${TAG}}"

LOG_DIR="${PROJECT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
# slurm.pl 风格日志路径必须包含 JOB
LOG_PATTERN="${LOG_DIR}/qwen38_27b_${STAGE}${MODE_TAG}${TAG}_${STAMP}.JOB.log"
LOG_ACTUAL="${LOG_DIR}/qwen38_27b_${STAGE}${MODE_TAG}${TAG}_${STAMP}.1.log"

INNER_ENV="STAGE='${STAGE}' STRATEGY='${STRATEGY}' DS_OFFLOAD='${DS_OFFLOAD}' NPU_COUNT='${NPU_COUNT}' LR='${LR}' EPOCHS='${EPOCHS}' BATCH_SIZE='${BATCH_SIZE}' GRAD_ACCUM='${GRAD_ACCUM}' MAX_LENGTH='${MAX_LENGTH}' LOSS_CHUNK_SIZE='${LOSS_CHUNK_SIZE}' ATTN_IMPL='${ATTN_IMPL}' SMOKE_ONLY='${SMOKE_ONLY}' SKIP_SMOKE='${SKIP_SMOKE}' PREFLIGHT_ONLY='${PREFLIGHT_ONLY}' SKIP_PREFLIGHT='${SKIP_PREFLIGHT}' RESUME='${RESUME}' BASE_MODEL='${BASE_MODEL}' DATA_DIR='${DATA_DIR}' RUN_SUFFIX='${CLEAN_SUFFIX}'"
if [[ -n "${OUTPUT_ROOT}" ]]; then
    INNER_ENV="${INNER_ENV} OUTPUT_ROOT='${OUTPUT_ROOT}'"
fi
INNER_CMD="${INNER_ENV} bash '${PROJECT_DIR}/experiments/qwen38_27b_schema1115_two_stage/scripts/run_qwen38_27b_npu.sh'"

CMD=(
    vc submit
    -p "${QUEUE}"
    -i "${IMAGE_FULL}"
    -g "${NPU_COUNT}"
    -c "${CPU_COUNT}"
    -m "${MEM_LIMIT}"
    "JOB=1:1" "${LOG_PATTERN}"
    --cmd "${INNER_CMD}"
)

echo "===== vc submit summary (Qwen3.8-27B Schema 1115) ====="
echo "QUEUE           : ${QUEUE}"
echo "IMAGE           : ${IMAGE_FULL}"
echo "RESOURCES       : NPU=${NPU_COUNT}, CPU=${CPU_COUNT}, MEM=${MEM_LIMIT} (SJTU 1:20:120)"
echo "STAGE           : ${STAGE}"
echo "STRATEGY        : ${STRATEGY} (ds_offload=${DS_OFFLOAD})"
echo "HYPERPARAMS     : lr=${LR}, epochs=${EPOCHS}, bs=${BATCH_SIZE}, ga=${GRAD_ACCUM}, eff_batch=${EFFECTIVE_BATCH}, max_len=${MAX_LENGTH}"
echo "MEMORY OPTIONS  : loss_chunk_size=${LOSS_CHUNK_SIZE}, attn_impl=${ATTN_IMPL}"
echo "FLAGS           : preflight_only=${PREFLIGHT_ONLY} skip_preflight=${SKIP_PREFLIGHT} smoke_only=${SMOKE_ONLY} skip_smoke=${SKIP_SMOKE} resume=${RESUME}"
echo "BASE_MODEL      : ${BASE_MODEL}"
echo "DATA_DIR        : ${DATA_DIR}"
echo "OUTPUT_ROOT     : ${RESOLVED_OUTPUT_ROOT}"
echo "PROJECT_DIR     : ${PROJECT_DIR}"
echo "LOG_FILE        : ${LOG_ACTUAL}"
echo "INNER_CMD       : ${INNER_CMD}"
echo
echo "Command:"
printf ' %q' "${CMD[@]}"
echo
echo

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Not submitted."
    exit 0
fi

mkdir -p "${LOG_DIR}"
"${CMD[@]}"

echo
echo "===== Monitor Commands ====="
echo "vc list"
echo "tail -f ${LOG_ACTUAL}"
echo "vc describe -j <JOBID>   # 若异常退出时查看最后日志"
