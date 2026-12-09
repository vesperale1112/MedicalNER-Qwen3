#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 队列提交
# Qwen4-35B-A3B Schema 1115 两阶段 4×/8× 910B（64GB HBM）BF16 LoRA 分布式训练任务。
#
# 用法示例：
#   # 1. 仅打印 vc submit 命令（不实际提交）
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --dry-run
#
#   # 2. 快速预检（环境、Qwen4Moe 类、GDN NPU 补丁测速、grouped_mm 探测、防注入模板一致性与全量长度审计）
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --preflight-only
#
#   # 3. 4 卡冒烟测试（默认 FSDP FULL_SHARD BF16 + loss_chunk_size=512）
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --smoke-only
#
#   # 4. 4 卡冒烟 + PLE CPU 卸载（若 4×64GB 出现 Layer-2 PLE 显存紧张）
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --smoke-only --ple-cpu-offload
#
#   # 5. 分开并行提交 entities 与 relations 两个独立 4 卡作业
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --stage entities --skip-smoke
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --stage relations --skip-smoke
#
#   # 6. 备选策略与显存兜底（FSDP CPU offload / DeepSpeed ZeRO-3 / 8 卡扩容 / eager 算子兜底）
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --ple-cpu-offload --experts-impl eager
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --fsdp-offload
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --strategy deepspeed --ds-offload
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/submit_qwen4_35b_npu.sh --npu-count 8 --stage relations --skip-smoke
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${EXP_DIR}/../.." && pwd)}"

QUEUE="${QUEUE:-pdgpu-sjtu-ai}"
TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v4.0}"
IMAGE_FULL="${IMAGE_FULL:-}"

# 严格遵循交大昇腾队列 1:20:120 资源配比（默认 4 卡 -> -g 4 -c 80 -m 480G；8 卡 -> -g 8 -c 160 -m 960G）
NPU_COUNT="${NPU_COUNT:-4}"
CPU_COUNT="${CPU_COUNT:-}"
MEM_LIMIT="${MEM_LIMIT:-}"

BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B}"
DATA_DIR="${DATA_DIR:-data/schema1115_two_stage/merged_with_gpt62_1000}"
STAGE="${STAGE:-both}"
STRATEGY="${STRATEGY:-fsdp}"
FSDP_OFFLOAD="${FSDP_OFFLOAD:-0}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-auto}"
DS_OFFLOAD="${DS_OFFLOAD:-0}"
DS_PARAM_OFFLOAD="${DS_PARAM_OFFLOAD:-0}"
LR="${LR:-5e-5}"
EPOCHS="${EPOCHS:-2}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-}"
MAX_LENGTH="${MAX_LENGTH:-5600}"
LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-512}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
EXPERTS_IMPL="${EXPERTS_IMPL:-auto}"
MODEL_LOADER="${MODEL_LOADER:-auto}"
PROMPT_ENCODING_MODE="${PROMPT_ENCODING_MODE:-auto}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-off}"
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
        --fsdp-offload)
            FSDP_OFFLOAD=1
            shift
            ;;
        --ple-cpu-offload)
            PLE_CPU_OFFLOAD=1
            shift
            ;;
        --no-ple-cpu-offload)
            PLE_CPU_OFFLOAD=0
            shift
            ;;
        --ds-offload)
            DS_OFFLOAD=1
            shift
            ;;
        --ds-param-offload)
            DS_PARAM_OFFLOAD=1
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
        --lora-rank)
            LORA_RANK="${2:?missing value for $1}"
            shift 2
            ;;
        --lora-alpha)
            LORA_ALPHA="${2:?missing value for $1}"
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
        --experts-impl|--experts-implementation)
            EXPERTS_IMPL="${2:?missing value for $1}"
            shift 2
            ;;
        --model-loader)
            MODEL_LOADER="${2:?missing value for $1}"
            shift 2
            ;;
        --prompt-encoding-mode)
            PROMPT_ENCODING_MODE="${2:?missing value for $1}"
            shift 2
            ;;
        --npu-fast-delta-rule)
            NPU_FAST_DELTA_RULE="${2:?missing value for $1}"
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
            sed -n '2,26p' "${BASH_SOURCE[0]}"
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
    fsdp|deepspeed) ;;
    *)
        echo "ERROR: invalid --strategy '${STRATEGY}' (expected fsdp|deepspeed)" >&2
        exit 1
        ;;
esac

if [[ "${PLE_CPU_OFFLOAD}" == "auto" ]]; then
    if [[ "${STRATEGY}" == "fsdp" ]]; then
        PLE_CPU_OFFLOAD=1
    else
        PLE_CPU_OFFLOAD=0
    fi
fi

if [[ "${STRATEGY}" == "deepspeed" && "${PLE_CPU_OFFLOAD}" == "1" ]]; then
    echo "ERROR: --ple-cpu-offload requires --strategy fsdp" >&2
    exit 1
fi
if [[ "${STRATEGY}" == "deepspeed" && "${FSDP_OFFLOAD}" == "1" ]]; then
    echo "ERROR: --fsdp-offload cannot be combined with --strategy deepspeed" >&2
    exit 1
fi
if [[ "${STRATEGY}" == "fsdp" && ( "${DS_OFFLOAD}" == "1" || "${DS_PARAM_OFFLOAD}" == "1" ) ]]; then
    echo "ERROR: --ds-offload / --ds-param-offload cannot be combined with --strategy fsdp" >&2
    exit 1
fi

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
RESOLVED_OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/qwen4_35b_schema1115_two_stage${TAG}}"

LOG_DIR="${PROJECT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
# slurm.pl 风格日志路径必须包含 JOB
LOG_PATTERN="${LOG_DIR}/qwen4_35b_${STAGE}${MODE_TAG}${TAG}_${STAMP}.JOB.log"
LOG_ACTUAL="${LOG_DIR}/qwen4_35b_${STAGE}${MODE_TAG}${TAG}_${STAMP}.1.log"

INNER_ENV="STAGE='${STAGE}' STRATEGY='${STRATEGY}' FSDP_OFFLOAD='${FSDP_OFFLOAD}' PLE_CPU_OFFLOAD='${PLE_CPU_OFFLOAD}' DS_OFFLOAD='${DS_OFFLOAD}' DS_PARAM_OFFLOAD='${DS_PARAM_OFFLOAD}' NPU_COUNT='${NPU_COUNT}' LR='${LR}' EPOCHS='${EPOCHS}' LORA_RANK='${LORA_RANK}' LORA_ALPHA='${LORA_ALPHA}' BATCH_SIZE='${BATCH_SIZE}' GRAD_ACCUM='${GRAD_ACCUM}' MAX_LENGTH='${MAX_LENGTH}' LOSS_CHUNK_SIZE='${LOSS_CHUNK_SIZE}' ATTN_IMPL='${ATTN_IMPL}' EXPERTS_IMPL='${EXPERTS_IMPL}' MODEL_LOADER='${MODEL_LOADER}' PROMPT_ENCODING_MODE='${PROMPT_ENCODING_MODE}' NPU_FAST_DELTA_RULE='${NPU_FAST_DELTA_RULE}' SMOKE_ONLY='${SMOKE_ONLY}' SKIP_SMOKE='${SKIP_SMOKE}' PREFLIGHT_ONLY='${PREFLIGHT_ONLY}' SKIP_PREFLIGHT='${SKIP_PREFLIGHT}' RESUME='${RESUME}' BASE_MODEL='${BASE_MODEL}' DATA_DIR='${DATA_DIR}' RUN_SUFFIX='${CLEAN_SUFFIX}'"
if [[ -n "${OUTPUT_ROOT}" ]]; then
    INNER_ENV="${INNER_ENV} OUTPUT_ROOT='${OUTPUT_ROOT}'"
fi
INNER_CMD="${INNER_ENV} bash '${PROJECT_DIR}/experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh'"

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

echo "===== vc submit summary (Qwen4-35B-A3B Schema 1115) ====="
echo "QUEUE           : ${QUEUE}"
echo "IMAGE           : ${IMAGE_FULL}"
echo "RESOURCES       : NPU=${NPU_COUNT}, CPU=${CPU_COUNT}, MEM=${MEM_LIMIT} (SJTU 1:20:120)"
echo "STAGE           : ${STAGE}"
echo "STRATEGY        : ${STRATEGY} (fsdp_offload=${FSDP_OFFLOAD}, ple_cpu_offload=${PLE_CPU_OFFLOAD}, ds_offload=${DS_OFFLOAD}, ds_param_offload=${DS_PARAM_OFFLOAD})"
echo "HYPERPARAMS     : lr=${LR}, epochs=${EPOCHS}, lora=r${LORA_RANK}/a${LORA_ALPHA}, bs=${BATCH_SIZE}, ga=${GRAD_ACCUM}, eff_batch=${EFFECTIVE_BATCH}, max_len=${MAX_LENGTH}"
echo "RUNTIME OPTIONS : loss_chunk_size=${LOSS_CHUNK_SIZE}, attn=${ATTN_IMPL}, experts=${EXPERTS_IMPL}, loader=${MODEL_LOADER}, prompt_enc=${PROMPT_ENCODING_MODE}, gdn_patch=${NPU_FAST_DELTA_RULE}"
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
