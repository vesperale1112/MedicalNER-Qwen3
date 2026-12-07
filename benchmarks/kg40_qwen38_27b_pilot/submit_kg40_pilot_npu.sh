#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 队列提交
# Qwen3.8-27B KG40 临时推理任务（默认 2 卡 NPU / 40 CPU / 240G MEM，使用 v3.0 镜像）。
# 所有脚本、日志、预测输出和评测报告均隔离在 benchmarks/kg40_qwen38_27b_pilot/ 目录内。
#
# 用法示例：
#   # 1. 先 dry-run 核对完整提交命令与路径
#   bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --dry-run
#
#   # 2. 前 2 篇 smoke test（强烈建议先跑一次快速验通 2 卡加载与双阶段输出）
#   bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --limit 2
#
#   # 3. 正式提交全量 40 篇推理 + 自动一致性评测（阶段1=实体LoRA，阶段2=原生Qwen3.8-27B底座）
#   bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh
#
#   # 4. 可选：仅跑阶段 1 实体（跳过阶段 2 关系）
#   bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --skip-relations
#
#   # 5. 可选：评测 ep1 checkpoint（checkpoint-2038）并自动加后缀区分
#   bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --suffix ep1 \
#       --entity-adapter outputs/qwen38_27b_schema1115_two_stage/entities/checkpoint-2038
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PILOT_REL="benchmarks/kg40_qwen38_27b_pilot"

QUEUE="${QUEUE:-pdgpu-sjtu-ai}"
TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v3.0}"
IMAGE_FULL="${IMAGE_FULL:-}"

# 严格遵循交大昇腾队列 1:20:120 资源配比（默认 2 卡 -> -g 2 -c 40 -m 240G）
NPU_COUNT="${NPU_COUNT:-2}"
CPU_COUNT="${CPU_COUNT:-}"
MEM_LIMIT="${MEM_LIMIT:-}"

RUN_SUFFIX="${RUN_SUFFIX:-}"
BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-outputs/qwen38_27b_schema1115_two_stage/entities}"
RELATION_ADAPTER="${RELATION_ADAPTER:-}"
STAGE2_MODE="${STAGE2_MODE:-base}"
SCHEMA="${SCHEMA:-v3.1.0}"
SHORT_CHARS="${SHORT_CHARS:-3200}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-600}"
BATCH_SIZE="${BATCH_SIZE:-2}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-1}"
DO_SAMPLE="${DO_SAMPLE:-0}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.9}"
SEED="${SEED:-}"
RESUME="${RESUME:-1}"
LIMIT="${LIMIT:-}"
RUN_EVAL="${RUN_EVAL:-1}"

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage2-mode)
            STAGE2_MODE="${2:?missing value for $1}"
            shift 2
            ;;
        --skip-relations)
            STAGE2_MODE="skip"
            shift
            ;;
        --base-model)
            BASE_MODEL="${2:?missing value for $1}"
            shift 2
            ;;
        --entity-adapter)
            ENTITY_ADAPTER="${2:?missing value for $1}"
            shift 2
            ;;
        --relation-adapter)
            RELATION_ADAPTER="${2:?missing value for $1}"
            shift 2
            ;;
        --schema)
            SCHEMA="${2:?missing value for $1}"
            shift 2
            ;;
        --short-chars)
            SHORT_CHARS="${2:?missing value for $1}"
            shift 2
            ;;
        --window-overlap)
            WINDOW_OVERLAP="${2:?missing value for $1}"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="${2:?missing value for $1}"
            shift 2
            ;;
        --attn-impl|--attn-implementation)
            ATTN_IMPL="${2:?missing value for $1}"
            shift 2
            ;;
        --no-npu-fast-delta-rule)
            NPU_FAST_DELTA_RULE=0
            shift
            ;;
        --npu-count)
            NPU_COUNT="${2:?missing value for $1}"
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
        --no-resume)
            RESUME=0
            shift
            ;;
        --no-eval)
            RUN_EVAL=0
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,23p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${STAGE2_MODE}" in
    base)
        MODE_STEM="kg40_qwen38_27b_ent_lora_rel_base"
        ;;
    skip)
        MODE_STEM="kg40_qwen38_27b_ent_lora_only"
        ;;
    adapter)
        MODE_STEM="kg40_qwen38_27b_two_stage_lora"
        ;;
    *)
        echo "ERROR: invalid --stage2-mode '${STAGE2_MODE}' (expected base|skip|adapter)" >&2
        exit 1
        ;;
esac

if ! [[ "${NPU_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --npu-count must be a positive integer, got '${NPU_COUNT}'" >&2
    exit 1
fi
if [[ "${STAGE2_MODE}" == "adapter" && -z "${RELATION_ADAPTER}" ]]; then
    echo "ERROR: --stage2-mode adapter requires --relation-adapter" >&2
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

CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi
if [[ -n "${LIMIT}" ]]; then
    TAG="${TAG}_smoke"
fi

LOG_DIR="${SCRIPT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
# slurm.pl 风格日志路径必须包含 JOB
LOG_PATTERN="${LOG_DIR}/${MODE_STEM}${TAG}_${STAMP}.JOB.log"
LOG_ACTUAL="${LOG_DIR}/${MODE_STEM}${TAG}_${STAMP}.1.log"

INNER_ENV="RUN_SUFFIX='${CLEAN_SUFFIX}' BASE_MODEL='${BASE_MODEL}' ENTITY_ADAPTER='${ENTITY_ADAPTER}' STAGE2_MODE='${STAGE2_MODE}' SCHEMA='${SCHEMA}' SHORT_CHARS='${SHORT_CHARS}' WINDOW_OVERLAP='${WINDOW_OVERLAP}' BATCH_SIZE='${BATCH_SIZE}' ATTN_IMPL='${ATTN_IMPL}' NPU_FAST_DELTA_RULE='${NPU_FAST_DELTA_RULE}' DO_SAMPLE='${DO_SAMPLE}' TEMPERATURE='${TEMPERATURE}' TOP_P='${TOP_P}' RESUME='${RESUME}' RUN_EVAL='${RUN_EVAL}'"
if [[ -n "${RELATION_ADAPTER}" ]]; then
    INNER_ENV="${INNER_ENV} RELATION_ADAPTER='${RELATION_ADAPTER}'"
fi
if [[ -n "${SEED}" ]]; then
    INNER_ENV="${INNER_ENV} SEED='${SEED}'"
fi
if [[ -n "${LIMIT}" ]]; then
    INNER_ENV="${INNER_ENV} LIMIT='${LIMIT}'"
fi
INNER_CMD="${INNER_ENV} bash '${PROJECT_DIR}/${PILOT_REL}/run_kg40_pilot_npu.sh'"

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

echo "===== vc submit summary (Qwen3.8-27B KG40 Pilot) ====="
echo "QUEUE            : ${QUEUE}"
echo "IMAGE            : ${IMAGE_FULL}"
echo "RESOURCES        : NPU=${NPU_COUNT}, CPU=${CPU_COUNT}, MEM=${MEM_LIMIT} (SJTU 1:20:120)"
echo "STAGE2_MODE      : ${STAGE2_MODE}"
echo "SCHEMA / WINDOW  : ${SCHEMA} / ${SHORT_CHARS}:${WINDOW_OVERLAP}"
echo "RUN_SUFFIX       : ${CLEAN_SUFFIX:-<default>}"
echo "OUTPUT_JSON      : ${PILOT_REL}/predictions/${MODE_STEM}${TAG}.json"
echo "EVAL_REPORT      : ${PILOT_REL}/result/${MODE_STEM}${TAG}_evaluation.md"
echo "BASE_MODEL       : ${BASE_MODEL}"
echo "ENTITY_ADAPTER   : ${ENTITY_ADAPTER}"
echo "RELATION_ADAPTER : ${RELATION_ADAPTER:-<none>}"
echo "DECODING         : do_sample=${DO_SAMPLE} temp=${TEMPERATURE} top_p=${TOP_P} seed=${SEED:-<unset>}"
echo "ATTN / DELTA     : attn=${ATTN_IMPL}, npu_fast_delta_rule=${NPU_FAST_DELTA_RULE}, bs=${BATCH_SIZE}"
echo "LOG_FILE         : ${LOG_ACTUAL}"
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
