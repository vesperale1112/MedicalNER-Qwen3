#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 队列提交 KG40 推理与评测任务。
# 统一适配三套模型架构与镜像：
#   - qwen4-35b  : v4.0 镜像，默认 2× 910B（-g 2 -c 40 -m 240G，PLE CPU 卸载 + grouped_mm），串跑 LoRA + Base
#   - qwen38-27b : v3.0 镜像，默认 2× 910B（-g 2 -c 40 -m 240G，balanced + DeltaNet 补丁），串跑 LoRA + Base
#   - qwen3-8b   : v2.0 镜像，默认 1× 910B（-g 1 -c 20 -m 120G），向后兼容原 MedicalNER-Qwen3 LoRA
#
# 用法示例：
#   # 1. dry-run 核对完整提交命令
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --dry-run
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen38-27b --dry-run
#
#   # 2. 先跑 2 篇 smoke test 验证 2 卡显存、LoRA 指纹与 disable_adapter 切换
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --limit 2
#
#   # 3. 正式提交全量 40 篇（同作业串跑 LoRA + Base = 80 篇次，模型只加载一次，完成后自动评测与汇总）
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen38-27b
#
#   # 4. 若 Qwen4 在 2 卡下显存吃紧，一键扩容至 4 卡（自动按 1:20:120 申请 -g 4 -c 80 -m 480G）
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --npu-count 4
#
#   # 5. 单独只跑 LoRA 或只跑 Base，或切换 checkpoint
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --mode lora
#   bash benchmarks/inference/submit_kg40_npu.sh --profile qwen4-35b --mode base
#
#   # 6. 向后兼容旧版 Qwen3-8B LoRA 提交方式
#   bash benchmarks/inference/submit_kg40_npu.sh --suffix run2 --dry-run
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

QUEUE="${QUEUE:-pdgpu-sjtu-ai}"
TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-}"
IMAGE_FULL="${IMAGE_FULL:-}"

PROFILE="${PROFILE:-qwen3-8b}"
MODE="${MODE:-}"
NPU_COUNT="${NPU_COUNT:-}"
CPU_COUNT="${CPU_COUNT:-}"
MEM_LIMIT="${MEM_LIMIT:-}"

RUN_SUFFIX="${RUN_SUFFIX:-}"
BASE_MODEL="${BASE_MODEL:-}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-}"
RELATION_ADAPTER="${RELATION_ADAPTER:-}"
SCHEMA="${SCHEMA:-v3.1.0}"
PROMPT_STYLE="${PROMPT_STYLE:-}"
SHORT_CHARS="${SHORT_CHARS:-}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
EXPERTS_IMPL="${EXPERTS_IMPL:-}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-}"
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
        --profile)
            PROFILE="${2:?missing value for $1}"
            shift 2
            ;;
        --mode)
            MODE="${2:?missing value for $1}"
            shift 2
            ;;
        --npu-count)
            NPU_COUNT="${2:?missing value for $1}"
            shift 2
            ;;
        --image-tag)
            IMAGE_TAG="${2:?missing value for $1}"
            shift 2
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
        --suffix|--run-suffix)
            RUN_SUFFIX="${2:?missing value for $1}"
            shift 2
            ;;
        --schema)
            SCHEMA="${2:?missing value for $1}"
            shift 2
            ;;
        --prompt-style)
            PROMPT_STYLE="${2:?missing value for $1}"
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
        --experts-impl|--experts-implementation)
            EXPERTS_IMPL="${2:?missing value for $1}"
            shift 2
            ;;
        --ple-cpu-offload)
            PLE_CPU_OFFLOAD=1
            shift
            ;;
        --no-ple-cpu-offload)
            PLE_CPU_OFFLOAD=0
            shift
            ;;
        --npu-fast-delta-rule)
            NPU_FAST_DELTA_RULE=1
            shift
            ;;
        --no-npu-fast-delta-rule)
            NPU_FAST_DELTA_RULE=0
            shift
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
            sed -n '2,29p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${PROFILE,,}" in
    qwen3|qwen3-8b|qwen3_8b|medicalner)
        PROFILE="qwen3-8b"
        PROFILE_SLUG="qwen3_8b"
        DEFAULT_IMAGE_TAG="v2.0"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_MODE="lora"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B"
        DEFAULT_ENTITY_ADAPTER="models/medicalner-lora/adapters/entity_short_complete_lr1e4_r16_e2"
        DEFAULT_RELATION_ADAPTER="models/medicalner-lora/adapters/relation_short_canonical_complete_lr1e4_r16_e2"
        DEFAULT_PROMPT_STYLE="legacy"
        DEFAULT_SHORT_CHARS="2400"
        DEFAULT_WINDOW_OVERLAP=""
        DEFAULT_BATCH_SIZE="4"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_PLE_CPU_OFFLOAD="0"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        LORA_STEM="kg40_medicalner_lora"
        BASE_STEM="kg40_qwen3_8b_base"
        ;;
    qwen3-8b-v2-ep1|qwen3_8b_v2_ep1|qwen3-8b-1115-v2-ep1|qwen3-8b-v2-fixed-ep1)
        PROFILE="qwen3-8b-v2-ep1"
        PROFILE_SLUG="qwen3_8b_v2_ep1"
        DEFAULT_IMAGE_TAG="v3.0"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_MODE="lora"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B"
        DEFAULT_ENTITY_ADAPTER="outputs/imported_adapters/qwen3_8b_schema1115_v2_fixed_ep1/entities"
        DEFAULT_RELATION_ADAPTER="outputs/imported_adapters/qwen3_8b_schema1115_v2_fixed_ep1/relations"
        DEFAULT_PROMPT_STYLE="schema1115"
        DEFAULT_SHORT_CHARS="3200"
        DEFAULT_WINDOW_OVERLAP="600"
        DEFAULT_BATCH_SIZE="4"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_PLE_CPU_OFFLOAD="0"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        LORA_STEM="kg40_qwen3_8b_schema1115_v2_fixed_ep1"
        BASE_STEM="kg40_qwen3_8b_base"
        ;;
    qwen3-8b-v2|qwen3-8b-v2-ep2|qwen3_8b_v2_ep2|qwen3-8b-1115-v2|qwen3-8b-1115-v2-ep2|qwen3-8b-v2-fixed-ep2)
        PROFILE="qwen3-8b-v2-ep2"
        PROFILE_SLUG="qwen3_8b_v2_ep2"
        DEFAULT_IMAGE_TAG="v3.0"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_MODE="lora"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B"
        DEFAULT_ENTITY_ADAPTER="outputs/imported_adapters/qwen3_8b_schema1115_v2_fixed_ep2/entities"
        DEFAULT_RELATION_ADAPTER="outputs/imported_adapters/qwen3_8b_schema1115_v2_fixed_ep2/relations"
        DEFAULT_PROMPT_STYLE="schema1115"
        DEFAULT_SHORT_CHARS="3200"
        DEFAULT_WINDOW_OVERLAP="600"
        DEFAULT_BATCH_SIZE="4"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_PLE_CPU_OFFLOAD="0"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        LORA_STEM="kg40_qwen3_8b_schema1115_v2_fixed_ep2"
        BASE_STEM="kg40_qwen3_8b_base"
        ;;
    qwen35-9b-ep1|qwen35_9b_ep1|qwen3.5-9b-ep1|qwen35-ep1)
        PROFILE="qwen35-9b-ep1"
        PROFILE_SLUG="qwen35_9b_ep1"
        DEFAULT_IMAGE_TAG="v3.0"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_MODE="lora"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.5-9B"
        DEFAULT_ENTITY_ADAPTER="outputs/imported_adapters/qwen35_9b_schema1115_v2_ep1/entities"
        DEFAULT_RELATION_ADAPTER="outputs/imported_adapters/qwen35_9b_schema1115_v2_ep1/relations"
        DEFAULT_PROMPT_STYLE="schema1115"
        DEFAULT_SHORT_CHARS="3200"
        DEFAULT_WINDOW_OVERLAP="600"
        DEFAULT_BATCH_SIZE="2"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_PLE_CPU_OFFLOAD="0"
        DEFAULT_NPU_FAST_DELTA_RULE="1"
        LORA_STEM="kg40_qwen35_9b_schema1115_v2_ep1"
        BASE_STEM="kg40_qwen35_9b_base"
        ;;
    qwen35|qwen3.5|qwen35-9b|qwen3.5-9b|qwen35-9b-ep2|qwen35_9b_ep2|qwen3.5-9b-ep2|qwen35-ep2)
        PROFILE="qwen35-9b-ep2"
        PROFILE_SLUG="qwen35_9b_ep2"
        DEFAULT_IMAGE_TAG="v3.0"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_MODE="lora"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.5-9B"
        DEFAULT_ENTITY_ADAPTER="outputs/imported_adapters/qwen35_9b_schema1115_v2_ep2/entities"
        DEFAULT_RELATION_ADAPTER="outputs/imported_adapters/qwen35_9b_schema1115_v2_ep2/relations"
        DEFAULT_PROMPT_STYLE="schema1115"
        DEFAULT_SHORT_CHARS="3200"
        DEFAULT_WINDOW_OVERLAP="600"
        DEFAULT_BATCH_SIZE="2"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_PLE_CPU_OFFLOAD="0"
        DEFAULT_NPU_FAST_DELTA_RULE="1"
        LORA_STEM="kg40_qwen35_9b_schema1115_v2_ep2"
        BASE_STEM="kg40_qwen35_9b_base"
        ;;
    qwen38|qwen3.8|qwen3.8-27b|qwen38-27b|qwen38_27b)
        PROFILE="qwen38-27b"
        PROFILE_SLUG="qwen38_27b"
        DEFAULT_IMAGE_TAG="v3.0"
        DEFAULT_NPU_COUNT="2"
        DEFAULT_MODE="both"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen38_27b_schema1115_two_stage/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen38_27b_schema1115_two_stage/relations"
        DEFAULT_PROMPT_STYLE="schema1115"
        DEFAULT_SHORT_CHARS="3200"
        DEFAULT_WINDOW_OVERLAP="600"
        DEFAULT_BATCH_SIZE="2"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_PLE_CPU_OFFLOAD="0"
        DEFAULT_NPU_FAST_DELTA_RULE="1"
        LORA_STEM="kg40_qwen38_27b_two_stage_lora"
        BASE_STEM="kg40_qwen38_27b_base"
        ;;
    qwen4|qwen4-35b|qwen4_35b|qwen4-35b-a3b|qwen4_35b_a3b)
        PROFILE="qwen4-35b"
        PROFILE_SLUG="qwen4_35b"
        DEFAULT_IMAGE_TAG="v4.0"
        DEFAULT_NPU_COUNT="2"
        DEFAULT_MODE="both"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen4_35b_schema1115_two_stage/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen4_35b_schema1115_two_stage/relations"
        DEFAULT_PROMPT_STYLE="schema1115"
        DEFAULT_SHORT_CHARS="3200"
        DEFAULT_WINDOW_OVERLAP="600"
        DEFAULT_BATCH_SIZE="2"
        DEFAULT_EXPERTS_IMPL="grouped_mm"
        DEFAULT_PLE_CPU_OFFLOAD="1"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        LORA_STEM="kg40_qwen4_35b_two_stage_lora"
        BASE_STEM="kg40_qwen4_35b_base"
        ;;
    *)
        echo "ERROR: unknown --profile '${PROFILE}' (expected qwen3-8b|qwen3-8b-v2-ep1|qwen3-8b-v2-ep2|qwen35-9b-ep1|qwen35-9b-ep2|qwen38-27b|qwen4-35b)" >&2
        exit 1
        ;;
esac

IMAGE_TAG="${IMAGE_TAG:-${DEFAULT_IMAGE_TAG}}"
NPU_COUNT="${NPU_COUNT:-${DEFAULT_NPU_COUNT}}"
MODE="${MODE:-${DEFAULT_MODE}}"
BASE_MODEL="${BASE_MODEL:-${DEFAULT_BASE_MODEL}}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-${DEFAULT_ENTITY_ADAPTER}}"
RELATION_ADAPTER="${RELATION_ADAPTER:-${DEFAULT_RELATION_ADAPTER}}"
PROMPT_STYLE="${PROMPT_STYLE:-${DEFAULT_PROMPT_STYLE}}"
SHORT_CHARS="${SHORT_CHARS:-${DEFAULT_SHORT_CHARS}}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-${DEFAULT_WINDOW_OVERLAP}}"
BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BATCH_SIZE}}"
EXPERTS_IMPL="${EXPERTS_IMPL:-${DEFAULT_EXPERTS_IMPL}}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-${DEFAULT_PLE_CPU_OFFLOAD}}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-${DEFAULT_NPU_FAST_DELTA_RULE}}"

case "${MODE}" in
    lora|base|both) ;;
    *)
        echo "ERROR: invalid --mode '${MODE}' (expected lora|base|both)" >&2
        exit 1
        ;;
esac

if ! [[ "${NPU_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --npu-count must be a positive integer, got '${NPU_COUNT}'" >&2
    exit 1
fi

if [[ -z "${IMAGE_FULL}" ]]; then
    IMAGE_FULL="hub.szaic.com/sjtu/sjtu_${TEAM}-${IMAGE_NAME}:${IMAGE_TAG}"
fi
# 严格遵循交大昇腾队列 1:20:120 资源配比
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

LOG_DIR="${PROJECT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
# slurm.pl 风格日志路径必须包含 JOB
LOG_PATTERN="${LOG_DIR}/kg40_${PROFILE_SLUG}_${MODE}${TAG}_${STAMP}.JOB.log"
LOG_ACTUAL="${LOG_DIR}/kg40_${PROFILE_SLUG}_${MODE}${TAG}_${STAMP}.1.log"

INNER_ENV="PROFILE='${PROFILE}' MODE='${MODE}' RUN_SUFFIX='${CLEAN_SUFFIX}' BASE_MODEL='${BASE_MODEL}' ENTITY_ADAPTER='${ENTITY_ADAPTER}' RELATION_ADAPTER='${RELATION_ADAPTER}' SCHEMA='${SCHEMA}' PROMPT_STYLE='${PROMPT_STYLE}' SHORT_CHARS='${SHORT_CHARS}' BATCH_SIZE='${BATCH_SIZE}' ATTN_IMPL='${ATTN_IMPL}' EXPERTS_IMPL='${EXPERTS_IMPL}' PLE_CPU_OFFLOAD='${PLE_CPU_OFFLOAD}' NPU_FAST_DELTA_RULE='${NPU_FAST_DELTA_RULE}' DO_SAMPLE='${DO_SAMPLE}' TEMPERATURE='${TEMPERATURE}' TOP_P='${TOP_P}' RESUME='${RESUME}' RUN_EVAL='${RUN_EVAL}'"
if [[ -n "${WINDOW_OVERLAP}" ]]; then
    INNER_ENV="${INNER_ENV} WINDOW_OVERLAP='${WINDOW_OVERLAP}'"
fi
if [[ -n "${SEED}" ]]; then
    INNER_ENV="${INNER_ENV} SEED='${SEED}'"
fi
if [[ -n "${LIMIT}" ]]; then
    INNER_ENV="${INNER_ENV} LIMIT='${LIMIT}'"
fi
INNER_CMD="${INNER_ENV} bash '${PROJECT_DIR}/benchmarks/inference/run_kg40_npu.sh'"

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

echo "===== vc submit summary (KG40 ${PROFILE} / mode=${MODE}) ====="
echo "QUEUE            : ${QUEUE}"
echo "IMAGE            : ${IMAGE_FULL}"
echo "RESOURCES        : NPU=${NPU_COUNT}, CPU=${CPU_COUNT}, MEM=${MEM_LIMIT} (SJTU 1:20:120)"
echo "PROFILE / MODE   : ${PROFILE} / ${MODE}"
echo "SCHEMA / STYLE   : ${SCHEMA} / ${PROMPT_STYLE} (window=${SHORT_CHARS}/${WINDOW_OVERLAP:-auto})"
echo "RUN_SUFFIX       : ${CLEAN_SUFFIX:-<default>}"
if [[ "${MODE}" == "lora" || "${MODE}" == "both" ]]; then
    echo "LORA_OUTPUT_JSON : benchmarks/predictions/${LORA_STEM}${TAG}.json"
    echo "LORA_EVAL_REPORT : benchmarks/result/${LORA_STEM}${TAG}_evaluation.md"
fi
if [[ "${MODE}" == "base" || "${MODE}" == "both" ]]; then
    echo "BASE_OUTPUT_JSON : benchmarks/predictions/${BASE_STEM}${TAG}.json"
    echo "BASE_EVAL_REPORT : benchmarks/result/${BASE_STEM}${TAG}_evaluation.md"
fi
echo "BASE_MODEL       : ${BASE_MODEL}"
if [[ "${MODE}" == "lora" || "${MODE}" == "both" ]]; then
    echo "ENTITY_ADAPTER   : ${ENTITY_ADAPTER}"
    echo "RELATION_ADAPTER : ${RELATION_ADAPTER}"
fi
echo "DECODING         : do_sample=${DO_SAMPLE} temp=${TEMPERATURE} top_p=${TOP_P} seed=${SEED:-<unset>}"
echo "RUNTIME OPTIONS  : bs=${BATCH_SIZE}, attn=${ATTN_IMPL}, experts=${EXPERTS_IMPL}, ple_offload=${PLE_CPU_OFFLOAD}, delta_rule=${NPU_FAST_DELTA_RULE}"
echo "PROJECT_DIR      : ${PROJECT_DIR}"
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
