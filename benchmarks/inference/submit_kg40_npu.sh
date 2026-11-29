#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 队列提交 40 篇推理任务。
#
# 支持通过 --suffix（或 RUN_SUFFIX）区分多次推理，自动为预测 JSON、run 目录、评测报告和日志文件加后缀：
#   bash benchmarks/inference/submit_kg40_npu.sh --suffix run2
#   bash benchmarks/inference/submit_kg40_npu.sh --suffix run3
#
# 如需让多轮推理产生随机采样差异（测多次推理一致性/稳定性），可加 --do-sample 和不同 --seed：
#   bash benchmarks/inference/submit_kg40_npu.sh --suffix run2 --do-sample --temperature 0.6 --top-p 0.9 --seed 102
#   bash benchmarks/inference/submit_kg40_npu.sh --suffix run3 --do-sample --temperature 0.6 --top-p 0.9 --seed 203
#
# 其他用法：
#   bash benchmarks/inference/submit_kg40_npu.sh --suffix run2 --dry-run   # 仅打印提交命令
#   LIMIT=2 bash benchmarks/inference/submit_kg40_npu.sh --suffix test     # 2 篇 smoke test
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

QUEUE="${QUEUE:-pdgpu-sjtu-ai}"
TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v2.0}"
IMAGE_FULL="${IMAGE_FULL:-hub.szaic.com/sjtu/sjtu_${TEAM}-${IMAGE_NAME}:${IMAGE_TAG}}"

# 严格遵循交大昇腾队列 1:20:120 资源配比
NPU_COUNT="${NPU_COUNT:-1}"
CPU_COUNT="${CPU_COUNT:-20}"
MEM_LIMIT="${MEM_LIMIT:-120G}"

RUN_SUFFIX="${RUN_SUFFIX:-}"
BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B}"
SCHEMA="${SCHEMA:-v3.1.0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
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
        --schema)
            SCHEMA="${2:?missing value for $1}"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="${2:?missing value for $1}"
            shift 2
            ;;
        --limit)
            LIMIT="${2:?missing value for $1}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,15p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi

LOG_DIR="${PROJECT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
# slurm.pl 风格日志路径必须包含 JOB
LOG_PATTERN="${LOG_DIR}/kg40_infer${TAG}_${STAMP}.JOB.log"
LOG_ACTUAL="${LOG_DIR}/kg40_infer${TAG}_${STAMP}.1.log"

INNER_ENV="RUN_SUFFIX='${CLEAN_SUFFIX}' BASE_MODEL='${BASE_MODEL}' SCHEMA='${SCHEMA}' BATCH_SIZE='${BATCH_SIZE}' ATTN_IMPL='${ATTN_IMPL}' DO_SAMPLE='${DO_SAMPLE}' TEMPERATURE='${TEMPERATURE}' TOP_P='${TOP_P}' RESUME='${RESUME}' RUN_EVAL='${RUN_EVAL}'"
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

echo "===== vc submit summary ====="
echo "QUEUE       : ${QUEUE}"
echo "IMAGE       : ${IMAGE_FULL}"
echo "RESOURCES   : NPU=${NPU_COUNT}, CPU=${CPU_COUNT}, MEM=${MEM_LIMIT}"
echo "RUN_SUFFIX  : ${CLEAN_SUFFIX:-<default>}"
echo "OUTPUT_JSON : benchmarks/predictions/kg40_medicalner_lora${TAG}.json"
echo "EVAL_REPORT : benchmarks/result/kg40_medicalner_lora${TAG}_evaluation.md"
echo "DECODING    : do_sample=${DO_SAMPLE} temp=${TEMPERATURE} top_p=${TOP_P} seed=${SEED:-<unset>}"
echo "PROJECT_DIR : ${PROJECT_DIR}"
echo "BASE_MODEL  : ${BASE_MODEL}"
echo "LOG_FILE    : ${LOG_ACTUAL}"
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
