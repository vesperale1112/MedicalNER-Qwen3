#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 队列提交 40 篇推理任务。
#
# 前置步骤（首次构建/更新 Dockerfile 后执行一次，计算节点必须从 hub.szaic.com 拉取镜像）：
#   IMAGE_TAG=v2.0 bash scripts/build_medicalner_qwen3_npu_image.sh --push
#
# 用法：
#   bash benchmarks/inference/submit_kg40_npu.sh                 # 提交正式 40 篇推理 + 自动评测
#   bash benchmarks/inference/submit_kg40_npu.sh --dry-run       # 仅打印 vc submit 命令，不提交
#   LIMIT=2 bash benchmarks/inference/submit_kg40_npu.sh         # 提交 2 篇 smoke test
#   IMAGE_TAG=v2.1 BATCH_SIZE=2 bash benchmarks/inference/submit_kg40_npu.sh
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

BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B}"
SCHEMA="${SCHEMA:-v3.1.0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
RESUME="${RESUME:-1}"
LIMIT="${LIMIT:-}"
RUN_EVAL="${RUN_EVAL:-1}"

DRY_RUN=0
for arg in "$@"; do
    case "${arg}" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            sed -n '2,12p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            exit 1
            ;;
    esac
done

LOG_DIR="${PROJECT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
# slurm.pl 风格日志路径必须包含 JOB
LOG_PATTERN="${LOG_DIR}/kg40_infer_${STAMP}.JOB.log"
LOG_ACTUAL="${LOG_DIR}/kg40_infer_${STAMP}.1.log"

INNER_ENV="BASE_MODEL='${BASE_MODEL}' SCHEMA='${SCHEMA}' BATCH_SIZE='${BATCH_SIZE}' ATTN_IMPL='${ATTN_IMPL}' RESUME='${RESUME}' RUN_EVAL='${RUN_EVAL}'"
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
