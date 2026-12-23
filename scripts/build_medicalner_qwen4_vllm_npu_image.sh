#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上构建 Qwen4-35B-A3B vLLM-Ascend 专用推理镜像（默认 v4.2）。
#
# 注意：
#   - 严禁覆盖历史 tag（v1.0 / v1.0-fix / v2.0 / v3.0 / v4.0 / v4.1），每次改动必须使用全新 IMAGE_TAG
#     （参见 docs/npu_image_tag_pitfall.md）。
#   - 默认基础镜像为已在调试机完成零权重自检的 quay.m.daocloud.io/ascend/vllm-ascend:qwen4-35b-a3b
#     （CANN 9.3.0.P253 / torch 2.10.0 / torch_npu 2.10.0.post7 / fla_npu / AscendQwen4ExpForConditionalGeneration）。
#
# 用法：
#   bash scripts/build_medicalner_qwen4_vllm_npu_image.sh              # 仅本地构建（默认 v4.2，约几秒）
#   bash scripts/build_medicalner_qwen4_vllm_npu_image.sh --push       # 构建并推送到 hub.szaic.com
#   IMAGE_TAG=v4.2-custom bash scripts/build_medicalner_qwen4_vllm_npu_image.sh --push
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v4.2}"
BASE_IMAGE="${BASE_IMAGE:-quay.m.daocloud.io/ascend/vllm-ascend:qwen4-35b-a3b}"

PUSH=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --push)
            PUSH=1
            shift
            ;;
        --image-tag)
            IMAGE_TAG="${2:?missing value for $1}"
            shift 2
            ;;
        --base-image)
            BASE_IMAGE="${2:?missing value for $1}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,15p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "unknown arg: $1" >&2
            exit 1
            ;;
    esac
done

case "${IMAGE_TAG}" in
    v1.0|v1.0-fix|v2.0|v3.0|v4.0|v4.1)
        echo "ERROR: Refusing to overwrite legacy/active image tag '${IMAGE_TAG}' (see docs/npu_image_tag_pitfall.md). Use a new tag such as v4.2." >&2
        exit 1
        ;;
esac

IMAGE_FULL="hub.szaic.com/sjtu/sjtu_${TEAM}-${IMAGE_NAME}:${IMAGE_TAG}"
DOCKERFILE_PATH="${ROOT_DIR}/docker/Dockerfile.qwen4-vllm"

echo "===== Qwen4 vLLM-Ascend NPU Image Build Context ====="
echo "ROOT_DIR   : ${ROOT_DIR}"
echo "DOCKERFILE : ${DOCKERFILE_PATH}"
echo "BASE_IMAGE : ${BASE_IMAGE}"
echo "IMAGE_FULL : ${IMAGE_FULL}"
echo "PUSH       : ${PUSH}"
echo

if [[ ! -f "${DOCKERFILE_PATH}" ]]; then
    echo "ERROR: ${DOCKERFILE_PATH} not found." >&2
    exit 1
fi

echo "===== docker build ====="
docker build \
    --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
    -t "${IMAGE_FULL}" \
    -f "${DOCKERFILE_PATH}" \
    "${ROOT_DIR}/docker"

echo
echo "===== docker images ====="
docker images "${IMAGE_FULL}" || true

if [[ -z "$(docker images -q "${IMAGE_FULL}")" ]]; then
    echo "ERROR: docker build did not produce ${IMAGE_FULL}; aborting." >&2
    exit 1
fi

if [[ "${PUSH}" -eq 1 ]]; then
    echo
    echo "===== docker push ====="
    docker push "${IMAGE_FULL}"
fi

echo
echo "done. image = ${IMAGE_FULL}"
