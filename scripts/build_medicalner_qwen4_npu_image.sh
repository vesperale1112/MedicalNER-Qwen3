#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上构建 Qwen4-35B-A3B 专用 NPU 镜像（默认 v4.0）。
#
# 注意：
#   - 严禁覆盖历史 tag（v1.0 / v1.0-fix / v2.0 / v3.0），每次改动 Dockerfile.qwen4 / 依赖必须用全新 IMAGE_TAG
#     （参见 docs/npu_image_tag_pitfall.md）。
#   - 默认基础镜像为已验卡通过的 quay.io/ascend/verl:latest-vllm-910b-ubuntu
#     （Python 3.12.13 / CANN 9.1.0 / torch 2.10.0 / torch_npu 2.10.0.post4）。
#
# 用法：
#   bash scripts/build_medicalner_qwen4_npu_image.sh              # 构建本地镜像（默认 v4.0）
#   bash scripts/build_medicalner_qwen4_npu_image.sh --push       # 构建并推送到 hub.szaic.com
#   IMAGE_TAG=v4.0-cann851 bash scripts/build_medicalner_qwen4_npu_image.sh \
#       --base-image hub.szaic.com/sjtu/sjtu_wumengyue-shotawatanabe:qwen-vllm-ascend-0.18.0 --push
#   bash scripts/build_medicalner_qwen4_npu_image.sh --transformers-spec "git+https://github.com/huggingface/transformers.git@main" --push
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v4.0}"
BASE_IMAGE="${BASE_IMAGE:-quay.io/ascend/verl:latest-vllm-910b-ubuntu}"
TRANSFORMERS_SPEC="${TRANSFORMERS_SPEC:-}"
TRANSFORMERS_GIT_URL="${TRANSFORMERS_GIT_URL:-https://github.com/huggingface/transformers.git}"
TRANSFORMERS_GIT_REF="${TRANSFORMERS_GIT_REF:-main}"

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
        --transformers-spec)
            TRANSFORMERS_SPEC="${2:?missing value for $1}"
            shift 2
            ;;
        --transformers-git-url)
            TRANSFORMERS_GIT_URL="${2:?missing value for $1}"
            shift 2
            ;;
        --transformers-git-ref)
            TRANSFORMERS_GIT_REF="${2:?missing value for $1}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,17p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "unknown arg: $1" >&2
            exit 1
            ;;
    esac
done

case "${IMAGE_TAG}" in
    v1.0|v1.0-fix|v2.0|v3.0)
        echo "ERROR: Refusing to overwrite legacy/active image tag '${IMAGE_TAG}' (see docs/npu_image_tag_pitfall.md). Use a new tag such as v4.0." >&2
        exit 1
        ;;
esac

IMAGE_FULL="hub.szaic.com/sjtu/sjtu_${TEAM}-${IMAGE_NAME}:${IMAGE_TAG}"
DOCKERFILE_PATH="${ROOT_DIR}/docker/Dockerfile.qwen4"
FA_PATCH_FILE="${ROOT_DIR}/docker/npu_flash_attn.py"

echo "===== Qwen4 NPU Image Build Context ====="
echo "ROOT_DIR             : ${ROOT_DIR}"
echo "DOCKERFILE           : ${DOCKERFILE_PATH}"
echo "BASE_IMAGE           : ${BASE_IMAGE}"
echo "IMAGE_FULL           : ${IMAGE_FULL}"
echo "TRANSFORMERS_SPEC    : ${TRANSFORMERS_SPEC:-<auto: PyPI >=5.26.0 else GitHub>}"
echo "TRANSFORMERS_GIT_URL : ${TRANSFORMERS_GIT_URL}@${TRANSFORMERS_GIT_REF}"
echo "FA_PATCH_FILE        : ${FA_PATCH_FILE}"
echo "PUSH                 : ${PUSH}"
echo

if [[ ! -f "${DOCKERFILE_PATH}" ]]; then
    echo "ERROR: ${DOCKERFILE_PATH} not found." >&2
    exit 1
fi
if [[ ! -f "${FA_PATCH_FILE}" ]]; then
    echo "ERROR: ${FA_PATCH_FILE} not found in repo." >&2
    exit 1
fi
if ! grep -q "verify_and_patch_npu_sdpa" "${FA_PATCH_FILE}"; then
    echo "ERROR: ${FA_PATCH_FILE} does not look like the standalone verified NPU SDPA module." >&2
    exit 1
fi

BUILD_ARGS=(
    --build-arg "BASE_IMAGE=${BASE_IMAGE}"
    --build-arg "TRANSFORMERS_GIT_URL=${TRANSFORMERS_GIT_URL}"
    --build-arg "TRANSFORMERS_GIT_REF=${TRANSFORMERS_GIT_REF}"
)
if [[ -n "${TRANSFORMERS_SPEC}" ]]; then
    BUILD_ARGS+=(--build-arg "TRANSFORMERS_SPEC=${TRANSFORMERS_SPEC}")
fi

echo "===== docker build ====="
docker build \
    "${BUILD_ARGS[@]}" \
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
