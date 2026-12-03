#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上构建 MedicalNER-Qwen3 NPU 镜像。
#
# 注意：
#   - 根据 docs/npu_image_tag_pitfall.md，每次改动 Dockerfile/依赖后必须使用全新 IMAGE_TAG
#     （不要重复覆盖已有 tag，否则计算节点会沿用旧缓存）。
#   - 本脚本直接使用仓库内已修复的 docker/npu_flash_attn.py，不再用公共目录的旧 patch 覆盖它。
#
# 用法：
#   bash scripts/build_medicalner_qwen3_npu_image.sh              # 构建本地镜像（默认 v3.0）
#   bash scripts/build_medicalner_qwen3_npu_image.sh --push       # 构建并 push 到 hub.szaic.com
#   IMAGE_TAG=v3.1 bash scripts/build_medicalner_qwen3_npu_image.sh --push
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-v3.0}"
IMAGE_FULL="hub.szaic.com/sjtu/sjtu_${TEAM}-${IMAGE_NAME}:${IMAGE_TAG}"

FA_PATCH_FILE="${ROOT_DIR}/docker/npu_flash_attn.py"

PUSH=0
for arg in "$@"; do
    case "${arg}" in
        --push) PUSH=1 ;;
        -h|--help)
            sed -n '2,15p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "unknown arg: ${arg}" >&2
            exit 1
            ;;
    esac
done

echo "===== Build context ====="
echo "ROOT_DIR      : ${ROOT_DIR}"
echo "IMAGE_FULL    : ${IMAGE_FULL}"
echo "FA_PATCH_FILE : ${FA_PATCH_FILE}"
echo "PUSH          : ${PUSH}"
echo

if [[ ! -f "${FA_PATCH_FILE}" ]]; then
    echo "ERROR: ${FA_PATCH_FILE} not found in repo." >&2
    exit 1
fi
if ! grep -q "verify_and_patch_npu_sdpa" "${FA_PATCH_FILE}"; then
    echo "ERROR: ${FA_PATCH_FILE} does not look like the standalone verified NPU SDPA module." >&2
    exit 1
fi

echo "===== docker build ====="
docker build \
    -t "${IMAGE_FULL}" \
    -f "${ROOT_DIR}/docker/Dockerfile" \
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
