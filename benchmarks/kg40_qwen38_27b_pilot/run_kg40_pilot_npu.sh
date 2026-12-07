#!/usr/bin/env bash
# 在昇腾 2× 910B（64GB HBM）容器内运行 Qwen3.8-27B KG40 临时推理与一致性评测。
# 默认：阶段 1 使用已训练的 entities LoRA，阶段 2 使用原生 Qwen3.8-27B 底座（无 LoRA），
# Prompt 与校验先对齐 Schema v3.1.0，所有预测与评测产物均写入 benchmarks/kg40_qwen38_27b_pilot/ 下。
#
# 用法示例：
#   bash benchmarks/kg40_qwen38_27b_pilot/run_kg40_pilot_npu.sh                     # 40篇全量 + 自动评测
#   LIMIT=2 bash benchmarks/kg40_qwen38_27b_pilot/run_kg40_pilot_npu.sh             # 前2篇 smoke test
#   bash benchmarks/kg40_qwen38_27b_pilot/run_kg40_pilot_npu.sh --skip-relations    # 仅跑阶段1实体
#   bash benchmarks/kg40_qwen38_27b_pilot/run_kg40_pilot_npu.sh --suffix ep1 \
#       --entity-adapter outputs/qwen38_27b_schema1115_two_stage/entities/checkpoint-2038
#
# 常用环境变量 / CLI 参数：
#   --stage2-mode base|skip|adapter   阶段2模式（默认 base=原生Qwen3.8-27B底座；skip=跳过；adapter=关系LoRA）
#   --skip-relations                  等价于 --stage2-mode skip
#   --entity-adapter PATH             实体 LoRA 目录（默认 outputs/qwen38_27b_schema1115_two_stage/entities）
#   --relation-adapter PATH           关系 LoRA 目录（仅 --stage2-mode adapter 时需要）
#   --base-model PATH                 Qwen3.8-27B 底座路径
#   --schema v3.1.0|schema1115        推理 Schema（默认 v3.1.0）
#   --short-chars INT                 切窗字符长度（默认 3200，与训练一致）
#   --window-overlap INT              切窗重叠字符数（默认 600，与训练一致）
#   --batch-size INT                  单批窗口数（2×64GB NPU 默认 2）
#   --attn-impl auto|sdpa|eager       注意力后端（默认 auto，先跑 NPU SDPA 自检）
#   --suffix TAG                      输出后缀，自动区分预测/断点/评测文件
#   --limit N                         只跑前 N 篇做冒烟（自动加 _smoke 后缀并跳过全量评测）
#   --no-resume                       禁用断点续跑
#   --no-eval                         推理完成后不自动跑一致性评测
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PILOT_REL="benchmarks/kg40_qwen38_27b_pilot"
cd "${PROJECT_DIR}"

# 缓存放共享存储，TMPDIR 必须留在容器本地 /tmp（避开共享存储 .__dpc* 影子文件清理报错）
KG_CACHE_ROOT="${KG_CACHE_ROOT:-${PROJECT_DIR}/.cache}"
export HF_HOME="${HF_HOME:-${KG_CACHE_ROOT}/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${KG_CACHE_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${KG_CACHE_ROOT}/matplotlib}"
export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${MPLCONFIGDIR}"
mkdir -p "${TMPDIR}" 2>/dev/null || true

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

RUN_SUFFIX="${RUN_SUFFIX:-}"
BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-outputs/qwen38_27b_schema1115_two_stage/entities}"
RELATION_ADAPTER="${RELATION_ADAPTER:-}"
STAGE2_MODE="${STAGE2_MODE:-base}"
INPUT_JSON="${INPUT_JSON:-benchmarks/datasets/kg_40/dhy_pilot.json}"
SCHEMA="${SCHEMA:-v3.1.0}"
SHORT_CHARS="${SHORT_CHARS:-3200}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-600}"
BATCH_SIZE="${BATCH_SIZE:-2}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-1}"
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
        --device)
            DEVICE="${2:?missing value for $1}"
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
        -h|--help)
            sed -n '2,28p' "${BASH_SOURCE[0]}"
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
        echo "[ERROR] Invalid STAGE2_MODE='${STAGE2_MODE}' (expected base|skip|adapter)" >&2
        exit 1
        ;;
esac

CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi
if [[ -n "${LIMIT}" ]]; then
    TAG="${TAG}_smoke"
fi

OUTPUT_JSON="${OUTPUT_JSON:-${PILOT_REL}/predictions/${MODE_STEM}${TAG}.json}"
RUN_DIR="${RUN_DIR:-${PILOT_REL}/predictions/${MODE_STEM}${TAG}_run}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-${PILOT_REL}/result/${MODE_STEM}${TAG}_eval}"
EVAL_SUMMARY_MD="${EVAL_SUMMARY_MD:-${PILOT_REL}/result/${MODE_STEM}${TAG}_evaluation.md}"

echo "===== Qwen3.8-27B KG40 Pilot Runtime Info ====="
hostname
date
echo "PROJECT_DIR       : ${PROJECT_DIR}"
echo "PILOT_DIR         : ${PILOT_REL}"
echo "STAGE2_MODE       : ${STAGE2_MODE}"
echo "RUN_SUFFIX        : ${CLEAN_SUFFIX:-<default>}"
echo "BASE_MODEL        : ${BASE_MODEL}"
echo "ENTITY_ADAPTER    : ${ENTITY_ADAPTER}"
echo "RELATION_ADAPTER  : ${RELATION_ADAPTER:-<none>}"
echo "INPUT_JSON        : ${INPUT_JSON}"
echo "OUTPUT_JSON       : ${OUTPUT_JSON}"
echo "RUN_DIR           : ${RUN_DIR}"
echo "EVAL_SUMMARY_MD   : ${EVAL_SUMMARY_MD}"
echo "SCHEMA            : ${SCHEMA}"
echo "WINDOW            : short_chars=${SHORT_CHARS}, overlap=${WINDOW_OVERLAP}"
echo "DEVICE / ATTN     : ${DEVICE} / ${ATTN_IMPL} (npu_fast_delta_rule=${NPU_FAST_DELTA_RULE})"
echo "BATCH_SIZE        : ${BATCH_SIZE}"
echo "DECODING          : do_sample=${DO_SAMPLE} temp=${TEMPERATURE} top_p=${TOP_P} seed=${SEED:-<unset>}"
echo "RESUME / LIMIT    : ${RESUME} / ${LIMIT:-<all>}"
echo "ASCEND_VISIBLE    : ${ASCEND_VISIBLE_DEVICES:-<unset>}"
echo "ASCEND_RT_VISIBLE : ${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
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
    for i in range(torch_npu.npu.device_count()):
        try:
            free_b, total_b = torch.npu.mem_get_info(i)
            print(f"  npu:{i}: free={free_b/(1024**3):.2f} GiB / total={total_b/(1024**3):.2f} GiB")
        except Exception as exc:
            print(f"  npu:{i}: mem_get_info error: {exc}")
except Exception as exc:
    print("torch_npu import failed:", exc)
for pkg in ("transformers", "peft", "accelerate", "safetensors", "tokenizers"):
    try:
        print(f"{pkg}: {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg}: <not installed>")
PY

REQUIRED_FILES=(
    "${BASE_MODEL}/config.json"
    "${ENTITY_ADAPTER}/adapter_model.safetensors"
    "${ENTITY_ADAPTER}/training_manifest.json"
    "${INPUT_JSON}"
)
if [[ "${STAGE2_MODE}" == "adapter" ]]; then
    if [[ -z "${RELATION_ADAPTER}" ]]; then
        echo "[ERROR] STAGE2_MODE=adapter requires RELATION_ADAPTER" >&2
        exit 1
    fi
    REQUIRED_FILES+=(
        "${RELATION_ADAPTER}/adapter_model.safetensors"
        "${RELATION_ADAPTER}/training_manifest.json"
    )
fi

for path_check in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "${path_check}" ]]; then
        echo "[ERROR] Required file not found: ${path_check}" >&2
        exit 1
    fi
done

CMD=(
    python3 "${PILOT_REL}/run_pilot.py"
    --input "${INPUT_JSON}"
    --output "${OUTPUT_JSON}"
    --run-dir "${RUN_DIR}"
    --base-model "${BASE_MODEL}"
    --entity-adapter "${ENTITY_ADAPTER}"
    --stage2-mode "${STAGE2_MODE}"
    --schema "${SCHEMA}"
    --entity-variant short_source
    --variant short_canonical
    --short-chars "${SHORT_CHARS}"
    --window-overlap "${WINDOW_OVERLAP}"
    --max-input-tokens 8192
    --max-new-tokens 4096
    --batch-size "${BATCH_SIZE}"
    --device "${DEVICE}"
    --attn-implementation "${ATTN_IMPL}"
)

if [[ "${STAGE2_MODE}" == "adapter" ]]; then
    CMD+=(--relation-adapter "${RELATION_ADAPTER}")
fi
if [[ "${NPU_FAST_DELTA_RULE}" == "0" ]]; then
    CMD+=(--no-npu-fast-delta-rule)
fi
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

echo "===== Start Qwen3.8-27B Pilot Inference ====="
printf ' %q' "${CMD[@]}"
echo
"${CMD[@]}"

echo "===== Inference Finished ====="
date

if [[ -z "${LIMIT}" && "${RUN_EVAL}" == "1" ]]; then
    echo "===== Start Consistency Evaluation (Gold / Human / Codex / GPT) ====="
    python3 "${PILOT_REL}/evaluate_pilot.py" \
        --stage2-mode "${STAGE2_MODE}" \
        --predictions "${OUTPUT_JSON}" \
        --out-dir "${EVAL_OUT_DIR}" \
        --summary-md "${EVAL_SUMMARY_MD}"
    echo "===== Evaluation Finished ====="
    date
fi
