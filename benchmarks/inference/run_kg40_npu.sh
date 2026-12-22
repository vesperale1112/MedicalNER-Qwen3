#!/usr/bin/env bash
# 在昇腾 NPU 容器内部运行 40 篇 KG 两阶段推理与一致性评测（统一支持 Qwen3-8B / Qwen3.8-27B / Qwen4-35B-A3B）。
# 既可由 submit_kg40_npu.sh 通过 vc submit 调度执行，也可在调试机容器（docker exec）内直接运行。
#
# 用法示例：
#   bash benchmarks/inference/run_kg40_npu.sh --profile qwen4-35b                    # Qwen4 LoRA + Base 串跑 + 评测
#   bash benchmarks/inference/run_kg40_npu.sh --profile qwen38-27b                   # Qwen3.8 LoRA + Base 串跑 + 评测
#   bash benchmarks/inference/run_kg40_npu.sh --profile qwen4-35b --limit 2          # Qwen4 2篇 smoke test
#   bash benchmarks/inference/run_kg40_npu.sh --profile qwen38-27b --mode base       # 仅跑 Qwen3.8 纯基模
#   bash benchmarks/inference/run_kg40_npu.sh --suffix run2                          # 向后兼容 Qwen3-8B LoRA
#
# 常用参数 / 环境变量：
#   --profile qwen3-8b|qwen38-27b|qwen4-35b   模型配置（默认 qwen3-8b 以保持向后兼容）
#   --mode lora|base|both                     运行模式（qwen38-27b/qwen4-35b 默认 both 串跑；qwen3-8b 默认 lora）
#   --schema v3.1.0|schema1115|trained        推理 Schema（默认 v3.1.0）
#   --prompt-style legacy|schema1115          Prompt 头部风格（按 profile 自动匹配）
#   --short-chars INT / --window-overlap INT  切窗几何（qwen38/qwen4 默认 3200/600；qwen3-8b 默认 2400/400）
#   --batch-size INT                          单批窗口数（qwen38/qwen4 默认 2；qwen3-8b 默认 4；遇 OOM 自动拆批）
#   --attn-impl auto|sdpa|eager               注意力实现（默认 auto，先跑 NPU SDPA 数学自检）
#   --experts-impl auto|grouped_mm|eager      Qwen4 MoE 专家实现（qwen4-35b 默认 grouped_mm）
#   --ple-cpu-offload / --no-ple-cpu-offload  Qwen4 Layer-2 PLE CPU 卸载（qwen4-35b 默认开启）
#   --no-npu-fast-delta-rule                  禁用 Qwen3.8 Gated DeltaNet NPU 补丁
#   --base-model / --entity-adapter / --relation-adapter PATH
#   --suffix TAG                              输出后缀（自动区分 predictions/run_dir/result）
#   --limit N                                 只跑前 N 篇做冒烟（自动加 _smoke 后缀并跳过全量评测）
#   --no-resume / --no-eval                   禁用断点续跑 / 禁用自动评测
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${PROJECT_DIR}"

# 若基础镜像（如 v4.0 / verl-910b）未自动导出 Ascend CANN 环境变量，兜底加载 set_env.sh
if [[ -z "${ASCEND_TOOLKIT_HOME:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    for _ascend_env in /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [[ -f "${_ascend_env}" ]]; then
            set +u
            # shellcheck disable=SC1090
            source "${_ascend_env}"
            set -u
            break
        fi
    done
fi

# 缓存放共享存储，TMPDIR 与 Triton/Inductor 编译缓存必须留在容器本地 /tmp
KG_CACHE_ROOT="${KG_CACHE_ROOT:-${PROJECT_DIR}/.cache}"
export HF_HOME="${HF_HOME:-${KG_CACHE_ROOT}/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${KG_CACHE_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${KG_CACHE_ROOT}/matplotlib}"
export TMPDIR="${TMPDIR:-/tmp}"
JOB_SCOPE="${JobID:-${VC_JOB_ID:-pid$$}}"
export TRITON_HOME="${TRITON_HOME:-${TMPDIR}/kg40_triton_${JOB_SCOPE}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TRITON_HOME}/cache}"
export TRITON_DUMP_DIR="${TRITON_DUMP_DIR:-${TRITON_HOME}/dump}"
export TRITON_OVERRIDE_DIR="${TRITON_OVERRIDE_DIR:-${TRITON_HOME}/override}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR}/kg40_inductor_${JOB_SCOPE}}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${MPLCONFIGDIR}"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TRITON_DUMP_DIR}" "${TRITON_OVERRIDE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" 2>/dev/null || true

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

PROFILE="${PROFILE:-qwen3-8b}"
MODE="${MODE:-}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
BASE_MODEL="${BASE_MODEL:-}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-}"
RELATION_ADAPTER="${RELATION_ADAPTER:-}"
INPUT_JSON="${INPUT_JSON:-benchmarks/datasets/kg_40/dhy_pilot.json}"
SCHEMA="${SCHEMA:-v3.1.0}"
PROMPT_STYLE="${PROMPT_STYLE:-}"
SHORT_CHARS="${SHORT_CHARS:-}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
EXPERTS_IMPL="${EXPERTS_IMPL:-}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-}"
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
        --profile)
            PROFILE="${2:?missing value for $1}"
            shift 2
            ;;
        --mode)
            MODE="${2:?missing value for $1}"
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

case "${PROFILE,,}" in
    qwen3|qwen3-8b|qwen3_8b|medicalner)
        PROFILE="qwen3-8b"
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
        echo "[ERROR] Unknown --profile '${PROFILE}' (expected qwen3-8b|qwen3-8b-v2-ep1|qwen3-8b-v2-ep2|qwen35-9b-ep1|qwen35-9b-ep2|qwen38-27b|qwen4-35b)" >&2
        exit 1
        ;;
esac

MODE="${MODE:-${DEFAULT_MODE}}"
case "${MODE}" in
    lora|base|both) ;;
    *)
        echo "[ERROR] Invalid --mode '${MODE}' (expected lora|base|both)" >&2
        exit 1
        ;;
esac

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

# 规范化后缀（去掉前导 _ 或 -）
CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi
if [[ -n "${LIMIT}" ]]; then
    TAG="${TAG}_smoke"
fi

LORA_OUTPUT_JSON="${LORA_OUTPUT_JSON:-benchmarks/predictions/${LORA_STEM}${TAG}.json}"
LORA_RUN_DIR="${LORA_RUN_DIR:-benchmarks/predictions/${LORA_STEM}${TAG}_run}"
LORA_EVAL_OUT_DIR="${LORA_EVAL_OUT_DIR:-benchmarks/result/${LORA_STEM}${TAG}_eval}"
LORA_EVAL_SUMMARY_MD="${LORA_EVAL_SUMMARY_MD:-benchmarks/result/${LORA_STEM}${TAG}_evaluation.md}"

BASE_OUTPUT_JSON="${BASE_OUTPUT_JSON:-benchmarks/predictions/${BASE_STEM}${TAG}.json}"
BASE_RUN_DIR="${BASE_RUN_DIR:-benchmarks/predictions/${BASE_STEM}${TAG}_run}"
BASE_EVAL_OUT_DIR="${BASE_EVAL_OUT_DIR:-benchmarks/result/${BASE_STEM}${TAG}_eval}"
BASE_EVAL_SUMMARY_MD="${BASE_EVAL_SUMMARY_MD:-benchmarks/result/${BASE_STEM}${TAG}_evaluation.md}"

# 向后兼容单模式 OUTPUT_JSON / RUN_DIR 覆盖
if [[ "${MODE}" == "lora" && -n "${OUTPUT_JSON:-}" ]]; then
    LORA_OUTPUT_JSON="${OUTPUT_JSON}"
fi
if [[ "${MODE}" == "lora" && -n "${RUN_DIR:-}" ]]; then
    LORA_RUN_DIR="${RUN_DIR}"
fi
if [[ "${MODE}" == "base" && -n "${OUTPUT_JSON:-}" ]]; then
    BASE_OUTPUT_JSON="${OUTPUT_JSON}"
fi
if [[ "${MODE}" == "base" && -n "${RUN_DIR:-}" ]]; then
    BASE_RUN_DIR="${RUN_DIR}"
fi

echo "===== KG40 Inference Runtime Info (${PROFILE}) ====="
hostname
date
echo "PROJECT_DIR       : ${PROJECT_DIR}"
echo "PROFILE / MODE    : ${PROFILE} / ${MODE}"
echo "RUN_SUFFIX        : ${CLEAN_SUFFIX:-<default>}"
echo "BASE_MODEL        : ${BASE_MODEL}"
echo "ENTITY_ADAPTER    : ${ENTITY_ADAPTER}"
echo "RELATION_ADAPTER  : ${RELATION_ADAPTER}"
echo "INPUT_JSON        : ${INPUT_JSON}"
if [[ "${MODE}" == "lora" || "${MODE}" == "both" ]]; then
    echo "LORA_OUTPUT_JSON  : ${LORA_OUTPUT_JSON}"
    echo "LORA_EVAL_MD      : ${LORA_EVAL_SUMMARY_MD}"
fi
if [[ "${MODE}" == "base" || "${MODE}" == "both" ]]; then
    echo "BASE_OUTPUT_JSON  : ${BASE_OUTPUT_JSON}"
    echo "BASE_EVAL_MD      : ${BASE_EVAL_SUMMARY_MD}"
fi
echo "SCHEMA / STYLE    : ${SCHEMA} / ${PROMPT_STYLE}"
echo "WINDOW            : short_chars=${SHORT_CHARS}, overlap=${WINDOW_OVERLAP:-auto}"
echo "DEVICE / ATTN     : ${DEVICE} / ${ATTN_IMPL}"
echo "QWEN38 / QWEN4    : delta_rule=${NPU_FAST_DELTA_RULE}, ple_cpu_offload=${PLE_CPU_OFFLOAD}, experts=${EXPERTS_IMPL}"
echo "BATCH_SIZE        : ${BATCH_SIZE}"
echo "DECODING          : do_sample=${DO_SAMPLE} temp=${TEMPERATURE} top_p=${TOP_P} seed=${SEED:-<unset>}"
echo "RESUME / LIMIT    : ${RESUME} / ${LIMIT:-<all>}"
echo "TRITON_CACHE_DIR  : ${TRITON_CACHE_DIR}"
echo "ASCEND_VISIBLE    : ${ASCEND_VISIBLE_DEVICES:-<unset>}"
echo "ASCEND_RT_VISIBLE : ${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
which python3
python3 --version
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
for pkg in ("transformers", "peft", "accelerate", "safetensors", "tokenizers", "tiktoken"):
    try:
        print(f"{pkg}: {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg}: <not installed>")
PY

REQUIRED_FILES=("${BASE_MODEL}/config.json" "${INPUT_JSON}")
if [[ "${MODE}" == "lora" || "${MODE}" == "both" ]]; then
    REQUIRED_FILES+=(
        "${ENTITY_ADAPTER}/adapter_model.safetensors"
        "${ENTITY_ADAPTER}/training_manifest.json"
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
    python3 benchmarks/inference/run_semantic.py
    --profile "${PROFILE}"
    --mode "${MODE}"
    --input "${INPUT_JSON}"
    --base-model "${BASE_MODEL}"
    --entity-adapter "${ENTITY_ADAPTER}"
    --relation-adapter "${RELATION_ADAPTER}"
    --schema "${SCHEMA}"
    --prompt-style "${PROMPT_STYLE}"
    --entity-variant short_source
    --variant short_canonical
    --short-chars "${SHORT_CHARS}"
    --max-input-tokens 8192
    --max-new-tokens 4096
    --batch-size "${BATCH_SIZE}"
    --device "${DEVICE}"
    --attn-implementation "${ATTN_IMPL}"
    --experts-implementation "${EXPERTS_IMPL}"
)

if [[ -n "${WINDOW_OVERLAP}" ]]; then
    CMD+=(--window-overlap "${WINDOW_OVERLAP}")
fi
if [[ "${PLE_CPU_OFFLOAD}" == "1" ]]; then
    CMD+=(--ple-cpu-offload)
else
    CMD+=(--no-ple-cpu-offload)
fi
if [[ "${NPU_FAST_DELTA_RULE}" == "1" ]]; then
    CMD+=(--npu-fast-delta-rule)
else
    CMD+=(--no-npu-fast-delta-rule)
fi

if [[ "${MODE}" == "both" ]]; then
    CMD+=(
        --lora-output "${LORA_OUTPUT_JSON}"
        --lora-run-dir "${LORA_RUN_DIR}"
        --base-output "${BASE_OUTPUT_JSON}"
        --base-run-dir "${BASE_RUN_DIR}"
    )
elif [[ "${MODE}" == "lora" ]]; then
    CMD+=(--output "${LORA_OUTPUT_JSON}" --run-dir "${LORA_RUN_DIR}")
else
    CMD+=(--output "${BASE_OUTPUT_JSON}" --run-dir "${BASE_RUN_DIR}")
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

echo "===== Start Inference (${PROFILE}, mode=${MODE}) ====="
printf ' %q' "${CMD[@]}"
echo
"${CMD[@]}"

echo "===== Inference Finished ====="
date

CHECK_PRED_FILES=()
if [[ "${MODE}" == "lora" || "${MODE}" == "both" ]]; then
    CHECK_PRED_FILES+=("lora:${LORA_OUTPUT_JSON}")
fi
if [[ "${MODE}" == "base" || "${MODE}" == "both" ]]; then
    CHECK_PRED_FILES+=("base:${BASE_OUTPUT_JSON}")
fi

python3 - "${CHECK_PRED_FILES[@]}" <<'PY'
import json
import sys
from pathlib import Path

failed_passes = []
for item in sys.argv[1:]:
    label, raw_path = item.split(":", 1)
    path = Path(raw_path)
    if not path.is_file():
        print(f"[ERROR] Missing prediction file for {label}: {path}", file=sys.stderr)
        failed_passes.append(label)
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary") or {}
    total = int(summary.get("total_documents", 0))
    complete = int(summary.get("complete_documents", 0))
    ent_n = int(summary.get("total_entities", 0))
    rel_n = int(summary.get("total_relations", 0))
    print(f"[summary:{label}] complete={complete}/{total}, entities={ent_n}, relations={rel_n} ({path})")
    if total > 0 and complete == 0:
        sample_err = next(
            (r.get("error") for r in (data.get("records") or []) if r.get("error")),
            "unknown",
        )
        print(
            f"[ERROR] {label} pass produced 0/{total} complete documents (sample_error={sample_err!r}); "
            "aborting before evaluation to avoid overwriting benchmark tables with empty results.",
            file=sys.stderr,
        )
        failed_passes.append(label)
if failed_passes:
    sys.exit(1)
PY

if [[ -z "${LIMIT}" && "${RUN_EVAL}" == "1" ]]; then
    echo "===== Start Consistency Evaluation (Gold / Human / Codex / GPT) ====="
    if [[ "${MODE}" == "lora" || "${MODE}" == "both" ]]; then
        python3 benchmarks/inference/evaluate_kg40.py \
            --profile "${PROFILE}" \
            --mode lora \
            --predictions "${LORA_OUTPUT_JSON}" \
            --out-dir "${LORA_EVAL_OUT_DIR}" \
            --summary-md "${LORA_EVAL_SUMMARY_MD}"
    fi
    if [[ "${MODE}" == "base" || "${MODE}" == "both" ]]; then
        python3 benchmarks/inference/evaluate_kg40.py \
            --profile "${PROFILE}" \
            --mode base \
            --predictions "${BASE_OUTPUT_JSON}" \
            --out-dir "${BASE_EVAL_OUT_DIR}" \
            --summary-md "${BASE_EVAL_SUMMARY_MD}"
    fi
    if [[ -z "${CLEAN_SUFFIX}" ]]; then
        echo "===== Refresh Cross-Model Comparison Table ====="
        python3 benchmarks/inference/compare_kg40_models.py || true
    fi
    echo "===== Evaluation Finished ====="
    date
fi
