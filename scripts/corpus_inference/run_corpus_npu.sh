#!/usr/bin/env bash
# 在昇腾 NPU 容器内运行大规模文献语料（~7万篇）Schema 1115 两阶段知识图谱抽取，或运行 vLLM-Ascend 探测。
# 既可由 submit_corpus_npu.sh 通过 vc submit 调度执行，也可在调试机容器内直接运行。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${PROJECT_DIR}"

# 兜底加载昇腾 CANN 环境（v4.x / verl-910b 基础镜像可能未自动导出）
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

# 兜底导出 vllm-ascend 自定义算子包路径（v4.1 已在镜像 ENV 固化；此处保留兼容 v4.0 及防止 set_env.sh 覆盖）
_VLLM_ASCEND_CUSTOM_OPP="${VLLM_ASCEND_CUSTOM_OPP:-/vllm-ascend/csrc/build/_CPack_Packages/Linux/External/cann-ops-transformer-custom_linux-aarch64.run/packages/vendors/custom_transformer}"
if [[ -f "${_VLLM_ASCEND_CUSTOM_OPP}/op_api/lib/libcust_opapi.so" ]]; then
    case ":${ASCEND_CUSTOM_OPP_PATH:-}:" in
        *":${_VLLM_ASCEND_CUSTOM_OPP}:"*) ;;
        *) export ASCEND_CUSTOM_OPP_PATH="${_VLLM_ASCEND_CUSTOM_OPP}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}" ;;
    esac
    case ":${LD_LIBRARY_PATH:-}:" in
        *":${_VLLM_ASCEND_CUSTOM_OPP}/op_api/lib:"*) ;;
        *) export LD_LIBRARY_PATH="${_VLLM_ASCEND_CUSTOM_OPP}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
    esac
fi

# 缓存放共享存储，TMPDIR 与 Triton/Inductor/vLLM 编译缓存必须留在容器本地 /tmp（防止多作业并发写共享 .cache 互相锁文件）
KG_CACHE_ROOT="${KG_CACHE_ROOT:-${PROJECT_DIR}/.cache}"
export HF_HOME="${HF_HOME:-${KG_CACHE_ROOT}/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${KG_CACHE_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${KG_CACHE_ROOT}/matplotlib}"
export TMPDIR="${TMPDIR:-/tmp}"
JOB_SCOPE="${JobID:-${VC_JOB_ID:-pid$$}}"
export TRITON_HOME="${TRITON_HOME:-${TMPDIR}/corpus_triton_${JOB_SCOPE}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TRITON_HOME}/cache}"
export TRITON_DUMP_DIR="${TRITON_DUMP_DIR:-${TRITON_HOME}/dump}"
export TRITON_OVERRIDE_DIR="${TRITON_OVERRIDE_DIR:-${TRITON_HOME}/override}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR}/corpus_inductor_${JOB_SCOPE}}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${TMPDIR}/corpus_vllm_${JOB_SCOPE}}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${MPLCONFIGDIR}"
mkdir -p "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TRITON_DUMP_DIR}" "${TRITON_OVERRIDE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${VLLM_CACHE_ROOT}" 2>/dev/null || true

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

TASK_ACTION="${TASK_ACTION:-infer}" # infer | probe_vllm | merge_lora
PROFILE="${PROFILE:-qwen3-8b-v2-ep2}"
BACKEND="${BACKEND:-hf}"
MODE="${MODE:-lora}"
STAGE_MODE="${STAGE_MODE:-interleaved}"
STAGE1_INPUT="${STAGE1_INPUT:-}"
INPUT_JSON="${INPUT_JSON:-data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_ID="${SHARD_ID:-0}"
LIMIT="${LIMIT:-}"

BASE_MODEL="${BASE_MODEL:-}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-}"
RELATION_ADAPTER="${RELATION_ADAPTER:-}"
SCHEMA="${SCHEMA:-schema1115}"
PROMPT_STYLE="${PROMPT_STYLE:-schema1115}"
SHORT_CHARS="${SHORT_CHARS:-3200}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-600}"
MAX_INPUT_TOKENS="${MAX_INPUT_TOKENS:-8192}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
BATCH_SIZE="${BATCH_SIZE:-}"
CHUNK_DOCS="${CHUNK_DOCS:-}"

DEVICE="${DEVICE:-npu}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
EXPERTS_IMPL="${EXPERTS_IMPL:-}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-0}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-}"
DROP_INVALID_RECORDS="${DROP_INVALID_RECORDS:-0}"
STRICT_STAGE2_STATUS="${STRICT_STAGE2_STATUS:-1}"
RESUME="${RESUME:-1}"
SKIP_FAILED="${SKIP_FAILED:-0}"
INCLUDE_TEXT="${INCLUDE_TEXT:-0}"
INCLUDE_RAW_COMPLETIONS="${INCLUDE_RAW_COMPLETIONS:-0}"

VLLM_LORA_MODE="${VLLM_LORA_MODE:-dynamic}"
VLLM_TP="${VLLM_TP:-}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.90}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"

PROBE_PROMPTS="${PROBE_PROMPTS:-16}"
PROBE_REPORT="${PROBE_REPORT:-}"

case "${PROFILE,,}" in
    qwen3-8b-v2|qwen3-8b-v2-ep2|qwen3_8b_v2_ep2|qwen3-8b-1115-v2-ep2)
        PROFILE="qwen3-8b-v2-ep2"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen3_8b_schema1115_v2_fixed_ep2/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen3_8b_schema1115_v2_fixed_ep2/relations"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        DEFAULT_HF_BS="16"
        DEFAULT_HF_CHUNK="64"
        DEFAULT_VLLM_BS="64"
        DEFAULT_VLLM_CHUNK="256"
        ;;
    qwen3-8b-v2-ep1|qwen3_8b_v2_ep1)
        PROFILE="qwen3-8b-v2-ep1"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen3_8b_schema1115_v2_fixed_ep1/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen3_8b_schema1115_v2_fixed_ep1/relations"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        DEFAULT_HF_BS="16"
        DEFAULT_HF_CHUNK="64"
        DEFAULT_VLLM_BS="64"
        DEFAULT_VLLM_CHUNK="256"
        ;;
    qwen35-9b-ep1|qwen3.5-9b-ep1)
        PROFILE="qwen35-9b-ep1"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.5-9B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen35_9b_schema1115_v2_ep1/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen35_9b_schema1115_v2_ep1/relations"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_NPU_FAST_DELTA_RULE="1"
        DEFAULT_HF_BS="8"
        DEFAULT_HF_CHUNK="32"
        DEFAULT_VLLM_BS="32"
        DEFAULT_VLLM_CHUNK="128"
        ;;
    qwen38|qwen38-27b|qwen3.8-27b)
        PROFILE="qwen38-27b"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen38_27b_schema1115_two_stage/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen38_27b_schema1115_two_stage/relations"
        DEFAULT_EXPERTS_IMPL="auto"
        DEFAULT_NPU_FAST_DELTA_RULE="1"
        DEFAULT_HF_BS="4"
        DEFAULT_HF_CHUNK="32"
        DEFAULT_VLLM_BS="32"
        DEFAULT_VLLM_CHUNK="128"
        ;;
    qwen4|qwen4-35b|qwen4-35b-a3b)
        PROFILE="qwen4-35b"
        DEFAULT_BASE_MODEL="/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B"
        DEFAULT_ENTITY_ADAPTER="outputs/qwen4_35b_schema1115_two_stage/entities"
        DEFAULT_RELATION_ADAPTER="outputs/qwen4_35b_schema1115_two_stage/relations"
        DEFAULT_EXPERTS_IMPL="grouped_mm"
        DEFAULT_NPU_FAST_DELTA_RULE="0"
        DEFAULT_HF_BS="8"
        DEFAULT_HF_CHUNK="32"
        DEFAULT_VLLM_BS="32"
        DEFAULT_VLLM_CHUNK="128"
        ;;
    *)
        echo "[ERROR] Unknown PROFILE='${PROFILE}'" >&2
        exit 1
        ;;
esac

BASE_MODEL="${BASE_MODEL:-${DEFAULT_BASE_MODEL}}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-${DEFAULT_ENTITY_ADAPTER}}"
RELATION_ADAPTER="${RELATION_ADAPTER:-${DEFAULT_RELATION_ADAPTER}}"
EXPERTS_IMPL="${EXPERTS_IMPL:-${DEFAULT_EXPERTS_IMPL}}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-${DEFAULT_NPU_FAST_DELTA_RULE}}"

if [[ "${BACKEND}" == "vllm" ]]; then
    BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_VLLM_BS}}"
    CHUNK_DOCS="${CHUNK_DOCS:-${DEFAULT_VLLM_CHUNK}}"
else
    BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_HF_BS}}"
    CHUNK_DOCS="${CHUNK_DOCS:-${DEFAULT_HF_CHUNK}}"
fi

PROFILE_SLUG="${PROFILE//-/_}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/corpus_kg_extraction/${PROFILE_SLUG}_schema1115_${BACKEND}}"

echo "===== Corpus KG Extraction Runtime Info ====="
hostname
date
echo "TASK_ACTION       : ${TASK_ACTION}"
echo "PROFILE / BACKEND : ${PROFILE} / ${BACKEND} (mode=${MODE}, stage=${STAGE_MODE})"
echo "SHARD / LIMIT     : ${SHARD_ID}/${NUM_SHARDS} (limit=${LIMIT:-<all>})"
echo "INPUT_JSON        : ${INPUT_JSON}"
echo "OUTPUT_DIR        : ${OUTPUT_DIR}"
echo "BASE_MODEL        : ${BASE_MODEL}"
echo "ENTITY_ADAPTER    : ${ENTITY_ADAPTER}"
echo "RELATION_ADAPTER  : ${RELATION_ADAPTER}"
echo "SCHEMA / STYLE    : ${SCHEMA} / ${PROMPT_STYLE} (window=${SHORT_CHARS}/${WINDOW_OVERLAP})"
echo "BATCH / CHUNK     : batch_size=${BATCH_SIZE}, chunk_docs=${CHUNK_DOCS}"
echo "RUNTIME           : device=${DEVICE}, attn=${ATTN_IMPL}, experts=${EXPERTS_IMPL}, ple_offload=${PLE_CPU_OFFLOAD}, delta_rule=${NPU_FAST_DELTA_RULE}"
echo "VLLM              : lora_mode=${VLLM_LORA_MODE}, tp=${VLLM_TP:-auto}, mem_util=${VLLM_GPU_MEM_UTIL}, eager=${VLLM_ENFORCE_EAGER}"
echo "VLLM_CACHE_ROOT   : ${VLLM_CACHE_ROOT}"
echo "CUSTOM_OPP_PATH   : ${ASCEND_CUSTOM_OPP_PATH:-<unset>}"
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
    cnt = torch_npu.npu.device_count()
    print("torch_npu.npu.device_count():", cnt)
    for i in range(cnt):
        try:
            free_b, total_b = torch.npu.mem_get_info(i)
            print(f"  npu:{i}: free={free_b/(1024**3):.2f} GiB / total={total_b/(1024**3):.2f} GiB")
        except Exception as exc:
            print(f"  npu:{i}: mem_get_info error: {exc}")
except Exception as exc:
    print("torch_npu import failed:", exc)
for pkg in ("transformers", "peft", "accelerate", "vllm", "vllm-ascend", "vllm_ascend", "safetensors", "tokenizers", "tiktoken"):
    try:
        print(f"{pkg}: {md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY

if [[ "${TASK_ACTION}" == "probe_vllm" ]]; then
    PROBE_REPORT="${PROBE_REPORT:-${OUTPUT_DIR}/vllm_probe_${PROFILE_SLUG}.json}"
    PROBE_CMD=(
        python3 scripts/corpus_inference/probe_vllm_ascend.py
        --profile "${PROFILE}"
        --base-model "${BASE_MODEL}"
        --entity-adapter "${ENTITY_ADAPTER}"
        --relation-adapter "${RELATION_ADAPTER}"
        --lora-mode "${VLLM_LORA_MODE}"
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}"
        --num-prompts "${PROBE_PROMPTS}"
        --output-report "${PROBE_REPORT}"
    )
    if [[ -n "${VLLM_TP}" ]]; then
        PROBE_CMD+=(--tp "${VLLM_TP}")
    fi
    if [[ -n "${VLLM_MAX_MODEL_LEN}" ]]; then
        PROBE_CMD+=(--max-model-len "${VLLM_MAX_MODEL_LEN}")
    fi
    if [[ -n "${VLLM_MAX_NUM_SEQS}" ]]; then
        PROBE_CMD+=(--max-num-seqs "${VLLM_MAX_NUM_SEQS}")
    fi
    if [[ "${VLLM_ENFORCE_EAGER}" == "1" ]]; then
        PROBE_CMD+=(--enforce-eager)
    fi
    if [[ -f "${INPUT_JSON}" ]]; then
        PROBE_CMD+=(--input "${INPUT_JSON}")
    fi
    echo "===== Start vLLM-Ascend Probe ====="
    export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
    # 清理非标准 VLLM_* 外层脚本变量，避免 vLLM envs.py 打印 Unknown environment variable 警告
    unset VLLM_LORA_MODE VLLM_TP VLLM_GPU_MEM_UTIL VLLM_MAX_MODEL_LEN VLLM_MAX_NUM_SEQS VLLM_ENFORCE_EAGER
    printf ' %q' "${PROBE_CMD[@]}"
    echo
    "${PROBE_CMD[@]}"
    exit 0
fi

# 推理前文件存在性校验
REQUIRED_FILES=("${BASE_MODEL}/config.json" "${INPUT_JSON}")
if [[ "${MODE}" == "lora" && ( "${BACKEND}" == "hf" || "${VLLM_LORA_MODE}" == "dynamic" ) ]]; then
    if [[ "${STAGE_MODE}" != "relations_only" ]]; then
        REQUIRED_FILES+=(
            "${ENTITY_ADAPTER}/adapter_model.safetensors"
            "${ENTITY_ADAPTER}/training_manifest.json"
        )
    fi
    if [[ "${STAGE_MODE}" != "entities_only" ]]; then
        REQUIRED_FILES+=(
            "${RELATION_ADAPTER}/adapter_model.safetensors"
            "${RELATION_ADAPTER}/training_manifest.json"
        )
    fi
fi

for req in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "${req}" ]]; then
        echo "[ERROR] Required file not found: ${req}" >&2
        exit 1
    fi
done

CMD=(
    python3 scripts/corpus_inference/run_corpus_inference.py
    --profile "${PROFILE}"
    --backend "${BACKEND}"
    --mode "${MODE}"
    --stage-mode "${STAGE_MODE}"
    --input "${INPUT_JSON}"
    --output-dir "${OUTPUT_DIR}"
    --num-shards "${NUM_SHARDS}"
    --shard-id "${SHARD_ID}"
    --base-model "${BASE_MODEL}"
    --entity-adapter "${ENTITY_ADAPTER}"
    --relation-adapter "${RELATION_ADAPTER}"
    --schema "${SCHEMA}"
    --prompt-style "${PROMPT_STYLE}"
    --short-chars "${SHORT_CHARS}"
    --window-overlap "${WINDOW_OVERLAP}"
    --max-input-tokens "${MAX_INPUT_TOKENS}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --batch-size "${BATCH_SIZE}"
    --chunk-docs "${CHUNK_DOCS}"
    --device "${DEVICE}"
    --attn-implementation "${ATTN_IMPL}"
    --experts-implementation "${EXPERTS_IMPL}"
    --vllm-lora-mode "${VLLM_LORA_MODE}"
    --vllm-gpu-memory-utilization "${VLLM_GPU_MEM_UTIL}"
)

if [[ -n "${STAGE1_INPUT}" ]]; then
    CMD+=(--stage1-input "${STAGE1_INPUT}")
fi
if [[ -n "${LIMIT}" ]]; then
    CMD+=(--limit "${LIMIT}")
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
if [[ -n "${VLLM_TP}" ]]; then
    CMD+=(--vllm-tp "${VLLM_TP}")
fi
if [[ -n "${VLLM_MAX_MODEL_LEN}" ]]; then
    CMD+=(--vllm-max-model-len "${VLLM_MAX_MODEL_LEN}")
fi
if [[ -n "${VLLM_MAX_NUM_SEQS}" ]]; then
    CMD+=(--vllm-max-num-seqs "${VLLM_MAX_NUM_SEQS}")
fi
if [[ "${VLLM_ENFORCE_EAGER}" == "1" ]]; then
    CMD+=(--vllm-enforce-eager)
fi
if [[ "${DROP_INVALID_RECORDS}" == "1" ]]; then
    CMD+=(--drop-invalid-records)
fi
if [[ "${STRICT_STAGE2_STATUS}" == "1" ]]; then
    CMD+=(--strict-stage2-status)
else
    CMD+=(--no-strict-stage2-status)
fi
if [[ "${RESUME}" == "1" ]]; then
    CMD+=(--resume)
fi
if [[ "${SKIP_FAILED}" == "1" ]]; then
    CMD+=(--skip-failed)
fi
if [[ "${INCLUDE_TEXT}" == "1" ]]; then
    CMD+=(--include-text)
fi
if [[ "${INCLUDE_RAW_COMPLETIONS}" == "1" ]]; then
    CMD+=(--include-raw-completions)
fi

echo "===== Start Corpus Extraction ====="
if [[ "${BACKEND}" == "vllm" ]]; then
    export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
fi
unset VLLM_LORA_MODE VLLM_TP VLLM_GPU_MEM_UTIL VLLM_MAX_MODEL_LEN VLLM_MAX_NUM_SEQS VLLM_ENFORCE_EAGER
printf ' %q' "${CMD[@]}"
echo
"${CMD[@]}"
echo "===== Done ====="
date
