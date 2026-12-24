#!/usr/bin/env bash
# 在交大昇腾公共调试机（szaic-hpc-debug-0003）上一键向 pdgpu-sjtu-ai 提交大规模文献语料 KG 抽取任务。
# 严格遵循 1:20:120 资源配比与 slurm.pl 风格（JOB=1:1 logs/...JOB.log --cmd "..."）。
#
# 常用示例（建议全部先加 --dry-run 核对）：
#   # 1. 探测 vLLM-Ascend（1卡测 Qwen3-8B 用 v4.1 / 4卡测 Qwen4-35B-A3B 用 v4.2）
#   bash scripts/corpus_inference/submit_corpus_npu.sh --probe-vllm --profile qwen3-8b-v2-ep2 --dry-run
#   bash scripts/corpus_inference/submit_corpus_npu.sh --probe-vllm --profile qwen4-35b --dry-run
#
#   # 2. 先跑 100 篇冒烟测速（vLLM 后端：Qwen4-35B-A3B 4卡 v4.2 动态 LoRA）
#   bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm --limit 100 --dry-run
#
#   # 3. 正式提交：Qwen3-8B 8卡 DP（v4.1），或 Qwen4-35B-A3B 4卡串行全量（v4.2，输出独立不覆盖 Qwen3-8B）
#   bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen3-8b-v2-ep2 --backend vllm --dp-workers 8 --dry-run
#   bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm --dry-run
#   bash scripts/corpus_inference/submit_corpus_npu.sh --profile qwen4-35b --backend vllm
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

QUEUE="${QUEUE:-pdgpu-sjtu-ai}"
TEAM="${TEAM:-wumengyue}"
IMAGE_NAME="${IMAGE_NAME:-xiranwang-medicalner-qwen3}"
IMAGE_TAG="${IMAGE_TAG:-}"
IMAGE_FULL="${IMAGE_FULL:-}"

TASK_ACTION="infer"
PROFILE="${PROFILE:-qwen3-8b-v2-ep2}"
BACKEND="${BACKEND:-hf}"
MODE="${MODE:-lora}"
STAGE_MODE="${STAGE_MODE:-interleaved}"
STAGE1_INPUT="${STAGE1_INPUT:-}"
INPUT_JSON="${INPUT_JSON:-data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
NUM_SHARDS="${NUM_SHARDS:-1}"
NUM_SHARDS_EXPLICIT=0
SHARD_ID="${SHARD_ID:-0}"
SUBMIT_ALL_SHARDS=0
DP_WORKERS="${DP_WORKERS:-1}"
DP_STAGGER_SECONDS="${DP_STAGGER_SECONDS:-5}"
LIMIT="${LIMIT:-}"

NPU_COUNT="${NPU_COUNT:-}"
CPU_COUNT="${CPU_COUNT:-}"
MEM_LIMIT="${MEM_LIMIT:-}"

BASE_MODEL="${BASE_MODEL:-}"
ENTITY_ADAPTER="${ENTITY_ADAPTER:-}"
RELATION_ADAPTER="${RELATION_ADAPTER:-}"
SCHEMA="${SCHEMA:-schema1115}"
PROMPT_STYLE="${PROMPT_STYLE:-schema1115}"
SHORT_CHARS="${SHORT_CHARS:-3200}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-600}"
BATCH_SIZE="${BATCH_SIZE:-}"
CHUNK_DOCS="${CHUNK_DOCS:-}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
EXPERTS_IMPL="${EXPERTS_IMPL:-}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-0}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-}"
DROP_INVALID_RECORDS="${DROP_INVALID_RECORDS:-0}"
STRICT_STAGE2_STATUS="${STRICT_STAGE2_STATUS:-1}"
RESUME="${RESUME:-1}"
SKIP_FAILED="${SKIP_FAILED:-0}"

VLLM_LORA_MODE="${VLLM_LORA_MODE:-dynamic}"
VLLM_TP="${VLLM_TP:-}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.90}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"
VLLM_ENABLE_EXPERT_PARALLEL="${VLLM_ENABLE_EXPERT_PARALLEL:-0}"
VLLM_ENGRAM_CPU_OFFLOAD="${VLLM_ENGRAM_CPU_OFFLOAD:-0}"
VLLM_ENGRAM_CONFIG="${VLLM_ENGRAM_CONFIG:-}"
VLLM_COMPILATION_CONFIG="${VLLM_COMPILATION_CONFIG:-}"
VLLM_ADDITIONAL_CONFIG="${VLLM_ADDITIONAL_CONFIG:-}"
VLLM_TOKENIZER_MODE="${VLLM_TOKENIZER_MODE:-}"
PROBE_PROMPTS="${PROBE_PROMPTS:-16}"

MERGE_STAGE="${MERGE_STAGE:-entities}"
MERGE_OUTPUT_DIR="${MERGE_OUTPUT_DIR:-}"
MERGE_BACKEND="${MERGE_BACKEND:-auto}"
MERGE_SYMLINK_UNCHANGED="${MERGE_SYMLINK_UNCHANGED:-1}"

DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --probe-vllm) TASK_ACTION="probe_vllm"; shift ;;
        --merge-lora) TASK_ACTION="merge_lora"; shift ;;
        --merge-stage) MERGE_STAGE="${2:?missing value for $1}"; shift 2 ;;
        --merge-output-dir) MERGE_OUTPUT_DIR="${2:?missing value for $1}"; shift 2 ;;
        --merge-backend) MERGE_BACKEND="${2:?missing value for $1}"; shift 2 ;;
        --merge-symlink-unchanged) MERGE_SYMLINK_UNCHANGED=1; shift ;;
        --no-merge-symlink-unchanged) MERGE_SYMLINK_UNCHANGED=0; shift ;;
        --profile) PROFILE="${2:?missing value for $1}"; shift 2 ;;
        --backend) BACKEND="${2:?missing value for $1}"; shift 2 ;;
        --mode) MODE="${2:?missing value for $1}"; shift 2 ;;
        --stage-mode) STAGE_MODE="${2:?missing value for $1}"; shift 2 ;;
        --stage1-input) STAGE1_INPUT="${2:?missing value for $1}"; shift 2 ;;
        --input) INPUT_JSON="${2:?missing value for $1}"; shift 2 ;;
        --output-dir) OUTPUT_DIR="${2:?missing value for $1}"; shift 2 ;;
        --num-shards) NUM_SHARDS="${2:?missing value for $1}"; NUM_SHARDS_EXPLICIT=1; shift 2 ;;
        --shard-id) SHARD_ID="${2:?missing value for $1}"; shift 2 ;;
        --submit-all-shards) SUBMIT_ALL_SHARDS=1; shift ;;
        --dp-workers) DP_WORKERS="${2:?missing value for $1}"; shift 2 ;;
        --dp-stagger) DP_STAGGER_SECONDS="${2:?missing value for $1}"; shift 2 ;;
        --limit) LIMIT="${2:?missing value for $1}"; shift 2 ;;
        --npu-count) NPU_COUNT="${2:?missing value for $1}"; shift 2 ;;
        --image-tag) IMAGE_TAG="${2:?missing value for $1}"; shift 2 ;;
        --base-model) BASE_MODEL="${2:?missing value for $1}"; shift 2 ;;
        --entity-adapter) ENTITY_ADAPTER="${2:?missing value for $1}"; shift 2 ;;
        --relation-adapter) RELATION_ADAPTER="${2:?missing value for $1}"; shift 2 ;;
        --schema) SCHEMA="${2:?missing value for $1}"; shift 2 ;;
        --prompt-style) PROMPT_STYLE="${2:?missing value for $1}"; shift 2 ;;
        --batch-size) BATCH_SIZE="${2:?missing value for $1}"; shift 2 ;;
        --chunk-docs) CHUNK_DOCS="${2:?missing value for $1}"; shift 2 ;;
        --attn-impl) ATTN_IMPL="${2:?missing value for $1}"; shift 2 ;;
        --experts-impl) EXPERTS_IMPL="${2:?missing value for $1}"; shift 2 ;;
        --ple-cpu-offload) PLE_CPU_OFFLOAD=1; shift ;;
        --no-ple-cpu-offload) PLE_CPU_OFFLOAD=0; shift ;;
        --drop-invalid-records) DROP_INVALID_RECORDS=1; shift ;;
        --no-strict-stage2-status) STRICT_STAGE2_STATUS=0; shift ;;
        --no-resume) RESUME=0; shift ;;
        --skip-failed) SKIP_FAILED=1; shift ;;
        --vllm-lora-mode) VLLM_LORA_MODE="${2:?missing value for $1}"; shift 2 ;;
        --vllm-tp) VLLM_TP="${2:?missing value for $1}"; shift 2 ;;
        --vllm-gpu-mem-util) VLLM_GPU_MEM_UTIL="${2:?missing value for $1}"; shift 2 ;;
        --vllm-max-model-len) VLLM_MAX_MODEL_LEN="${2:?missing value for $1}"; shift 2 ;;
        --vllm-max-num-seqs) VLLM_MAX_NUM_SEQS="${2:?missing value for $1}"; shift 2 ;;
        --vllm-enforce-eager) VLLM_ENFORCE_EAGER=1; shift ;;
        --vllm-enable-expert-parallel) VLLM_ENABLE_EXPERT_PARALLEL=1; shift ;;
        --vllm-engram-cpu-offload) VLLM_ENGRAM_CPU_OFFLOAD=1; shift ;;
        --vllm-engram-config) VLLM_ENGRAM_CONFIG="${2:?missing value for $1}"; shift 2 ;;
        --vllm-compilation-config) VLLM_COMPILATION_CONFIG="${2:?missing value for $1}"; shift 2 ;;
        --vllm-additional-config) VLLM_ADDITIONAL_CONFIG="${2:?missing value for $1}"; shift 2 ;;
        --vllm-tokenizer-mode) VLLM_TOKENIZER_MODE="${2:?missing value for $1}"; shift 2 ;;
        --probe-prompts) PROBE_PROMPTS="${2:?missing value for $1}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '2,24p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

case "${PROFILE,,}" in
    qwen3-8b-v2|qwen3-8b-v2-ep2|qwen3_8b_v2_ep2|qwen3-8b-1115-v2-ep2)
        PROFILE="qwen3-8b-v2-ep2"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_HF_IMAGE_TAG="v3.0"
        DEFAULT_VLLM_IMAGE_TAG="v4.1"
        ;;
    qwen3-8b-v2-ep1|qwen3_8b_v2_ep1)
        PROFILE="qwen3-8b-v2-ep1"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_HF_IMAGE_TAG="v3.0"
        DEFAULT_VLLM_IMAGE_TAG="v4.1"
        ;;
    qwen35-9b-ep1|qwen3.5-9b-ep1)
        PROFILE="qwen35-9b-ep1"
        DEFAULT_NPU_COUNT="1"
        DEFAULT_HF_IMAGE_TAG="v3.0"
        DEFAULT_VLLM_IMAGE_TAG="v4.1"
        ;;
    qwen38|qwen38-27b|qwen3.8-27b)
        PROFILE="qwen38-27b"
        DEFAULT_NPU_COUNT="2"
        DEFAULT_HF_IMAGE_TAG="v3.0"
        DEFAULT_VLLM_IMAGE_TAG="v4.1"
        ;;
    qwen4|qwen4-35b|qwen4-35b-a3b)
        PROFILE="qwen4-35b"
        DEFAULT_NPU_COUNT="4"
        DEFAULT_HF_IMAGE_TAG="v4.1"
        DEFAULT_VLLM_IMAGE_TAG="v4.2"
        ;;
    *)
        echo "ERROR: unknown --profile '${PROFILE}'" >&2
        exit 1
        ;;
esac

if [[ "${TASK_ACTION}" == "probe_vllm" || "${BACKEND}" == "vllm" ]]; then
    DEFAULT_IMAGE_TAG="${DEFAULT_VLLM_IMAGE_TAG}"
elif [[ "${TASK_ACTION}" == "merge_lora" ]]; then
    if [[ "${MERGE_BACKEND}" == "peft" ]]; then
        DEFAULT_IMAGE_TAG="${DEFAULT_HF_IMAGE_TAG}"
    else
        DEFAULT_IMAGE_TAG="${DEFAULT_VLLM_IMAGE_TAG}"
    fi
else
    DEFAULT_IMAGE_TAG="${DEFAULT_HF_IMAGE_TAG}"
fi

IMAGE_TAG="${IMAGE_TAG:-${DEFAULT_IMAGE_TAG}}"

if ! [[ "${DP_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --dp-workers must be a positive integer, got '${DP_WORKERS}'" >&2
    exit 1
fi
if [[ ( "${TASK_ACTION}" == "probe_vllm" || "${TASK_ACTION}" == "merge_lora" ) && "${DP_WORKERS}" -gt 1 ]]; then
    echo "ERROR: --dp-workers cannot be > 1 when using --probe-vllm or --merge-lora" >&2
    exit 1
fi
if [[ "${TASK_ACTION}" == "merge_lora" ]]; then
    if [[ "${MERGE_STAGE}" != "entities" && "${MERGE_STAGE}" != "relations" ]]; then
        echo "ERROR: --merge-stage must be 'entities' or 'relations', got '${MERGE_STAGE}'" >&2
        exit 1
    fi
    # 离线 safetensors 合并在 CPU 逐分片完成，仅需最小 1:20:120 资源槽位
    NPU_COUNT="${NPU_COUNT:-1}"
fi

TP_PER_WORKER="${VLLM_TP:-${DEFAULT_NPU_COUNT}}"
if [[ "${DP_WORKERS}" -gt 1 ]]; then
    if [[ "${SUBMIT_ALL_SHARDS}" -eq 1 ]]; then
        echo "ERROR: --dp-workers ${DP_WORKERS} already launches all workers in one multi-NPU job; omit --submit-all-shards" >&2
        exit 1
    fi
    if [[ "${NUM_SHARDS_EXPLICIT}" -eq 0 && "${NUM_SHARDS}" -eq 1 ]]; then
        NUM_SHARDS="${DP_WORKERS}"
    fi
    if (( SHARD_ID + DP_WORKERS > NUM_SHARDS )); then
        echo "ERROR: SHARD_ID (${SHARD_ID}) + DP_WORKERS (${DP_WORKERS}) exceeds NUM_SHARDS (${NUM_SHARDS})" >&2
        exit 1
    fi
    NEEDED_NPUS=$((DP_WORKERS * TP_PER_WORKER))
    NPU_COUNT="${NPU_COUNT:-${NEEDED_NPUS}}"
    if (( NPU_COUNT < NEEDED_NPUS )); then
        echo "ERROR: NPU_COUNT (${NPU_COUNT}) < DP_WORKERS (${DP_WORKERS}) * TP_PER_WORKER (${TP_PER_WORKER})" >&2
        exit 1
    fi
    if [[ "${BACKEND}" == "vllm" && -z "${VLLM_TP}" ]]; then
        VLLM_TP="${TP_PER_WORKER}"
    fi
else
    NPU_COUNT="${NPU_COUNT:-${DEFAULT_NPU_COUNT}}"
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

PROFILE_SLUG="${PROFILE//-/_}"
SCHEMA_SLUG="${SCHEMA//./_}"
SCHEMA_SLUG="${SCHEMA_SLUG//-/_}"
if [[ "${TASK_ACTION}" == "merge_lora" && -z "${MERGE_OUTPUT_DIR}" ]]; then
    MERGE_OUTPUT_DIR="outputs/merged_models/${PROFILE_SLUG}_${MERGE_STAGE}"
fi
if [[ -z "${OUTPUT_DIR}" ]]; then
    if [[ "${TASK_ACTION}" == "probe_vllm" ]]; then
        OUTPUT_DIR="outputs/corpus_kg_extraction/vllm_probes"
    elif [[ "${TASK_ACTION}" == "merge_lora" ]]; then
        OUTPUT_DIR="${MERGE_OUTPUT_DIR}"
    elif [[ -n "${LIMIT}" ]]; then
        OUTPUT_DIR="outputs/corpus_kg_extraction/${PROFILE_SLUG}_${SCHEMA_SLUG}_${BACKEND}_smoke${LIMIT}"
    else
        OUTPUT_DIR="outputs/corpus_kg_extraction/${PROFILE_SLUG}_${SCHEMA_SLUG}_${BACKEND}"
    fi
fi

LOG_DIR="${PROJECT_DIR}/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"

sq_val() {
    printf "'%s'" "${1//\'/\'\\\'\'}"
}

submit_one() {
    local sid="$1"
    local tag_label
    if [[ "${TASK_ACTION}" == "probe_vllm" ]]; then
        tag_label="probe_vllm_${PROFILE_SLUG}"
    elif [[ "${TASK_ACTION}" == "merge_lora" ]]; then
        tag_label="merge_lora_${PROFILE_SLUG}_${MERGE_STAGE}"
    elif [[ "${DP_WORKERS}" -gt 1 ]]; then
        tag_label="corpus_${PROFILE_SLUG}_${BACKEND}_dp${DP_WORKERS}_s${sid}of${NUM_SHARDS}"
        if [[ -n "${LIMIT}" ]]; then
            tag_label="${tag_label}_lim${LIMIT}"
        fi
    else
        tag_label="corpus_${PROFILE_SLUG}_${BACKEND}_s${sid}of${NUM_SHARDS}"
        if [[ -n "${LIMIT}" ]]; then
            tag_label="${tag_label}_lim${LIMIT}"
        fi
    fi

    # slurm.pl 风格日志路径必须包含 JOB
    local log_pattern="${LOG_DIR}/${tag_label}_${STAMP}.JOB.log"
    local log_actual="${LOG_DIR}/${tag_label}_${STAMP}.1.log"

    local inner_env="TASK_ACTION='${TASK_ACTION}' PROFILE='${PROFILE}' BACKEND='${BACKEND}' MODE='${MODE}' STAGE_MODE='${STAGE_MODE}' INPUT_JSON='${INPUT_JSON}' OUTPUT_DIR='${OUTPUT_DIR}' NUM_SHARDS='${NUM_SHARDS}' SHARD_ID='${sid}' DP_WORKERS='${DP_WORKERS}' DP_STAGGER_SECONDS='${DP_STAGGER_SECONDS}' SCHEMA='${SCHEMA}' PROMPT_STYLE='${PROMPT_STYLE}' SHORT_CHARS='${SHORT_CHARS}' WINDOW_OVERLAP='${WINDOW_OVERLAP}' ATTN_IMPL='${ATTN_IMPL}' PLE_CPU_OFFLOAD='${PLE_CPU_OFFLOAD}' DROP_INVALID_RECORDS='${DROP_INVALID_RECORDS}' STRICT_STAGE2_STATUS='${STRICT_STAGE2_STATUS}' RESUME='${RESUME}' SKIP_FAILED='${SKIP_FAILED}' VLLM_LORA_MODE='${VLLM_LORA_MODE}' VLLM_GPU_MEM_UTIL='${VLLM_GPU_MEM_UTIL}' VLLM_ENFORCE_EAGER='${VLLM_ENFORCE_EAGER}' VLLM_ENABLE_EXPERT_PARALLEL='${VLLM_ENABLE_EXPERT_PARALLEL}' VLLM_ENGRAM_CPU_OFFLOAD='${VLLM_ENGRAM_CPU_OFFLOAD}' PROBE_PROMPTS='${PROBE_PROMPTS}'"

    [[ -n "${BASE_MODEL}" ]] && inner_env="${inner_env} BASE_MODEL=$(sq_val "${BASE_MODEL}")"
    [[ -n "${ENTITY_ADAPTER}" ]] && inner_env="${inner_env} ENTITY_ADAPTER=$(sq_val "${ENTITY_ADAPTER}")"
    [[ -n "${RELATION_ADAPTER}" ]] && inner_env="${inner_env} RELATION_ADAPTER=$(sq_val "${RELATION_ADAPTER}")"
    [[ -n "${STAGE1_INPUT}" ]] && inner_env="${inner_env} STAGE1_INPUT=$(sq_val "${STAGE1_INPUT}")"
    [[ -n "${LIMIT}" ]] && inner_env="${inner_env} LIMIT=$(sq_val "${LIMIT}")"
    [[ -n "${BATCH_SIZE}" ]] && inner_env="${inner_env} BATCH_SIZE=$(sq_val "${BATCH_SIZE}")"
    [[ -n "${CHUNK_DOCS}" ]] && inner_env="${inner_env} CHUNK_DOCS=$(sq_val "${CHUNK_DOCS}")"
    [[ -n "${EXPERTS_IMPL}" ]] && inner_env="${inner_env} EXPERTS_IMPL=$(sq_val "${EXPERTS_IMPL}")"
    [[ -n "${NPU_FAST_DELTA_RULE}" ]] && inner_env="${inner_env} NPU_FAST_DELTA_RULE=$(sq_val "${NPU_FAST_DELTA_RULE}")"
    [[ -n "${VLLM_TP}" ]] && inner_env="${inner_env} VLLM_TP=$(sq_val "${VLLM_TP}")"
    [[ -n "${VLLM_MAX_MODEL_LEN}" ]] && inner_env="${inner_env} VLLM_MAX_MODEL_LEN=$(sq_val "${VLLM_MAX_MODEL_LEN}")"
    [[ -n "${VLLM_MAX_NUM_SEQS}" ]] && inner_env="${inner_env} VLLM_MAX_NUM_SEQS=$(sq_val "${VLLM_MAX_NUM_SEQS}")"
    [[ -n "${VLLM_ENGRAM_CONFIG}" ]] && inner_env="${inner_env} VLLM_ENGRAM_CONFIG=$(sq_val "${VLLM_ENGRAM_CONFIG}")"
    [[ -n "${VLLM_COMPILATION_CONFIG}" ]] && inner_env="${inner_env} VLLM_COMPILATION_CONFIG=$(sq_val "${VLLM_COMPILATION_CONFIG}")"
    [[ -n "${VLLM_ADDITIONAL_CONFIG}" ]] && inner_env="${inner_env} VLLM_ADDITIONAL_CONFIG=$(sq_val "${VLLM_ADDITIONAL_CONFIG}")"
    [[ -n "${VLLM_TOKENIZER_MODE}" ]] && inner_env="${inner_env} VLLM_TOKENIZER_MODE=$(sq_val "${VLLM_TOKENIZER_MODE}")"
    if [[ "${TASK_ACTION}" == "merge_lora" ]]; then
        inner_env="${inner_env} MERGE_STAGE=$(sq_val "${MERGE_STAGE}") MERGE_OUTPUT_DIR=$(sq_val "${MERGE_OUTPUT_DIR}") MERGE_BACKEND=$(sq_val "${MERGE_BACKEND}") MERGE_SYMLINK_UNCHANGED=$(sq_val "${MERGE_SYMLINK_UNCHANGED}")"
    fi

    local inner_cmd="${inner_env} bash '${PROJECT_DIR}/scripts/corpus_inference/run_corpus_npu.sh'"

    local cmd=(
        vc submit
        -p "${QUEUE}"
        -i "${IMAGE_FULL}"
        -g "${NPU_COUNT}"
        -c "${CPU_COUNT}"
        -m "${MEM_LIMIT}"
        "JOB=1:1" "${log_pattern}"
        --cmd "${inner_cmd}"
    )

    echo "===== vc submit summary (${tag_label}) ====="
    echo "QUEUE       : ${QUEUE}"
    echo "IMAGE       : ${IMAGE_FULL}"
    echo "RESOURCES   : NPU=${NPU_COUNT}, CPU=${CPU_COUNT}, MEM=${MEM_LIMIT} (SJTU 1:20:120)"
    echo "PROFILE     : ${PROFILE} (backend=${BACKEND}, action=${TASK_ACTION}, stage=${STAGE_MODE})"
    echo "SCHEMA      : ${SCHEMA} / prompt_style=${PROMPT_STYLE} (window=${SHORT_CHARS}/${WINDOW_OVERLAP})"
    if [[ "${DP_WORKERS}" -gt 1 ]]; then
        echo "DP_WORKERS  : ${DP_WORKERS} in-container workers (tp_per_worker=${TP_PER_WORKER}, shards=${sid}..$((sid + DP_WORKERS - 1))/${NUM_SHARDS}, eager=${VLLM_ENFORCE_EAGER})"
    else
        echo "SHARD       : ${sid}/${NUM_SHARDS} (limit=${LIMIT:-<all>})"
    fi
    echo "LIMIT       : ${LIMIT:-<all>}"
    echo "INPUT_JSON  : ${INPUT_JSON}"
    echo "OUTPUT_DIR  : ${OUTPUT_DIR}"
    echo "PLE_OFFLOAD : ${PLE_CPU_OFFLOAD}"
    if [[ "${BACKEND}" == "vllm" || "${TASK_ACTION}" == "probe_vllm" ]]; then
        echo "VLLM_OPTS   : lora=${VLLM_LORA_MODE}, tp=${VLLM_TP:-auto}, eager=${VLLM_ENFORCE_EAGER}, ep=${VLLM_ENABLE_EXPERT_PARALLEL}, engram_cpu_offload=${VLLM_ENGRAM_CPU_OFFLOAD}"
    elif [[ "${TASK_ACTION}" == "merge_lora" ]]; then
        echo "MERGE_OPTS  : stage=${MERGE_STAGE}, backend=${MERGE_BACKEND}, symlink_unchanged=${MERGE_SYMLINK_UNCHANGED}, output=${MERGE_OUTPUT_DIR}"
    fi
    echo "LOG_FILE    : ${log_actual}"
    echo "Command:"
    printf ' %q' "${cmd[@]}"
    echo
    echo

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${LOG_DIR}"
        "${cmd[@]}"
        echo "Monitor: tail -f ${log_actual}"
        echo
    fi
}

if [[ "${TASK_ACTION}" == "probe_vllm" || "${TASK_ACTION}" == "merge_lora" ]]; then
    submit_one 0
elif [[ "${SUBMIT_ALL_SHARDS}" -eq 1 ]]; then
    for ((s = 0; s < NUM_SHARDS; s++)); do
        submit_one "${s}"
    done
else
    submit_one "${SHARD_ID}"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Not submitted."
fi
