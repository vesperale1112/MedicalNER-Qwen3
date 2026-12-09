#!/usr/bin/env bash
# 在昇腾 4×/8× 910B（64GB HBM）容器内部运行的 Qwen4-35B-A3B Schema 1115 两阶段 BF16 LoRA 训练入口。
# 既可由 submit_qwen4_35b_npu.sh 通过 vc submit 调度执行，也可在调试机容器内直接运行。
#
# 用法示例：
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh --preflight-only
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh --stage entities --smoke-only
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh --stage both
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh --stage relations --resume
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh --ple-cpu-offload --loss-chunk-size 512
#   bash experiments/qwen4_35b_schema1115_two_stage/scripts/run_qwen4_35b_npu.sh --strategy deepspeed --ds-offload
#
# 常用环境变量 / CLI 参数：
#   --stage both|entities|relations       训练阶段（默认 both）
#   --preflight-only                      仅运行环境/NPU算子/模板防注入/全量 tokenizer 长度预检
#   --skip-preflight                      跳过预检直接进入冒烟/训练
#   --smoke-only                          仅运行 2-step 多卡冒烟验证
#   --skip-smoke                          跳过冒烟直接正式训练
#   --resume                              从输出目录下最新已验证 checkpoint-* 断点续训
#   --strategy fsdp|deepspeed             分布式切分策略（默认 fsdp FULL_SHARD BF16）
#   --fsdp-offload                        FSDP 开启 CPU 参数卸载兜底
#   --ple-cpu-offload / --no-ple-cpu-offload  Layer-2 冻结 PLE 表卸载至主机 CPU 内存（FSDP 默认开启，DeepSpeed 默认关闭）
#   --ds-offload                          DeepSpeed ZeRO-3 启用 CPU 优化器卸载
#   --ds-param-offload                    DeepSpeed ZeRO-3 启用 CPU 参数 + 优化器卸载
#   --npu-count N                         NPU 卡数（默认 4）
#   --lr FLOAT                            学习率（默认 5e-5）
#   --epochs INT                          训练轮数（默认 2）
#   --lora-rank INT                       LoRA rank（默认 16）
#   --lora-alpha INT                      LoRA alpha（默认 32）
#   --batch-size INT                      每卡 micro-batch size（默认 1）
#   --grad-accum INT                      梯度累积步数（默认按 8 // (NPU_COUNT * BATCH_SIZE) 自动计算）
#   --max-length INT                      最大 token 预算（默认 5600）
#   --loss-chunk-size INT                 纯 PyTorch 分块 CE 显存优化块大小（默认 512；0=标准 loss）
#   --attn-impl auto|sdpa|eager           注意力实现（默认 auto，先跑 NPU SDPA 数学自检）
#   --experts-impl auto|eager|grouped_mm  MoE 专家计算实现（默认 auto）
#   --model-loader auto|causal_lm|conditional_generation  模型加载类（默认 auto 优先纯文本 CausalLM）
#   --prompt-encoding-mode auto|direct_chat_template|render_then_encode  Prompt 编码模式（默认 auto）
#   --npu-fast-delta-rule auto|force|off  NPU Gated DeltaNet 块递归补丁模式（默认 off；transformers>=5.27+CANN 9.1 原生更快）
#   --base-model PATH                     Qwen4-35B-A3B 本地权重路径
#   --data-dir PATH                       Schema 1115 合并数据集目录（含 STAGE_RELEASE.json）
#   --output-root PATH                    输出根目录（默认 outputs/qwen4_35b_schema1115_two_stage）
#   --suffix TAG                          可选运行后缀（自动追加到默认输出根目录）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${EXP_DIR}/../.." && pwd)}"
cd "${PROJECT_DIR}"

# 若基础镜像未自动导出 Ascend CANN 环境变量，兜底加载 set_env.sh（避免 nounset 误伤）
if [[ -z "${ASCEND_TOOLKIT_HOME:-}" && -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    set +u
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    set -u
fi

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
export WANDB_MODE=disabled
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

# 默认超参与路径（支持环境变量或 CLI 覆盖）
STAGE="${STAGE:-both}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
RESUME="${RESUME:-0}"
STRATEGY="${STRATEGY:-fsdp}"
FSDP_OFFLOAD="${FSDP_OFFLOAD:-0}"
PLE_CPU_OFFLOAD="${PLE_CPU_OFFLOAD:-auto}"
DS_OFFLOAD="${DS_OFFLOAD:-0}"
DS_PARAM_OFFLOAD="${DS_PARAM_OFFLOAD:-0}"
NPU_COUNT="${NPU_COUNT:-${GPU_PER_TASK:-4}}"
LR="${LR:-5e-5}"
EPOCHS="${EPOCHS:-2}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-}"
MAX_LENGTH="${MAX_LENGTH:-5600}"
LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-512}"
ATTN_IMPL="${ATTN_IMPL:-auto}"
EXPERTS_IMPL="${EXPERTS_IMPL:-auto}"
MODEL_LOADER="${MODEL_LOADER:-auto}"
PROMPT_ENCODING_MODE="${PROMPT_ENCODING_MODE:-auto}"
NPU_FAST_DELTA_RULE="${NPU_FAST_DELTA_RULE:-off}"
DEVICE="${DEVICE:-auto}"
SEED="${SEED:-42}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
BASE_MODEL="${BASE_MODEL:-/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B}"
DATA_DIR="${DATA_DIR:-data/schema1115_two_stage/merged_with_gpt62_1000}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
TORCHRUN_MASTER_PORT="${TORCHRUN_MASTER_PORT:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage)
            STAGE="${2:?missing value for $1}"
            shift 2
            ;;
        --smoke-only)
            SMOKE_ONLY=1
            shift
            ;;
        --skip-smoke)
            SKIP_SMOKE=1
            shift
            ;;
        --preflight-only)
            PREFLIGHT_ONLY=1
            shift
            ;;
        --skip-preflight)
            SKIP_PREFLIGHT=1
            shift
            ;;
        --resume)
            RESUME=1
            shift
            ;;
        --strategy)
            STRATEGY="${2:?missing value for $1}"
            shift 2
            ;;
        --fsdp-offload)
            FSDP_OFFLOAD=1
            shift
            ;;
        --ple-cpu-offload)
            PLE_CPU_OFFLOAD=1
            shift
            ;;
        --no-ple-cpu-offload)
            PLE_CPU_OFFLOAD=0
            shift
            ;;
        --ds-offload)
            DS_OFFLOAD=1
            shift
            ;;
        --ds-param-offload)
            DS_PARAM_OFFLOAD=1
            shift
            ;;
        --npu-count)
            NPU_COUNT="${2:?missing value for $1}"
            shift 2
            ;;
        --lr|--learning-rate)
            LR="${2:?missing value for $1}"
            shift 2
            ;;
        --epochs)
            EPOCHS="${2:?missing value for $1}"
            shift 2
            ;;
        --lora-rank)
            LORA_RANK="${2:?missing value for $1}"
            shift 2
            ;;
        --lora-alpha)
            LORA_ALPHA="${2:?missing value for $1}"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="${2:?missing value for $1}"
            shift 2
            ;;
        --grad-accum|--gradient-accumulation)
            GRAD_ACCUM="${2:?missing value for $1}"
            shift 2
            ;;
        --max-length)
            MAX_LENGTH="${2:?missing value for $1}"
            shift 2
            ;;
        --loss-chunk-size)
            LOSS_CHUNK_SIZE="${2:?missing value for $1}"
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
        --model-loader)
            MODEL_LOADER="${2:?missing value for $1}"
            shift 2
            ;;
        --prompt-encoding-mode)
            PROMPT_ENCODING_MODE="${2:?missing value for $1}"
            shift 2
            ;;
        --npu-fast-delta-rule)
            NPU_FAST_DELTA_RULE="${2:?missing value for $1}"
            shift 2
            ;;
        --device)
            DEVICE="${2:?missing value for $1}"
            shift 2
            ;;
        --seed)
            SEED="${2:?missing value for $1}"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="${2:?missing value for $1}"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="${2:?missing value for $1}"
            shift 2
            ;;
        --base-model)
            BASE_MODEL="${2:?missing value for $1}"
            shift 2
            ;;
        --suffix|--run-suffix)
            RUN_SUFFIX="${2:?missing value for $1}"
            shift 2
            ;;
        --master-port)
            TORCHRUN_MASTER_PORT="${2:?missing value for $1}"
            shift 2
            ;;
        -h|--help)
            sed -n '2,43p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${STAGE}" in
    both|entities|relations) ;;
    *)
        echo "ERROR: invalid --stage '${STAGE}' (expected both|entities|relations)" >&2
        exit 1
        ;;
esac

case "${STRATEGY}" in
    fsdp|deepspeed) ;;
    *)
        echo "ERROR: invalid --strategy '${STRATEGY}' (expected fsdp|deepspeed)" >&2
        exit 1
        ;;
esac

if [[ "${PLE_CPU_OFFLOAD}" == "auto" ]]; then
    if [[ "${STRATEGY}" == "fsdp" ]]; then
        PLE_CPU_OFFLOAD=1
    else
        PLE_CPU_OFFLOAD=0
    fi
fi

if [[ "${STRATEGY}" == "deepspeed" && "${PLE_CPU_OFFLOAD}" == "1" ]]; then
    echo "ERROR: --ple-cpu-offload requires --strategy fsdp (DeepSpeed ZeRO-3 manages all params inside zero.Init)" >&2
    exit 1
fi
if [[ "${STRATEGY}" == "deepspeed" && "${FSDP_OFFLOAD}" == "1" ]]; then
    echo "ERROR: --fsdp-offload cannot be combined with --strategy deepspeed" >&2
    exit 1
fi
if [[ "${STRATEGY}" == "fsdp" && ( "${DS_OFFLOAD}" == "1" || "${DS_PARAM_OFFLOAD}" == "1" ) ]]; then
    echo "ERROR: --ds-offload / --ds-param-offload cannot be combined with --strategy fsdp" >&2
    exit 1
fi

if ! [[ "${NPU_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --npu-count must be a positive integer, got '${NPU_COUNT}'" >&2
    exit 1
fi
if ! [[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --batch-size must be a positive integer, got '${BATCH_SIZE}'" >&2
    exit 1
fi

# 自动保持全局有效 batch size = 8（4 卡 × bs=1 × ga=2 = 8；8 卡 × bs=1 × ga=1 = 8）
if [[ -z "${GRAD_ACCUM}" ]]; then
    DENOM=$((NPU_COUNT * BATCH_SIZE))
    GRAD_ACCUM=$((8 / DENOM))
    if [[ "${GRAD_ACCUM}" -lt 1 ]]; then
        GRAD_ACCUM=1
    fi
fi
EFFECTIVE_BATCH=$((NPU_COUNT * BATCH_SIZE * GRAD_ACCUM))

CLEAN_SUFFIX="${RUN_SUFFIX#"${RUN_SUFFIX%%[!_-]*}"}"
TAG=""
if [[ -n "${CLEAN_SUFFIX}" ]]; then
    TAG="_${CLEAN_SUFFIX}"
fi
if [[ -z "${OUTPUT_ROOT}" ]]; then
    OUTPUT_ROOT="outputs/qwen4_35b_schema1115_two_stage${TAG}"
fi
mkdir -p "${OUTPUT_ROOT}"

TRAIN_SCRIPT="${SCRIPT_DIR}/train_qwen4_npu.py"
PREFLIGHT_SCRIPT="${SCRIPT_DIR}/preflight_qwen4_npu.py"

echo "===== Qwen4-35B-A3B Ascend NPU Runtime Info ====="
hostname
date
echo "PROJECT_DIR       : ${PROJECT_DIR}"
echo "STAGE             : ${STAGE}"
echo "STRATEGY          : ${STRATEGY} (fsdp_offload=${FSDP_OFFLOAD}, ple_cpu_offload=${PLE_CPU_OFFLOAD}, ds_offload=${DS_OFFLOAD}, ds_param_offload=${DS_PARAM_OFFLOAD})"
echo "NPU_COUNT         : ${NPU_COUNT}"
echo "BATCH / GA / EFF  : ${BATCH_SIZE} × ${GRAD_ACCUM} × ${NPU_COUNT} = ${EFFECTIVE_BATCH}"
echo "LR / EPOCHS / LORA: ${LR} / ${EPOCHS} / r=${LORA_RANK}, alpha=${LORA_ALPHA}"
echo "MAX_LENGTH        : ${MAX_LENGTH}"
echo "LOSS_CHUNK_SIZE   : ${LOSS_CHUNK_SIZE}"
echo "ATTN / EXPERTS    : ${ATTN_IMPL} / ${EXPERTS_IMPL} (loader=${MODEL_LOADER}, gdn_patch=${NPU_FAST_DELTA_RULE})"
echo "PROMPT_ENCODING   : ${PROMPT_ENCODING_MODE}"
echo "BASE_MODEL        : ${BASE_MODEL}"
echo "DATA_DIR          : ${DATA_DIR}"
echo "OUTPUT_ROOT       : ${OUTPUT_ROOT}"
echo "FLAGS             : preflight_only=${PREFLIGHT_ONLY} skip_preflight=${SKIP_PREFLIGHT} smoke_only=${SMOKE_ONLY} skip_smoke=${SKIP_SMOKE} resume=${RESUME}"
echo "TMPDIR            : ${TMPDIR}"
echo "HCCL_TIMEOUT      : connect=${HCCL_CONNECT_TIMEOUT}s exec=${HCCL_EXEC_TIMEOUT}s"
echo "PYTORCH_NPU_ALLOC : ${PYTORCH_NPU_ALLOC_CONF}"
echo "ASCEND_VISIBLE    : ${ASCEND_VISIBLE_DEVICES:-<unset>}"
echo "ASCEND_RT_VISIBLE : ${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
which python3
python3 --version
which torchrun || true
npu-smi info || true
echo

# 1. 服务器端预检（不加载 105.84 GB 权重，检查环境/NPU算子/模板防注入/SHA256/全量 tokenizer 长度）
if [[ "${SKIP_PREFLIGHT}" != "1" ]]; then
    echo "===== Step 1: Qwen4-35B-A3B Preflight Check ====="
    python3 "${PREFLIGHT_SCRIPT}" \
        --base-model "${BASE_MODEL}" \
        --data-dir "${DATA_DIR}" \
        --max-length "${MAX_LENGTH}" \
        --require-npu-count "${NPU_COUNT}" \
        --report-json "${OUTPUT_ROOT}/preflight_report.json"
    if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
        echo "Preflight-only completed cleanly."
        exit 0
    fi
elif [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
    echo "ERROR: cannot combine --preflight-only and --skip-preflight" >&2
    exit 1
fi

if [[ "${STAGE}" == "both" ]]; then
    STAGES=("entities" "relations")
else
    STAGES=("${STAGE}")
fi

verify_stage_manifest() {
    local stage_name="$1"
    local stage_dir="$2"
    local is_smoke="$3"
    python3 - "${DATA_DIR}" "${stage_name}" "${stage_dir}" "${is_smoke}" "${EPOCHS}" "${BASE_MODEL}" <<'PY'
import json
from pathlib import Path
import sys

data_dir, stage, stage_dir, is_smoke_s, epochs_s, base_model = sys.argv[1:7]
is_smoke = is_smoke_s == "1"
epochs = int(float(epochs_s))
release = json.loads((Path(data_dir) / "STAGE_RELEASE.json").read_text(encoding="utf-8"))
item = release["stages"][stage]
manifest_path = Path(stage_dir) / "training_manifest.json"
if not manifest_path.is_file():
    raise SystemExit(f"[ERROR] Missing training_manifest.json: {manifest_path}")
receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
expected_sha = item["smoke_sha256"] if is_smoke else item["sha256"]
checks = [
    (receipt.get("completed") is True, "completed != True"),
    (receipt.get("failed") is not True, "failed == True"),
    (receipt.get("saved_weights_bitwise_verified") is True, "saved_weights_bitwise_verified != True"),
    (receipt.get("stage") == stage, f"stage mismatch: {receipt.get('stage')} != {stage}"),
    (receipt.get("smoke_only") == is_smoke, f"smoke_only mismatch: {receipt.get('smoke_only')} != {is_smoke}"),
    (receipt.get("ontology_sha256") == release["ontology_sha256"], "ontology_sha256 mismatch"),
    (receipt.get("data_sha256") == expected_sha, "data_sha256 mismatch"),
    (receipt.get("base_model") == base_model, "base_model mismatch"),
    (isinstance(receipt.get("adapter_final_sha256"), str) and len(receipt["adapter_final_sha256"]) == 64, "invalid adapter_final_sha256"),
]
if not is_smoke:
    exp = receipt.get("observed_exposure") or {}
    checks.append((int(exp.get("min_visits", 0)) >= epochs, f"min_visits={exp.get('min_visits')} < epochs={epochs}"))
    checks.append((int((receipt.get("dataset") or {}).get("rows", 0)) == int(item["rows"]), "dataset row count mismatch"))
failed = [msg for ok, msg in checks if not ok]
if failed:
    raise SystemExit(f"[ERROR] Manifest verification failed for {stage_dir}: " + "; ".join(failed))
print(
    f"[verified] stage={stage} smoke={is_smoke} step={receipt.get('global_step')} "
    f"adapter_sha256={receipt['adapter_final_sha256'][:16]}... "
    f"min_visits={(receipt.get('observed_exposure') or {}).get('min_visits')}",
    flush=True,
)
PY
}

find_latest_verified_checkpoint() {
    local stage_dir="$1"
    python3 - "${stage_dir}" <<'PY'
from pathlib import Path
import sys

stage_dir = Path(sys.argv[1])
candidates = []
for ckpt in stage_dir.glob("checkpoint-*"):
    if not ckpt.is_dir():
        continue
    if (ckpt / "adapter_model.safetensors").is_file() and (ckpt / "training_manifest.json").is_file():
        try:
            step = int(ckpt.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, ckpt))
if not candidates:
    raise SystemExit(f"ERROR: no verified checkpoint-* found under {stage_dir}")
candidates.sort(key=lambda pair: pair[0])
print(candidates[-1][1])
PY
}

launch_stage() {
    local stage_name="$1"
    local is_smoke="$2"
    local stage_out
    if [[ "${is_smoke}" == "1" ]]; then
        stage_out="${OUTPUT_ROOT}/smoke_${stage_name}"
    else
        stage_out="${OUTPUT_ROOT}/${stage_name}"
    fi

    local torchrun_cmd=(torchrun)
    if [[ -n "${TORCHRUN_MASTER_PORT}" ]]; then
        torchrun_cmd+=(--nnodes=1 --nproc_per_node="${NPU_COUNT}" --master_addr=127.0.0.1 --master_port="${TORCHRUN_MASTER_PORT}")
    else
        torchrun_cmd+=(--standalone --nproc_per_node="${NPU_COUNT}")
    fi

    local train_cmd=(
        "${torchrun_cmd[@]}"
        "${TRAIN_SCRIPT}"
        --stage "${stage_name}"
        --data-dir "${DATA_DIR}"
        --base-model "${BASE_MODEL}"
        --output-dir "${stage_out}"
        --quantization-bit 0
        --epochs "${EPOCHS}"
        --learning-rate "${LR}"
        --batch-size "${BATCH_SIZE}"
        --gradient-accumulation "$([[ "${is_smoke}" == "1" ]] && echo 1 || echo "${GRAD_ACCUM}")"
        --lora-rank "${LORA_RANK}"
        --lora-alpha "${LORA_ALPHA}"
        --dropout 0.05
        --warmup-ratio 0.05
        --weight-decay 0.01
        --max-length "${MAX_LENGTH}"
        --seed "${SEED}"
        --logging-steps "$([[ "${is_smoke}" == "1" ]] && echo 1 || echo "${LOGGING_STEPS}")"
        --no-group-by-length
        --strategy "${STRATEGY}"
        --device "${DEVICE}"
        --attn-implementation "${ATTN_IMPL}"
        --experts-implementation "${EXPERTS_IMPL}"
        --model-loader "${MODEL_LOADER}"
        --prompt-encoding-mode "${PROMPT_ENCODING_MODE}"
        --npu-fast-delta-rule "${NPU_FAST_DELTA_RULE}"
        --loss-chunk-size "${LOSS_CHUNK_SIZE}"
    )

    if [[ "${FSDP_OFFLOAD}" == "1" ]]; then
        train_cmd+=(--fsdp-offload)
    fi
    if [[ "${PLE_CPU_OFFLOAD}" == "1" ]]; then
        train_cmd+=(--ple-cpu-offload)
    else
        train_cmd+=(--no-ple-cpu-offload)
    fi
    if [[ "${DS_OFFLOAD}" == "1" ]]; then
        train_cmd+=(--ds-offload)
    fi
    if [[ "${DS_PARAM_OFFLOAD}" == "1" ]]; then
        train_cmd+=(--ds-param-offload)
    fi
    if [[ "${is_smoke}" == "1" ]]; then
        train_cmd+=(--smoke-only --max-steps 2)
    elif [[ "${RESUME}" == "1" ]]; then
        local ckpt_dir
        ckpt_dir="$(find_latest_verified_checkpoint "${stage_out}")"
        echo "[resume] ${stage_name} resuming from ${ckpt_dir}"
        train_cmd+=(--resume-from-checkpoint "${ckpt_dir}")
    fi

    echo "===== Launching stage=${stage_name} (smoke=${is_smoke}) ====="
    printf ' %q' "${train_cmd[@]}"
    echo
    "${train_cmd[@]}"
    verify_stage_manifest "${stage_name}" "${stage_out}" "${is_smoke}"
}

# 2. 冒烟验证（除非 --skip-smoke 或 --resume）
if [[ "${SKIP_SMOKE}" != "1" && "${RESUME}" != "1" ]]; then
    for s in "${STAGES[@]}"; do
        smoke_dir="${OUTPUT_ROOT}/smoke_${s}"
        if [[ "${SMOKE_ONLY}" != "1" && -f "${smoke_dir}/training_manifest.json" ]] && verify_stage_manifest "${s}" "${smoke_dir}" 1 >/dev/null 2>&1; then
            echo "[smoke] Reusing already-verified ${smoke_dir}"
        else
            launch_stage "${s}" 1
        fi
    done
fi

if [[ "${SMOKE_ONLY}" == "1" ]]; then
    echo "===== Qwen4-35B-A3B Smoke Test PASSED ====="
    date
    exit 0
fi

# 3. 正式训练
for s in "${STAGES[@]}"; do
    launch_stage "${s}" 0
done

# 若两阶段均完成，校验 entities 与 relations 权重指纹不同
if [[ "${STAGE}" == "both" ]]; then
    python3 - "${OUTPUT_ROOT}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
ent = json.loads((root / "entities/training_manifest.json").read_text(encoding="utf-8"))
rel = json.loads((root / "relations/training_manifest.json").read_text(encoding="utf-8"))
if ent["adapter_final_sha256"] == rel["adapter_final_sha256"]:
    raise SystemExit("[ERROR] Entities and relations saved identical adapter_final_sha256!")
print(
    "[verified] Distinct two-stage Qwen4-35B-A3B adapters confirmed:\n"
    f"  entities : {ent['adapter_final_sha256']}\n"
    f"  relations: {rel['adapter_final_sha256']}",
    flush=True,
)
PY
fi

echo "===== Qwen4-35B-A3B Training COMPLETE ====="
date
