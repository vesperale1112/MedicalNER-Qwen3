#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
qwen_root="$(cd "$run_dir/../../.." && pwd)"
source "$qwen_root/activate.sh"
export PYTHONPATH="$run_dir/implementation/agent"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
cd "$run_dir"
exec python "$run_dir/scripts/run_stages.py"
