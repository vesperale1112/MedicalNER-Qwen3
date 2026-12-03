#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
qwen_root="$(cd "$run_dir/../../.." && pwd)"
source "$qwen_root/activate.sh"
printf 'running\n' > "$run_dir/logs/length_audit.status"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "failed exit=%s\n" "$code" > "$run_dir/logs/length_audit.status"; fi' EXIT
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -u "$run_dir/scripts/balance_and_audit.py" --tokenizer "$qwen_root/models/Qwen3-8B" --cutoff 8192
printf 'complete\n' > "$run_dir/logs/length_audit.status"
