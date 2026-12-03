#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
qwen_root="$(cd "$run_dir/../../.." && pwd)"
source "$qwen_root/activate.sh"
job_kind="${1:-train}"
case "$job_kind" in
  smoke) config_name=smoke_longest_8k.yaml ;;
  train) config_name=train_balanced_8k.yaml ;;
  *) printf 'Usage: run_training.sh smoke|train\n'; exit 2 ;;
esac
mkdir -p "$run_dir/logs"
status_path="$run_dir/logs/$job_kind.status"
printf 'preflight\n' > "$status_path"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "failed exit=%s\n" "$code" > "$status_path"; fi' EXIT
python - "$run_dir" "$config_name" "$job_kind" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);config=sys.argv[2];kind=sys.argv[3]
contract=json.loads((root/'TRAINING_CONTRACT.json').read_text())
for prefix in ('train','dev','smoke'):
    assert hashlib.sha256((root/contract[prefix+'_file']).read_bytes()).hexdigest()==contract[prefix+'_sha256'],prefix+' data changed'
assert hashlib.sha256((root/'configs'/config).read_bytes()).hexdigest()==contract['config_sha256'][config],'training config changed'
assert contract['train_counts']['who']==contract['train_counts']['articles']
if kind=='train':
    status=(root/'logs/smoke.status').read_text().strip()
    assert status=='complete','longest-sample GPU smoke test has not passed'
print('TRAINING_PREFLIGHT_OK',kind,contract['train_counts'],flush=True)
PY
export CUDA_VISIBLE_DEVICES=0,1
export FORCE_TORCHRUN=1
export NPROC_PER_NODE=2
export NNODES=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-29531}"
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export CUDA_CACHE_PATH="$qwen_root/.cache/cuda"
mkdir -p "$CUDA_CACHE_PATH"
printf 'running\n' > "$status_path"
cd "$run_dir"
llamafactory-cli train "$run_dir/configs/$config_name"
python - "$run_dir" "$job_kind" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);kind=sys.argv[2]
contract=json.loads((root/'TRAINING_CONTRACT.json').read_text())
output=Path(contract['outputs'])/('smoke_longest_8k' if kind=='smoke' else 'qlora_balanced_8k')
state=json.loads((output/'trainer_state.json').read_text())
assert state['global_step']>=2,'trainer exited before completing actual optimizer steps'
assert (output/'adapter_model.safetensors').is_file(),'missing trained LoRA weights'
print('TRAINING_RESULT_VERIFIED',kind,'global_step',state['global_step'],flush=True)
PY
printf 'complete\n' > "$status_path"
if [ "$job_kind" = train ]; then
  printf 'running\n' > "$run_dir/logs/post_train_sanity.status"
  if CUDA_VISIBLE_DEVICES=1 python "$run_dir/scripts/post_train_sanity.py" > "$run_dir/logs/post_train_sanity.log" 2>&1; then
    printf 'complete\n' > "$run_dir/logs/post_train_sanity.status"
  else
    printf 'failed\n' > "$run_dir/logs/post_train_sanity.status"
  fi
fi
