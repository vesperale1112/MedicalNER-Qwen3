#!/usr/bin/env bash
set -euo pipefail
run_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
qwen_root="$(cd "$run_dir/../../.." && pwd)"
source "$qwen_root/activate.sh"
python - "$run_dir" <<'PY'
import hashlib,json,sys
from pathlib import Path
run=Path(sys.argv[1]); pause=json.loads((run/'comparison/PAUSE_RECORD.json').read_text())
assert (run/'comparison/WORKFLOW_STATUS.json').is_file()
workflow=json.loads((run/'comparison/WORKFLOW_STATUS.json').read_text())
assert workflow['status'] in ('complete','needs_attention'), 'inference still running'
assert (run/'logs/train.status').read_text().strip()=='paused'
contract=json.loads((run/'TRAINING_CONTRACT.json').read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
for split in ('train','dev'):
    assert sha(run/contract[split+'_file'])==contract[split+'_sha256']
for name,digest in pause['files_sha256'].items():
    assert sha(Path(pause['resume_checkpoint'])/name)==digest, name
assert sha(Path(pause['resume_config']))==pause['resume_config_sha256']
print('RESUME_VERIFIED',pause['checkpoint_step'],'of',pause['planned_total_steps'],flush=True)
PY
export CUDA_VISIBLE_DEVICES=0,1 FORCE_TORCHRUN=1 NPROC_PER_NODE=2 NNODES=1
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29531
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 CUDA_CACHE_PATH="$qwen_root/.cache/cuda"
printf 'running_resumed\n' > "$run_dir/logs/train.status"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "resume_failed exit=%s\n" "$code" > "$run_dir/logs/train.status"; fi' EXIT
cd "$run_dir"
llamafactory-cli train "$run_dir/configs/resume_after_halfway.yaml"
python - "$run_dir" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1]);contract=json.loads((run/'TRAINING_CONTRACT.json').read_text())
output=Path(contract['outputs'])/'qlora_balanced_8k'
state=json.loads((output/'trainer_state.json').read_text())
assert state['global_step']==504, 'training did not reach all 504 steps'
assert (output/'adapter_model.safetensors').stat().st_size>0
assert state['best_model_checkpoint'], 'missing best checkpoint selection'
print('RESUME_FINAL_STATE_VERIFIED',state['global_step'],state['best_model_checkpoint'],flush=True)
PY
printf 'complete\n' > "$run_dir/logs/train.status"
