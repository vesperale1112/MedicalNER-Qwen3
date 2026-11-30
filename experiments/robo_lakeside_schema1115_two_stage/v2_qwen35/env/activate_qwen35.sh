#!/usr/bin/env bash
export QWEN_WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$QWEN_WORKSPACE/.venv_qwen35/bin/activate"
export UV_CACHE_DIR="$QWEN_WORKSPACE/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$QWEN_WORKSPACE/.python"
export UV_PYTHON_BIN_DIR="$QWEN_WORKSPACE/.tools/bin"
export PIP_CACHE_DIR="$QWEN_WORKSPACE/.cache/pip"
export XDG_CACHE_HOME="$QWEN_WORKSPACE/.cache"
export HF_HOME="$QWEN_WORKSPACE/.cache/huggingface"
export MODELSCOPE_CACHE="$QWEN_WORKSPACE/.cache/modelscope"
export TORCH_HOME="$QWEN_WORKSPACE/.cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$QWEN_WORKSPACE/.cache/torchinductor"
export TRITON_CACHE_DIR="$QWEN_WORKSPACE/.cache/triton"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TMPDIR="$QWEN_WORKSPACE/.cache/tmp"
export USE_MODELSCOPE_HUB=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
