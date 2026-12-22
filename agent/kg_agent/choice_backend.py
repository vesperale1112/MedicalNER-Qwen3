"""Artifact SHA-256 digest helpers shared by semantic training and NPU inference."""

from __future__ import annotations

import hashlib
from pathlib import Path


def base_input_digest(path):
    """Bind tokenizer and model configuration, not a hash of the base weights."""
    value = hashlib.sha256()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        file = Path(path) / name
        if name in {"config.json", "tokenizer.json", "tokenizer_config.json"} and not file.is_file():
            raise ValueError(f"Missing base input artifact: {name}")
        value.update(name.encode())
        value.update(file.read_bytes() if file.is_file() else b"ABSENT")
    return value.hexdigest()


def adapter_files_digest(path):
    """Compute a deterministic SHA-256 digest over LoRA adapter config and weights."""
    value = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        file = Path(path) / name
        if not file.is_file():
            raise ValueError(f"Missing adapter artifact: {name}")
        value.update(name.encode())
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                value.update(block)
    return value.hexdigest()
