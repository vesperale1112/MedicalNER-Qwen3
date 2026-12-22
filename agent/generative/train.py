"""Canonical LoRA parameter fingerprinting shared by two-stage training and inference."""

from __future__ import annotations

import hashlib


def adapter_fingerprint(model, adapter):
    """Compute a deterministic FP32 SHA-256 fingerprint for one loaded PEFT adapter."""
    result, count = hashlib.sha256(), 0
    for name, parameter in sorted(model.named_parameters()):
        if "lora_" in name and f".{adapter}." in name:
            result.update(name.replace(f".{adapter}.", ".ADAPTER.").encode())
            result.update(str(tuple(parameter.shape)).encode())
            result.update(
                parameter.detach().float().cpu().contiguous().numpy().tobytes()
            )
            count += 1
    if not count:
        raise RuntimeError(f"No LoRA parameters found for {adapter}")
    return result.hexdigest()
