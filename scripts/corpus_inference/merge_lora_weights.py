#!/usr/bin/env python3
"""Merge a verified two-stage LoRA adapter into BF16 base weights (for vLLM merged mode).

Runs cleanly on CPU RAM (recommended on 120G-480G compute nodes or debug host) without
altering the original base model or LoRA adapter directories. Verifies the adapter's
``training_manifest.json`` SHA-256 contract before merging.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_DIR = ROOT / "benchmarks" / "inference"
AGENT_DIR = ROOT / "agent"
for _extra in (INFERENCE_DIR, AGENT_DIR):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from model_profiles import get_profile, resolve_profile_name
from npu_generator import (
    _load_first_adapter,
    _resolve_from_pretrained_dtype_kwarg,
    _restore_exact_lora_tensors_from_disk,
    check_adapter_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="e.g. qwen3-8b-v2-ep2 or qwen4-35b")
    parser.add_argument("--stage", choices=("entities", "relations"), required=True)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-shard-size", default="5GB")
    args = parser.parse_args()

    profile = get_profile(resolve_profile_name(args.profile))
    base_model = Path(args.base_model or profile.base_model)
    adapter_dir = Path(
        args.adapter or (profile.entity_adapter if args.stage == "entities" else profile.relation_adapter)
    )

    print(f"[merge] Verifying adapter manifest: {adapter_dir} (stage={args.stage})...", flush=True)
    receipt = check_adapter_manifest(adapter_dir, args.stage)
    print(f"[merge] Manifest verified: adapter_final_sha256={receipt['adapter_final_sha256']}", flush=True)

    import torch
    import transformers
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    load_kwargs = {
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        **_resolve_from_pretrained_dtype_kwarg(transformers, torch.bfloat16),
    }
    if profile.trust_remote_code:
        load_kwargs["trust_remote_code"] = True

    print(f"[merge] Loading base model on CPU from {base_model}...", flush=True)
    base_obj = AutoModelForCausalLM.from_pretrained(str(base_model), **load_kwargs)
    print(f"[merge] Loaded {type(base_obj).__name__} in {time.monotonic() - t0:.1f}s", flush=True)

    print(f"[merge] Attaching LoRA adapter ({adapter_dir})...", flush=True)
    peft_model = _load_first_adapter(PeftModel, LoraConfig, base_obj, str(adapter_dir), args.stage)
    _restore_exact_lora_tensors_from_disk(peft_model, args.stage, adapter_dir)

    t_merge = time.monotonic()
    print("[merge] Running merge_and_unload(safe_merge=True)...", flush=True)
    merged = peft_model.merge_and_unload(safe_merge=True)
    print(f"[merge] Merged in {time.monotonic() - t_merge:.1f}s", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] Saving merged BF16 checkpoint to {args.output_dir}...", flush=True)
    merged.save_pretrained(str(args.output_dir), safe_serialization=True, max_shard_size=args.max_shard_size)

    tok_kwargs = {"local_files_only": True}
    if profile.trust_remote_code:
        tok_kwargs["trust_remote_code"] = True
    tokenizer = AutoTokenizer.from_pretrained(str(base_model), **tok_kwargs)
    tokenizer.save_pretrained(str(args.output_dir))

    # Preserve any custom remote-code Python files from base_model (e.g. Qwen4 tokenizer/modeling files)
    for py_file in base_model.glob("*.py"):
        dst = args.output_dir / py_file.name
        if not dst.exists():
            shutil.copy2(py_file, dst)

    meta = {
        "profile": profile.name,
        "stage": args.stage,
        "base_model": str(base_model),
        "adapter_dir": str(adapter_dir),
        "adapter_final_sha256": receipt["adapter_final_sha256"],
        "adapter_files_sha256": receipt["adapter_files_sha256"],
        "schema_version": receipt.get("schema_version"),
        "merged_unix": time.time(),
    }
    (args.output_dir / "merge_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[merge] Done in {time.monotonic() - t0:.1f}s -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
