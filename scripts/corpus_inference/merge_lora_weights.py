#!/usr/bin/env python3
"""Merge a verified two-stage LoRA adapter into BF16 base weights (for vLLM merged mode).

Supports two backends:
  - ``safetensors`` (default for ``qwen4-35b``, or whenever ``peft`` is unavailable):
    Shard-by-shard FP32 delta merge directly on the base checkpoint's ``.safetensors`` files
    (``W_merged = (W_base.fp32 + scaling * (B.fp32 @ A.fp32)).to(W_base.dtype)``).
    * Preserves the exact original checkpoint layout & architecture (e.g.
      ``Qwen4MoeForConditionalGeneration`` with ``visual.*``, ``mtp.*``, ``ple.*`` intact).
    * Symlinks untouched shards (e.g. 38.15 GiB PLE, vision tower, MTP, pure routed-expert
      shards) directly to the base model to save disk space and I/O time.
    * Peak host RAM stays under a single shard (~3-10 GiB) and requires only ``torch`` +
      ``safetensors`` (works cleanly inside both ``v4.1`` and ``v4.2`` images or CPU hosts).
    * Enforces 100% ``(lora_A, lora_B)`` mapping coverage, exact matrix shape checks,
      finiteness checks, non-zero weight update checks, and representative forward-pass
      numerical spot-checks comparing ``x @ W_merged.T`` against
      ``x @ W_base.T + scaling * ((x @ A.T) @ B.T)`` with summaries written to
      ``merge_manifest.json``.
  - ``peft``: Legacy ``AutoModelForCausalLM`` + ``PeftModel.merge_and_unload`` flow.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Mapping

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

WRAPPER_SEGMENTS: tuple[str, ...] = (
    "_fsdp_wrapped_module.",
    "_checkpoint_wrapped_module.",
    "_orig_mod.",
)

# Priority order for selecting representative layers in numerical spot-checks.
SPOTCHECK_PROJECTION_PRIORITY: tuple[str, ...] = (
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "in_proj_ba",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_LORA_KEY_RE = re.compile(
    r"^(?P<prefix>.+)\.(?P<kind>lora_A|lora_B)(?:\.(?P<adapter>[^.]+))?\.weight$"
)


def _strip_wrapper_segments(key: str) -> str:
    cleaned = key
    while cleaned.startswith("module."):
        cleaned = cleaned[len("module.") :]
    for seg in WRAPPER_SEGMENTS:
        while seg in cleaned:
            cleaned = cleaned.replace(seg, "")
    return cleaned


def _lookup_pattern_override(
    module_path: str,
    pattern_map: Mapping[str, Any] | None,
    default_value: Any,
) -> Any:
    """Resolve PEFT ``rank_pattern`` / ``alpha_pattern`` overrides by suffix or regex."""
    if not pattern_map:
        return default_value
    for pat, val in pattern_map.items():
        if module_path == pat or module_path.endswith(f".{pat}") or re.search(rf"(^|\.){pat}$", module_path):
            return val
    return default_value


def parse_lora_adapter_pairs(
    adapter_keys: Mapping[str, Any] | list[str] | set[str],
    adapter_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Pair every ``lora_A`` / ``lora_B`` key in an adapter and compute exact PEFT scaling.

    Raises ``NotImplementedError`` for unsupported PEFT variants (DoRA, LoRA bias) and
    ``ValueError`` if any key is unrecognized or unpaired.
    """
    if adapter_config.get("use_dora"):
        raise NotImplementedError("Safetensors delta merge does not support DoRA (use_dora=True)")
    if adapter_config.get("lora_bias"):
        raise NotImplementedError("Safetensors delta merge does not support lora_bias=True")
    if adapter_config.get("modules_to_save"):
        raise NotImplementedError(
            f"Safetensors delta merge does not support modules_to_save={adapter_config.get('modules_to_save')!r}"
        )

    default_r = adapter_config.get("r")
    default_alpha = adapter_config.get("lora_alpha")
    if not isinstance(default_r, int) or default_r <= 0:
        raise ValueError(f"Invalid LoRA rank r={default_r!r} in adapter_config.json")
    if not isinstance(default_alpha, (int, float)) or default_alpha <= 0:
        raise ValueError(f"Invalid lora_alpha={default_alpha!r} in adapter_config.json")

    use_rslora = bool(adapter_config.get("use_rslora", False))
    rank_pattern = adapter_config.get("rank_pattern") or {}
    alpha_pattern = adapter_config.get("alpha_pattern") or {}

    grouped: dict[str, dict[str, str]] = {}
    unexpected_keys: list[str] = []
    for raw_key in sorted(adapter_keys):
        cleaned = _strip_wrapper_segments(str(raw_key))
        m = _LORA_KEY_RE.match(cleaned)
        if not m:
            unexpected_keys.append(str(raw_key))
            continue
        prefix = m.group("prefix")
        if prefix.startswith("base_model.model."):
            module_path = prefix[len("base_model.model.") :]
        elif prefix.startswith("base_model."):
            module_path = prefix[len("base_model.") :]
        else:
            module_path = prefix
        kind = m.group("kind")
        slot = grouped.setdefault(module_path, {})
        if kind in slot:
            raise ValueError(
                f"Duplicate {kind} entry for module {module_path!r}: {slot[kind]!r} vs {raw_key!r}"
            )
        slot[kind] = str(raw_key)

    if unexpected_keys:
        raise ValueError(
            f"Adapter contains {len(unexpected_keys)} unsupported non-LoRA-AB tensor key(s), "
            f"sample={unexpected_keys[:5]}"
        )
    if not grouped:
        raise ValueError("Adapter contains no lora_A / lora_B tensor pairs")

    pairs: list[dict[str, Any]] = []
    for module_path in sorted(grouped):
        slot = grouped[module_path]
        if "lora_A" not in slot or "lora_B" not in slot:
            raise ValueError(
                f"Unpaired LoRA weights for module {module_path!r}: found keys {sorted(slot.keys())}"
            )
        r = int(_lookup_pattern_override(module_path, rank_pattern, default_r))
        alpha = float(_lookup_pattern_override(module_path, alpha_pattern, default_alpha))
        scaling = alpha / math.sqrt(r) if use_rslora else alpha / float(r)
        pairs.append({
            "module_path": module_path,
            "proj_name": module_path.rsplit(".", 1)[-1],
            "a_key": slot["lora_A"],
            "b_key": slot["lora_B"],
            "r": r,
            "alpha": alpha,
            "use_rslora": use_rslora,
            "scaling": scaling,
        })
    return pairs


def resolve_base_weight_key(
    module_path: str,
    base_weight_keys: Mapping[str, Any] | set[str],
) -> str:
    """Map a PEFT module path to its exact base checkpoint ``.weight`` tensor key.

    Handles both identical prefixes and ``AutoModelForCausalLM`` (``model.layers.*``) <->
    ``ForConditionalGeneration`` (``model.language_model.layers.*``) naming differences.
    """
    candidates: list[str] = [f"{module_path}.weight"]
    if module_path.startswith("model.layers."):
        tail = module_path[len("model.") :]
        candidates.append(f"model.language_model.{tail}.weight")
    elif module_path.startswith("model.language_model.layers."):
        tail = module_path[len("model.language_model.") :]
        candidates.append(f"model.{tail}.weight")
    elif module_path.startswith("layers."):
        candidates.append(f"model.{module_path}.weight")
        candidates.append(f"model.language_model.{module_path}.weight")

    matches: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand in base_weight_keys:
            matches.append(cand)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous base weight mapping for LoRA module {module_path!r}: matched {matches}"
        )
    raise KeyError(
        f"LoRA module {module_path!r} did not match any base weight tensor (tried {candidates})"
    )


def map_lora_pairs_to_base_weights(
    pairs: list[dict[str, Any]],
    weight_map: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Resolve 100% of LoRA pairs to unique base weight keys & shard filenames."""
    mapped: list[dict[str, Any]] = []
    used_base_keys: dict[str, str] = {}
    for pair in pairs:
        base_key = resolve_base_weight_key(pair["module_path"], weight_map)
        if base_key in used_base_keys:
            raise ValueError(
                f"Multiple LoRA modules map to the same base tensor {base_key!r}: "
                f"{used_base_keys[base_key]!r} and {pair['module_path']!r}"
            )
        used_base_keys[base_key] = pair["module_path"]
        mapped.append({
            **pair,
            "base_key": base_key,
            "shard": weight_map[base_key],
        })
    return mapped


def select_numerical_spotcheck_targets(
    mapped_pairs: list[dict[str, Any]],
    *,
    max_targets: int = 12,
) -> list[dict[str, Any]]:
    """Select representative LoRA layers covering every distinct projection family.

    Prioritizes Qwen4 GDN (``in_proj_a``, ``in_proj_b``, ``in_proj_qkv``, ``in_proj_z``,
    ``out_proj``), QSA (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``), and shared-expert
    MLP (``gate_proj``, ``up_proj``, ``down_proj``) projections.
    """
    by_proj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in mapped_pairs:
        by_proj[str(item["proj_name"])].append(item)

    ordered_proj_names: list[str] = [p for p in SPOTCHECK_PROJECTION_PRIORITY if p in by_proj]
    for proj in sorted(by_proj):
        if proj not in ordered_proj_names:
            ordered_proj_names.append(proj)

    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    # Always include at least one layer from every distinct projection family.
    for proj in ordered_proj_names:
        cand = by_proj[proj][0]
        selected.append(cand)
        selected_keys.add(cand["base_key"])

    # If the adapter has fewer distinct projection types than max_targets, also sample a deeper layer.
    if len(selected) < max_targets:
        for proj in ordered_proj_names:
            if len(selected) >= max_targets:
                break
            layers = by_proj[proj]
            if len(layers) > 1:
                last = layers[-1]
                if last["base_key"] not in selected_keys:
                    selected.append(last)
                    selected_keys.add(last["base_key"])

    return selected


def _dtype_rel_l2_tolerance(dtype_name: str) -> float:
    name = str(dtype_name).lower()
    if "bfloat16" in name or "bf16" in name:
        return 0.025
    if "float16" in name or "fp16" in name:
        return 0.005
    return 1e-4


def _load_base_weight_map(base_model: Path) -> tuple[dict[str, str], list[str], bool]:
    """Return ``(weight_map, ordered_shards, is_sharded)`` for a safetensors checkpoint."""
    index_path = base_model / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = dict(index_data.get("weight_map") or {})
        if not weight_map:
            raise ValueError(f"Empty weight_map in {index_path}")
        ordered_shards = sorted(set(weight_map.values()))
        return weight_map, ordered_shards, True

    single_sf = base_model / "model.safetensors"
    if single_sf.is_file():
        from safetensors import safe_open

        with safe_open(str(single_sf), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
        return {k: "model.safetensors" for k in keys}, ["model.safetensors"], False

    raise FileNotFoundError(
        f"No model.safetensors.index.json or model.safetensors found under {base_model}"
    )


def _read_safetensors_metadata(path: Path) -> dict[str, str] | None:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata()
    return dict(meta) if meta else None


def _copy_non_weight_files(base_model: Path, output_dir: Path, shard_names: set[str]) -> list[str]:
    """Copy config, tokenizer, index, and remote-code files into ``output_dir``."""
    copied: list[str] = []
    skip_names = set(shard_names) | {"merge_manifest.json"}
    for entry in sorted(base_model.iterdir()):
        if entry.name.startswith(".") or entry.name in skip_names:
            continue
        if entry.is_dir():
            continue
        dst = output_dir / entry.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copy2(entry, dst)
        copied.append(entry.name)
    return copied


def _place_unchanged_shard(src: Path, dst: Path, *, symlink: bool) -> str:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if symlink:
        dst.symlink_to(src.resolve())
        return "symlink"
    shutil.copy2(src, dst)
    return "copy"


def _spotcheck_merged_linear(
    torch_mod: Any,
    *,
    w_base: Any,
    w_merged: Any,
    lora_a: Any,
    lora_b: Any,
    scaling: float,
    base_key: str,
    proj_name: str,
    seed: int,
    batch_size: int,
) -> dict[str, Any]:
    """Numerically verify ``x @ W_merged.T`` against ``x @ W_base.T + scaling * ((x @ A.T) @ B.T)``."""
    in_features = int(w_base.shape[1])
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(int(seed))
    x_fp32 = torch_mod.randn((batch_size, in_features), generator=gen, dtype=torch_mod.float32) * 0.5
    x_native = x_fp32.to(dtype=w_base.dtype)
    x_eval = x_native.float()

    w_base_f = w_base.float()
    w_merged_f = w_merged.float()
    a_f = lora_a.float()
    b_f = lora_b.float()

    y_base = x_eval @ w_base_f.T
    y_lora = ((x_eval @ a_f.T) @ b_f.T) * float(scaling)
    y_ref = y_base + y_lora
    y_merged_fp32 = x_eval @ w_merged_f.T
    y_merged_native = (x_native @ w_merged.T).float()

    err_fp32 = y_merged_fp32 - y_ref
    err_native = y_merged_native - y_ref
    ref_norm = float(y_ref.norm().item())
    denom = max(ref_norm, 1e-8)

    max_abs_err = float(err_fp32.abs().max().item())
    rel_l2_err = float(err_fp32.norm().item()) / denom
    native_max_abs_err = float(err_native.abs().max().item())
    native_rel_l2_err = float(err_native.norm().item()) / denom
    output_delta_l2 = float((y_merged_fp32 - y_base).norm().item())
    weight_delta_l2 = float((w_merged_f - w_base_f).norm().item())
    lora_delta_fp32_max = float((((b_f @ a_f) * float(scaling)).abs().max()).item())

    tol = _dtype_rel_l2_tolerance(str(w_base.dtype))
    passed = (
        math.isfinite(max_abs_err)
        and math.isfinite(rel_l2_err)
        and rel_l2_err <= tol
        and (lora_delta_fp32_max == 0.0 or (weight_delta_l2 > 0.0 and output_delta_l2 > 0.0))
    )

    result = {
        "base_key": base_key,
        "proj_name": proj_name,
        "shape": [int(w_base.shape[0]), int(w_base.shape[1])],
        "dtype": str(w_base.dtype),
        "lora_rank": int(lora_a.shape[0]),
        "scaling": round(float(scaling), 6),
        "weight_delta_l2": round(weight_delta_l2, 6),
        "lora_delta_fp32_max": round(lora_delta_fp32_max, 8),
        "output_delta_l2": round(output_delta_l2, 6),
        "max_abs_err": round(max_abs_err, 6),
        "rel_l2_err": round(rel_l2_err, 6),
        "native_max_abs_err": round(native_max_abs_err, 6),
        "native_rel_l2_err": round(native_rel_l2_err, 6),
        "tolerance_rel_l2": tol,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"Numerical spot-check FAILED for {base_key}: "
            f"rel_l2_err={rel_l2_err:.6g} (tol={tol}), "
            f"weight_delta_l2={weight_delta_l2:.6g}, output_delta_l2={output_delta_l2:.6g}"
        )
    return result


def merge_safetensors_checkpoint(
    *,
    base_model: Path,
    adapter_dir: Path,
    output_dir: Path,
    profile_name: str,
    stage: str,
    receipt: dict[str, Any] | None = None,
    symlink_unchanged: bool = True,
    verify_seed: int = 42,
    verify_batch: int = 4,
    verify_max_layers: int = 12,
    torch_mod: Any = None,
    load_file_fn: Any = None,
    save_file_fn: Any = None,
    read_metadata_fn: Any = None,
    load_weight_map_fn: Any = None,
) -> dict[str, Any]:
    """Perform shard-by-shard FP32 LoRA delta merge directly on safetensors files."""
    if torch_mod is None:
        import torch as torch_mod  # type: ignore
    if load_file_fn is None or save_file_fn is None:
        from safetensors.torch import load_file as _st_load_file, save_file as _st_save_file

        load_file_fn = load_file_fn or _st_load_file
        save_file_fn = save_file_fn or _st_save_file
    if read_metadata_fn is None:
        read_metadata_fn = _read_safetensors_metadata
    if load_weight_map_fn is None:
        load_weight_map_fn = _load_base_weight_map

    t0 = time.monotonic()
    base_model = Path(base_model)
    adapter_dir = Path(adapter_dir)
    output_dir = Path(output_dir)
    if output_dir.resolve() == base_model.resolve():
        raise ValueError(f"Refusing to merge in-place into base_model directory: {base_model}")

    adapter_cfg_path = adapter_dir / "adapter_config.json"
    adapter_sf_path = adapter_dir / "adapter_model.safetensors"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json: {adapter_cfg_path}")
    if not adapter_sf_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors: {adapter_sf_path}")

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    adapter_tensors = load_file_fn(str(adapter_sf_path), device="cpu")
    lora_pairs = parse_lora_adapter_pairs(adapter_tensors, adapter_cfg)

    weight_map, ordered_shards, is_sharded = load_weight_map_fn(base_model)
    mapped_pairs = map_lora_pairs_to_base_weights(lora_pairs, weight_map)
    if len(mapped_pairs) != len(lora_pairs):
        raise RuntimeError(
            f"Incomplete LoRA mapping: mapped {len(mapped_pairs)} / {len(lora_pairs)} pairs"
        )

    pairs_by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in mapped_pairs:
        pairs_by_shard[item["shard"]].append(item)

    spotcheck_targets = select_numerical_spotcheck_targets(
        mapped_pairs, max_targets=verify_max_layers
    )
    spotcheck_keys = {item["base_key"]: idx for idx, item in enumerate(spotcheck_targets)}

    output_dir.mkdir(parents=True, exist_ok=True)
    copied_aux = _copy_non_weight_files(base_model, output_dir, set(ordered_shards))

    modified_shards: list[str] = []
    symlinked_shards: list[str] = []
    copied_shards: list[str] = []
    spotcheck_results: list[dict[str, Any]] = []
    merged_tensor_count = 0
    nonzero_updated_tensors = 0
    total_changed_elements = 0

    print(
        f"[merge:safetensors] Base={base_model} ({len(ordered_shards)} shard(s)), "
        f"adapter={adapter_dir} ({len(mapped_pairs)} LoRA tensor pairs -> "
        f"{len(pairs_by_shard)} modified shard(s), "
        f"{len(ordered_shards) - len(pairs_by_shard)} untouched shard(s), "
        f"spotcheck={len(spotcheck_keys)} layers)",
        flush=True,
    )

    for shard_idx, shard_name in enumerate(ordered_shards, start=1):
        src_shard = base_model / shard_name
        dst_shard = output_dir / shard_name
        if not src_shard.is_file():
            raise FileNotFoundError(f"Missing base shard listed in index: {src_shard}")

        shard_pairs = pairs_by_shard.get(shard_name)
        if not shard_pairs:
            mode_used = _place_unchanged_shard(src_shard, dst_shard, symlink=symlink_unchanged)
            if mode_used == "symlink":
                symlinked_shards.append(shard_name)
            else:
                copied_shards.append(shard_name)
            continue

        t_shard = time.monotonic()
        shard_meta = read_metadata_fn(src_shard)
        shard_tensors = dict(load_file_fn(str(src_shard), device="cpu"))

        for item in shard_pairs:
            base_key = item["base_key"]
            if base_key not in shard_tensors:
                raise KeyError(f"Base weight {base_key!r} missing inside shard {src_shard}")
            w_base = shard_tensors[base_key]
            lora_a = adapter_tensors[item["a_key"]]
            lora_b = adapter_tensors[item["b_key"]]
            r = int(item["r"])
            scaling = float(item["scaling"])

            if w_base.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2:
                raise ValueError(
                    f"Expected 2D matrices for {base_key}: "
                    f"W={tuple(w_base.shape)}, A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
                )
            if tuple(lora_b.shape) != (int(w_base.shape[0]), r) or tuple(lora_a.shape) != (
                r,
                int(w_base.shape[1]),
            ):
                raise ValueError(
                    f"LoRA shape mismatch for {base_key}: W={tuple(w_base.shape)}, "
                    f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}, r={r}"
                )

            with torch_mod.no_grad():
                delta_fp32 = (lora_b.float() @ lora_a.float()) * scaling
                w_merged = (w_base.float() + delta_fp32).to(dtype=w_base.dtype).contiguous()
                if not bool(torch_mod.isfinite(w_merged).all().item()):
                    raise RuntimeError(f"Non-finite merged weight detected in {base_key}")
                changed_elems = int((w_merged != w_base).sum().item())
                if changed_elems > 0:
                    nonzero_updated_tensors += 1
                    total_changed_elements += changed_elems

                if base_key in spotcheck_keys:
                    sc_idx = spotcheck_keys[base_key]
                    sc = _spotcheck_merged_linear(
                        torch_mod,
                        w_base=w_base,
                        w_merged=w_merged,
                        lora_a=lora_a,
                        lora_b=lora_b,
                        scaling=scaling,
                        base_key=base_key,
                        proj_name=item["proj_name"],
                        seed=verify_seed + sc_idx,
                        batch_size=verify_batch,
                    )
                    spotcheck_results.append(sc)

            shard_tensors[base_key] = w_merged
            merged_tensor_count += 1

        tmp_shard = dst_shard.with_name(f".{dst_shard.name}.tmp.{os.getpid()}")
        if dst_shard.is_symlink():
            dst_shard.unlink()
        save_file_fn(shard_tensors, str(tmp_shard), metadata=shard_meta)
        os.replace(tmp_shard, dst_shard)
        modified_shards.append(shard_name)
        print(
            f"[merge:safetensors] [{shard_idx}/{len(ordered_shards)}] {shard_name}: "
            f"merged {len(shard_pairs)} tensor(s) in {time.monotonic() - t_shard:.1f}s",
            flush=True,
        )
        del shard_tensors
        gc.collect()

    if merged_tensor_count != len(lora_pairs):
        raise RuntimeError(
            f"Merged tensor count mismatch: merged {merged_tensor_count} vs expected {len(lora_pairs)}"
        )
    if nonzero_updated_tensors == 0:
        raise RuntimeError(
            "Zero weights changed after LoRA merge; adapter weights appear to be all zeros or ineffective"
        )
    if len(spotcheck_results) != len(spotcheck_keys):
        raise RuntimeError(
            f"Spot-check count mismatch: checked {len(spotcheck_results)} vs planned {len(spotcheck_keys)}"
        )

    elapsed = round(time.monotonic() - t0, 2)
    max_rel_l2 = max((r["rel_l2_err"] for r in spotcheck_results), default=0.0)
    max_abs = max((r["max_abs_err"] for r in spotcheck_results), default=0.0)

    meta: dict[str, Any] = {
        "profile": profile_name,
        "stage": stage,
        "merge_backend": "safetensors",
        "base_model": str(base_model),
        "adapter_dir": str(adapter_dir),
        "adapter_final_sha256": receipt.get("adapter_final_sha256") if receipt else None,
        "adapter_files_sha256": receipt.get("adapter_files_sha256") if receipt else None,
        "schema_version": receipt.get("schema_version") if receipt else None,
        "checkpoint_sharded": is_sharded,
        "total_lora_pairs": len(lora_pairs),
        "merged_tensor_count": merged_tensor_count,
        "nonzero_updated_tensors": nonzero_updated_tensors,
        "total_changed_elements": total_changed_elements,
        "total_shards": len(ordered_shards),
        "modified_shards_count": len(modified_shards),
        "symlinked_shards_count": len(symlinked_shards),
        "copied_shards_count": len(copied_shards),
        "modified_shards": modified_shards,
        "symlinked_shards": symlinked_shards,
        "copied_shards": copied_shards,
        "copied_auxiliary_files": copied_aux,
        "numerical_spotcheck": {
            "passed": all(r["passed"] for r in spotcheck_results),
            "seed": verify_seed,
            "batch_size": verify_batch,
            "checked_count": len(spotcheck_results),
            "max_rel_l2_err": round(max_rel_l2, 6),
            "max_abs_err": round(max_abs, 6),
            "layers": spotcheck_results,
        },
        "merged_unix": time.time(),
        "elapsed_seconds": elapsed,
    }
    manifest_tmp = output_dir / f".merge_manifest.json.tmp.{os.getpid()}"
    manifest_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, output_dir / "merge_manifest.json")

    print(
        f"[merge:safetensors] Done in {elapsed:.1f}s -> {output_dir} "
        f"(merged={merged_tensor_count}/{len(lora_pairs)}, nonzero={nonzero_updated_tensors}, "
        f"modified_shards={len(modified_shards)}, symlinked_shards={len(symlinked_shards)}, "
        f"spotcheck={len(spotcheck_results)} PASS max_rel_l2={max_rel_l2:.6f})",
        flush=True,
    )
    return meta


def merge_peft_checkpoint(
    *,
    base_model: Path,
    adapter_dir: Path,
    output_dir: Path,
    profile: Any,
    stage: str,
    receipt: dict[str, Any] | None,
    max_shard_size: str = "5GB",
) -> dict[str, Any]:
    """Legacy PEFT merge path via ``AutoModelForCausalLM`` + ``merge_and_unload``."""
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

    print(f"[merge:peft] Loading base model on CPU from {base_model}...", flush=True)
    base_obj = AutoModelForCausalLM.from_pretrained(str(base_model), **load_kwargs)
    print(f"[merge:peft] Loaded {type(base_obj).__name__} in {time.monotonic() - t0:.1f}s", flush=True)

    print(f"[merge:peft] Attaching LoRA adapter ({adapter_dir})...", flush=True)
    peft_model = _load_first_adapter(PeftModel, LoraConfig, base_obj, str(adapter_dir), stage)
    _restore_exact_lora_tensors_from_disk(peft_model, stage, adapter_dir)

    t_merge = time.monotonic()
    print("[merge:peft] Running merge_and_unload(safe_merge=True)...", flush=True)
    merged = peft_model.merge_and_unload(safe_merge=True)
    print(f"[merge:peft] Merged in {time.monotonic() - t_merge:.1f}s", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge:peft] Saving merged BF16 checkpoint to {output_dir}...", flush=True)
    merged.save_pretrained(str(output_dir), safe_serialization=True, max_shard_size=max_shard_size)

    tok_kwargs = {"local_files_only": True}
    if profile.trust_remote_code:
        tok_kwargs["trust_remote_code"] = True
    tokenizer = AutoTokenizer.from_pretrained(str(base_model), **tok_kwargs)
    tokenizer.save_pretrained(str(output_dir))

    for py_file in base_model.glob("*.py"):
        dst = output_dir / py_file.name
        if not dst.exists():
            shutil.copy2(py_file, dst)

    meta = {
        "profile": profile.name,
        "stage": stage,
        "merge_backend": "peft",
        "base_model": str(base_model),
        "adapter_dir": str(adapter_dir),
        "adapter_final_sha256": receipt.get("adapter_final_sha256") if receipt else None,
        "adapter_files_sha256": receipt.get("adapter_files_sha256") if receipt else None,
        "schema_version": receipt.get("schema_version") if receipt else None,
        "merged_unix": time.time(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (output_dir / "merge_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[merge:peft] Done in {time.monotonic() - t0:.1f}s -> {output_dir}", flush=True)
    return meta


def resolve_merge_backend(requested: str, profile_name: str) -> str:
    mode = (requested or "auto").strip().lower()
    if mode in ("safetensors", "peft"):
        return mode
    if mode != "auto":
        raise ValueError(f"Unsupported --merge-backend {requested!r}; choose auto|safetensors|peft")
    if profile_name == "qwen4-35b":
        return "safetensors"
    try:
        import peft  # noqa: F401

        return "peft"
    except ImportError:
        return "safetensors"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="e.g. qwen4-35b or qwen3-8b-v2-ep2")
    parser.add_argument("--stage", choices=("entities", "relations"), required=True)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--merge-backend",
        choices=("auto", "safetensors", "peft"),
        default="auto",
        help="Shard-level safetensors delta merge (default for qwen4-35b) or legacy PEFT merge",
    )
    parser.add_argument(
        "--symlink-unchanged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In safetensors mode, symlink untouched base shards (saves 38+ GiB PLE/visual/mtp space)",
    )
    parser.add_argument("--verify-seed", type=int, default=42)
    parser.add_argument("--verify-batch", type=int, default=4)
    parser.add_argument("--verify-max-layers", type=int, default=12)
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--skip-manifest-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    profile = get_profile(resolve_profile_name(args.profile))
    base_model = Path(args.base_model or profile.base_model)
    adapter_dir = Path(
        args.adapter or (profile.entity_adapter if args.stage == "entities" else profile.relation_adapter)
    )

    receipt: dict[str, Any] | None = None
    if not args.skip_manifest_check:
        print(f"[merge] Verifying adapter manifest: {adapter_dir} (stage={args.stage})...", flush=True)
        receipt = check_adapter_manifest(adapter_dir, args.stage)
        print(f"[merge] Manifest verified: adapter_final_sha256={receipt['adapter_final_sha256']}", flush=True)

    backend = resolve_merge_backend(args.merge_backend, profile.name)
    print(f"[merge] Resolved merge backend: {backend} (profile={profile.name}, stage={args.stage})", flush=True)

    if backend == "safetensors":
        merge_safetensors_checkpoint(
            base_model=base_model,
            adapter_dir=adapter_dir,
            output_dir=args.output_dir,
            profile_name=profile.name,
            stage=args.stage,
            receipt=receipt,
            symlink_unchanged=args.symlink_unchanged,
            verify_seed=args.verify_seed,
            verify_batch=args.verify_batch,
            verify_max_layers=args.verify_max_layers,
        )
    else:
        merge_peft_checkpoint(
            base_model=base_model,
            adapter_dir=adapter_dir,
            output_dir=args.output_dir,
            profile=profile,
            stage=args.stage,
            receipt=receipt,
            max_shard_size=args.max_shard_size,
        )


if __name__ == "__main__":
    main()
