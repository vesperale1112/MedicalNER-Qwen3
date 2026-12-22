"""Ascend NPU & CUDA multi-architecture two-stage generator (Qwen3-8B / Qwen3.8-27B / Qwen4-35B-A3B).

Supports:
- **Qwen3-8B** (``qwen3-8b``): single-NPU/GPU BF16 + dual LoRA (backward compatible).
- **Qwen3.8-27B** (``qwen38-27b``): 2x Ascend 910B balanced multi-device sharding,
  ``npu_flash_attn.py`` SDPA self-test, and ``npu_gated_delta_rule.py`` exact NPU
  Gated DeltaNet patch.
- **Qwen4-35B-A3B** (``qwen4-35b``): ``trust_remote_code=True``, canonical anti-injection
  ``qwen4_encoding.py`` direct ``apply_chat_template(..., tokenize=True, enable_thinking=False)``,
  ``experts_implementation="grouped_mm"``, Layer-2 38.15 GiB PLE N-gram CPU offload
  (``_CpuOffloadedEmbedding``) before balanced multi-NPU dispatch (fits 2x or 4x 910B),
  and per-process local ``/tmp`` Triton/Inductor cache isolation.
- **Zero-reload LoRA + Base serial execution**: load base + ``entities`` + ``relations``
  LoRAs once, run LoRA via ``set_adapter(stage)``, and run pure base model via
  ``model.disable_adapter()`` (or pure base without PEFT when ``load_adapters=False``).
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import gc
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_DIR = Path(__file__).resolve().parent
AGENT_DIR = ROOT / "agent"
DOCKER_DIR = ROOT / "docker"
QWEN38_SCRIPTS_DIR = ROOT / "experiments" / "qwen38_27b_schema1115_two_stage" / "scripts"
QWEN4_SCRIPTS_DIR = ROOT / "experiments" / "qwen4_35b_schema1115_two_stage" / "scripts"

for _extra in (AGENT_DIR, INFERENCE_DIR):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from generative.chat import render_prompt
from generative.train import adapter_fingerprint
from kg_agent.choice_backend import adapter_files_digest
from model_profiles import get_profile, infer_profile_from_model_type
from semantic import protocol as base_protocol
from semantic.data import sha
from semantic.runtime import decode_completion

_INERT_PEFT_FIELD_DEFAULTS = {
    "alora_invocation_tokens": (None,),
    "arrow_config": (None,),
    "astra_config": (None,),
    "corda_config": (None,),
    "ensure_weight_tying": (False, None),
    "eva_config": (None,),
    "exclude_modules": (None,),
    "kasa_config": (None,),
    "lora_bias": (False, None),
    "lora_ga_config": (None,),
    "monteclora_config": (None,),
    "qalora_group_size": (16, None),
    "target_parameters": (None,),
    "trainable_token_indices": (None,),
    "use_bdlora": (False, None),
    "use_qalora": (False, None),
    "use_rslora": (False, None),
    "use_dora": (False, None),
    "velora_config": (None,),
    "megatron_config": (None,),
    "megatron_core": ("megatron.core", None),
    "loftq_config": ({}, None),
    "alpha_pattern": ({}, None),
    "rank_pattern": ({}, None),
}


def _ensure_script_dir_on_path(directory: Path) -> None:
    if directory.is_dir() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


def configure_local_triton_cache(tmp_dir: str | Path | None = None) -> dict[str, str]:
    """Ensure Triton-Ascend / TorchInductor caches live on container-local ``/tmp``."""
    base_tmp = Path(tmp_dir) if tmp_dir is not None else Path(os.environ.get("TMPDIR") or "/tmp")
    raw_scope = (
        os.environ.get("JobID")
        or os.environ.get("VC_JOB_ID")
        or os.environ.get("HOSTNAME")
        or f"pid{os.getpid()}"
    )
    scope = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_scope).strip("_") or "default"
    triton_home = base_tmp / f"qwen4_infer_triton_{scope}"
    triton_cache = triton_home / "cache"
    triton_dump = triton_home / "dump"
    triton_override = triton_home / "override"
    inductor_cache = base_tmp / f"qwen4_infer_inductor_{scope}"
    for directory in (triton_cache, triton_dump, triton_override, inductor_cache):
        directory.mkdir(parents=True, exist_ok=True)
    updates = {
        "TRITON_HOME": str(triton_home),
        "TRITON_CACHE_DIR": str(triton_cache),
        "TRITON_DUMP_DIR": str(triton_dump),
        "TRITON_OVERRIDE_DIR": str(triton_override),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
    }
    for key, val in updates.items():
        if not os.environ.get(key):
            os.environ[key] = val
    return {key: os.environ[key] for key in updates}


def check_adapter_manifest(
    path: str | Path,
    stage: str,
    *,
    require_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate LoRA adapter manifest & files without requiring base_input_sha256."""
    if stage not in ("entities", "relations"):
        raise ValueError(f"Unknown semantic adapter stage: {stage!r}")
    adapter_dir = Path(path)
    manifest_path = adapter_dir / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing training_manifest.json in {adapter_dir}")
    receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
    if receipt.get("contract") != base_protocol.CONTRACT or receipt.get("stage") != stage:
        raise ValueError(
            f"Adapter at {adapter_dir} has contract={receipt.get('contract')!r}, "
            f"stage={receipt.get('stage')!r}; expected {base_protocol.CONTRACT!r} / {stage!r}"
        )
    if (
        receipt.get("completed") is not True
        or receipt.get("smoke_only") is not False
        or receipt.get("failed") is True
    ):
        raise ValueError(f"Adapter at {adapter_dir} is not a completed non-smoke semantic adapter")
    if require_protocol_sha256 is not None and receipt.get("protocol_sha256") != require_protocol_sha256:
        raise ValueError("Semantic protocol differs from the training receipt")
    actual_files_sha = adapter_files_digest(adapter_dir)
    if receipt.get("adapter_files_sha256") != actual_files_sha:
        raise ValueError(f"Adapter files in {adapter_dir} differ from training_manifest.json")
    if not isinstance(receipt.get("adapter_final_sha256"), str) or len(receipt["adapter_final_sha256"]) != 64:
        raise ValueError(f"Adapter manifest in {adapter_dir} has no valid adapter_final_sha256")
    return receipt


def _detect_device(torch_module: Any, requested: str = "auto") -> tuple[str, dict[str, Any]]:
    """Detect Ascend NPU or CUDA devices and report per-device HBM metadata."""
    requested = (requested or "auto").lower()
    if requested not in ("auto", "npu", "cuda"):
        raise ValueError(f"Unsupported --device {requested!r}; choose 'auto', 'npu', or 'cuda'")

    torch_npu_version = None
    if requested in ("auto", "npu"):
        try:
            import torch_npu  # type: ignore

            torch_npu_version = getattr(torch_npu, "__version__", "installed")
        except ImportError:
            if requested == "npu":
                raise RuntimeError("Requested --device npu, but torch_npu could not be imported")

    npu_avail = bool(hasattr(torch_module, "npu") and torch_module.npu.is_available())
    cuda_avail = bool(hasattr(torch_module, "cuda") and torch_module.cuda.is_available())

    if requested == "npu" or (requested == "auto" and npu_avail):
        if not npu_avail:
            raise RuntimeError(
                "Ascend NPU is not available (torch.npu.is_available() == False). "
                "Check ASCEND_VISIBLE_DEVICES / container NPU mapping."
            )
        bf16_check = getattr(torch_module.npu, "is_bf16_supported", None)
        if callable(bf16_check) and not bf16_check():
            raise RuntimeError("BF16 support on Ascend NPU is required for semantic inference")
        count = int(torch_module.npu.device_count())
        devices = []
        mem_fn = getattr(torch_module.npu, "mem_get_info", None)
        for idx in range(count):
            entry: dict[str, Any] = {"index": idx}
            if callable(mem_fn):
                try:
                    free_b, total_b = mem_fn(idx)
                    entry["free_memory_gb"] = round(free_b / (1024**3), 2)
                    entry["total_memory_gb"] = round(total_b / (1024**3), 2)
                except Exception:
                    pass
            devices.append(entry)
        return "npu", {
            "device": "npu",
            "torch_version": getattr(torch_module, "__version__", "unknown"),
            "torch_npu_version": torch_npu_version,
            "device_count": count,
            "devices": devices,
        }

    if requested == "cuda" or (requested == "auto" and cuda_avail):
        if not cuda_avail or not torch_module.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA GPU is required when using CUDA")
        count = int(torch_module.cuda.device_count())
        devices = []
        mem_fn = getattr(torch_module.cuda, "mem_get_info", None)
        for idx in range(count):
            entry = {"index": idx}
            if callable(mem_fn):
                try:
                    free_b, total_b = mem_fn(idx)
                    entry["free_memory_gb"] = round(free_b / (1024**3), 2)
                    entry["total_memory_gb"] = round(total_b / (1024**3), 2)
                except Exception:
                    pass
            devices.append(entry)
        return "cuda", {
            "device": "cuda",
            "torch_version": getattr(torch_module, "__version__", "unknown"),
            "torch_npu_version": None,
            "device_count": count,
            "devices": devices,
        }

    raise RuntimeError(
        "No supported BF16 accelerator found (neither Ascend NPU nor CUDA GPU is available)."
    )


def _clear_device_cache(torch_module: Any, device_type: str, device_count: int = 1) -> None:
    gc.collect()
    if device_type == "npu" and hasattr(torch_module, "npu"):
        if device_count <= 1 or not hasattr(torch_module.npu, "set_device"):
            torch_module.npu.empty_cache()
        else:
            for idx in range(device_count):
                try:
                    torch_module.npu.set_device(idx)
                    torch_module.npu.empty_cache()
                except Exception:
                    pass
            try:
                torch_module.npu.set_device(0)
            except Exception:
                pass
    elif device_type == "cuda" and hasattr(torch_module, "cuda"):
        if device_count <= 1 or not hasattr(torch_module.cuda, "device"):
            torch_module.cuda.empty_cache()
        else:
            for idx in range(device_count):
                try:
                    with torch_module.cuda.device(idx):
                        torch_module.cuda.empty_cache()
                except Exception:
                    pass


def _is_oom_error(torch_module: Any, exc: BaseException) -> bool:
    oom_types = []
    for candidate in (
        getattr(torch_module, "OutOfMemoryError", None),
        getattr(getattr(torch_module, "cuda", None), "OutOfMemoryError", None),
    ):
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            oom_types.append(candidate)
    if oom_types and isinstance(exc, tuple(oom_types)):
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("out of memory", "aclrtmalloc", "hbm", "oom"))


def _resolve_from_pretrained_dtype_kwarg(transformers_module: Any, dtype_val: Any) -> dict[str, Any]:
    ver = getattr(transformers_module, "__version__", None)
    if not ver:
        return {"torch_dtype": dtype_val}
    try:
        major = int(str(ver).split(".", 1)[0])
    except ValueError:
        return {"torch_dtype": dtype_val}
    return {"dtype": dtype_val} if major >= 5 else {"torch_dtype": dtype_val}


def _build_balanced_max_memory(
    device_type: str,
    device_info: dict[str, Any],
    *,
    headroom_gib: int = 10,
    cpu_gib: int = 120,
) -> dict[int | str, str]:
    """Compute per-accelerator ``max_memory`` map for balanced multi-NPU/GPU loading."""
    count = int(device_info.get("device_count", 1))
    devices_meta = {d["index"]: d for d in device_info.get("devices") or [] if "index" in d}
    max_memory: dict[int | str, str] = {}
    default_total_gib = 64 if device_type == "npu" else 48
    for idx in range(count):
        meta = devices_meta.get(idx, {})
        free_gb = meta.get("free_memory_gb") or meta.get("total_memory_gb") or default_total_gib
        usable = max(16, int(math.floor(float(free_gb) - headroom_gib)))
        max_memory[idx] = f"{usable}GiB"
    max_memory["cpu"] = f"{cpu_gib}GiB"
    return max_memory


def _build_qwen4_no_offload_max_memory(
    device_type: str,
    device_info: dict[str, Any],
    *,
    ple_card_cap_gib: int = 45,
    remaining_backbone_gib: float = 62.0,
    headroom_gib: int = 10,
    cpu_gib: int = 160,
) -> dict[int | str, str]:
    """Compute asymmetric ``max_memory`` for Qwen4-35B-A3B without PLE CPU offload.

    Qwen4's ``model.layers.1`` contains the 38.15 GiB Layer-2 PLE N-gram embedding table
    (~40 GiB for that single no-split decoder layer), while the remaining 39 layers +
    embeddings/lm_head total ~63.5 GiB. Standard ``device_map="balanced"`` divides total
    weights uniformly across cards (~26 GiB/card on 4x 910B), which is smaller than
    ``model.layers.1`` and causes Accelerate to spill layers onto CPU.

    Instead, pair this ``max_memory`` with ``device_map="auto"`` so card 0 holds
    ``embed_tokens + layers.0 + layers.1`` (~43 GiB, leaving ~17 GiB HBM headroom on
    64 GB 910B), middle cards split ``layers.2..39`` evenly (~21 GiB each on 4x 910B),
    and the last card keeps full usable HBM as a safety absorber against CPU spill.
    """
    count = int(device_info.get("device_count", 1))
    devices_meta = {d["index"]: d for d in device_info.get("devices") or [] if "index" in d}
    default_total_gib = 64 if device_type == "npu" else 48
    usable: dict[int, int] = {}
    for idx in range(count):
        meta = devices_meta.get(idx, {})
        free_gb = meta.get("free_memory_gb") or meta.get("total_memory_gb") or default_total_gib
        usable[idx] = max(16, int(math.floor(float(free_gb) - headroom_gib)))

    max_memory: dict[int | str, str] = {}
    if count <= 1:
        max_memory[0] = f"{usable.get(0, 48)}GiB"
    else:
        max_memory[0] = f"{min(usable[0], ple_card_cap_gib)}GiB"
        other_cards = count - 1
        mid_target = max(12, int(math.ceil((remaining_backbone_gib / other_cards) * 1.08)))
        for idx in range(1, count - 1):
            max_memory[idx] = f"{min(usable[idx], mid_target)}GiB"
        max_memory[count - 1] = f"{usable[count - 1]}GiB"
    max_memory["cpu"] = f"{cpu_gib}GiB"
    return max_memory


def _model_param_bytes(model: Any) -> int:
    total = 0
    seen: set[int] = set()
    for tensor in list(model.parameters()) + list(model.buffers()):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        try:
            total += int(tensor.numel()) * int(tensor.element_size())
        except Exception:
            continue
    return total


def _resolve_no_split_modules(model: Any) -> list[str]:
    result: list[str] = []
    no_split = getattr(model, "_no_split_modules", None)
    if isinstance(no_split, (list, tuple, set)):
        for name in no_split:
            if name and str(name) not in result:
                result.append(str(name))
    for _, module in model.named_modules():
        cls_name = type(module).__name__
        if cls_name.endswith("DecoderLayer") and cls_name not in result:
            result.append(cls_name)
    return result


def _dispatch_model_balanced(
    model: Any,
    device_type: str,
    device_info: dict[str, Any],
    torch_module: Any,
    *,
    headroom_gib: int = 8,
    cpu_gib: int = 160,
) -> tuple[Any, dict[str, Any]]:
    """Evenly shard an already-loaded CPU model (e.g. post-PLE-offload Qwen4) across NPUs/GPUs."""
    from accelerate import dispatch_model, infer_auto_device_map

    count = int(device_info.get("device_count", 1))
    devices_meta = {d["index"]: d for d in device_info.get("devices") or [] if "index" in d}
    default_total_gib = 64 if device_type == "npu" else 48
    usable_by_idx: dict[int, int] = {}
    for idx in range(count):
        meta = devices_meta.get(idx, {})
        free_gb = meta.get("free_memory_gb") or meta.get("total_memory_gb") or default_total_gib
        usable_by_idx[idx] = max(16, int(math.floor(float(free_gb) - headroom_gib)))

    no_split = _resolve_no_split_modules(model)
    param_bytes = _model_param_bytes(model)
    param_gib = param_bytes / (1024**3)
    min_usable = min(usable_by_idx.values()) if usable_by_idx else 48
    base_target = max(16, int(math.ceil((param_gib / max(1, count)) * 1.06)))

    trials: list[int] = []
    cur = min(base_target, min_usable)
    while cur < min_usable:
        trials.append(cur)
        cur += 3
    if not trials or trials[-1] != min_usable:
        trials.append(min_usable)

    chosen_map: dict[str, Any] | None = None
    chosen_max_memory: dict[int | str, str] = {}
    for target in trials:
        trial_mm: dict[int | str, str] = {
            idx: f"{min(target, usable_by_idx[idx])}GiB" for idx in range(count)
        }
        trial_mm["cpu"] = f"{cpu_gib}GiB"
        candidate = infer_auto_device_map(
            model,
            max_memory=trial_mm,
            no_split_module_classes=no_split,
            dtype=torch_module.bfloat16,
        )
        chosen_map = candidate
        chosen_max_memory = trial_mm
        if not any(str(v) in ("cpu", "disk", "meta") for v in candidate.values()):
            break

    assert chosen_map is not None
    dispatched = dispatch_model(model, device_map=chosen_map)
    return dispatched, {
        "backbone_param_gb": round(param_gib, 2),
        "no_split_module_classes": no_split,
        "balanced_max_memory": chosen_max_memory,
    }


def _resolve_context_max(model: Any) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    val = getattr(cfg, "max_position_embeddings", None)
    if val is None and hasattr(cfg, "text_config"):
        val = getattr(cfg.text_config, "max_position_embeddings", None)
    return int(val) if isinstance(val, int) and val > 0 else None


def _resolve_input_device(model: Any, fallback: str) -> Any:
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            dev = emb.weight.device
            if getattr(dev, "type", None) != "meta":
                return dev
    except Exception:
        pass
    dev = getattr(model, "device", None)
    if dev is not None and getattr(dev, "type", None) != "meta":
        return dev
    return fallback


def _summarize_device_map(model: Any) -> dict[str, Any]:
    raw_map = getattr(model, "hf_device_map", None)
    if not isinstance(raw_map, dict) or not raw_map:
        return {"sharded": False, "devices": {}, "offloaded_to_cpu": False}
    counts = Counter(str(v) for v in raw_map.values())
    offloaded = any(k in ("cpu", "disk", "meta") for k in counts)
    return {
        "sharded": len(counts) > 1,
        "devices": dict(counts),
        "offloaded_to_cpu": offloaded,
    }


def _align_lora_devices_to_base(model: Any) -> int:
    """Ensure every PEFT LoRA parameter lives on the exact device of its parent base layer."""
    moved = 0
    for _, module in model.named_modules():
        base_layer = getattr(module, "base_layer", None)
        if base_layer is None or not hasattr(base_layer, "weight"):
            continue
        target_dev = base_layer.weight.device
        if getattr(target_dev, "type", None) == "meta":
            continue
        for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
            container = getattr(module, attr, None)
            if container is None:
                continue
            items = container.values() if hasattr(container, "values") else ()
            for sub in items:
                for p in sub.parameters(recurse=True):
                    if p.device != target_dev:
                        sub.to(target_dev)
                        moved += 1
                        break
    return moved


def _restore_exact_lora_tensors_from_disk(model: Any, adapter_name: str, adapter_path: str | Path) -> int:
    """Restore exact dtype & tensor values from ``adapter_model.safetensors`` onto live LoRA params.

    Guards against PEFT ``is_trainable=False`` BF16 downcasting of FP32 LoRA checkpoints so
    bit-exact ``adapter_final_sha256`` verification succeeds without losing checkpoint precision.
    """
    from safetensors.torch import load_file
    import torch

    sf_path = Path(adapter_path) / "adapter_model.safetensors"
    if not sf_path.is_file():
        return 0
    disk = load_file(str(sf_path), device="cpu")
    restored = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" not in name or f".{adapter_name}." not in name:
                continue
            disk_key = name.replace(f".{adapter_name}.", ".")
            if disk_key not in disk:
                continue
            src = disk[disk_key].to(device=param.device)
            if param.dtype != src.dtype:
                param.data = src.clone()
            else:
                param.data.copy_(src)
            restored += 1
    return restored


def _build_compat_lora_config(adapter_path: str | Path, lora_config_cls: Any):
    """Filter unknown inert fields from adapter_config.json only if PEFT is older."""
    cfg_path = Path(adapter_path) / "adapter_config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    sig = inspect.signature(lora_config_cls.__init__)
    accepted = set(sig.parameters) - {"self"}
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return None
    unknown = [key for key in raw if key not in accepted]
    if not unknown:
        return None
    unsupported_active = []
    filtered = {}
    for key, value in raw.items():
        if key in accepted:
            filtered[key] = value
        else:
            allowed_defaults = _INERT_PEFT_FIELD_DEFAULTS.get(key)
            if allowed_defaults is None or value not in allowed_defaults:
                unsupported_active.append((key, value))
    if unsupported_active:
        raise RuntimeError(
            f"Installed PEFT does not support active LoRA fields in {cfg_path}: {unsupported_active}. "
            "Rebuild the NPU Docker image with peft==0.17.1."
        )
    return lora_config_cls(**filtered)


def _load_first_adapter(PeftModel: Any, LoraConfig: Any, base_model_obj: Any, adapter_path: str, adapter_name: str):
    try:
        return PeftModel.from_pretrained(
            base_model_obj,
            adapter_path,
            adapter_name=adapter_name,
            is_trainable=False,
            local_files_only=True,
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        compat_cfg = _build_compat_lora_config(adapter_path, LoraConfig)
        if compat_cfg is None:
            raise
        return PeftModel.from_pretrained(
            base_model_obj,
            adapter_path,
            adapter_name=adapter_name,
            is_trainable=False,
            local_files_only=True,
            config=compat_cfg,
        )


def _load_additional_adapter(peft_model: Any, LoraConfig: Any, adapter_path: str, adapter_name: str):
    try:
        peft_model.load_adapter(
            adapter_path,
            adapter_name=adapter_name,
            is_trainable=False,
            local_files_only=True,
        )
    except TypeError as exc:
        if "unexpected keyword argument" not in str(exc):
            raise
        compat_cfg = _build_compat_lora_config(adapter_path, LoraConfig)
        if compat_cfg is None:
            raise
        peft_model.load_adapter(
            adapter_path,
            adapter_name=adapter_name,
            is_trainable=False,
            local_files_only=True,
            peft_config=compat_cfg,
        )


def _setup_npu_sdpa(
    device_type: str, requested_attn: str, torch_module: Any
) -> tuple[str, dict[str, Any] | None]:
    """Verify & patch Ascend NPU SDPA before model load when on NPU."""
    if requested_attn == "eager":
        return "eager", {"mode": "forced_eager", "recommended_attn_implementation": "eager"}
    if device_type != "npu":
        return "sdpa", None
    npu_fa_mod = None
    try:
        import npu_flash_attn as npu_fa_mod  # type: ignore
    except ImportError:
        if DOCKER_DIR.is_dir() and str(DOCKER_DIR) not in sys.path:
            sys.path.insert(0, str(DOCKER_DIR))
        try:
            import npu_flash_attn as npu_fa_mod  # type: ignore
        except ImportError:
            npu_fa_mod = None
    if npu_fa_mod is not None and hasattr(npu_fa_mod, "verify_and_patch_npu_sdpa"):
        report = npu_fa_mod.verify_and_patch_npu_sdpa(
            device="npu:0", dtype=torch_module.bfloat16, verbose=True
        )
        attn_impl = (
            report.get("recommended_attn_implementation", "sdpa")
            if requested_attn == "auto"
            else requested_attn
        )
        return attn_impl, report
    return ("sdpa" if requested_attn == "auto" else requested_attn), {
        "warning": "npu_flash_attn module not found; using unverified PyTorch SDPA",
    }


def _setup_npu_gated_delta_rule(device_type: str, enabled: bool) -> dict[str, Any] | None:
    if device_type != "npu" or not enabled:
        return None
    _ensure_script_dir_on_path(QWEN38_SCRIPTS_DIR)
    from npu_gated_delta_rule import patch_qwen3_5_gated_delta_rule

    return patch_qwen3_5_gated_delta_rule(device="npu:0", run_self_test=True, verbose=True)


def _left_pad_token_ids(
    id_lists: list[list[int]], pad_token_id: int, torch_module: Any
) -> dict[str, Any]:
    """Construct left-padded ``input_ids`` and ``attention_mask`` tensors directly from token IDs."""
    max_len = max(len(ids) for ids in id_lists)
    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    for ids in id_lists:
        pad_n = max_len - len(ids)
        padded_ids.append(([pad_token_id] * pad_n) + list(ids))
        attn_masks.append(([0] * pad_n) + ([1] * len(ids)))
    return {
        "input_ids": torch_module.tensor(padded_ids, dtype=torch_module.long),
        "attention_mask": torch_module.tensor(attn_masks, dtype=torch_module.long),
    }


def _read_model_type(base_path: Path) -> str | None:
    cfg_path = base_path / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data.get("model_type")
    except Exception:
        return None


def _unwrap_generation_model(model: Any) -> Any:
    """Unwrap PEFT wrappers to inspect the underlying GenerationMixin.generate signature."""
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        get_base = getattr(current, "get_base_model", None)
        if callable(get_base):
            try:
                candidate = get_base()
                if candidate is not None and candidate is not current:
                    current = candidate
                    continue
            except Exception:
                pass
        base = getattr(current, "base_model", None)
        if base is not None and base is not current:
            inner = getattr(base, "model", None)
            if inner is not None and inner is not base and inner is not current:
                current = inner
                continue
            current = base
            continue
        break
    return current


def _supports_use_model_defaults(model: Any) -> bool:
    """Return True only when the unwrapped model's generate() explicitly declares ``use_model_defaults``.

    Transformers >= 5.0 removed ``use_model_defaults`` from ``GenerationMixin.generate()``;
    never infer support from ``**kwargs`` (VAR_KEYWORD), because both ``PeftModel.generate``
    and ``GenerationMixin.generate`` accept ``**kwargs`` and then raise ``ValueError`` in
    ``_validate_model_kwargs`` for unsupported keys.
    """
    target = _unwrap_generation_model(model)
    gen_fn = getattr(target, "generate", None)
    if gen_fn is None:
        return False
    try:
        params = inspect.signature(gen_fn).parameters
    except (TypeError, ValueError):
        return False
    return "use_model_defaults" in params


class SemanticModelGenerator:
    """Multi-architecture deterministic or sampled generator for Ascend NPU and CUDA.

    Loads a base model (and optional ``entities`` + ``relations`` LoRA adapters) once and
    supports both ``use_adapter=True`` (trained LoRA) and ``use_adapter=False`` (pure base
    model via ``disable_adapter()`` or direct base model) with zero reload overhead.
    """

    def __init__(
        self,
        base_model: str | Path,
        entity_adapter: str | Path | None = None,
        relation_adapter: str | Path | None = None,
        *,
        model_profile: str | None = None,
        load_adapters: bool | None = None,
        max_input_tokens: int = 8192,
        max_new_tokens: int = 4096,
        batch_size: int = 4,
        device: str = "auto",
        attn_implementation: str = "auto",
        experts_implementation: str | None = None,
        ple_cpu_offload: bool | None = None,
        npu_fast_delta_rule: bool | None = None,
        trust_remote_code: bool | None = None,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        require_protocol_sha256: str | None = None,
        verify_weight_fingerprint: bool = True,
        clock=time.monotonic,
    ):
        if any(type(v) is not int or v < 1 for v in (max_input_tokens, max_new_tokens, batch_size)):
            raise ValueError("Token budgets and batch size must be positive integers")
        if attn_implementation not in ("auto", "sdpa", "eager"):
            raise ValueError(f"Unsupported --attn-implementation: {attn_implementation!r}")
        if do_sample:
            temperature = 0.6 if temperature is None else float(temperature)
            top_p = 0.9 if top_p is None else float(top_p)
            if not (math.isfinite(temperature) and temperature > 0.0):
                raise ValueError("--temperature must be a finite positive float when --do-sample is set")
            if not (math.isfinite(top_p) and 0.0 < top_p <= 1.0):
                raise ValueError("--top-p must be in (0, 1] when --do-sample is set")
        else:
            temperature = None
            top_p = None

        base_path = Path(base_model)
        if not base_path.is_dir() or not (base_path / "config.json").is_file():
            raise FileNotFoundError(
                f"Base model directory not found or missing config.json: {base_path}"
            )

        model_type = _read_model_type(base_path)
        resolved_profile_name = (
            get_profile(model_profile).name
            if model_profile is not None
            else (infer_profile_from_model_type(model_type) or "qwen3-8b")
        )
        profile = get_profile(resolved_profile_name)
        self.profile_name = profile.name
        self.use_qwen4_encoding = profile.use_qwen4_encoding

        use_trust_remote = profile.trust_remote_code if trust_remote_code is None else bool(trust_remote_code)
        use_ple_offload = profile.ple_cpu_offload if ple_cpu_offload is None else bool(ple_cpu_offload)
        use_delta_rule = profile.npu_fast_delta_rule if npu_fast_delta_rule is None else bool(npu_fast_delta_rule)
        resolved_experts_impl = (
            profile.experts_implementation if experts_implementation is None else str(experts_implementation)
        )
        if resolved_experts_impl not in ("auto", "grouped_mm", "eager"):
            raise ValueError(f"Unsupported --experts-implementation: {resolved_experts_impl!r}")

        if load_adapters is None:
            load_adapters = bool(entity_adapter or relation_adapter)
        self.has_adapters = bool(load_adapters)
        self.loaded_adapters: set[str] = set()
        self.receipts: dict[str, dict[str, Any]] = {}
        if self.has_adapters:
            if not entity_adapter or not relation_adapter:
                raise ValueError(
                    "Loading LoRA adapters requires both --entity-adapter and --relation-adapter"
                )
            self.receipts = {
                stage: check_adapter_manifest(
                    path, stage, require_protocol_sha256=require_protocol_sha256
                )
                for stage, path in (("entities", entity_adapter), ("relations", relation_adapter))
            }

        # Isolate Triton/Inductor caches onto container-local /tmp BEFORE importing torch/transformers for Qwen4
        self.triton_cache_info: dict[str, str] | None = None
        if self.profile_name == "qwen4-35b":
            self.triton_cache_info = configure_local_triton_cache()

        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device_type, self.device_info = _detect_device(torch, device)
        self.device_count = int(self.device_info.get("device_count", 1))
        if self.device_type == "npu" and hasattr(torch.npu, "set_device"):
            torch.npu.set_device(0)

        self.device_info.update({
            "profile": self.profile_name,
            "model_type": model_type,
            "base_model": str(base_path),
            "load_adapters": self.has_adapters,
            "base_input_sha256_check": "disabled",
            "transformers_version": getattr(transformers, "__version__", "unknown"),
            "trust_remote_code": use_trust_remote,
            "ple_cpu_offload_requested": use_ple_offload,
            "experts_implementation_requested": resolved_experts_impl,
        })

        self.do_sample = bool(do_sample)
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.device_info["decoding"] = {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        if self.seed is not None:
            self._apply_seed(self.seed)

        selected_attn, self.sdpa_verification = _setup_npu_sdpa(
            self.device_type, attn_implementation, torch
        )
        self.attn_implementation = selected_attn
        self.device_info["attn_implementation"] = selected_attn

        self.delta_rule_verification = _setup_npu_gated_delta_rule(self.device_type, use_delta_rule)

        tok_kwargs: dict[str, Any] = {"local_files_only": True}
        if use_trust_remote:
            tok_kwargs["trust_remote_code"] = True
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_path), **tok_kwargs)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.prompt_encoding_info: dict[str, Any] | None = None
        if self.use_qwen4_encoding:
            _ensure_script_dir_on_path(QWEN4_SCRIPTS_DIR)
            from qwen4_encoding import resolve_prompt_encoding_mode

            enc_mode, probe_report = resolve_prompt_encoding_mode(
                self.tokenizer, requested_mode="direct_chat_template"
            )
            self.prompt_encoding_mode = enc_mode
            self.prompt_encoding_info = {
                "mode": enc_mode,
                "eos_token": getattr(self.tokenizer, "eos_token", None),
                "eos_token_id": getattr(self.tokenizer, "eos_token_id", None),
                "pad_token": getattr(self.tokenizer, "pad_token", None),
                "pad_token_id": getattr(self.tokenizer, "pad_token_id", None),
                "ends_with_close_think": probe_report.get("ends_with_close_think"),
                "anti_injection_mismatches": probe_report.get("mismatch_count"),
            }
            self.device_info["prompt_encoding"] = self.prompt_encoding_info
        else:
            self.prompt_encoding_mode = "render_then_encode"

        load_kwargs: dict[str, Any] = {
            "attn_implementation": selected_attn,
            "local_files_only": True,
            **_resolve_from_pretrained_dtype_kwarg(transformers, torch.bfloat16),
        }
        if use_trust_remote:
            load_kwargs["trust_remote_code"] = True
        if resolved_experts_impl != "auto":
            load_kwargs["experts_implementation"] = resolved_experts_impl

        self.ple_offload_report: dict[str, Any] | None = None
        self.is_sharded = False
        already_placed = False

        if use_ple_offload:
            # Load onto CPU RAM first so Layer-2 PLE table can be detached before NPU dispatch.
            load_kwargs["low_cpu_mem_usage"] = True
            print(
                f"[{self.profile_name}] Loading {base_path} onto CPU for PLE offload "
                f"(attn={selected_attn}, experts={resolved_experts_impl}, devices={self.device_count})...",
                flush=True,
            )
            t_load = time.monotonic()
            base_obj = AutoModelForCausalLM.from_pretrained(str(base_path), **load_kwargs)
            print(
                f"[{self.profile_name}] Loaded {type(base_obj).__name__} in {time.monotonic() - t_load:.1f}s",
                flush=True,
            )
            _ensure_script_dir_on_path(QWEN4_SCRIPTS_DIR)
            from train_qwen4_npu import offload_ple_embedding_to_cpu

            self.ple_offload_report = offload_ple_embedding_to_cpu(base_obj, verbose=True)
            self.device_info["ple_offload"] = self.ple_offload_report

            if self.device_count >= 2:
                base_obj, dispatch_meta = _dispatch_model_balanced(
                    base_obj, self.device_type, self.device_info, torch
                )
                self.is_sharded = True
                already_placed = True
                self.device_info["load_strategy"] = "cpu_ple_offload_then_balanced_dispatch"
                self.device_info["dispatch_meta"] = dispatch_meta
            else:
                base_obj = base_obj.to(f"{self.device_type}:0")
                already_placed = True
                self.device_info["load_strategy"] = "cpu_ple_offload_single_device"
        elif self.device_count >= 2:
            if self.profile_name == "qwen4-35b" and not use_ple_offload:
                max_memory = _build_qwen4_no_offload_max_memory(self.device_type, self.device_info)
                load_kwargs["low_cpu_mem_usage"] = True
                load_kwargs["device_map"] = "auto"
                load_kwargs["max_memory"] = max_memory
                self.device_info["load_strategy"] = "qwen4_no_ple_offload_multi_device"
                self.device_info["max_memory"] = max_memory
                print(
                    f"[{self.profile_name}] Loading {base_path} onto {self.device_count} devices "
                    f"WITHOUT PLE CPU offload (attn={selected_attn}, experts={resolved_experts_impl}, "
                    f"max_memory={max_memory})...",
                    flush=True,
                )
            else:
                max_memory = _build_balanced_max_memory(self.device_type, self.device_info)
                load_kwargs["low_cpu_mem_usage"] = True
                load_kwargs["device_map"] = "balanced"
                load_kwargs["max_memory"] = max_memory
                self.device_info["load_strategy"] = "balanced_multi_device"
                self.device_info["max_memory"] = max_memory
                print(
                    f"[{self.profile_name}] Loading {base_path} (balanced across {self.device_count} devices, "
                    f"attn={selected_attn})...",
                    flush=True,
                )
            t_load = time.monotonic()
            base_obj = AutoModelForCausalLM.from_pretrained(str(base_path), **load_kwargs)
            print(
                f"[{self.profile_name}] Loaded {type(base_obj).__name__} in {time.monotonic() - t_load:.1f}s",
                flush=True,
            )
            self.is_sharded = True
            already_placed = True
        else:
            if self.profile_name != "qwen3-8b":
                load_kwargs["low_cpu_mem_usage"] = True
                load_kwargs["device_map"] = {"": f"{self.device_type}:0"}
                already_placed = True
            self.device_info["load_strategy"] = "single_device"
            base_obj = AutoModelForCausalLM.from_pretrained(str(base_path), **load_kwargs)

        if self.device_type == "npu" and use_delta_rule:
            _ensure_script_dir_on_path(QWEN38_SCRIPTS_DIR)
            from npu_gated_delta_rule import bind_model_gated_delta_rule

            bound_layers = bind_model_gated_delta_rule(base_obj, verbose=True)
            if self.delta_rule_verification is not None:
                self.delta_rule_verification["bound_layer_instances"] = bound_layers

        # Ensure KV cache & pad_token_id are properly configured for generation
        cfg = getattr(base_obj, "config", None)
        if cfg is not None:
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = True
            if hasattr(cfg, "pad_token_id"):
                cfg.pad_token_id = self.tokenizer.pad_token_id
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None:
                if hasattr(text_cfg, "use_cache"):
                    text_cfg.use_cache = True
                if hasattr(text_cfg, "pad_token_id"):
                    text_cfg.pad_token_id = self.tokenizer.pad_token_id

        device_map_summary = _summarize_device_map(base_obj)
        self.device_info["device_map_summary"] = device_map_summary
        if device_map_summary.get("sharded"):
            print(f"[{self.profile_name}] device_map summary: {device_map_summary}", flush=True)
        if device_map_summary.get("offloaded_to_cpu"):
            print(
                f"[{self.profile_name}][WARN] Some non-PLE modules were placed on CPU/disk! "
                "Inference will be slow; consider increasing --npu-count.",
                flush=True,
            )

        self.weight_verification: dict[str, dict[str, Any]] = {}
        if self.has_adapters:
            from peft import LoraConfig, PeftModel

            assert entity_adapter is not None and relation_adapter is not None
            self.model = _load_first_adapter(
                PeftModel, LoraConfig, base_obj, str(entity_adapter), "entities"
            )
            self.loaded_adapters.add("entities")

            def ensure_exact(stage: str, path: str | Path) -> None:
                expected = self.receipts[stage]["adapter_final_sha256"]
                if not verify_weight_fingerprint:
                    self.weight_verification[stage] = {
                        "expected_sha256": expected,
                        "skipped": True,
                    }
                    return
                attempts = 1
                actual = adapter_fingerprint(self.model, stage)
                if actual != expected:
                    _load_additional_adapter(self.model, LoraConfig, str(path), stage)
                    attempts += 1
                    actual = adapter_fingerprint(self.model, stage)
                if actual != expected:
                    restored = _restore_exact_lora_tensors_from_disk(self.model, stage, path)
                    if restored > 0:
                        attempts += 1
                        actual = adapter_fingerprint(self.model, stage)
                if actual != expected:
                    raise RuntimeError(
                        f"Loaded {stage} adapter differs from exact training fingerprint "
                        f"(expected {expected}, got {actual})"
                    )
                self.weight_verification[stage] = {
                    "expected_sha256": expected,
                    "loaded_sha256": actual,
                    "load_attempts": attempts,
                }

            ensure_exact("entities", entity_adapter)
            _load_additional_adapter(self.model, LoraConfig, str(relation_adapter), "relations")
            self.loaded_adapters.add("relations")
            ensure_exact("relations", relation_adapter)
            if verify_weight_fingerprint and (
                adapter_fingerprint(self.model, "entities")
                != self.receipts["entities"]["adapter_final_sha256"]
            ):
                raise RuntimeError("Loading relation adapter unexpectedly altered the entity adapter")

            if self.is_sharded or already_placed:
                moved_lora = _align_lora_devices_to_base(self.model)
                if moved_lora:
                    print(
                        f"[{self.profile_name}] Aligned {moved_lora} LoRA sub-modules to parent base devices",
                        flush=True,
                    )
                self.model.eval()
            else:
                self.model = self.model.to(self.device_type).eval()

            if verify_weight_fingerprint:
                for stage in ("entities", "relations"):
                    actual = adapter_fingerprint(self.model, stage)
                    if actual != self.receipts[stage]["adapter_final_sha256"]:
                        raise RuntimeError(
                            f"Moving/placing model on {self.device_type} altered the {stage} adapter"
                        )
                    self.weight_verification[stage]["device_sha256"] = actual
                    if self.device_type == "cuda":
                        self.weight_verification[stage]["cuda_sha256"] = actual
                    elif self.device_type == "npu":
                        self.weight_verification[stage]["npu_sha256"] = actual

            for name, parameter in self.model.named_parameters():
                if "lora_" in name and not torch.isfinite(parameter).all().item():
                    raise RuntimeError("Non-finite inference adapter parameter: " + name)
        else:
            self.model = base_obj
            if not self.is_sharded and not already_placed:
                self.model = self.model.to(self.device_type).eval()
            else:
                self.model.eval()
            self.weight_verification = {
                "entities": {"mode": "base", "adapter_loaded": False},
                "relations": {"mode": "base", "adapter_loaded": False},
            }

        self.input_device = _resolve_input_device(self.model, f"{self.device_type}:0")
        self.device_info["input_device"] = str(self.input_device)

        self._generate_accepts_use_model_defaults = _supports_use_model_defaults(self.model)
        self.device_info["decoding"]["use_model_defaults_supported"] = (
            self._generate_accepts_use_model_defaults
        )

        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.clock = clock

    def clear_cache(self) -> None:
        _clear_device_cache(self.torch, self.device_type, self.device_count)

    def _apply_seed(self, seed: int) -> None:
        seed_int = int(seed) & 0x7FFFFFFF
        manual_seed = getattr(self.torch, "manual_seed", None)
        if callable(manual_seed):
            manual_seed(seed_int)
        if self.device_type == "npu" and hasattr(self.torch, "npu"):
            npu_seed = getattr(self.torch.npu, "manual_seed_all", None) or getattr(
                self.torch.npu, "manual_seed", None
            )
            if callable(npu_seed):
                npu_seed(seed_int)
        elif self.device_type == "cuda" and hasattr(self.torch, "cuda"):
            cuda_seed = getattr(self.torch.cuda, "manual_seed_all", None) or getattr(
                self.torch.cuda, "manual_seed", None
            )
            if callable(cuda_seed):
                cuda_seed(seed_int)

    def _adapter_context(self, stage: str, *, use_adapter: bool):
        if use_adapter:
            if not self.has_adapters or stage not in self.loaded_adapters:
                raise RuntimeError(
                    f"Requested use_adapter=True for stage={stage!r}, but no adapter is loaded"
                )
            self.model.set_adapter(stage)
            return nullcontext()
        if self.has_adapters:
            return self.model.disable_adapter()
        return nullcontext()

    def _encode_prompt(self, prompt: str) -> tuple[int, Any, str]:
        """Return ``(token_length, payload_for_batching, rendered_sha256)``."""
        if self.use_qwen4_encoding:
            _ensure_script_dir_on_path(QWEN4_SCRIPTS_DIR)
            from qwen4_encoding import encode_qwen4_prompt_direct

            ids = encode_qwen4_prompt_direct(self.tokenizer, prompt)
            return len(ids), ids, sha(ids)
        rendered = render_prompt(self.tokenizer, prompt)
        length = len(self.tokenizer.encode(rendered, add_special_tokens=False))
        return length, rendered, sha(rendered)

    def _tokenize_batch(self, batch_payloads: list[Any]) -> dict[str, Any]:
        if self.use_qwen4_encoding:
            raw = _left_pad_token_ids(batch_payloads, int(self.tokenizer.pad_token_id), self.torch)
            return {k: v.to(self.input_device) for k, v in raw.items()}
        return self.tokenizer(
            batch_payloads,
            add_special_tokens=False,
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to(self.input_device)

    def _failure(
        self, prompt: str, stage: str, error: str, *, use_adapter: bool = True, **extra: Any
    ) -> dict[str, Any]:
        return {
            "completion_text": "",
            "trace": {
                "output_contract": base_protocol.CONTRACT,
                "stage": stage,
                "adapter_mode": f"lora:{stage}" if use_adapter else "base:no_adapter",
                "prompt_sha256": sha(prompt),
                "complete": False,
                "eos_observed": False,
                "generated_tokens": 0,
                "generated_token_ids": [],
                "completion_text": "",
                "budget_exhausted": False,
                "deadline_exhausted": False,
                "error": error,
                **extra,
            },
        }

    def generate(
        self, prompt: str, stage: str, *, deadline=None, use_adapter: bool = True
    ) -> dict[str, Any]:
        return self.generate_many([prompt], stage, deadline=deadline, use_adapter=use_adapter)[0]

    def generate_many(
        self,
        prompts: list[str],
        stage: str,
        *,
        deadline=None,
        use_adapter: bool = True,
    ) -> list[dict[str, Any]]:
        if stage not in ("entities", "relations"):
            raise ValueError(f"Unknown semantic inference stage: {stage!r}")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be a finite monotonic timestamp")
        outputs: list[Any] = [None] * len(prompts)
        prepared: list[tuple[int, int, Any, str]] = []
        context_max = _resolve_context_max(self.model)
        for index, prompt in enumerate(prompts):
            length, payload, rendered_sha = self._encode_prompt(prompt)
            if length > self.max_input_tokens or (context_max and length + self.max_new_tokens > context_max):
                outputs[index] = self._failure(
                    prompt,
                    stage,
                    "input_budget_exceeded_no_truncation",
                    use_adapter=use_adapter,
                    prompt_tokens=length,
                )
            else:
                prepared.append((length, index, payload, rendered_sha))
        prepared.sort(key=lambda row: (row[0], row[1]))

        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        generator = self

        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return deadline is not None and generator.clock() >= deadline

        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            num_beams=1,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p
        config = GenerationConfig(**gen_kwargs)
        adapter_mode_label = f"lora:{stage}" if use_adapter else "base:no_adapter"

        def run_batch(batch: list[tuple[int, int, Any, str]], retries: int = 0) -> None:
            if deadline is not None and self.clock() >= deadline:
                for length, index, _, _ in batch:
                    outputs[index] = self._failure(
                        prompts[index],
                        stage,
                        "deadline_before_generation",
                        use_adapter=use_adapter,
                        deadline_exhausted=True,
                        prompt_tokens=length,
                    )
                return
            started = self.clock()
            retry_smaller = False
            try:
                if self.do_sample and self.seed is not None:
                    batch_key = f"{self.seed}:{adapter_mode_label}:" + ",".join(
                        sha(prompts[row[1]])[:12] for row in batch
                    )
                    self._apply_seed(int(sha(batch_key)[:8], 16))
                inputs = self._tokenize_batch([row[2] for row in batch])
                width = inputs["input_ids"].shape[1]
                call_kwargs: dict[str, Any] = dict(
                    generation_config=config,
                    stopping_criteria=StoppingCriteriaList([Deadline()]),
                )
                if self._generate_accepts_use_model_defaults:
                    call_kwargs["use_model_defaults"] = False
                with self.torch.inference_mode():
                    generated = self.model.generate(**inputs, **call_kwargs)
                suffixes = generated[:, width:].tolist()
                if len(suffixes) != len(batch):
                    raise RuntimeError("Generation returned the wrong batch size")
                expired = deadline is not None and self.clock() >= deadline
                for (length, index, _, rendered_sha), suffix in zip(batch, suffixes):
                    result = decode_completion(
                        self.tokenizer,
                        suffix,
                        max_new_tokens=self.max_new_tokens,
                        deadline_exhausted=expired,
                    )
                    result["trace"].update(
                        stage=stage,
                        adapter_mode=adapter_mode_label,
                        prompt_tokens=length,
                        prompt_sha256=sha(prompts[index]),
                        rendered_prompt_sha256=rendered_sha,
                        elapsed_seconds=max(0.0, self.clock() - started),
                        batch_size=len(batch),
                        oom_retries=retries,
                        max_new_tokens=self.max_new_tokens,
                    )
                    outputs[index] = result
            except Exception as exc:
                if _is_oom_error(self.torch, exc) and len(batch) > 1:
                    retry_smaller = True
                else:
                    err_text = f"{type(exc).__name__}: {exc}"
                    print(
                        f"[{self.profile_name}][ERROR] stage={stage} mode={adapter_mode_label} "
                        f"batch_size={len(batch)} generation failed: {err_text}",
                        file=sys.stderr,
                        flush=True,
                    )
                    for length, index, _, _ in batch:
                        outputs[index] = self._failure(
                            prompts[index],
                            stage,
                            err_text,
                            use_adapter=use_adapter,
                            prompt_tokens=length,
                            oom_retries=retries,
                            elapsed_seconds=max(0.0, self.clock() - started),
                        )
            if retry_smaller:
                inputs = generated = None
                self.clear_cache()
                middle = len(batch) // 2
                run_batch(batch[:middle], retries + 1)
                run_batch(batch[middle:], retries + 1)

        with self._adapter_context(stage, use_adapter=use_adapter):
            for start in range(0, len(prepared), self.batch_size):
                run_batch(prepared[start : start + self.batch_size])
        return outputs
