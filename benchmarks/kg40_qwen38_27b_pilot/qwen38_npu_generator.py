"""Ascend 2x NPU & CUDA inference generator for Qwen3.8-27B KG40 pilot.

Supports:
- Stage 1 (``entities``): trained Qwen3.8-27B LoRA adapter (active).
- Stage 2 (``relations``):
  * ``base`` (default): native ``Qwen3.8-27B`` base model via ``model.disable_adapter()``
    with zero duplicate weight memory.
  * ``skip``: skip Stage 2 generation entirely (entities-only run).
  * ``adapter``: load a second trained ``relations`` LoRA adapter (future formal run).
- Multi-NPU balanced sharding (``device_map="balanced"``) for 52 GB BF16 weights on
  2x Ascend 910B (64 GB HBM), never forcing ``.to("npu")`` onto a single card.
- Ascend NPU runtime acceleration & verification:
  * ``docker/npu_flash_attn.py`` SDPA self-test and mask/GQA compatibility wrapper.
  * ``npu_gated_delta_rule.py`` exact block-recursive unit-lower-triangular solver for
    the 48 Gated DeltaNet linear-attention layers in Qwen3.8-27B.
- Canonical LoRA SHA256 fingerprint verification matching ``train_qwen38_npu.py``.
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "agent"
DOCKER_DIR = ROOT / "docker"
QWEN38_SCRIPTS_DIR = ROOT / "experiments" / "qwen38_27b_schema1115_two_stage" / "scripts"

for _extra in (AGENT_DIR, QWEN38_SCRIPTS_DIR):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from generative.chat import render_prompt
from kg_agent.choice_backend import adapter_files_digest
from semantic import protocol as base_protocol
from semantic.data import sha
from semantic.runtime import decode_completion

STAGE2_MODES = ("base", "skip", "adapter")


def canonical_lora_key(key: str, adapter: str | None = None) -> str:
    """Normalize LoRA parameter keys to match ``train_qwen38_npu.py``."""
    cleaned = key
    while True:
        for prefix in ("module.", "_fsdp_wrapped_module."):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):]
                break
        else:
            break
    if adapter and f".{adapter}." in cleaned:
        return cleaned.replace(f".{adapter}.", ".ADAPTER.")
    if ".ADAPTER." in cleaned:
        return cleaned
    return re.sub(r"(\.lora_[A-Za-z0-9_]+)\.(weight|bias)$", r"\1.ADAPTER.\2", cleaned)


def model_adapter_fingerprint(model: Any, adapter: str) -> str:
    """Compute canonical SHA256 of loaded in-memory LoRA weights for ``adapter``."""
    entries: list[tuple[str, Any]] = []
    for name, param in model.named_parameters():
        if "lora_" not in name or f".{adapter}." not in name:
            continue
        entries.append((canonical_lora_key(name, adapter=adapter), param))
    if not entries:
        raise RuntimeError(f"No LoRA parameters found on model for adapter={adapter!r}")
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for norm_key, param in entries:
        digest.update(norm_key.encode())
        digest.update(str(tuple(param.shape)).encode())
        digest.update(param.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_adapter_manifest(
    path: str | Path,
    stage: str,
    *,
    require_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate LoRA adapter manifest & files without brittle ``base_input_sha256``."""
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
    """Detect Ascend NPU or CUDA devices and report per-device HBM memory."""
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
            raise RuntimeError("BF16 support on Ascend NPU is required for Qwen3.8-27B inference")
        count = int(torch_module.npu.device_count())
        devices = []
        for idx in range(count):
            entry: dict[str, Any] = {"index": idx}
            try:
                free_b, total_b = torch_module.npu.mem_get_info(idx)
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
        for idx in range(count):
            entry = {"index": idx}
            try:
                free_b, total_b = torch_module.cuda.mem_get_info(idx)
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
        for idx in range(max(1, device_count)):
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
        for idx in range(max(1, device_count)):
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
    ver = getattr(transformers_module, "__version__", "0.0.0")
    try:
        major = int(str(ver).split(".", 1)[0])
    except ValueError:
        major = 5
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


def _setup_npu_gated_delta_rule(
    device_type: str, enabled: bool
) -> dict[str, Any] | None:
    if device_type != "npu" or not enabled:
        return None
    from npu_gated_delta_rule import patch_qwen3_5_gated_delta_rule

    return patch_qwen3_5_gated_delta_rule(
        device="npu:0", run_self_test=True, verbose=True
    )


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


class Qwen38PilotGenerator:
    """Length-bucketed Qwen3.8-27B generator for 2x Ascend NPU / CUDA.

    Stage 1 always activates the trained ``entities`` LoRA adapter.
    Stage 2 runs according to ``stage2_mode``:
      - ``"base"``: disables LoRA via ``model.disable_adapter()`` (native Qwen3.8-27B).
      - ``"adapter"``: activates the loaded ``relations`` LoRA adapter.
      - ``"skip"``: never invokes Stage 2 generation.
    """

    def __init__(
        self,
        base_model: str | Path,
        entity_adapter: str | Path,
        relation_adapter: str | Path | None = None,
        *,
        stage2_mode: str = "base",
        max_input_tokens: int = 8192,
        max_new_tokens: int = 4096,
        batch_size: int = 2,
        device: str = "auto",
        attn_implementation: str = "auto",
        npu_fast_delta_rule: bool = True,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        require_protocol_sha256: str | None = None,
        verify_weight_fingerprint: bool = True,
        clock=time.monotonic,
    ):
        if stage2_mode not in STAGE2_MODES:
            raise ValueError(f"Unsupported stage2_mode={stage2_mode!r}; expected one of {STAGE2_MODES}")
        if stage2_mode == "adapter" and not relation_adapter:
            raise ValueError("stage2_mode='adapter' requires --relation-adapter")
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

        self.stage2_mode = stage2_mode
        self.receipts: dict[str, dict[str, Any]] = {
            "entities": check_adapter_manifest(
                entity_adapter, "entities", require_protocol_sha256=require_protocol_sha256
            )
        }
        if stage2_mode == "adapter" and relation_adapter is not None:
            self.receipts["relations"] = check_adapter_manifest(
                relation_adapter, "relations", require_protocol_sha256=require_protocol_sha256
            )

        import torch
        import transformers
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device_type, self.device_info = _detect_device(torch, device)
        self.device_count = int(self.device_info.get("device_count", 1))
        if self.device_type == "npu":
            torch.npu.set_device(0)

        self.device_info["base_model"] = str(base_path)
        self.device_info["stage2_mode"] = stage2_mode
        self.device_info["base_input_sha256_check"] = "disabled"
        self.device_info["transformers_version"] = getattr(transformers, "__version__", "unknown")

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

        self.delta_rule_verification = _setup_npu_gated_delta_rule(
            self.device_type, bool(npu_fast_delta_rule)
        )

        self.tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "attn_implementation": selected_attn,
            "local_files_only": True,
            "low_cpu_mem_usage": True,
            **_resolve_from_pretrained_dtype_kwarg(transformers, torch.bfloat16),
        }
        if self.device_count >= 2:
            max_memory = _build_balanced_max_memory(self.device_type, self.device_info)
            load_kwargs["device_map"] = "balanced"
            load_kwargs["max_memory"] = max_memory
            self.device_info["load_strategy"] = "balanced_multi_device"
            self.device_info["max_memory"] = max_memory
        else:
            load_kwargs["device_map"] = {"": f"{self.device_type}:0"}
            self.device_info["load_strategy"] = "single_device"

        print(
            f"[qwen38-pilot] Loading {base_path} ({self.device_info['load_strategy']}, "
            f"devices={self.device_count}, attn={selected_attn})...",
            flush=True,
        )
        t_load = time.monotonic()
        base_obj = AutoModelForCausalLM.from_pretrained(str(base_path), **load_kwargs)
        print(
            f"[qwen38-pilot] Loaded {type(base_obj).__name__} in {time.monotonic() - t_load:.1f}s",
            flush=True,
        )

        if self.device_type == "npu" and npu_fast_delta_rule:
            from npu_gated_delta_rule import bind_model_gated_delta_rule

            bound_layers = bind_model_gated_delta_rule(base_obj, verbose=True)
            if self.delta_rule_verification is not None:
                self.delta_rule_verification["bound_layer_instances"] = bound_layers

        device_map_summary = _summarize_device_map(base_obj)
        self.device_info["device_map_summary"] = device_map_summary
        print(f"[qwen38-pilot] device_map summary: {device_map_summary}", flush=True)
        if device_map_summary.get("offloaded_to_cpu"):
            print(
                "[qwen38-pilot][WARN] Some model modules were placed on CPU/disk! "
                "Inference will be slow; check NPU memory and device count.",
                flush=True,
            )

        self.model = PeftModel.from_pretrained(
            base_obj,
            str(entity_adapter),
            adapter_name="entities",
            is_trainable=False,
            local_files_only=True,
        )
        self.weight_verification: dict[str, dict[str, Any]] = {}

        def ensure_exact(stage: str, path: str | Path) -> None:
            expected = self.receipts[stage]["adapter_final_sha256"]
            if not verify_weight_fingerprint:
                self.weight_verification[stage] = {
                    "expected_sha256": expected,
                    "skipped": True,
                }
                return
            attempts = 1
            actual = model_adapter_fingerprint(self.model, stage)
            if actual != expected:
                self.model.load_adapter(
                    str(path), adapter_name=stage, is_trainable=False, local_files_only=True
                )
                attempts += 1
                actual = model_adapter_fingerprint(self.model, stage)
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
        if stage2_mode == "adapter" and relation_adapter is not None:
            self.model.load_adapter(
                str(relation_adapter),
                adapter_name="relations",
                is_trainable=False,
                local_files_only=True,
            )
            ensure_exact("relations", relation_adapter)
            if verify_weight_fingerprint and (
                model_adapter_fingerprint(self.model, "entities")
                != self.receipts["entities"]["adapter_final_sha256"]
            ):
                raise RuntimeError("Loading relation adapter unexpectedly altered the entity adapter")
        else:
            self.weight_verification["relations"] = {
                "mode": stage2_mode,
                "adapter_loaded": False,
            }

        moved_lora = _align_lora_devices_to_base(self.model)
        if moved_lora:
            print(f"[qwen38-pilot] Aligned {moved_lora} LoRA sub-modules to parent base devices", flush=True)

        # NEVER call self.model.to(self.device_type) when sharded across multiple NPUs.
        self.model.eval()
        self.input_device = _resolve_input_device(self.model, f"{self.device_type}:0")
        self.device_info["input_device"] = str(self.input_device)

        if verify_weight_fingerprint:
            active_stages = ("entities", "relations") if stage2_mode == "adapter" else ("entities",)
            for stage in active_stages:
                actual = model_adapter_fingerprint(self.model, stage)
                if actual != self.receipts[stage]["adapter_final_sha256"]:
                    raise RuntimeError(f"Post-placement check altered the {stage} adapter")
                self.weight_verification[stage]["device_sha256"] = actual

        for name, parameter in self.model.named_parameters():
            if "lora_" in name and not torch.isfinite(parameter).all().item():
                raise RuntimeError("Non-finite inference adapter parameter: " + name)

        self._generate_accepts_use_model_defaults = (
            "use_model_defaults" in inspect.signature(self.model.generate).parameters
        )
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.clock = clock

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

    def _stage_adapter_context(self, stage: str):
        if stage == "entities":
            self.model.set_adapter("entities")
            return nullcontext()
        if stage == "relations":
            if self.stage2_mode == "base":
                return self.model.disable_adapter()
            if self.stage2_mode == "adapter":
                self.model.set_adapter("relations")
                return nullcontext()
            raise RuntimeError("Stage 2 generation was called while stage2_mode='skip'")
        raise ValueError(f"Unknown semantic inference stage: {stage!r}")

    def _failure(self, prompt: str, stage: str, error: str, **extra: Any) -> dict[str, Any]:
        return {
            "completion_text": "",
            "trace": {
                "output_contract": base_protocol.CONTRACT,
                "stage": stage,
                "adapter_mode": (
                    "lora:entities"
                    if stage == "entities"
                    else (f"lora:relations" if self.stage2_mode == "adapter" else f"base:{self.stage2_mode}")
                ),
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

    def generate(self, prompt: str, stage: str, *, deadline=None) -> dict[str, Any]:
        return self.generate_many([prompt], stage, deadline=deadline)[0]

    def generate_many(self, prompts: list[str], stage: str, *, deadline=None) -> list[dict[str, Any]]:
        if stage not in ("entities", "relations"):
            raise ValueError(f"Unknown semantic inference stage: {stage!r}")
        if stage == "relations" and self.stage2_mode == "skip":
            raise RuntimeError("Cannot generate relations when stage2_mode='skip'")
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError("deadline must be a finite monotonic timestamp")

        outputs: list[Any] = [None] * len(prompts)
        prepared: list[tuple[int, int, str]] = []
        context_max = _resolve_context_max(self.model)
        for index, prompt in enumerate(prompts):
            rendered = render_prompt(self.tokenizer, prompt)
            length = len(self.tokenizer.encode(rendered, add_special_tokens=False))
            if length > self.max_input_tokens or (context_max and length + self.max_new_tokens > context_max):
                outputs[index] = self._failure(
                    prompt, stage, "input_budget_exceeded_no_truncation", prompt_tokens=length
                )
            else:
                prepared.append((length, index, rendered))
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

        adapter_mode_label = (
            "lora:entities"
            if stage == "entities"
            else ("lora:relations" if self.stage2_mode == "adapter" else "base:no_adapter")
        )

        def run_batch(batch: list[tuple[int, int, str]], retries: int = 0) -> None:
            if deadline is not None and self.clock() >= deadline:
                for length, index, _ in batch:
                    outputs[index] = self._failure(
                        prompts[index],
                        stage,
                        "deadline_before_generation",
                        deadline_exhausted=True,
                        prompt_tokens=length,
                    )
                return
            started = self.clock()
            retry_smaller = False
            try:
                if self.do_sample and self.seed is not None:
                    batch_key = f"{self.seed}:{stage}:" + ",".join(
                        sha(prompts[row[1]])[:12] for row in batch
                    )
                    self._apply_seed(int(sha(batch_key)[:8], 16))
                inputs = self.tokenizer(
                    [row[2] for row in batch],
                    add_special_tokens=False,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                ).to(self.input_device)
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
                for (length, index, rendered), suffix in zip(batch, suffixes):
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
                        rendered_prompt_sha256=sha(rendered),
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
                    for length, index, _ in batch:
                        outputs[index] = self._failure(
                            prompts[index],
                            stage,
                            f"{type(exc).__name__}: {exc}",
                            prompt_tokens=length,
                            oom_retries=retries,
                            elapsed_seconds=max(0.0, self.clock() - started),
                        )
            if retry_smaller:
                inputs = generated = None
                _clear_device_cache(self.torch, self.device_type, self.device_count)
                middle = len(batch) // 2
                run_batch(batch[:middle], retries + 1)
                run_batch(batch[middle:], retries + 1)

        with self._stage_adapter_context(stage):
            for start in range(0, len(prepared), self.batch_size):
                run_batch(prepared[start : start + self.batch_size])
        return outputs
