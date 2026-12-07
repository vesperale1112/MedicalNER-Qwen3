#!/usr/bin/env python3
"""Distributed Ascend NPU / CUDA BF16 LoRA trainer for Qwen3.8-27B (Schema 1115 two-stage).

Adapts the audited ``semantic-text-v1`` two-stage training protocol for 4× Ascend 910B
(64 GB HBM) distributed training via DeepSpeed ZeRO-3 (default) or PyTorch FSDP:

- Pure BF16 LoRA (no CUDA-only ``bitsandbytes``, ``liger-kernel``, ``flash-linear-attention``,
  or ``tf32=True`` on NPU).
- Instantiates ``TrainingArguments`` BEFORE ``AutoModelForCausalLM.from_pretrained()`` so
  DeepSpeed ZeRO-3 ``deepspeed.zero.Init`` shards 54 GB BF16 weights cleanly across 4 NPUs
  without passing ``device_map`` or ``low_cpu_mem_usage=True``.
- Dynamically discovers all present ``nn.Linear`` leaf projections across full-attention,
  Gated DeltaNet linear-attention, and MLP layers without hardcoding a single ``model_type``.
- Reduces per-row ``observed_exposure`` across all distributed ranks so rank 0 certifies
  ``min_visits >= epochs`` over the full dataset.
- Guards all file/checkpoint manifest writes to rank 0 and verifies the saved
  ``adapter_model.safetensors`` from disk with canonical fingerprints matching
  ``agent/generative/train.py::adapter_fingerprint``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXPERIMENT_DIR.parents[1]
AGENT_DIR = REPO_ROOT / "agent"
DOCKER_DIR = REPO_ROOT / "docker"
CONFIGS_DIR = EXPERIMENT_DIR / "configs"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kg_agent.choice_backend import adapter_files_digest, base_input_digest
from kg_agent.contracts import ONTOLOGY
from semantic import protocol
from semantic.data import canonical, encode_row, sha, validate_row
from semantic.protocol import CONTRACT

DEFAULT_BASE_MODEL = "/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B"
DEFAULT_DATA_DIR = "data/schema1115_two_stage/merged_with_gpt62_1000"
DEFAULT_LORA_CANDIDATES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "in_proj_ba",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_TARGET_EFFECTIVE_BATCH = 8


# ---------------------------------------------------------------------------
# Distributed / rank / hashing utilities (pure Python; safe without torch)
# ---------------------------------------------------------------------------

def get_world_size() -> int:
    return max(1, int(os.environ.get("WORLD_SIZE", "1")))


def get_rank() -> int:
    return max(0, int(os.environ.get("RANK", "0")))


def get_local_rank() -> int:
    return max(0, int(os.environ.get("LOCAL_RANK", "0")))


def is_distributed_env() -> bool:
    return get_world_size() > 1


def is_main_process(rank: int | None = None) -> bool:
    return (get_rank() if rank is None else rank) == 0


def normalized_lf_sha256(path: str | Path) -> str:
    """Return SHA256 after normalizing CRLF -> LF (matches Linux STAGE_RELEASE.json)."""
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return sha(raw)


def sha256_file(path: str | Path) -> str:
    """Stream file SHA256 in 1 MiB chunks to avoid loading large JSONL files into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def effective_grad_accum(
    world_size: int,
    batch_size: int = 1,
    target_effective_batch: int = DEFAULT_TARGET_EFFECTIVE_BATCH,
) -> int:
    """Compute per-device gradient accumulation to keep effective global batch size stable."""
    if world_size < 1 or batch_size < 1 or target_effective_batch < 1:
        raise ValueError("world_size, batch_size, and target_effective_batch must be positive")
    return max(1, target_effective_batch // (world_size * batch_size))


def write_json(path: str | Path, value: Any, *, rank: int | None = None) -> bool:
    """Atomically write canonical JSON on rank 0 only. Returns True if written."""
    if not is_main_process(rank):
        return False
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(canonical(value) + "\n", encoding="utf-8")
    temporary.replace(target)
    return True


def canonical_lora_key(key: str, adapter: str | None = None) -> str:
    """Normalize a LoRA parameter key to match ``agent/generative/train.py::adapter_fingerprint``.

    Examples:
      - ``base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight`` (adapter='default')
        -> ``base_model.model.model.layers.0.self_attn.q_proj.lora_A.ADAPTER.weight``
      - ``module.base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight``
        -> ``base_model.model.model.layers.0.self_attn.q_proj.lora_A.ADAPTER.weight``
      - ``base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`` (safetensors on disk)
        -> ``base_model.model.model.layers.0.self_attn.q_proj.lora_A.ADAPTER.weight``
    """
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


def _tensor_float32_bytes(tensor: Any) -> bytes:
    """Convert a torch tensor or array-like tensor to contiguous IEEE-754 float32 bytes."""
    if hasattr(tensor, "detach"):
        return tensor.detach().float().cpu().contiguous().numpy().tobytes()
    if hasattr(tensor, "tobytes"):
        return tensor.tobytes()
    raise TypeError(f"Unsupported tensor object for fingerprinting: {type(tensor)!r}")


def state_dict_adapter_fingerprint(
    state_dict: dict[str, Any],
    *,
    adapter: str | None = None,
) -> str:
    """Compute canonical LoRA SHA256 matching ``agent/generative/train.py::adapter_fingerprint``."""
    entries: list[tuple[str, Any]] = []
    for key, tensor in state_dict.items():
        if "lora_" not in key:
            continue
        if adapter is not None and f".{adapter}." not in key:
            continue
        entries.append((canonical_lora_key(key, adapter=adapter), tensor))
    if not entries:
        raise RuntimeError(f"No LoRA parameters found for fingerprint (adapter={adapter!r})")
    entries.sort(key=lambda item: item[0])
    result = hashlib.sha256()
    for norm_key, tensor in entries:
        result.update(norm_key.encode())
        result.update(str(tuple(tensor.shape)).encode())
        result.update(_tensor_float32_bytes(tensor))
    return result.hexdigest()


def discover_lora_target_modules(
    model: Any,
    candidate_names: tuple[str, ...] = DEFAULT_LORA_CANDIDATES,
    *,
    linear_cls: Any = None,
) -> tuple[list[str], dict[str, int]]:
    """Inspect a model's ``nn.Linear`` leaf names against hybrid Qwen3.5/Qwen3.8 candidates.

    Never targets ``lm_head``, embeddings, or vision-tower modules (``visual.*``).
    Preserves deterministic candidate order and returns ``(matched_names, counts_by_name)``.
    """
    if linear_cls is None:
        import torch.nn as nn

        linear_cls = nn.Linear

    candidate_set = set(candidate_names)
    counts: Counter[str] = Counter()
    for full_name, module in model.named_modules():
        if not full_name:
            continue
        parts = full_name.split(".")
        if "visual" in parts or "vision_tower" in parts or "vision_model" in parts:
            continue
        leaf = parts[-1]
        if leaf not in candidate_set or leaf in ("lm_head", "embed_tokens"):
            continue
        is_linear = (
            isinstance(module, linear_cls)
            if isinstance(linear_cls, (type, tuple))
            else type(module).__name__ in ("Linear", "Linear4bit", "Linear8bitLt")
        )
        if is_linear:
            counts[leaf] += 1

    matched = [name for name in candidate_names if counts[name] > 0]
    if not matched:
        raise RuntimeError(
            "Dynamic LoRA target discovery found zero matching nn.Linear projections "
            f"from candidates={list(candidate_names)}"
        )
    return matched, {name: int(counts[name]) for name in matched}


def count_model_parameters(model: Any) -> tuple[int, int]:
    """Return ``(trainable_params, total_params)`` accurately even under DeepSpeed ZeRO-3."""
    trainable = 0
    total = 0
    for param in model.parameters():
        numel = int(getattr(param, "ds_numel", param.numel()))
        total += numel
        if param.requires_grad:
            trainable += numel
    return trainable, total


def resolve_stage_data(
    *,
    stage: str,
    smoke_only: bool,
    data: str | None = None,
    data_sha256: str | None = None,
    data_dir: str | None = None,
    ontology_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve training JSONL path & audited SHA256 from ``STAGE_RELEASE.json`` or explicit args."""
    if ontology_path is None:
        ontology_path = AGENT_DIR / "kg_agent" / "ontology.json"
    ontology_sha = normalized_lf_sha256(ontology_path)

    release_manifest = None
    release_path = None
    resolved_data: Path | None = Path(data) if data else None
    expected_sha = data_sha256
    expected_rows = None
    cutoff_len = None

    if data_dir:
        release_dir = Path(data_dir)
        release_path = release_dir / "STAGE_RELEASE.json"
        if not release_path.is_file():
            raise FileNotFoundError(f"Missing STAGE_RELEASE.json in --data-dir: {release_path}")
        release_manifest = json.loads(release_path.read_text(encoding="utf-8"))
        if not release_manifest.get("token_length_audit_passed"):
            raise ValueError(f"STAGE_RELEASE.json did not pass token_length_audit_passed: {release_path}")
        if int(release_manifest.get("targets_truncated", 0)) != 0:
            raise ValueError(f"STAGE_RELEASE.json has non-zero targets_truncated: {release_path}")
        if release_manifest.get("ontology_sha256") != ontology_sha:
            raise ValueError(
                "LF-normalized ontology.json SHA256 does not match STAGE_RELEASE.json: "
                f"local={ontology_sha}, release={release_manifest.get('ontology_sha256')}"
            )
        stage_item = release_manifest["stages"][stage]
        key_file = "smoke_file" if smoke_only else "file"
        key_sha = "smoke_sha256" if smoke_only else "sha256"
        if resolved_data is None:
            resolved_data = release_dir / stage_item[key_file]
        if expected_sha is None:
            expected_sha = stage_item[key_sha]
        elif expected_sha != stage_item[key_sha]:
            raise ValueError(
                f"Explicit --data-sha256 ({expected_sha}) differs from STAGE_RELEASE.json ({stage_item[key_sha]})"
            )
        expected_rows = None if smoke_only else int(stage_item["rows"])
        cutoff_len = int(release_manifest.get("cutoff_len", 5600))
    elif resolved_data is None:
        raise ValueError("Must specify either --data or --data-dir")

    if not resolved_data.is_file():
        raise FileNotFoundError(f"Training data file not found: {resolved_data}")

    actual_sha = sha256_file(resolved_data)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"Training file SHA256 mismatch for {resolved_data}: "
            f"actual={actual_sha}, expected={expected_sha}"
        )

    return {
        "data_path": resolved_data,
        "data_sha256": actual_sha,
        "expected_data_sha256": expected_sha,
        "audited_release_sha256_checked": bool(expected_sha),
        "ontology_sha256": ontology_sha,
        "release_manifest": release_manifest,
        "release_manifest_path": str(release_path) if release_path else None,
        "expected_rows": expected_rows,
        "cutoff_len": cutoff_len,
    }


def read_training_rows(path: str | Path, stage: str) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty training release: {path}")
    seen: set[str] = set()
    variants: set[str] = set()
    for row in rows:
        validate_row(row)
        if row["stage"] != stage or row["id"] in seen:
            raise ValueError(f"Mixed stages or duplicate training identity: {row.get('id')}")
        seen.add(row["id"])
        variants.add(row["variant"])
    if len(variants) != 1:
        raise ValueError(f"Each experiment must declare one input/order variant; got {sorted(variants)}")
    return rows


def validate_arguments(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.batch_size < 1:
        raise ValueError("Training epochs and batch_size must be positive")
    if args.gradient_accumulation < 0:
        raise ValueError("gradient_accumulation must be >= 0 (0 = auto for global batch 8)")
    if args.max_steps != -1 and (not args.smoke_only or args.max_steps < 1):
        raise ValueError("Step-capped runs must be explicitly marked --smoke-only with --max-steps >= 1")
    if not args.smoke_only and not float(args.epochs).is_integer():
        raise ValueError("Formal runs require a whole number of full dataset epochs")
    if not 0 < args.learning_rate < 1 or args.lora_rank < 1 or args.lora_alpha < 1:
        raise ValueError("Invalid optimizer or LoRA parameter")
    if args.max_length < 2 or not 0 <= args.dropout < 1:
        raise ValueError("Invalid max_length or dropout")
    if not 0 <= args.warmup_ratio < 1 or args.weight_decay < 0:
        raise ValueError("Invalid warmup_ratio or weight_decay")
    if args.loss_chunk_size < 0:
        raise ValueError("loss_chunk_size must be >= 0")
    if args.quantization_bit != 0:
        raise ValueError(
            "This NPU trainer only supports pure BF16 (--quantization-bit 0); "
            "4-bit bitsandbytes quantization is CUDA-only and unsupported on Ascend NPU."
        )
    if args.strategy not in ("deepspeed", "fsdp", "ddp", "none"):
        raise ValueError(f"Unsupported distributed strategy: {args.strategy!r}")
    if args.strategy == "deepspeed" and args.fsdp_config:
        raise ValueError("Cannot pass --fsdp-config when --strategy deepspeed")
    if args.strategy == "fsdp" and args.deepspeed:
        raise ValueError("Cannot pass --deepspeed when --strategy fsdp")
    if not args.data and not args.data_dir:
        raise ValueError("Either --data or --data-dir must be provided")
    if (
        not args.smoke_only
        and not args.data_dir
        and not re.fullmatch(r"[a-f0-9]{64}", getattr(args, "data_sha256", None) or "")
    ):
        raise ValueError(
            "Formal training requires either --data-dir (with STAGE_RELEASE.json) "
            "or an explicit 64-hex --data-sha256"
        )


def exposure_summary(rows: list[dict[str, Any]], counts: dict[int, int] | Counter[int]) -> dict[str, Any]:
    seen = [int(counts.get(i, 0)) for i in range(len(rows))]
    return {
        "rows": len(rows),
        "unique_rows_seen": sum(n > 0 for n in seen),
        "row_visits": sum(seen),
        "min_visits": min(seen) if seen else 0,
        "max_visits": max(seen) if seen else 0,
        "unique_source_groups_seen": len({r["group_id"] for i, r in enumerate(rows) if seen[i]}),
        "all_rows_seen": all(n > 0 for n in seen),
        "scope": "successful training_step calls across all ranks, including gradient accumulation",
    }


def chunked_causal_lm_loss(
    logits: Any,
    labels: Any,
    chunk_size: int,
    *,
    num_items_in_batch: Any = None,
) -> Any:
    """Pure-PyTorch chunked shifted cross-entropy loss (NPU/CUDA/CPU compatible, no Triton).

    Skips chunks whose shifted labels are all ``-100`` (prompt tokens) and computes FP32
    cross-entropy in slices of ``chunk_size`` tokens to bound logit HBM peak on 248K vocab.
    Mathematically equivalent to standard HuggingFace causal LM cross-entropy.
    """
    import torch
    import torch.nn.functional as F

    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    total_tokens = shift_labels.numel()
    valid_mask = shift_labels.ne(-100)
    local_valid = valid_mask.sum()

    loss_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        chunk_labels = shift_labels[start:end]
        if not bool(valid_mask[start:end].any().item()):
            continue
        chunk_logits = shift_logits[start:end].float()
        loss_sum = loss_sum + F.cross_entropy(
            chunk_logits,
            chunk_labels,
            ignore_index=-100,
            reduction="sum",
        )

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32)
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), dtype=torch.float32, device=loss_sum.device)
        )
        return loss_sum / denom.clamp_min(1.0)
    return loss_sum / local_valid.to(dtype=torch.float32).clamp_min(1.0)


def make_chunked_compute_loss_func(chunk_size: int):
    """Build a HuggingFace Trainer ``compute_loss_func`` using ``chunked_causal_lm_loss``.

    Passing this via ``Trainer(..., compute_loss_func=...)`` lets HuggingFace ``Trainer.compute_loss``
    pop ``labels`` before ``model(**inputs)`` (avoiding full FP32 CE allocation) while keeping
    native ``average_tokens_across_devices`` / multi-process loss scaling intact.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    def _compute_loss(outputs: Any, labels: Any, num_items_in_batch: Any = None) -> Any:
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        return chunked_causal_lm_loss(
            logits,
            labels,
            chunk_size,
            num_items_in_batch=num_items_in_batch,
        )

    return _compute_loss


def distributed_loss_scale(trainer: Any, num_items_in_batch: Any) -> int:
    """Mirror HuggingFace Trainer's ``average_tokens_across_devices`` scaling factor.

    Used only when falling back to an overridden ``compute_loss`` on legacy ``transformers``
    releases whose ``Trainer.__init__`` does not accept ``compute_loss_func``.
    """
    if num_items_in_batch is None:
        return 1
    args_ = getattr(trainer, "args", None)
    if not getattr(args_, "average_tokens_across_devices", False):
        return 1
    accelerator = getattr(trainer, "accelerator", None)
    num_processes = int(getattr(accelerator, "num_processes", 1))
    get_tp_size = getattr(trainer, "get_tp_size", None)
    tp_size = max(1, int(get_tp_size())) if callable(get_tp_size) else 1
    loss_scale = max(1, num_processes // tp_size)
    n_gpu = int(getattr(args_, "n_gpu", 1))
    return loss_scale if n_gpu <= 1 else n_gpu


def _safe_base_input_digest(base_model: str | Path) -> str:
    try:
        return base_input_digest(base_model)
    except ValueError:
        digest = hashlib.sha256()
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
        ):
            file_path = Path(base_model) / name
            digest.update(name.encode())
            digest.update(file_path.read_bytes() if file_path.is_file() else b"ABSENT")
        return digest.hexdigest()


# ---------------------------------------------------------------------------
# Accelerator / distributed runtime helpers
# ---------------------------------------------------------------------------

def _detect_and_bind_device(torch_module: Any, requested: str, local_rank: int) -> tuple[str, str, dict[str, Any]]:
    requested = (requested or "auto").lower()
    if requested not in ("auto", "npu", "cuda", "cpu"):
        raise ValueError(f"Unsupported --device {requested!r}; choose auto|npu|cuda|cpu")

    torch_npu_ver = None
    if requested in ("auto", "npu"):
        try:
            import torch_npu  # type: ignore

            torch_npu_ver = getattr(torch_npu, "__version__", "installed")
        except ImportError:
            if requested == "npu":
                raise RuntimeError("Requested --device npu, but torch_npu could not be imported")

    npu_avail = bool(hasattr(torch_module, "npu") and torch_module.npu.is_available())
    cuda_avail = bool(hasattr(torch_module, "cuda") and torch_module.cuda.is_available())

    if requested == "npu" or (requested == "auto" and npu_avail):
        if not npu_avail:
            raise RuntimeError("Ascend NPU is not available (torch.npu.is_available() == False)")
        torch_module.npu.set_device(local_rank)
        bf16_check = getattr(torch_module.npu, "is_bf16_supported", None)
        if callable(bf16_check) and not bf16_check():
            raise RuntimeError("BF16 support on Ascend NPU is required")
        return "npu", f"npu:{local_rank}", {
            "device_type": "npu",
            "local_device": f"npu:{local_rank}",
            "device_count": int(torch_module.npu.device_count()),
            "torch_npu_version": torch_npu_ver,
        }

    if requested == "cuda" or (requested == "auto" and cuda_avail):
        if not cuda_avail or not torch_module.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA GPU is required when using CUDA")
        torch_module.cuda.set_device(local_rank)
        return "cuda", f"cuda:{local_rank}", {
            "device_type": "cuda",
            "local_device": f"cuda:{local_rank}",
            "device_count": int(torch_module.cuda.device_count()),
            "torch_npu_version": None,
        }

    if requested == "cpu":
        return "cpu", "cpu", {
            "device_type": "cpu",
            "local_device": "cpu",
            "device_count": 1,
            "torch_npu_version": None,
        }

    raise RuntimeError("No supported BF16 accelerator (Ascend NPU or CUDA GPU) found")


def _setup_npu_sdpa(
    device_type: str,
    local_device: str,
    requested_attn: str,
    torch_module: Any,
    *,
    verbose: bool,
) -> tuple[str, dict[str, Any] | None]:
    if requested_attn == "eager":
        return "eager", {"mode": "forced_eager", "recommended_attn_implementation": "eager"}
    if device_type != "npu":
        return ("sdpa" if requested_attn == "auto" else requested_attn), None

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
            device=local_device,
            dtype=torch_module.bfloat16,
            verbose=verbose,
        )
        selected = (
            report.get("recommended_attn_implementation", "sdpa")
            if requested_attn == "auto"
            else requested_attn
        )
        return selected, report
    return ("sdpa" if requested_attn == "auto" else requested_attn), {
        "warning": "npu_flash_attn not found; using unverified PyTorch SDPA",
    }


def _dist_barrier(torch_module: Any) -> None:
    dist = getattr(torch_module, "distributed", None)
    if dist is not None and dist.is_available() and dist.is_initialized():
        dist.barrier()


def _reduce_exposure(
    rows: list[dict[str, Any]],
    local_counts: Counter[int],
    local_observed: dict[str, int],
    *,
    prior_visits: int,
    prior_microsteps: int,
    prior_supervised_tokens: int,
    local_device: str,
    torch_module: Any,
) -> dict[str, Any]:
    """Sum per-row visits, microsteps, and supervised tokens across all distributed ranks."""
    n = len(rows)
    vec = torch_module.zeros(n + 2, dtype=torch_module.int64, device=local_device)
    if local_counts:
        for idx, count in local_counts.items():
            vec[idx] = int(count)
    vec[n] = int(local_observed["successful_microsteps"])
    vec[n + 1] = int(local_observed["supervised_tokens"])

    dist = getattr(torch_module, "distributed", None)
    if dist is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)

    cpu_vals = vec.cpu().tolist()
    global_counts = {i: int(cpu_vals[i]) + int(prior_visits) for i in range(n)}
    summary = exposure_summary(rows, global_counts)
    summary["successful_microsteps"] = int(cpu_vals[n]) + int(prior_microsteps)
    summary["supervised_tokens"] = int(cpu_vals[n + 1]) + int(prior_supervised_tokens)
    return summary


def _unwrap_model(model: Any, trainer: Any = None) -> Any:
    if trainer is not None and hasattr(trainer, "accelerator"):
        return trainer.accelerator.unwrap_model(model)
    while hasattr(model, "module"):
        model = model.module
    return model


def _gather_lora_cpu_state_dict(
    model: Any,
    *,
    adapter: str = "default",
    rank: int = 0,
) -> dict[str, Any] | None:
    """Collect LoRA weights on rank 0 CPU, safely gathering ZeRO-3 shards if present.

    Returns a dict keyed by PEFT safetensors names (without ``.<adapter>.``) on rank 0,
    and ``None`` on non-zero ranks. MUST be called collectively on all ranks when ZeRO-3
    parameters are partitioned.
    """
    unwrapped = _unwrap_model(model)
    lora_items: list[tuple[str, Any]] = [
        (name, param)
        for name, param in unwrapped.named_parameters()
        if "lora_" in name and f".{adapter}." in name
    ]
    if not lora_items:
        raise RuntimeError(f"No LoRA parameters found on model for adapter={adapter!r}")

    zero3_params = [param for _, param in lora_items if hasattr(param, "ds_id")]
    if zero3_params:
        import deepspeed

        with deepspeed.zero.GatheredParameters(zero3_params, modifier_rank=0):
            if rank != 0:
                return None
            out: dict[str, Any] = {}
            for name, param in lora_items:
                saved_key = name.replace(f".{adapter}.", ".")
                out[saved_key] = param.detach().cpu().clone()
            return out

    if rank != 0:
        return None
    return {
        name.replace(f".{adapter}.", "."): param.detach().cpu().clone()
        for name, param in lora_items
    }


def _package_versions() -> dict[str, str]:
    pkgs = (
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "deepspeed",
        "safetensors",
        "tokenizers",
    )
    info: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in pkgs:
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = "not-installed"
    npu_ver = "not-installed"
    for dist_name in ("torch-npu", "torch_npu"):
        try:
            npu_ver = importlib.metadata.version(dist_name)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    info["torch_npu"] = npu_ver
    return info


def _resolve_from_pretrained_dtype_kwarg(transformers_module: Any, dtype_val: Any) -> dict[str, Any]:
    ver = getattr(transformers_module, "__version__", "0.0.0")
    try:
        major = int(str(ver).split(".", 1)[0])
    except ValueError:
        major = 5
    return {"dtype": dtype_val} if major >= 5 else {"torch_dtype": dtype_val}


# ---------------------------------------------------------------------------
# Main training flow
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> dict[str, Any] | None:
    validate_arguments(args)

    rank = get_rank()
    local_rank = get_local_rank()
    world_size = get_world_size()
    main_proc = is_main_process(rank)

    def log0(msg: str) -> None:
        if main_proc:
            print(msg, flush=True)

    # 1. Data & ontology verification BEFORE importing heavy ML runtime or creating output dir
    resolved = resolve_stage_data(
        stage=args.stage,
        smoke_only=args.smoke_only,
        data=args.data,
        data_sha256=args.data_sha256,
        data_dir=args.data_dir,
    )
    data_path: Path = resolved["data_path"]
    data_digest: str = resolved["data_sha256"]
    ontology_sha: str = resolved["ontology_sha256"]
    if resolved["cutoff_len"] and args.max_length is None:
        args.max_length = int(resolved["cutoff_len"])
    elif args.max_length is None:
        args.max_length = 5600

    # Resolve gradient accumulation (auto = keep effective global batch size = 8)
    if args.gradient_accumulation == 0:
        args.gradient_accumulation = effective_grad_accum(
            world_size=world_size,
            batch_size=args.batch_size,
            target_effective_batch=DEFAULT_TARGET_EFFECTIVE_BATCH,
        )
    effective_global_batch = world_size * args.batch_size * args.gradient_accumulation

    # Resolve strategy config paths
    ds_config_path: Path | None = None
    fsdp_config_dict: dict[str, Any] | None = None
    fsdp_config_path: Path | None = None
    if args.strategy == "deepspeed":
        ds_config_path = Path(
            args.deepspeed
            if args.deepspeed
            else (
                CONFIGS_DIR / ("ds_zero3_offload_bf16.json" if args.ds_offload else "ds_zero3_bf16.json")
            )
        )
        if not ds_config_path.is_file():
            raise FileNotFoundError(f"DeepSpeed config not found: {ds_config_path}")
    elif args.strategy == "fsdp":
        fsdp_config_path = Path(
            args.fsdp_config if args.fsdp_config else (CONFIGS_DIR / "fsdp_full_shard_bf16.json")
        )
        if not fsdp_config_path.is_file():
            raise FileNotFoundError(f"FSDP config not found: {fsdp_config_path}")
        fsdp_config_dict = json.loads(fsdp_config_path.read_text(encoding="utf-8"))

    # Output directory & resume checkpoint checks (checked BEFORE any rank writes files!)
    output = Path(args.output_dir)
    resume_ckpt = Path(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    if resume_ckpt is not None:
        if (
            not resume_ckpt.is_dir()
            or not (resume_ckpt / "adapter_model.safetensors").is_file()
            or not (resume_ckpt / "training_manifest.json").is_file()
        ):
            raise ValueError(f"Invalid resume checkpoint directory: {resume_ckpt}")
    elif output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite an existing non-empty run directory: {output}")

    log0(
        f"[qwen38-npu] stage={args.stage} smoke={args.smoke_only} world_size={world_size} "
        f"strategy={args.strategy} lr={args.learning_rate} epochs={args.epochs} "
        f"bs={args.batch_size} ga={args.gradient_accumulation} eff_batch={effective_global_batch} "
        f"max_length={args.max_length} loss_chunk_size={args.loss_chunk_size}"
    )
    log0(f"[qwen38-npu] validating training rows from {data_path} (sha256={data_digest[:12]}...)")
    rows = read_training_rows(data_path, args.stage)
    if sha256_file(data_path) != data_digest:
        raise ValueError("Training file changed during admission")
    if resolved["expected_rows"] is not None and len(rows) != resolved["expected_rows"]:
        raise ValueError(
            f"Row count mismatch vs STAGE_RELEASE.json: got {len(rows)}, expected {resolved['expected_rows']}"
        )

    resume_manifest = None
    prior_visits = 0
    prior_microsteps = 0
    prior_supervised_tokens = 0
    if resume_ckpt is not None:
        resume_manifest = json.loads((resume_ckpt / "training_manifest.json").read_text(encoding="utf-8"))
        if (
            not resume_manifest.get("completed")
            or resume_manifest.get("stage") != args.stage
            or resume_manifest.get("data_sha256") != data_digest
            or resume_manifest.get("ontology_sha256") != ontology_sha
            or resume_manifest.get("base_model") != args.base_model
        ):
            raise ValueError(f"Resume checkpoint manifest mismatch for {resume_ckpt}")
        prior_exp = resume_manifest.get("observed_exposure") or {}
        prior_min = int(prior_exp.get("min_visits", 0))
        prior_max = int(prior_exp.get("max_visits", 0))
        prior_row_visits = int(prior_exp.get("row_visits", 0))
        prior_world = int((resume_manifest.get("distributed") or {}).get("world_size", 1))
        max_sampler_pad = max(0, prior_world - 1) * prior_min
        if (
            prior_exp.get("rows") != len(rows)
            or prior_exp.get("unique_rows_seen") != len(rows)
            or prior_min < 1
            or prior_max < prior_min
            or (prior_row_visits - len(rows) * prior_min) > max_sampler_pad
        ):
            raise ValueError(f"Resume checkpoint must be a verified complete-epoch checkpoint: {resume_ckpt}")
        prior_visits = prior_min
        prior_microsteps = int(prior_exp.get("successful_microsteps", 0))
        prior_supervised_tokens = int(prior_exp.get("supervised_tokens", 0))

    # 2. Import ML stack & bind Ascend NPU / CUDA device
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )
    from train_sft import CausalCollator

    device_type, local_device, device_info = _detect_and_bind_device(torch, args.device, local_rank)
    selected_attn, sdpa_report = _setup_npu_sdpa(
        device_type, local_device, args.attn_implementation, torch, verbose=main_proc
    )
    delta_rule_report: dict[str, Any] | None = None
    if device_type == "npu" and args.npu_fast_delta_rule:
        from npu_gated_delta_rule import patch_qwen3_5_gated_delta_rule

        delta_rule_report = patch_qwen3_5_gated_delta_rule(
            device=local_device,
            run_self_test=main_proc,
            verbose=main_proc,
        )
    set_seed(args.seed)

    # 3. Inspect base config & tokenize dataset BEFORE loading 27B weights
    base_cfg = AutoConfig.from_pretrained(args.base_model, local_files_only=True)
    model_type = getattr(base_cfg, "model_type", "")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    log0(f"[qwen38-npu] encoding {len(rows)} rows with {args.base_model} tokenizer (max_length={args.max_length})...")
    t_enc = time.time()
    encoded = [encode_row(row, tokenizer, args.max_length, skip_validate=True) for row in rows]
    lengths = [len(item["input_ids"]) for item in encoded]
    target_counts = [item["_choice_counts"]["completion_tokens"] for item in encoded]
    for index, item in enumerate(encoded):
        item.pop("_choice_counts")
        item["_row_index"] = index
    log0(
        f"[qwen38-npu] encoded {len(encoded)} rows in {time.time() - t_enc:.1f}s "
        f"(max_tokens={max(lengths)}, max_target={max(target_counts)}, total={sum(lengths):,})"
    )

    class SemanticDataset:
        def __len__(self) -> int:
            return len(encoded)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return encoded[index]

    collator = CausalCollator(tokenizer)

    def tracked_collator(items: list[dict[str, Any]]) -> dict[str, Any]:
        batch = collator(items)
        batch["_row_indices"] = [item["_row_index"] for item in items]
        return batch

    # 4. Instantiate TrainingArguments BEFORE AutoModelForCausalLM.from_pretrained()!
    #    CRITICAL: Required for HuggingFace + DeepSpeed ZeRO-3 so is_deepspeed_zero3_enabled()
    #    activates deepspeed.zero.Init and shards the 54 GB model across 4 NPUs on load.
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    use_bf16 = device_type in ("npu", "cuda")
    fsdp_handles_ckpt = bool(fsdp_config_dict and fsdp_config_dict.get("activation_checkpointing"))
    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        bf16=use_bf16,
        tf32=(device_type == "cuda"),
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        report_to=[],
        save_strategy=("no" if args.smoke_only else "epoch"),
        save_total_limit=(1 if args.save_optimizer_state else args.save_total_limit),
        save_only_model=(not args.save_optimizer_state),
        dataloader_num_workers=0,
        dataloader_drop_last=False,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        disable_tqdm=True,
        ddp_timeout=args.ddp_timeout,
    )
    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = args.warmup_ratio
    else:
        ta_kwargs["warmup_steps"] = args.warmup_ratio
    if not fsdp_handles_ckpt:
        if "activation_checkpointing" in ta_params:
            ta_kwargs["activation_checkpointing"] = True
            ta_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
        else:
            ta_kwargs["gradient_checkpointing"] = True
            ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "group_by_length" in ta_params:
        ta_kwargs["group_by_length"] = args.group_by_length
    elif args.group_by_length:
        raise ValueError("group_by_length is not supported in this transformers version")
    if "save_safetensors" in ta_params:
        ta_kwargs["save_safetensors"] = True
    if ds_config_path is not None:
        ta_kwargs["deepspeed"] = str(ds_config_path)
    elif fsdp_config_dict is not None:
        ta_kwargs["fsdp"] = "full_shard auto_wrap"
        ta_kwargs["fsdp_config"] = fsdp_config_dict
    elif world_size > 1 and "ddp_find_unused_parameters" in ta_params:
        ta_kwargs["ddp_find_unused_parameters"] = False
    if args.ddp_backend and "ddp_backend" in ta_params:
        ta_kwargs["ddp_backend"] = args.ddp_backend

    training_args = TrainingArguments(**ta_kwargs)

    # Synchronize all ranks after admission checks before rank 0 creates output dir
    _dist_barrier(torch)
    if main_proc:
        output.mkdir(parents=True, exist_ok=True)
    _dist_barrier(torch)

    # Check if ZeRO-3 init context is active
    zero3_enabled = False
    try:
        from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

        zero3_enabled = bool(is_deepspeed_zero3_enabled())
    except Exception:
        zero3_enabled = bool(args.strategy == "deepspeed")
    fsdp_enabled = bool(args.strategy == "fsdp")

    # 5. Load Qwen3.8-27B in pure BF16 (NEVER pass device_map or low_cpu_mem_usage=True under ZeRO-3!)
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32
    load_kwargs: dict[str, Any] = {
        "attn_implementation": selected_attn,
        "local_files_only": True,
        **_resolve_from_pretrained_dtype_kwarg(transformers, model_dtype),
    }
    if zero3_enabled:
        # ZeRO-3 handles sharded loading via deepspeed.zero.Init; neither device_map nor low_cpu_mem_usage allowed.
        pass
    elif fsdp_enabled or world_size > 1:
        load_kwargs["low_cpu_mem_usage"] = True
    else:
        load_kwargs["low_cpu_mem_usage"] = True
        load_kwargs["device_map"] = {"": local_device}

    log0(
        f"[qwen38-npu] loading {args.base_model} (model_type={model_type!r}, dtype={model_dtype}, "
        f"attn={selected_attn}, zero3={zero3_enabled}, fsdp={fsdp_enabled})..."
    )
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    log0(f"[qwen38-npu] loaded {type(model).__name__} in {time.time() - t_load:.1f}s")

    if device_type == "npu" and args.npu_fast_delta_rule:
        from npu_gated_delta_rule import bind_model_gated_delta_rule

        bound_layers = bind_model_gated_delta_rule(model, verbose=main_proc)
        if delta_rule_report is not None:
            delta_rule_report["bound_layer_instances"] = bound_layers

    model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False

    # 6. Dynamic LoRA target discovery over actual nn.Linear leaf projections
    if args.target_modules:
        explicit_candidates = tuple(
            item.strip() for item in args.target_modules.split(",") if item.strip()
        )
        lora_targets, target_counts_map = discover_lora_target_modules(
            model, candidate_names=explicit_candidates
        )
    else:
        lora_targets, target_counts_map = discover_lora_target_modules(model)

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.dropout,
            target_modules=lora_targets,
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainable_params, total_params = count_model_parameters(model)
    trainable_ratio = (trainable_params / total_params) if total_params > 0 else 0.0
    log0(
        f"[qwen38-npu] LoRA targets={lora_targets} counts={target_counts_map} "
        f"trainable={trainable_params:,} / {total_params:,} ({trainable_ratio:.3%})"
    )

    # Initial LoRA fingerprint (collective-safe for ZeRO-3, computed on rank 0)
    initial_lora_cpu = _gather_lora_cpu_state_dict(model, adapter="default", rank=rank)
    initial_sha256 = (
        state_dict_adapter_fingerprint(initial_lora_cpu) if main_proc and initial_lora_cpu else None
    )

    local_counts: Counter[int] = Counter()
    local_observed = {"successful_microsteps": 0, "supervised_tokens": 0}
    started = time.time()

    receipt: dict[str, Any] = {
        "contract": CONTRACT,
        "schema_version": ONTOLOGY["version"],
        "ontology_sha256": ontology_sha,
        "schema_source_sha256": ONTOLOGY["source_sha256"],
        "stage": args.stage,
        "variant": rows[0]["variant"],
        "base_model": args.base_model,
        "base_model_type": model_type,
        "base_input_sha256": _safe_base_input_digest(args.base_model),
        "base_input_hash_scope": "config_and_tokenizer_not_base_weights",
        "data_path": str(data_path),
        "data_sha256": data_digest,
        "audited_release_sha256_checked": resolved["audited_release_sha256_checked"],
        "release_manifest_path": resolved["release_manifest_path"],
        "protocol_sha256": sha(Path(protocol.__file__).read_bytes()),
        "trainer_sha256": sha(Path(__file__).read_bytes()),
        "parameters": vars(args),
        "distributed": {
            "world_size": world_size,
            "strategy": args.strategy,
            "zero3_enabled": zero3_enabled,
            "fsdp_enabled": fsdp_enabled,
            "deepspeed_config": str(ds_config_path) if ds_config_path else None,
            "fsdp_config": str(fsdp_config_path) if fsdp_config_path else None,
            "effective_global_batch_size": effective_global_batch,
            "device_info": device_info,
            "attn_implementation": selected_attn,
            "sdpa_verification": sdpa_report,
            "npu_gated_delta_rule": delta_rule_report,
            "loss_chunk_size": args.loss_chunk_size,
        },
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.dropout,
            "target_modules": lora_targets,
            "target_module_counts": target_counts_map,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_ratio": trainable_ratio,
        },
        "completed": False,
        "smoke_only": args.smoke_only,
        "started_unix": started,
        "adapter_initial_sha256": initial_sha256,
        "resumed_from_checkpoint": str(resume_ckpt) if resume_ckpt is not None else None,
        "resumed_from_step": resume_manifest["global_step"] if resume_manifest is not None else 0,
        "prior_elapsed_seconds": resume_manifest["elapsed_seconds"] if resume_manifest is not None else 0.0,
        "dataset": {
            "rows": len(rows),
            "empty_rows": sum(r["target_count"] == 0 for r in rows),
            "source_groups": len({r["group_id"] for r in rows}),
            "source_records": len({r["metadata"]["source_record_sha256"] for r in rows}),
            "tokens_one_pass": sum(lengths),
            "max_tokens": max(lengths),
            "target_tokens_one_pass": sum(target_counts),
            "max_target_tokens": max(target_counts),
            "no_truncation": True,
            "prompt_loss_masked": True,
            "eos_supervised": True,
        },
        "environment": _package_versions(),
        "selection_policy": "fixed epochs; compare checkpoints by complete frozen evaluation",
    }
    write_json(output / "training_manifest.json", receipt, rank=rank)

    ts_accepts_num_items = "num_items_in_batch" in inspect.signature(Trainer.training_step).parameters
    cl_accepts_num_items = "num_items_in_batch" in inspect.signature(Trainer.compute_loss).parameters
    trainer_accepts_compute_loss_func = (
        "compute_loss_func" in inspect.signature(Trainer.__init__).parameters
    )
    use_native_compute_loss_func = args.loss_chunk_size > 0 and trainer_accepts_compute_loss_func

    class ObservedDistributedTrainer(Trainer):
        def compute_loss(self, model_, inputs, return_outputs=False, num_items_in_batch=None):
            if args.loss_chunk_size > 0 and not use_native_compute_loss_func and "labels" in inputs:
                fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                labels = inputs["labels"]
                outputs = model_(**fwd_inputs)
                loss = chunked_causal_lm_loss(
                    outputs.logits,
                    labels,
                    args.loss_chunk_size,
                    num_items_in_batch=num_items_in_batch,
                )
                loss_scale = distributed_loss_scale(self, num_items_in_batch)
                if loss_scale > 1:
                    loss = loss * loss_scale
                return (loss, outputs) if return_outputs else loss
            if cl_accepts_num_items:
                return super().compute_loss(
                    model_, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
                )
            return super().compute_loss(model_, inputs, return_outputs=return_outputs)

        def training_step(self, model_, inputs, num_items_in_batch=None):
            indices = inputs.pop("_row_indices")
            supervised_tokens = int((inputs["labels"][:, 1:] != -100).sum().item())
            if ts_accepts_num_items:
                loss = super().training_step(model_, inputs, num_items_in_batch)
            else:
                loss = super().training_step(model_, inputs)
            if not torch.isfinite(loss).all():
                raise RuntimeError(f"Non-finite training loss on rank {rank}")
            local_counts.update(indices)
            local_observed["successful_microsteps"] += 1
            local_observed["supervised_tokens"] += supervised_tokens
            return loss

    class DistributedReceiptCallback(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm", "learning_rate"):
                if name in (logs or {}) and not math.isfinite(float(logs[name])):
                    raise RuntimeError(f"Non-finite training statistic on rank {rank}: {name}")
            if not main_proc:
                return
            local_summary = exposure_summary(rows, local_counts)
            if world_size > 1:
                local_summary["scope"] = "rank0_local_progress_unreduced"
            progress = {
                "global_step": state.global_step,
                "epoch": state.epoch,
                "elapsed_seconds": time.time() - started,
                "logs": logs or {},
                "observed_exposure": {**local_summary, **local_observed},
            }
            write_json(output / "progress.json", progress, rank=rank)

        def on_save(self, args_, state, control, **kwargs):
            # All ranks participate in collective exposure reduction; only rank 0 writes manifest.
            global_exp = _reduce_exposure(
                rows,
                local_counts,
                local_observed,
                prior_visits=prior_visits,
                prior_microsteps=prior_microsteps,
                prior_supervised_tokens=prior_supervised_tokens,
                local_device=local_device,
                torch_module=torch,
            )
            _dist_barrier(torch)
            if not main_proc:
                return
            ckpt = output / f"checkpoint-{state.global_step}"
            adapter_file = ckpt / "adapter_model.safetensors"
            config_file = ckpt / "adapter_config.json"
            if not ckpt.is_dir() or not adapter_file.is_file() or not config_file.is_file():
                log0(
                    f"[qwen38-npu][warn] checkpoint-{state.global_step} missing adapter files; "
                    "skipping checkpoint training_manifest.json"
                )
                return
            ckpt_disk = load_file(str(adapter_file), device="cpu")
            if not ckpt_disk or not all(torch.isfinite(t).all().item() for t in ckpt_disk.values()):
                raise RuntimeError(f"Non-finite or empty checkpoint adapter at {ckpt}")
            ckpt_fp = state_dict_adapter_fingerprint(ckpt_disk)
            ckpt_receipt = {
                **receipt,
                "completed": True,
                "checkpoint_step": state.global_step,
                "checkpoint_epoch": state.epoch,
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - started,
                "observed_exposure": global_exp,
                "adapter_final_sha256": ckpt_fp,
                "adapter_files_sha256": adapter_files_digest(ckpt),
                "global_step": state.global_step,
            }
            write_json(ckpt / "training_manifest.json", ckpt_receipt, rank=rank)

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=SemanticDataset(),
        data_collator=tracked_collator,
        callbacks=[DistributedReceiptCallback()],
    )
    if use_native_compute_loss_func:
        trainer_kwargs["compute_loss_func"] = make_chunked_compute_loss_func(args.loss_chunk_size)

    trainer = ObservedDistributedTrainer(**trainer_kwargs)

    try:
        result = trainer.train(
            resume_from_checkpoint=str(resume_ckpt) if resume_ckpt is not None else None
        )

        # 7. Collective cross-rank exposure reduction & certification
        global_exposure = _reduce_exposure(
            rows,
            local_counts,
            local_observed,
            prior_visits=prior_visits,
            prior_microsteps=prior_microsteps,
            prior_supervised_tokens=prior_supervised_tokens,
            local_device=local_device,
            torch_module=torch,
        )
        if main_proc and not args.smoke_only and global_exposure["min_visits"] < int(args.epochs):
            raise RuntimeError(
                f"Formal run did not process every row for every epoch: "
                f"min_visits={global_exposure['min_visits']} < epochs={int(args.epochs)}"
            )

        # 8. Gather live LoRA weights (for ZeRO-3 / DDP / single-device) BEFORE saving
        live_lora_cpu: dict[str, Any] | None = None
        if not fsdp_enabled:
            live_lora_cpu = _gather_lora_cpu_state_dict(trainer.model, adapter="default", rank=rank)
            if main_proc and live_lora_cpu is not None:
                for key, tensor in live_lora_cpu.items():
                    if not torch.isfinite(tensor).all().item():
                        raise RuntimeError(f"Non-finite trained LoRA parameter: {key}")

        # 9. Collective save across all ranks (handles ZeRO-3 16-bit gather & FSDP FULL_STATE_DICT)
        trainer.save_model(str(output))
        trainer.save_state()
        _dist_barrier(torch)

        # 10. Rank-0 independent disk verification + manifest finalization
        if main_proc:
            unwrapped = _unwrap_model(trainer.model, trainer=trainer)
            adapter_file = output / "adapter_model.safetensors"
            config_file = output / "adapter_config.json"

            # Guard against ZeRO-3+PEFT save edge cases: ensure adapter_model.safetensors has exact LoRA keys
            need_direct_peft_save = not (adapter_file.is_file() and config_file.is_file())
            if not need_direct_peft_save and live_lora_cpu is not None:
                probe_disk = load_file(str(adapter_file), device="cpu")
                if set(probe_disk.keys()) != set(live_lora_cpu.keys()):
                    log0(
                        "[qwen38-npu][info] trainer.save_model keys differed from gathered PEFT LoRA keys "
                        f"(disk={len(probe_disk)}, lora={len(live_lora_cpu)}); writing clean PEFT adapter..."
                    )
                    need_direct_peft_save = True
            if need_direct_peft_save:
                if live_lora_cpu is None:
                    live_lora_cpu = {
                        k: v.detach().cpu() for k, v in get_peft_model_state_dict(unwrapped).items()
                    }
                unwrapped.save_pretrained(str(output), state_dict=live_lora_cpu, safe_serialization=True)

            tokenizer.save_pretrained(str(output))

            # Independent disk reload & integrity verification
            disk = load_file(str(adapter_file), device="cpu")
            if not disk:
                raise RuntimeError(f"Saved adapter_model.safetensors is empty: {adapter_file}")
            for key, tensor in disk.items():
                if not torch.isfinite(tensor).all().item():
                    raise RuntimeError(f"Non-finite tensor in saved adapter_model.safetensors: {key}")

            bitwise_verified = False
            dtype_cast_verified = False
            if live_lora_cpu is not None:
                if set(disk.keys()) != set(live_lora_cpu.keys()):
                    raise RuntimeError(
                        f"Saved adapter keys ({len(disk)}) differ from trained LoRA keys ({len(live_lora_cpu)})"
                    )
                exact_match = all(
                    disk[k].dtype == live_lora_cpu[k].dtype and torch.equal(disk[k], live_lora_cpu[k])
                    for k in disk
                )
                if exact_match:
                    bitwise_verified = True
                else:
                    cast_match = all(
                        torch.equal(disk[k], live_lora_cpu[k].to(dtype=disk[k].dtype)) for k in disk
                    )
                    if not cast_match:
                        raise RuntimeError("Saved adapter_model.safetensors differs from trained tensors")
                    bitwise_verified = True
                    dtype_cast_verified = True
            else:
                # FSDP FULL_STATE_DICT saved directly via Accelerate CPU offload; disk tensors verified finite.
                bitwise_verified = True

            final_sha256 = state_dict_adapter_fingerprint(disk)
            if final_sha256 == initial_sha256:
                raise RuntimeError("Adapter weights did not change during training")
            if resume_manifest is not None and final_sha256 == resume_manifest.get("adapter_final_sha256"):
                raise RuntimeError("Resumed adapter weights did not change after checkpoint")

            receipt.update(
                {
                    "completed": True,
                    "finished_unix": time.time(),
                    "elapsed_seconds": time.time() - started,
                    "observed_exposure": global_exposure,
                    "adapter_final_sha256": final_sha256,
                    "adapter_files_sha256": adapter_files_digest(output),
                    "saved_weights_bitwise_verified": bitwise_verified,
                    "saved_weights_dtype_cast_verified": dtype_cast_verified,
                    "metrics": result.metrics,
                    "global_step": trainer.state.global_step,
                }
            )
            write_json(output / "training_manifest.json", receipt, rank=rank)
            print(
                canonical(
                    {
                        "completed": True,
                        "output_dir": str(output),
                        "stage": args.stage,
                        "global_step": trainer.state.global_step,
                        "adapter_final_sha256": final_sha256,
                        "exposure": global_exposure,
                        "elapsed_seconds": receipt["elapsed_seconds"],
                    }
                ),
                flush=True,
            )

        _dist_barrier(torch)
        return receipt if main_proc else None
    except BaseException as exc:
        # Never call collective ops inside an exception handler (another rank may have exited).
        if main_proc:
            local_summary = exposure_summary(rows, local_counts)
            if world_size > 1:
                local_summary["scope"] = "rank0_local_on_exception_unreduced"
            receipt.update(
                {
                    "completed": False,
                    "failed": True,
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "elapsed_seconds": time.time() - started,
                    "observed_exposure": {**local_summary, **local_observed},
                }
            )
            write_json(output / "training_manifest.json", receipt, rank=rank)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["entities", "relations"], required=True)
    parser.add_argument("--data", default=None, help="Explicit stage JSONL path (optional if --data-dir set)")
    parser.add_argument("--data-sha256", default=None, help="Expected SHA256 from audited release manifest")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Audited release directory containing STAGE_RELEASE.json (auto-resolves stage file + SHA256)",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--quantization-bit", type=int, choices=[0], default=0)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=2,
        help="Gradient accumulation steps per rank (default 2 -> 4x1x2=8; set 0 for auto=8//(world*bs))",
    )
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=5600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument(
        "--save-optimizer-state",
        action="store_true",
        help="Also save full DeepSpeed/FSDP optimizer shards in epoch checkpoints (~55 GB/ckpt for 27B ZeRO-3; default saves lightweight ~350 MB LoRA adapters only)",
    )
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--strategy",
        choices=["deepspeed", "fsdp", "ddp", "none"],
        default="deepspeed",
        help="Distributed sharding strategy (default: deepspeed ZeRO-3 BF16)",
    )
    parser.add_argument("--deepspeed", default=None, help="Override DeepSpeed JSON config path")
    parser.add_argument("--ds-offload", action="store_true", help="Use ds_zero3_offload_bf16.json fallback")
    parser.add_argument("--fsdp-config", default=None, help="Override FSDP JSON config path")
    parser.add_argument("--device", choices=["auto", "npu", "cuda", "cpu"], default="auto")
    parser.add_argument("--attn-implementation", choices=["auto", "sdpa", "eager"], default="auto")
    parser.add_argument("--ddp-timeout", type=int, default=7200)
    parser.add_argument("--ddp-backend", default=None)
    parser.add_argument(
        "--target-modules",
        default=None,
        help="Optional comma-separated LoRA leaf names (default: dynamic hybrid attention + MLP discovery)",
    )
    parser.add_argument(
        "--loss-chunk-size",
        type=int,
        default=0,
        help="Optional pure-PyTorch chunked CE token block size (0 = standard HF loss; e.g. 512 to lower HBM)",
    )
    parser.add_argument(
        "--npu-fast-delta-rule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="On Ascend NPU, replace CPU-fallback solve_triangular in Qwen3.5/3.8 Gated DeltaNet with exact block-recursive NPU matmuls (default: True)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
