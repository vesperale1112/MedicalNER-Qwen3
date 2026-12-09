#!/usr/bin/env python3
"""Distributed Ascend NPU / CUDA BF16 LoRA trainer for Qwen4-35B-A3B (Schema 1115 two-stage).

Adapts the audited ``semantic-text-v1`` two-stage training protocol for ``Qwen/Qwen4-35B-A3B``
(``qwen4_moe`` hybrid Gated DeltaNet + Qwen Sparse Attention + 256-expert MoE + PLE +
Hyper-Connection + custom anti-injection ``Qwen4Tokenizer``) on 4x / 8x Ascend 910B (64 GB HBM):

- Pure BF16 LoRA on ``transformers>=5.26`` + ``peft>=0.22`` (no CUDA-only ``bitsandbytes``,
  ``liger-kernel``, or ``tf32=True`` on NPU; isolates per-rank Triton-Ascend / Inductor caches
  on container-local ``/tmp`` to prevent multi-rank ``.npubin`` races on shared storage).
- Supports PyTorch FSDP2 ``FULL_SHARD`` (default, auto-verified ``Qwen4MoeTextDecoderLayer``
  wrap and optional ``--fsdp-offload``) and DeepSpeed ZeRO-3 (``--strategy deepspeed``, optional
  ``--ds-offload`` / ``--ds-param-offload``).
- Default-enabled ``--ple-cpu-offload`` under FSDP (pass ``--no-ple-cpu-offload`` on 8x NPU)
  detaches the frozen 38.15 GiB Layer-2 PLE N-gram embedding table into host CPU RAM via
  ``_CpuOffloadedEmbedding`` so NPU HBM only shards the ~65.3 GiB MoE backbone.
- Defaults to ``--loss-chunk-size 512`` pure-PyTorch chunked shifted cross-entropy via native
  HF ``compute_loss_func`` to cap 248,320-vocab FP32 CE peak from ~10.6 GB down to ~0.5 GB.
- Uses ``qwen4_encoding.py`` canonical anti-injection ``apply_chat_template(..., tokenize=True,
  enable_thinking=False)`` with ``trust_remote_code=True`` and preserves ``eos_token_id=248046``
  (``<|im_end|>``) distinct from ``pad_token_id=248044`` (``<|endoftext|>``).
- Dynamically targets QSA full-attention (``q/k/v/o_proj``), Gated DeltaNet
  (``in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj``), and MoE shared expert
  (``gate/up/down_proj``) while strictly excluding ``visual.*``, ``mtp.*``,
  ``*_hyper_connection.*``, PLE/N-gram, ``mlp.experts.*``, ``mlp.gate``,
  ``mlp.shared_expert_gate``, ``self_attn.indexer.*``, ``lm_head``, and ``embed_tokens`` via
  both PEFT ``exclude_modules`` and post-wrap parameter assertion.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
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
from qwen4_encoding import (
    encode_qwen4_row,
    resolve_prompt_encoding_mode,
)
from semantic import protocol
from semantic.data import canonical, sha, validate_row
from semantic.protocol import CONTRACT

DEFAULT_BASE_MODEL = "/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen4-35B-A3B"
DEFAULT_DATA_DIR = "data/schema1115_two_stage/merged_with_gpt62_1000"
DEFAULT_QWEN4_LORA_CANDIDATES: tuple[str, ...] = (
    # QSA full-attention (10 layers)
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Gated DeltaNet linear-attention (30 layers)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    # MoE shared expert (40 layers; routed experts are 3D nn.Parameter and excluded)
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_TARGET_EFFECTIVE_BATCH = 8

FORBIDDEN_EXACT_SEGMENTS: tuple[str, ...] = (
    "visual",
    "vision_tower",
    "vision_model",
    "merger",
    "mtp",
    "ple",
    "ple_embedding",
    "ngram_embedding",
    "per_layer_token_embd",
    "engram",
    "experts",
    "gate",
    "shared_expert_gate",
    "lm_head",
    "embed_tokens",
)
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ("hyper_connection",)


# ---------------------------------------------------------------------------
# Distributed / rank / hashing utilities (pure Python; safe without torch)
# ---------------------------------------------------------------------------

def get_world_size() -> int:
    return max(1, int(os.environ.get("WORLD_SIZE", "1")))


def get_rank() -> int:
    return max(0, int(os.environ.get("RANK", "0")))


def get_local_rank() -> int:
    return max(0, int(os.environ.get("LOCAL_RANK", "0")))


def is_main_process(rank: int | None = None) -> bool:
    return (get_rank() if rank is None else rank) == 0


def configure_local_triton_cache(
    local_rank: int,
    *,
    tmp_dir: str | Path | None = None,
) -> dict[str, str]:
    """Isolate Triton-Ascend / TorchInductor caches per rank on container-local storage.

    Prevents concurrent ``torchrun`` ranks from racing on ``.npubin`` renames inside the
    default shared-filesystem ``$HOME/.triton/cache`` during ``fla`` backward compilation.
    Must be invoked BEFORE importing ``torch``, ``triton``, ``fla``, or ``transformers``.
    """
    base_tmp = Path(tmp_dir) if tmp_dir is not None else Path(os.environ.get("TMPDIR") or "/tmp")
    raw_scope = (
        os.environ.get("JobID")
        or os.environ.get("VC_JOB_ID")
        or os.environ.get("HOSTNAME")
        or f"ppid{os.getppid()}"
    )
    scope = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_scope).strip("_") or "default"
    triton_home = base_tmp / f"qwen4_triton_{scope}" / f"rank{local_rank}"
    triton_cache = triton_home / "cache"
    triton_dump = triton_home / "dump"
    triton_override = triton_home / "override"
    inductor_cache = base_tmp / f"qwen4_inductor_{scope}" / f"rank{local_rank}"
    for directory in (triton_cache, triton_dump, triton_override, inductor_cache):
        directory.mkdir(parents=True, exist_ok=True)
    env_updates = {
        "TRITON_HOME": str(triton_home),
        "TRITON_CACHE_DIR": str(triton_cache),
        "TRITON_DUMP_DIR": str(triton_dump),
        "TRITON_OVERRIDE_DIR": str(triton_override),
        "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
    }
    os.environ.update(env_updates)
    return env_updates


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


DISTRIBUTED_WRAPPER_SEGMENTS: tuple[str, ...] = (
    "_fsdp_wrapped_module.",
    "_checkpoint_wrapped_module.",
    "_orig_mod.",
)


def strip_distributed_wrapper_keys(key: str) -> str:
    """Remove DDP / FSDP / Activation-Checkpointing / torch.compile wrapper segments from a key.

    PyTorch ``apply_activation_checkpointing`` (enabled via FSDP ``activation_checkpointing: true``)
    injects ``._checkpoint_wrapped_module.`` into ``named_parameters()`` inside every decoder layer.
    Stripping those wrapper segments ensures saved PEFT ``adapter_model.safetensors`` keys and
    fingerprints remain 100% loadable by standard ``PeftModel.from_pretrained()``.
    """
    cleaned = key
    while cleaned.startswith("module."):
        cleaned = cleaned[len("module."):]
    for seg in DISTRIBUTED_WRAPPER_SEGMENTS:
        while seg in cleaned:
            cleaned = cleaned.replace(seg, "")
    return cleaned


def canonical_lora_key(key: str, adapter: str | None = None) -> str:
    """Normalize a LoRA parameter key to match ``agent/generative/train.py::adapter_fingerprint``."""
    cleaned = strip_distributed_wrapper_keys(key)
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


# ---------------------------------------------------------------------------
# Qwen4-MoE LoRA target discovery & exclusion guards
# ---------------------------------------------------------------------------

def is_forbidden_qwen4_module_path(
    full_name: str,
    *,
    include_qsa_indexer: bool = False,
) -> bool:
    """Return True if ``full_name`` belongs to a frozen/excluded Qwen4 component."""
    if not full_name:
        return True
    parts = full_name.split(".")
    forbidden_segments = set(FORBIDDEN_EXACT_SEGMENTS)
    if not include_qsa_indexer:
        forbidden_segments.add("indexer")
    for part in parts:
        if part in forbidden_segments:
            return True
        for sub in FORBIDDEN_SUBSTRINGS:
            if sub in part:
                return True
    return False


def build_peft_exclude_regex(*, include_qsa_indexer: bool = False) -> str:
    """Build a full-match PEFT ``exclude_modules`` regex for Qwen4-35B-A3B.

    Matches both ``re.fullmatch`` (used by PEFT ``LoraConfig.exclude_modules``) and ``re.search``.
    """
    segs = list(FORBIDDEN_EXACT_SEGMENTS)
    if not include_qsa_indexer:
        segs.append("indexer")
    seg_alt = "|".join(re.escape(s) for s in segs)
    sub_alt = "|".join(re.escape(s) for s in FORBIDDEN_SUBSTRINGS)
    return rf"^.*((^|\.)({seg_alt})(\.|$)|{sub_alt}).*$"


def discover_qwen4_lora_target_modules(
    model: Any,
    candidate_names: tuple[str, ...] = DEFAULT_QWEN4_LORA_CANDIDATES,
    *,
    include_qsa_indexer: bool = False,
    linear_cls: Any = None,
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Inspect a Qwen4-MoE model's ``nn.Linear`` leaf names against safe LoRA candidates.

    Strictly excludes ``visual.*``, ``mtp.*``, ``*_hyper_connection.*``, PLE/N-gram,
    ``mlp.experts.*``, ``mlp.gate``, ``mlp.shared_expert_gate``, ``lm_head``, ``embed_tokens``,
    and (by default) ``self_attn.indexer.*``.

    Returns ``(matched_names, counts_by_name, excluded_linear_summary)``.
    """
    if linear_cls is None:
        import torch.nn as nn

        linear_cls = nn.Linear

    candidates = list(candidate_names)
    if include_qsa_indexer and "index_qk_proj" not in candidates:
        candidates.append("index_qk_proj")
    candidate_set = set(candidates)

    counts: Counter[str] = Counter()
    excluded_counts: Counter[str] = Counter()

    for full_name, module in model.named_modules():
        if not full_name:
            continue
        is_linear = (
            isinstance(module, linear_cls)
            if isinstance(linear_cls, (type, tuple))
            else type(module).__name__ in ("Linear", "Linear4bit", "Linear8bitLt")
        )
        if not is_linear:
            continue

        leaf = full_name.rsplit(".", 1)[-1]
        if is_forbidden_qwen4_module_path(full_name, include_qsa_indexer=include_qsa_indexer):
            excluded_counts[leaf] += 1
            continue
        if leaf in candidate_set:
            counts[leaf] += 1

    matched = [name for name in candidates if counts[name] > 0]
    if not matched:
        raise RuntimeError(
            "Dynamic Qwen4 LoRA target discovery found zero matching nn.Linear projections "
            f"from candidates={candidates}"
        )
    return (
        matched,
        {name: int(counts[name]) for name in matched},
        {name: int(excluded_counts[name]) for name in sorted(excluded_counts)},
    )


def assert_lora_params_clean(
    model: Any,
    *,
    include_qsa_indexer: bool = False,
) -> int:
    """Verify NO ``lora_*`` parameter was attached to any excluded Qwen4 component."""
    violations: list[str] = []
    lora_param_count = 0
    for name, _ in model.named_parameters():
        if "lora_" not in name:
            continue
        lora_param_count += 1
        # Strip PEFT wrapper prefixes and trailing .lora_A/B... to inspect base module path
        mod_path = re.sub(r"\.lora_[A-Za-z0-9_]+\..*$", "", name)
        if is_forbidden_qwen4_module_path(mod_path, include_qsa_indexer=include_qsa_indexer):
            violations.append(name)
    if lora_param_count == 0:
        raise RuntimeError("No LoRA parameters found on model after get_peft_model()")
    if violations:
        raise RuntimeError(
            f"Forbidden Qwen4 modules received LoRA adapters ({len(violations)} params), "
            f"examples={violations[:10]}"
        )
    return lora_param_count


def count_model_parameters(model: Any) -> tuple[int, int]:
    """Return ``(trainable_params, total_params)`` accurately even under ZeRO-3 / FSDP."""
    trainable = 0
    total = 0
    for param in model.parameters():
        numel = int(getattr(param, "ds_numel", param.numel()))
        total += numel
        if param.requires_grad:
            trainable += numel
    return trainable, total


def resolve_fsdp_transformer_layer_classes(
    model: Any,
    configured_classes: list[str] | str | None = None,
) -> list[str]:
    """Verify or auto-discover valid FSDP ``transformer_layer_cls_to_wrap`` names from ``model``.

    Prevents runtime crashes like ``Could not find the transformer layer class Qwen4MoeDecoderLayer``
    when upstream ``transformers`` names the layer ``Qwen4MoeTextDecoderLayer``.
    """
    present_classes: set[str] = set()
    ordered_decoder_layers: list[str] = []
    for _, module in model.named_modules():
        cls_name = type(module).__name__
        present_classes.add(cls_name)
        if cls_name.endswith("DecoderLayer") and cls_name not in ordered_decoder_layers:
            ordered_decoder_layers.append(cls_name)

    if isinstance(configured_classes, str):
        requested = [c.strip() for c in configured_classes.split(",") if c.strip()]
    elif isinstance(configured_classes, (list, tuple)):
        requested = [str(c).strip() for c in configured_classes if str(c).strip()]
    else:
        requested = []

    if requested and all(cls_name in present_classes for cls_name in requested):
        return requested

    # Inspect HuggingFace _no_split_modules on model and unwrapped inner base model
    candidates_from_model: list[str] = []
    seen_obj_ids: set[int] = set()
    cur: Any = model
    while cur is not None and id(cur) not in seen_obj_ids:
        seen_obj_ids.add(id(cur))
        no_split = getattr(cur, "_no_split_modules", None)
        if isinstance(no_split, (list, tuple, set)):
            for cls_name in no_split:
                if cls_name in present_classes and cls_name not in candidates_from_model:
                    candidates_from_model.append(str(cls_name))
        next_cur = getattr(cur, "base_model", None)
        if next_cur is None or id(next_cur) in seen_obj_ids:
            next_cur = getattr(cur, "model", None)
        cur = next_cur

    if candidates_from_model:
        return candidates_from_model
    if ordered_decoder_layers:
        return ordered_decoder_layers

    raise RuntimeError(
        f"Could not find any FSDP transformer decoder layer class in model "
        f"(configured={requested!r}, sample_present={sorted(present_classes)[:20]})"
    )


# ---------------------------------------------------------------------------
# Layer-2 PLE / N-gram embedding CPU offload (default for FSDP on 4x 64GB NPU)
# ---------------------------------------------------------------------------

PLE_HUGE_PARAM_THRESHOLD = 1_000_000_000  # 1B elements (Layer-2 PLE is ~20.48B / 38.15 GiB; embed_tokens is 0.51B)


def _find_huge_parameters(
    model: Any,
    *,
    threshold: int = PLE_HUGE_PARAM_THRESHOLD,
) -> list[dict[str, Any]]:
    """Return metadata for any ``nn.Parameter`` with ``>= threshold`` elements."""
    huge: list[dict[str, Any]] = []
    for pname, param in model.named_parameters():
        try:
            n_el = int(getattr(param, "ds_numel", param.numel()))
        except Exception:
            continue
        if n_el >= threshold:
            elem_size = param.element_size() if hasattr(param, "element_size") else 2
            huge.append(
                {
                    "name": pname,
                    "shape": list(param.shape),
                    "dtype": str(getattr(param, "dtype", "unknown")),
                    "gb": round(n_el * elem_size / (1024**3), 2),
                }
            )
    return huge


def is_ple_embedding_module(full_name: str, module: Any) -> bool:
    """Identify large frozen Layer-2 PLE / N-gram embedding lookup table modules.

    Matches any ``nn.Embedding`` (or embedding-like module with ``weight``, ``num_embeddings``,
    ``embedding_dim``) excluding ``embed_tokens`` / ``lm_head`` if EITHER:
      1. Its path indicates PLE/N-gram (``ngram``, ``engram``, ``ple_embedding``,
         ``per_layer_token_embd``, ``.ple.``, or trailing ``.ple``), OR
      2. Its weight has ``>= 1B`` parameters (guaranteed to catch the 20.48B / 38.15 GiB
         PLE table even if upstream renames the submodule).
    """
    if not full_name:
        return False
    leaf = full_name.rsplit(".", 1)[-1]
    if leaf in ("embed_tokens", "lm_head"):
        return False
    cls_name = type(module).__name__
    is_emb_like = cls_name == "Embedding" or (
        hasattr(module, "weight")
        and hasattr(module, "num_embeddings")
        and hasattr(module, "embedding_dim")
    )
    if not is_emb_like:
        return False

    lower = full_name.lower()
    if (
        any(tok in lower for tok in ("ngram_embedding", "ple_embedding", "per_layer_token_embd", "ngram", "engram", ".ple."))
        or lower.endswith(".ple")
    ):
        return True

    weight = getattr(module, "weight", None)
    if weight is not None and hasattr(weight, "numel"):
        try:
            if int(weight.numel()) >= PLE_HUGE_PARAM_THRESHOLD:
                return True
        except Exception:
            pass
    return False


def _load_safetensors_weight_to_cpu(
    base_model_dir: Path,
    candidate_keys: list[str],
    expected_shape: tuple[int, ...],
) -> Any | None:
    """Load a specific PLE weight tensor (or concat split shards) directly to CPU via mmap."""
    from safetensors import safe_open
    import torch

    index_path = base_model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})

    # 1. Direct single-key match
    for key in candidate_keys:
        shard_file = weight_map.get(key)
        if shard_file:
            with safe_open(str(base_model_dir / shard_file), framework="pt", device="cpu") as f:
                tensor = f.get_tensor(key)
                if tuple(tensor.shape) == expected_shape:
                    return tensor

    # 2. Concatenated split_ngram_parts shards (e.g. *.ngram_embedding.shard_0.weight .. shard_127.weight)
    for key in candidate_keys:
        if not key.endswith(".weight"):
            continue
        prefix = key[: -len(".weight")] + ".shard_"
        shard_entries: list[tuple[int, str, str]] = []
        for wkey, sfile in weight_map.items():
            if wkey.startswith(prefix) and wkey.endswith(".weight"):
                idx_str = wkey[len(prefix) : -len(".weight")]
                if idx_str.isdigit():
                    shard_entries.append((int(idx_str), wkey, sfile))
        if shard_entries:
            shard_entries.sort(key=lambda item: item[0])
            parts = []
            for _, wkey, sfile in shard_entries:
                with safe_open(str(base_model_dir / sfile), framework="pt", device="cpu") as f:
                    parts.append(f.get_tensor(wkey))
            merged = torch.cat(parts, dim=0)
            if tuple(merged.shape) == expected_shape:
                return merged

    return None


def _make_cpu_offloaded_embedding_module(cpu_weight: Any, orig_embedding: Any) -> Any:
    """Create a lightweight ``nn.Module`` wrapping a frozen CPU PLE weight outside ``_parameters``.

    Why a thin subclass with ``@property def weight``:
      - ``modeling_qwen4_moe.py`` checks ``self.ngram_embedding.weight.device`` during forward
        to dispatch n-gram index lookups to the embedding's device (CPU).
      - Storing the plain ``torch.Tensor`` (not ``nn.Parameter``, not buffer) on
        ``self._ple_cpu_weight`` keeps it 100% invisible to FSDP2 ``fully_shard`` and
        ``.to(device)`` so the 38.15 GiB table stays pinned in host CPU RAM, while
        ``self.weight`` still returns the real CPU tensor (``.device == cpu``, ``.dtype == bf16``).
    """
    import torch.nn as nn
    import torch.nn.functional as F

    plain_weight = cpu_weight.data if isinstance(cpu_weight, nn.Parameter) else cpu_weight

    class _CpuOffloadedEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._ple_cpu_weight = plain_weight
            self.num_embeddings = int(getattr(orig_embedding, "num_embeddings", plain_weight.shape[0]))
            self.embedding_dim = int(getattr(orig_embedding, "embedding_dim", plain_weight.shape[1]))
            self.padding_idx = getattr(orig_embedding, "padding_idx", None)
            self.max_norm = getattr(orig_embedding, "max_norm", None)
            self.norm_type = float(getattr(orig_embedding, "norm_type", 2.0))
            self.scale_grad_by_freq = bool(getattr(orig_embedding, "scale_grad_by_freq", False))
            self.sparse = bool(getattr(orig_embedding, "sparse", False))

        @property
        def weight(self) -> Any:
            return self._ple_cpu_weight

        def forward(self, input_ids: Any) -> Any:
            orig_device = input_ids.device
            cpu_ids = input_ids if orig_device.type == "cpu" else input_ids.to("cpu", non_blocking=False)
            out = F.embedding(
                cpu_ids,
                self._ple_cpu_weight,
                padding_idx=self.padding_idx,
                max_norm=self.max_norm,
                norm_type=self.norm_type,
                scale_grad_by_freq=self.scale_grad_by_freq,
                sparse=self.sparse,
            )
            return out if orig_device.type == "cpu" else out.to(device=orig_device, non_blocking=False)

        def extra_repr(self) -> str:
            return (
                f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
                f"offloaded_device={self._ple_cpu_weight.device}, dtype={self._ple_cpu_weight.dtype}"
            )

    return _CpuOffloadedEmbedding()


def offload_ple_embedding_to_cpu(
    model: Any,
    *,
    base_model_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Detach frozen PLE N-gram embedding table(s) to CPU RAM outside nn.Parameter.

    Replaces each matched ``nn.Embedding`` on its parent module with a thin
    ``_CpuOffloadedEmbedding`` wrapper whose ``@property weight`` returns the CPU tensor
    (satisfying ``modeling_qwen4_moe.py``'s ``self.ngram_embedding.weight.device`` check)
    while remaining completely invisible to FSDP2 ``fully_shard`` and ``.to(device)``.
    """
    matched_modules: list[tuple[str, Any]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if is_ple_embedding_module(name, mod)
    ]
    if not matched_modules:
        ple_candidates = [
            f"{name} ({type(mod).__name__})"
            for name, mod in model.named_modules()
            if name and any(k in name.lower() for k in ("ple", "ngram", "engram"))
        ]
        remaining_huge = _find_huge_parameters(model)
        if remaining_huge:
            raise RuntimeError(
                "PLE CPU offload matched 0 nn.Embedding modules, but found >=1B-parameter "
                f"nn.Parameter tensor(s) still on model: {remaining_huge}; "
                f"observed ple/ngram submodules={ple_candidates[:12]}"
            )
        if verbose:
            print(
                "[qwen4-npu][ple-offload] no PLE/N-gram nn.Embedding modules matched; "
                f"observed ple/ngram submodules={ple_candidates[:12]}",
                flush=True,
            )
        return {
            "offloaded": False,
            "module_count": 0,
            "offloaded_params": 0,
            "modules": [],
            "observed_ple_submodules": ple_candidates[:20],
        }

    base_dir = Path(base_model_dir) if base_model_dir else None
    offloaded_names: list[str] = []
    total_offloaded_params = 0
    total_offloaded_bytes = 0

    for full_name, mod in matched_modules:
        weight = getattr(mod, "weight", None)
        if weight is None:
            continue
        expected_shape = tuple(weight.shape)
        if getattr(weight, "device", None) is not None and weight.device.type == "meta":
            if base_dir is None:
                raise RuntimeError(
                    f"PLE module {full_name!r} is on meta device and base_model_dir was not provided"
                )
            bare = full_name
            for pfx in ("base_model.model.", "model.language_model.", "model."):
                if bare.startswith(pfx):
                    bare = bare[len(pfx):]
            candidates = [
                f"{full_name}.weight",
                f"model.language_model.{bare}.weight",
                f"model.{bare}.weight",
                f"{bare}.weight",
            ]
            cpu_weight = _load_safetensors_weight_to_cpu(base_dir, candidates, expected_shape)
            if cpu_weight is None:
                raise RuntimeError(
                    f"Failed to reload meta PLE weight for {full_name!r} (shape={expected_shape}) "
                    f"from {base_dir}; tried keys={candidates}"
                )
            cpu_weight = cpu_weight.detach().to("cpu").contiguous()
        else:
            cpu_weight = weight.detach().to("cpu").contiguous()

        cpu_weight.requires_grad_(False)
        wrapper = _make_cpu_offloaded_embedding_module(cpu_weight, mod)

        if "." in full_name:
            parent_path, child_name = full_name.rsplit(".", 1)
            parent = model.get_submodule(parent_path)
        else:
            parent, child_name = model, full_name
        setattr(parent, child_name, wrapper)

        offloaded_names.append(full_name)
        total_offloaded_params += int(cpu_weight.numel())
        total_offloaded_bytes += int(cpu_weight.numel() * cpu_weight.element_size())

    import gc

    gc.collect()
    remaining_huge = _find_huge_parameters(model)
    if remaining_huge:
        raise RuntimeError(
            "PLE CPU offload left >=1B-parameter tensor(s) still registered as nn.Parameter "
            "(which will OOM 64 GB Ascend 910B during FSDP2 gather/shard): "
            f"{remaining_huge}. Offloaded so far: {offloaded_names}"
        )

    report = {
        "offloaded": bool(offloaded_names),
        "module_count": len(offloaded_names),
        "offloaded_params": total_offloaded_params,
        "offloaded_gb": round(total_offloaded_bytes / (1024**3), 2),
        "sample_modules": offloaded_names[:8],
    }
    if verbose:
        print(
            f"[qwen4-npu][ple-offload] offloaded {report['module_count']} PLE embedding module(s) "
            f"to CPU RAM ({report['offloaded_params']:,} params, {report['offloaded_gb']} GiB, "
            f"modules={report['sample_modules']})",
            flush=True,
        )
    return report


# ---------------------------------------------------------------------------
# Data & argument validation
# ---------------------------------------------------------------------------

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


def resolve_ple_cpu_offload_flag(args: argparse.Namespace) -> bool:
    """Resolve ``--ple-cpu-offload`` default: enabled for FSDP (required on 4x 64GB 910B), off for ZeRO-3."""
    if getattr(args, "ple_cpu_offload", None) is None:
        return args.strategy == "fsdp"
    return bool(args.ple_cpu_offload)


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
    if args.strategy not in ("fsdp", "deepspeed", "ddp", "none"):
        raise ValueError(f"Unsupported distributed strategy: {args.strategy!r}")
    if args.strategy == "deepspeed" and args.fsdp_config:
        raise ValueError("Cannot pass --fsdp-config when --strategy deepspeed")
    if args.strategy == "deepspeed" and args.fsdp_offload:
        raise ValueError("Cannot pass --fsdp-offload when --strategy deepspeed")
    if args.strategy == "fsdp" and args.deepspeed:
        raise ValueError("Cannot pass --deepspeed when --strategy fsdp")
    if args.strategy == "fsdp" and (args.ds_offload or args.ds_param_offload):
        raise ValueError("Cannot pass --ds-offload / --ds-param-offload when --strategy fsdp")
    if args.ple_cpu_offload is True and args.strategy == "deepspeed":
        raise ValueError(
            "--ple-cpu-offload cannot be combined with DeepSpeed ZeRO-3 (deepspeed.zero.Init "
            "partitions all parameters during from_pretrained). Use --strategy fsdp --ple-cpu-offload "
            "or --strategy deepspeed --ds-param-offload instead."
        )
    if args.experts_implementation not in ("auto", "eager", "grouped_mm"):
        raise ValueError(f"Unsupported --experts-implementation: {args.experts_implementation!r}")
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
    cross-entropy in slices of ``chunk_size`` tokens. When gradients are enabled, each chunk
    is wrapped in non-reentrant activation checkpointing so autograd does not retain FP32
    log-softmax buffers for all target chunks simultaneously (~0.5 GB peak even for 3,870-token
    relation completions on 248,320 vocab).
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    if chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    total_tokens = shift_labels.numel()
    valid_mask = shift_labels.ne(-100)
    local_valid = valid_mask.sum()

    def _chunk_ce(chunk_logits_slice: Any, chunk_labels_slice: Any) -> Any:
        return F.cross_entropy(
            chunk_logits_slice.float(),
            chunk_labels_slice,
            ignore_index=-100,
            reduction="sum",
        )

    use_ckpt = bool(torch.is_grad_enabled() and getattr(logits, "requires_grad", False))
    loss_sum = torch.zeros((), dtype=torch.float32, device=logits.device)
    any_valid_chunk = False
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        chunk_labels = shift_labels[start:end]
        if not bool(valid_mask[start:end].any().item()):
            continue
        any_valid_chunk = True
        chunk_logits_slice = shift_logits[start:end]
        if use_ckpt:
            chunk_loss = torch_checkpoint(
                _chunk_ce,
                chunk_logits_slice,
                chunk_labels,
                use_reentrant=False,
            )
        else:
            chunk_loss = _chunk_ce(chunk_logits_slice, chunk_labels)
        loss_sum = loss_sum + chunk_loss

    if not any_valid_chunk and use_ckpt and total_tokens > 0:
        loss_sum = loss_sum + shift_logits[:1, :1].float().sum() * 0.0

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32)
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), dtype=torch.float32, device=loss_sum.device)
        )
        return loss_sum / denom.clamp_min(1.0)
    return loss_sum / local_valid.to(dtype=torch.float32).clamp_min(1.0)


def make_chunked_compute_loss_func(chunk_size: int):
    """Build a HuggingFace Trainer ``compute_loss_func`` using ``chunked_causal_lm_loss``."""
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
            "tiktoken.model",
            "tokenization_qwen4.py",
            "encoding_qwen4.py",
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


def _has_fsdp2_dtensor_lora(model: Any, *, adapter: str = "default") -> bool:
    unwrapped = _unwrap_model(model)
    for name, param in unwrapped.named_parameters():
        if "lora_" in name and f".{adapter}." in name:
            return hasattr(param, "full_tensor")
    return False


def _broadcast_lora_weights_from_rank0(
    model: Any,
    *,
    adapter: str = "default",
    local_device: str,
    torch_module: Any,
) -> int:
    """Broadcast lightweight LoRA weights (~42 MB) from rank 0 so all FSDP ranks start bit-identical."""
    dist = getattr(torch_module, "distributed", None)
    if dist is None or not dist.is_available() or not dist.is_initialized():
        return 0
    count = 0
    with torch_module.no_grad():
        for name, param in model.named_parameters():
            if "lora_" not in name or f".{adapter}." not in name:
                continue
            buf = param.data.to(device=local_device)
            dist.broadcast(buf, src=0)
            param.data.copy_(buf.to(device=param.device))
            del buf
            count += 1
    return count


def _device_memory_stats_gb(torch_module: Any, device_type: str) -> dict[str, float]:
    stats: dict[str, float] = {}
    if device_type == "npu" and hasattr(torch_module, "npu"):
        try:
            stats["allocated_gb"] = round(torch_module.npu.memory_allocated() / (1024**3), 2)
            stats["reserved_gb"] = round(torch_module.npu.memory_reserved() / (1024**3), 2)
            stats["max_allocated_gb"] = round(torch_module.npu.max_memory_allocated() / (1024**3), 2)
        except Exception:
            pass
    elif device_type == "cuda" and hasattr(torch_module, "cuda"):
        try:
            stats["allocated_gb"] = round(torch_module.cuda.memory_allocated() / (1024**3), 2)
            stats["reserved_gb"] = round(torch_module.cuda.memory_reserved() / (1024**3), 2)
            stats["max_allocated_gb"] = round(torch_module.cuda.max_memory_allocated() / (1024**3), 2)
        except Exception:
            pass
    return stats


def _host_memory_gb() -> dict[str, float]:
    """Read current process RSS and peak HWM in GiB from ``/proc/self/status`` (Linux)."""
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return {}
    stats: dict[str, float] = {}
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                stats["rss_gb"] = round(kb / (1024**2), 2)
            elif line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                stats["hwm_gb"] = round(kb / (1024**2), 2)
    except Exception:
        return {}
    return stats


def _checkpoint_has_trainer_state(ckpt_dir: Path) -> bool:
    """Return True if ``ckpt_dir`` contains full Trainer optimizer/scheduler state for exact resume."""
    if not (ckpt_dir / "trainer_state.json").is_file():
        return False
    optimizer_markers = (
        ckpt_dir / "optimizer.pt",
        ckpt_dir / "optimizer.bin",
        ckpt_dir / "pytorch_model_fsdp_0",
        ckpt_dir / "optimizer_0",
        ckpt_dir / ".metadata",
    )
    if any(p.exists() for p in optimizer_markers):
        return True
    return any(ckpt_dir.glob("global_step*"))


def build_training_arguments_kwargs(
    args: argparse.Namespace,
    *,
    output_dir: str | Path,
    device_type: str,
    world_size: int,
    ds_config_path: Path | None,
    fsdp_config_dict: dict[str, Any] | None,
    ta_params: set[str] | None = None,
    num_train_epochs_override: float | None = None,
    data_seed_override: int | None = None,
) -> dict[str, Any]:
    """Build version-safe ``TrainingArguments`` kwargs for ``transformers >= 5.26`` (and NPU).

    Notably omits removed v5 arguments such as ``save_safetensors``, adapts ``warmup_ratio`` vs
    ``warmup_steps``, ``activation_checkpointing`` vs ``gradient_checkpointing``, and
    ``train_sampling_strategy`` vs ``group_by_length``, and avoids passing CUDA-only ``tf32``
    on Ascend NPU.
    """
    use_bf16 = device_type in ("npu", "cuda")
    fsdp_handles_ckpt = bool(fsdp_config_dict and fsdp_config_dict.get("activation_checkpointing"))
    epochs_val = args.epochs if num_train_epochs_override is None else num_train_epochs_override
    data_seed_val = args.seed if data_seed_override is None else data_seed_override

    ta_kwargs: dict[str, Any] = dict(
        output_dir=str(output_dir),
        num_train_epochs=epochs_val,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        bf16=use_bf16,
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
        data_seed=data_seed_val,
        disable_tqdm=True,
        ddp_timeout=args.ddp_timeout,
    )
    if device_type == "cuda" and (ta_params is None or "tf32" in ta_params):
        ta_kwargs["tf32"] = True

    if ta_params is None:
        ta_kwargs["warmup_steps"] = args.warmup_ratio
    elif "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = args.warmup_ratio
    elif "warmup_steps" in ta_params:
        ta_kwargs["warmup_steps"] = args.warmup_ratio

    if not fsdp_handles_ckpt:
        if ta_params is None or "activation_checkpointing" in ta_params:
            ta_kwargs["activation_checkpointing"] = True
        elif "gradient_checkpointing" in ta_params:
            ta_kwargs["gradient_checkpointing"] = True
        if ta_params is None or "activation_checkpointing_kwargs" in ta_params:
            ta_kwargs["activation_checkpointing_kwargs"] = {"use_reentrant": False}
        elif "gradient_checkpointing_kwargs" in ta_params:
            ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    if args.group_by_length:
        if ta_params is None or "train_sampling_strategy" in ta_params:
            ta_kwargs["train_sampling_strategy"] = "group_by_length"
        elif "group_by_length" in ta_params:
            ta_kwargs["group_by_length"] = True
        else:
            raise ValueError("group_by_length / train_sampling_strategy is unsupported in this transformers version")

    if ds_config_path is not None:
        ta_kwargs["deepspeed"] = str(ds_config_path)
    elif fsdp_config_dict is not None:
        ta_kwargs["fsdp"] = "full_shard auto_wrap offload" if args.fsdp_offload else "full_shard auto_wrap"
        ta_kwargs["fsdp_config"] = fsdp_config_dict
    elif world_size > 1 and (ta_params is None or "ddp_find_unused_parameters" in ta_params):
        ta_kwargs["ddp_find_unused_parameters"] = False

    if args.ddp_backend and (ta_params is None or "ddp_backend" in ta_params):
        ta_kwargs["ddp_backend"] = args.ddp_backend

    if ta_params is not None:
        ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}
    return ta_kwargs


def _gather_lora_cpu_state_dict(
    model: Any,
    *,
    adapter: str = "default",
    rank: int = 0,
) -> dict[str, Any] | None:
    """Collect LoRA weights on rank 0 CPU, safely gathering ZeRO-3 or FSDP2 DTensor shards.

    Under PyTorch FSDP2, each LoRA parameter is a ``DTensor`` (~42 MB total for Qwen4-35B r=16);
    calling ``param.detach().full_tensor()`` collectively gathers ONLY the tiny LoRA tensors
    without touching the 55.5B frozen base weights. Wrapper path segments such as
    ``_checkpoint_wrapped_module.`` and ``_fsdp_wrapped_module.`` are stripped so the returned
    keys match standard PEFT ``adapter_model.safetensors`` format.
    """
    unwrapped = _unwrap_model(model)
    lora_items: list[tuple[str, Any]] = [
        (name, param)
        for name, param in unwrapped.named_parameters()
        if "lora_" in name and f".{adapter}." in name
    ]
    if not lora_items:
        raise RuntimeError(f"No LoRA parameters found on model for adapter={adapter!r}")

    def _clean_peft_key(raw_name: str) -> str:
        return strip_distributed_wrapper_keys(raw_name).replace(f".{adapter}.", ".")

    def _to_cpu_contiguous(tensor: Any) -> Any:
        out_t = tensor.cpu().clone()
        return out_t.contiguous() if hasattr(out_t, "contiguous") else out_t

    zero3_params = [param for _, param in lora_items if hasattr(param, "ds_id")]
    if zero3_params:
        import deepspeed

        with deepspeed.zero.GatheredParameters(zero3_params, modifier_rank=0):
            if rank != 0:
                return None
            out: dict[str, Any] = {}
            for name, param in lora_items:
                out[_clean_peft_key(name)] = _to_cpu_contiguous(param.detach())
            return out

    has_dtensor = any(hasattr(param, "full_tensor") for _, param in lora_items)
    if has_dtensor:
        out_dt: dict[str, Any] = {}
        for name, param in lora_items:
            tensor = param.detach()
            if hasattr(tensor, "full_tensor"):
                tensor = tensor.full_tensor()
            if rank == 0:
                out_dt[_clean_peft_key(name)] = _to_cpu_contiguous(tensor)
        return out_dt if rank == 0 else None

    if rank != 0:
        return None
    return {
        _clean_peft_key(name): _to_cpu_contiguous(param.detach())
        for name, param in lora_items
    }


def _save_clean_peft_adapter_dir(
    unwrapped_peft_model: Any,
    output_dir: Path,
    lora_cpu_state_dict: dict[str, Any],
    *,
    adapter: str = "default",
) -> None:
    """Write ``adapter_model.safetensors`` and ``adapter_config.json`` directly from CPU LoRA tensors."""
    from safetensors.torch import save_file

    bad_keys = [
        k for k in lora_cpu_state_dict if any(seg in k for seg in DISTRIBUTED_WRAPPER_SEGMENTS)
    ]
    if bad_keys:
        raise RuntimeError(
            f"Refusing to write corrupted PEFT adapter containing distributed/checkpoint wrapper keys: "
            f"{bad_keys[:5]}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(lora_cpu_state_dict, str(output_dir / "adapter_model.safetensors"))
    peft_configs = getattr(unwrapped_peft_model, "peft_config", None) or {}
    if adapter in peft_configs:
        peft_configs[adapter].save_pretrained(str(output_dir))
    else:
        unwrapped_peft_model.save_pretrained(str(output_dir), state_dict={}, safe_serialization=True)


def _save_tokenizer_with_remote_code(
    tokenizer: Any,
    base_model_dir: str | Path,
    output_dir: Path,
) -> None:
    """Save ``Qwen4Tokenizer`` and copy custom remote-code tokenizer files if not emitted automatically."""
    tokenizer.save_pretrained(str(output_dir))
    src_root = Path(base_model_dir)
    for fname in ("tokenization_qwen4.py", "encoding_qwen4.py", "tiktoken.model"):
        src = src_root / fname
        dst = output_dir / fname
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)


def _package_versions() -> dict[str, str]:
    pkgs = (
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "deepspeed",
        "safetensors",
        "tokenizers",
        "tiktoken",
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
        if args.deepspeed:
            ds_config_path = Path(args.deepspeed)
        elif args.ds_param_offload:
            ds_config_path = CONFIGS_DIR / "ds_zero3_param_offload_bf16.json"
        elif args.ds_offload:
            ds_config_path = CONFIGS_DIR / "ds_zero3_offload_bf16.json"
        else:
            ds_config_path = CONFIGS_DIR / "ds_zero3_bf16.json"
        if not ds_config_path.is_file():
            raise FileNotFoundError(f"DeepSpeed config not found: {ds_config_path}")
    elif args.strategy == "fsdp":
        fsdp_config_path = Path(
            args.fsdp_config if args.fsdp_config else (CONFIGS_DIR / "fsdp_full_shard_bf16.json")
        )
        if not fsdp_config_path.is_file():
            raise FileNotFoundError(f"FSDP config not found: {fsdp_config_path}")
        fsdp_config_dict = json.loads(fsdp_config_path.read_text(encoding="utf-8"))

    # Output directory & resume checkpoint checks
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

    ple_cpu_offload_enabled = resolve_ple_cpu_offload_flag(args)
    log0(
        f"[qwen4-npu] stage={args.stage} smoke={args.smoke_only} world_size={world_size} "
        f"strategy={args.strategy} fsdp_offload={args.fsdp_offload} ple_cpu_offload={ple_cpu_offload_enabled} "
        f"lr={args.learning_rate} epochs={args.epochs} r={args.lora_rank} alpha={args.lora_alpha} "
        f"bs={args.batch_size} ga={args.gradient_accumulation} eff_batch={effective_global_batch} "
        f"max_length={args.max_length} loss_chunk_size={args.loss_chunk_size}"
    )
    log0(f"[qwen4-npu] validating training rows from {data_path} (sha256={data_digest[:12]}...)")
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
    prior_step = 0
    adapter_only_resume = False
    remaining_epochs: float | None = None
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
        prior_step = int(resume_manifest.get("global_step", 0))
        adapter_only_resume = not _checkpoint_has_trainer_state(resume_ckpt)
        if adapter_only_resume:
            remaining_epochs = float(args.epochs) - float(prior_visits)
            if remaining_epochs <= 0:
                raise ValueError(
                    f"Resume checkpoint {resume_ckpt} already completed {prior_visits} epoch(s) "
                    f"(requested --epochs {args.epochs})"
                )
            log0(
                f"[qwen4-npu][resume] {resume_ckpt} is a verified adapter-only checkpoint "
                f"(save_only_model=True; prior_epochs={prior_visits}, prior_step={prior_step}); "
                f"will load LoRA weights before FSDP wrap and continue for {remaining_epochs:g} remaining epoch(s)."
            )

    # 2. Isolate per-rank Triton-Ascend / Inductor caches on local /tmp BEFORE importing torch/triton/fla
    triton_cache_dirs = configure_local_triton_cache(local_rank)
    log0(f"[qwen4-npu] per-rank local Triton cache: {triton_cache_dirs['TRITON_CACHE_DIR']}")

    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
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
    set_seed(args.seed)

    # 3. Inspect base config & load custom Qwen4Tokenizer (trust_remote_code=True) BEFORE loading 106 GB weights
    base_cfg = AutoConfig.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=True,
    )
    text_cfg = getattr(base_cfg, "text_config", base_cfg)
    model_type = getattr(base_cfg, "model_type", "")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    prompt_encoding_mode, template_probe = resolve_prompt_encoding_mode(
        tokenizer, requested_mode="direct_chat_template"
    )
    log0(
        f"[qwen4-npu] tokenizer={type(tokenizer).__name__} eos={tokenizer.eos_token!r}({tokenizer.eos_token_id}) "
        f"pad={tokenizer.pad_token!r}({tokenizer.pad_token_id}) "
        f"text_cfg_eos={getattr(text_cfg, 'eos_token_id', None)} "
        f"prompt_encoding_mode={prompt_encoding_mode} "
        f"anti_injection_probe_mismatches={template_probe['mismatch_count']}"
    )

    log0(
        f"[qwen4-npu] encoding {len(rows)} rows with {args.base_model} tokenizer "
        f"(mode={prompt_encoding_mode}, max_length={args.max_length})..."
    )
    t_enc = time.time()
    encoded: list[dict[str, Any]] = []
    lengths: list[int] = []
    target_counts: list[int] = []
    for index, row in enumerate(rows):
        item = encode_qwen4_row(
            row,
            tokenizer,
            args.max_length,
            prompt_encoding_mode=prompt_encoding_mode,
            skip_validate=True,
        )
        lengths.append(len(item["input_ids"]))
        target_counts.append(int(item["_choice_counts"]["completion_tokens"]))
        # Store compact int32 arrays (saves ~11 GiB host RAM across 4 ranks vs Python int lists);
        # drop unused attention_mask (reconstructed on the fly by CausalCollator).
        encoded.append(
            {
                "input_ids": array("i", item["input_ids"]),
                "labels": array("i", item["labels"]),
                "_row_index": index,
            }
        )
        row.pop("prompt", None)
        row.pop("completion", None)
    gc.collect()
    log0(
        f"[qwen4-npu] encoded {len(encoded)} rows in {time.time() - t_enc:.1f}s "
        f"(max_tokens={max(lengths)}, max_target={max(target_counts)}, total={sum(lengths):,})"
    )

    class SemanticDataset:
        def __len__(self) -> int:
            return len(encoded)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row_enc = encoded[index]
            return {
                "input_ids": row_enc["input_ids"].tolist(),
                "labels": row_enc["labels"].tolist(),
                "_row_index": row_enc["_row_index"],
            }

    collator = CausalCollator(tokenizer)

    def tracked_collator(items: list[dict[str, Any]]) -> dict[str, Any]:
        batch = collator(items)
        batch["_row_indices"] = [item["_row_index"] for item in items]
        return batch

    # 4. Instantiate TrainingArguments BEFORE from_pretrained() (required for ZeRO-3 & FSDP; transformers >= 5.26)
    use_bf16 = device_type in ("npu", "cuda")
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    ta_kwargs = build_training_arguments_kwargs(
        args,
        output_dir=output,
        device_type=device_type,
        world_size=world_size,
        ds_config_path=ds_config_path,
        fsdp_config_dict=fsdp_config_dict,
        ta_params=ta_params,
        num_train_epochs_override=(remaining_epochs if adapter_only_resume else None),
        data_seed_override=((args.seed + prior_visits) if adapter_only_resume else None),
    )
    training_args = TrainingArguments(**ta_kwargs)

    _dist_barrier(torch)
    if main_proc:
        output.mkdir(parents=True, exist_ok=True)
    _dist_barrier(torch)

    zero3_enabled = False
    try:
        from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

        zero3_enabled = bool(is_deepspeed_zero3_enabled())
    except Exception:
        zero3_enabled = bool(args.strategy == "deepspeed")
    fsdp_enabled = bool(args.strategy == "fsdp")

    # 5. Load pure-text Qwen4MoeForCausalLM in BF16 (automatically skips 333 visual + 31 MTP tensors)
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32
    load_kwargs: dict[str, Any] = {
        "attn_implementation": selected_attn,
        "local_files_only": True,
        "trust_remote_code": True,
        "dtype": model_dtype,
    }
    if args.experts_implementation != "auto":
        load_kwargs["experts_implementation"] = args.experts_implementation
    if zero3_enabled:
        pass
    elif fsdp_enabled or world_size > 1:
        load_kwargs["low_cpu_mem_usage"] = True
    else:
        load_kwargs["low_cpu_mem_usage"] = True
        load_kwargs["device_map"] = {"": local_device}

    log0(
        f"[qwen4-npu] loading {args.base_model} (model_type={model_type!r}, dtype={model_dtype}, "
        f"attn={selected_attn}, experts_impl={args.experts_implementation}, "
        f"zero3={zero3_enabled}, fsdp={fsdp_enabled})..."
    )
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    loaded_model_class = type(model).__name__
    rss_after_load = _host_memory_gb()
    log0(
        f"[qwen4-npu] loaded {loaded_model_class} in {time.time() - t_load:.1f}s"
        + (
            f" (rank0 host RSS={rss_after_load.get('rss_gb')} GiB, HWM={rss_after_load.get('hwm_gb')} GiB)"
            if rss_after_load
            else ""
        )
    )

    # Sync pad_token_id & disable KV cache and router aux loss (router stays frozen)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model.config, "output_router_logits"):
        model.config.output_router_logits = False
    if hasattr(model.config, "text_config"):
        if hasattr(model.config.text_config, "use_cache"):
            model.config.text_config.use_cache = False
        if hasattr(model.config.text_config, "pad_token_id"):
            model.config.text_config.pad_token_id = tokenizer.pad_token_id
        if hasattr(model.config.text_config, "output_router_logits"):
            model.config.text_config.output_router_logits = False

    # Optional Layer-2 PLE N-gram CPU offload (before PEFT & FSDP wrapping)
    ple_offload_report: dict[str, Any] = {"offloaded": False, "enabled": ple_cpu_offload_enabled}
    if ple_cpu_offload_enabled:
        ple_offload_report = offload_ple_embedding_to_cpu(
            model,
            base_model_dir=args.base_model,
            verbose=main_proc,
        )
        rss_after_ple = _host_memory_gb()
        if rss_after_ple:
            log0(
                f"[qwen4-npu][ple-offload] rank0 host RSS={rss_after_ple.get('rss_gb')} GiB "
                f"(HWM={rss_after_ple.get('hwm_gb')} GiB)"
            )

    # 6. Dynamic Qwen4 LoRA target discovery + strict PEFT exclude_modules guard
    if args.target_modules:
        explicit_candidates = tuple(
            item.strip() for item in args.target_modules.split(",") if item.strip()
        )
        lora_targets, target_counts_map, excluded_linear_map = discover_qwen4_lora_target_modules(
            model,
            candidate_names=explicit_candidates,
            include_qsa_indexer=args.include_qsa_indexer,
        )
    else:
        lora_targets, target_counts_map, excluded_linear_map = discover_qwen4_lora_target_modules(
            model,
            include_qsa_indexer=args.include_qsa_indexer,
        )

    exclude_regex = build_peft_exclude_regex(include_qsa_indexer=args.include_qsa_indexer)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.dropout,
            target_modules=lora_targets,
            exclude_modules=exclude_regex,
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    lora_param_tensors = assert_lora_params_clean(
        model, include_qsa_indexer=args.include_qsa_indexer
    )
    if adapter_only_resume and resume_ckpt is not None:
        raw_resume_sd = load_file(str(resume_ckpt / "adapter_model.safetensors"), device="cpu")
        clean_resume_sd = {strip_distributed_wrapper_keys(k): v for k, v in raw_resume_sd.items()}
        resume_load_res = set_peft_model_state_dict(model, clean_resume_sd, adapter_name="default")
        unexpected = list(getattr(resume_load_res, "unexpected_keys", None) or [])
        if unexpected:
            raise RuntimeError(
                f"Adapter-only resume from {resume_ckpt} had unexpected LoRA keys ({len(unexpected)}): "
                f"{unexpected[:5]}"
            )
        log0(
            f"[qwen4-npu][resume] loaded {len(clean_resume_sd)} LoRA weight tensors from {resume_ckpt} "
            "before FSDP2 wrap"
        )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Synchronize lightweight LoRA init weights across ranks when FSDP sync_module_states=False
    if fsdp_enabled and world_size > 1:
        synced_lora = _broadcast_lora_weights_from_rank0(
            model, adapter="default", local_device=local_device, torch_module=torch
        )
        if synced_lora == 0:
            log0(
                "[qwen4-npu][warn] torch.distributed not yet initialized before FSDP2 wrap; "
                "relying on deterministic seed for LoRA init parity across ranks"
            )
        else:
            log0(f"[qwen4-npu] synchronized {synced_lora} LoRA init tensors from rank 0 before FSDP2 wrap")
        if device_type == "npu" and hasattr(torch, "npu"):
            torch.npu.empty_cache()

    trainable_params, total_params = count_model_parameters(model)
    total_with_offloaded_ple = total_params + int(ple_offload_report.get("offloaded_params", 0))
    trainable_ratio = (trainable_params / total_with_offloaded_ple) if total_with_offloaded_ple > 0 else 0.0
    log0(
        f"[qwen4-npu] LoRA targets={lora_targets} counts={target_counts_map} "
        f"lora_tensors={lora_param_tensors} excluded_linears={excluded_linear_map} "
        f"trainable={trainable_params:,} / {total_with_offloaded_ple:,} ({trainable_ratio:.3%})"
    )

    # Verify / auto-discover exact FSDP transformer layer class name(s) BEFORE Trainer builds Accelerator
    resolved_fsdp_wrap_classes: list[str] | None = None
    if fsdp_enabled and isinstance(getattr(training_args, "fsdp_config", None), dict):
        configured_wrap = training_args.fsdp_config.get("transformer_layer_cls_to_wrap")
        resolved_fsdp_wrap_classes = resolve_fsdp_transformer_layer_classes(model, configured_wrap)
        if resolved_fsdp_wrap_classes != configured_wrap:
            log0(
                f"[qwen4-npu][info] updated FSDP transformer_layer_cls_to_wrap "
                f"{configured_wrap!r} -> {resolved_fsdp_wrap_classes!r} from live model"
            )
            if "FSDP_TRANSFORMER_CLS_TO_WRAP" in os.environ:
                os.environ["FSDP_TRANSFORMER_CLS_TO_WRAP"] = ",".join(resolved_fsdp_wrap_classes)
        else:
            log0(f"[qwen4-npu] verified FSDP transformer_layer_cls_to_wrap={resolved_fsdp_wrap_classes!r}")
        training_args.fsdp_config["transformer_layer_cls_to_wrap"] = resolved_fsdp_wrap_classes

    # Initial LoRA fingerprint (collective-safe for ZeRO-3, computed on rank 0)
    initial_lora_cpu = _gather_lora_cpu_state_dict(model, adapter="default", rank=rank)
    initial_sha256 = (
        state_dict_adapter_fingerprint(initial_lora_cpu) if main_proc and initial_lora_cpu else None
    )
    if main_proc and adapter_only_resume and resume_manifest is not None:
        expected_resume_sha = resume_manifest.get("adapter_final_sha256")
        if expected_resume_sha and initial_sha256 != expected_resume_sha:
            raise RuntimeError(
                f"Loaded resume adapter fingerprint ({initial_sha256}) does not match "
                f"checkpoint manifest ({expected_resume_sha})"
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
        "loaded_model_class": loaded_model_class,
        "base_input_sha256": _safe_base_input_digest(args.base_model),
        "base_input_hash_scope": "config_and_tokenizer_not_base_weights",
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
            "pad_token_id": tokenizer.pad_token_id,
            "text_config_eos_token_id": getattr(text_cfg, "eos_token_id", None),
            "prompt_encoding_mode": prompt_encoding_mode,
            "anti_injection_probe": template_probe,
        },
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
            "fsdp_offload": bool(args.fsdp_offload),
            "ple_cpu_offload": ple_offload_report,
            "deepspeed_config": str(ds_config_path) if ds_config_path else None,
            "fsdp_config": str(fsdp_config_path) if fsdp_config_path else None,
            "fsdp_transformer_layer_cls_to_wrap": resolved_fsdp_wrap_classes,
            "effective_global_batch_size": effective_global_batch,
            "device_info": device_info,
            "attn_implementation": selected_attn,
            "experts_implementation": args.experts_implementation,
            "sdpa_verification": sdpa_report,
            "triton_cache_dir": triton_cache_dirs["TRITON_CACHE_DIR"],
            "loss_chunk_size": args.loss_chunk_size,
        },
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.dropout,
            "target_modules": lora_targets,
            "target_module_counts": target_counts_map,
            "excluded_linear_counts": excluded_linear_map,
            "exclude_modules_regex": exclude_regex,
            "lora_param_tensors": lora_param_tensors,
            "trainable_params": trainable_params,
            "device_model_params": total_params,
            "total_params": total_with_offloaded_ple,
            "trainable_ratio": trainable_ratio,
        },
        "completed": False,
        "smoke_only": args.smoke_only,
        "started_unix": started,
        "adapter_initial_sha256": initial_sha256,
        "resumed_from_checkpoint": str(resume_ckpt) if resume_ckpt is not None else None,
        "resumed_mode": (
            "adapter_only_continuation"
            if adapter_only_resume
            else ("full_trainer_state" if resume_ckpt is not None else None)
        ),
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

    class ObservedDistributedTrainer(Trainer):
        def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
            # Under FSDP2 + PEFT LoRA, default Trainer.save_model either dumps 65.3 GiB of
            # frozen base-model DCP shards (SHARDED_STATE_DICT) or all-gathers all 65.3 GiB
            # onto rank 0 (FULL_STATE_DICT -> NPU HBM / host RAM OOM). Collectively gather
            # ONLY the ~42 MB LoRA DTensors and write clean wrapper-free PEFT adapter files.
            if fsdp_enabled and _has_fsdp2_dtensor_lora(self.model, adapter="default"):
                target_dir = Path(output_dir if output_dir is not None else self.args.output_dir)
                lora_cpu = _gather_lora_cpu_state_dict(self.model, adapter="default", rank=rank)
                if main_proc and lora_cpu is not None:
                    _save_clean_peft_adapter_dir(
                        _unwrap_model(self.model, trainer=self),
                        target_dir,
                        lora_cpu,
                        adapter="default",
                    )
                _dist_barrier(torch)
                return
            return super().save_model(output_dir=output_dir, _internal_call=_internal_call)

        def training_step(self, model_, inputs, num_items_in_batch=None):
            indices = inputs.pop("_row_indices")
            supervised_tokens = int((inputs["labels"][:, 1:] != -100).sum().item())
            loss = super().training_step(model_, inputs, num_items_in_batch)
            if not torch.isfinite(loss).all():
                raise RuntimeError(f"Non-finite training loss on rank {rank}")
            local_counts.update(indices)
            local_observed["successful_microsteps"] += 1
            local_observed["supervised_tokens"] += supervised_tokens
            return loss

    class DistributedReceiptCallback(TrainerCallback):
        def on_log(self, args_, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm", "learning_rate"):
                val = (logs or {}).get(name)
                if val is not None and not math.isfinite(float(val)):
                    raise RuntimeError(f"Non-finite training statistic on rank {rank}: {name}={val!r}")
            if not main_proc:
                return
            local_summary = exposure_summary(rows, local_counts)
            if world_size > 1:
                local_summary["scope"] = "rank0_local_progress_unreduced"
            mem_stats = _device_memory_stats_gb(torch, device_type)
            host_mem = _host_memory_gb()
            if mem_stats or host_mem:
                log0(
                    f"[qwen4-npu] step={state.global_step} HBM: "
                    f"alloc={mem_stats.get('allocated_gb')} GiB, "
                    f"peak={mem_stats.get('max_allocated_gb')} GiB, "
                    f"reserved={mem_stats.get('reserved_gb')} GiB"
                    + (
                        f" | host RSS={host_mem.get('rss_gb')} GiB (HWM={host_mem.get('hwm_gb')} GiB)"
                        if host_mem
                        else ""
                    )
                )
            progress = {
                "global_step": state.global_step + (prior_step if adapter_only_resume else 0),
                "epoch": (state.epoch or 0.0) + (prior_visits if adapter_only_resume else 0.0),
                "elapsed_seconds": time.time() - started,
                "logs": logs or {},
                "device_memory_gb": mem_stats,
                "host_memory_gb": host_mem,
                "observed_exposure": {**local_summary, **local_observed},
            }
            write_json(output / "progress.json", progress, rank=rank)

        def on_save(self, args_, state, control, **kwargs):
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
            ckpt = output / f"checkpoint-{state.global_step}"
            adapter_file = ckpt / "adapter_model.safetensors"
            config_file = ckpt / "adapter_config.json"
            _dist_barrier(torch)
            if not main_proc:
                return
            if not ckpt.is_dir() or not adapter_file.is_file() or not config_file.is_file():
                log0(
                    f"[qwen4-npu][warn] checkpoint-{state.global_step} missing adapter files; "
                    "skipping checkpoint training_manifest.json"
                )
                return
            ckpt_disk = load_file(str(adapter_file), device="cpu")
            if not ckpt_disk or not all(torch.isfinite(t).all().item() for t in ckpt_disk.values()):
                raise RuntimeError(f"Non-finite or empty checkpoint adapter at {ckpt}")
            ckpt_fp = state_dict_adapter_fingerprint(ckpt_disk)
            effective_step = state.global_step + (prior_step if adapter_only_resume else 0)
            effective_epoch = (state.epoch or 0.0) + (prior_visits if adapter_only_resume else 0.0)
            ckpt_receipt = {
                **receipt,
                "completed": True,
                "checkpoint_step": effective_step,
                "checkpoint_epoch": effective_epoch,
                "finished_unix": time.time(),
                "elapsed_seconds": time.time() - started,
                "observed_exposure": global_exp,
                "adapter_final_sha256": ckpt_fp,
                "adapter_files_sha256": adapter_files_digest(ckpt),
                "global_step": effective_step,
            }
            write_json(ckpt / "training_manifest.json", ckpt_receipt, rank=rank)

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=SemanticDataset(),
        data_collator=tracked_collator,
        callbacks=[DistributedReceiptCallback()],
    )
    if args.loss_chunk_size > 0:
        trainer_kwargs["compute_loss_func"] = make_chunked_compute_loss_func(args.loss_chunk_size)

    trainer = ObservedDistributedTrainer(**trainer_kwargs)
    gc.collect()

    try:
        trainer_resume_arg = (
            str(resume_ckpt) if (resume_ckpt is not None and not adapter_only_resume) else None
        )
        result = trainer.train(resume_from_checkpoint=trainer_resume_arg)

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

        # 8. Gather live LoRA weights BEFORE saving (ZeRO-3, FSDP2 DTensor, DDP, single-device)
        live_lora_cpu: dict[str, Any] | None = None
        if not fsdp_enabled or _has_fsdp2_dtensor_lora(trainer.model, adapter="default"):
            live_lora_cpu = _gather_lora_cpu_state_dict(trainer.model, adapter="default", rank=rank)
            if main_proc and live_lora_cpu is not None:
                for key, tensor in live_lora_cpu.items():
                    if not torch.isfinite(tensor).all().item():
                        raise RuntimeError(f"Non-finite trained LoRA parameter: {key}")

        # 9. Collective save across all ranks (handles FSDP FULL_STATE_DICT & ZeRO-3 16-bit gather)
        trainer.save_model(str(output))
        trainer.save_state()
        _dist_barrier(torch)

        # 10. Rank-0 independent disk verification + manifest finalization
        if main_proc:
            unwrapped = _unwrap_model(trainer.model, trainer=trainer)
            adapter_file = output / "adapter_model.safetensors"
            config_file = output / "adapter_config.json"

            need_direct_peft_save = not (adapter_file.is_file() and config_file.is_file())
            if not need_direct_peft_save and live_lora_cpu is not None:
                probe_disk = load_file(str(adapter_file), device="cpu")
                if set(probe_disk.keys()) != set(live_lora_cpu.keys()):
                    log0(
                        "[qwen4-npu][info] trainer.save_model keys differed from gathered PEFT LoRA keys "
                        f"(disk={len(probe_disk)}, lora={len(live_lora_cpu)}); writing clean PEFT adapter..."
                    )
                    need_direct_peft_save = True
            if need_direct_peft_save:
                if fsdp_enabled and live_lora_cpu is None:
                    raise RuntimeError(
                        f"FSDP trainer.save_model did not produce {adapter_file} and {config_file}; "
                        "check FSDP state_dict_type / PEFT integration."
                    )
                if live_lora_cpu is None:
                    live_lora_cpu = {
                        k: v.detach().cpu() for k, v in get_peft_model_state_dict(unwrapped).items()
                    }
                _save_clean_peft_adapter_dir(unwrapped, output, live_lora_cpu, adapter="default")

            _save_tokenizer_with_remote_code(tokenizer, args.base_model, output)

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
                bitwise_verified = True

            final_sha256 = state_dict_adapter_fingerprint(disk)
            if final_sha256 == initial_sha256:
                raise RuntimeError("Adapter weights did not change during training")
            if resume_manifest is not None and final_sha256 == resume_manifest.get("adapter_final_sha256"):
                raise RuntimeError("Resumed adapter weights did not change after checkpoint")

            final_global_step = trainer.state.global_step + (prior_step if adapter_only_resume else 0)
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
                    "global_step": final_global_step,
                }
            )
            write_json(output / "training_manifest.json", receipt, rank=rank)
            print(
                canonical(
                    {
                        "completed": True,
                        "output_dir": str(output),
                        "stage": args.stage,
                        "global_step": final_global_step,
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
        help="Also save full FSDP/DeepSpeed optimizer shards in epoch checkpoints (default saves lightweight LoRA adapters only)",
    )
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--strategy",
        choices=["fsdp", "deepspeed", "ddp", "none"],
        default="fsdp",
        help="Distributed sharding strategy (default: fsdp FULL_SHARD BF16 for Qwen4-MoE)",
    )
    parser.add_argument("--fsdp-config", default=None, help="Override FSDP JSON config path")
    parser.add_argument("--fsdp-offload", action="store_true", help="Enable FSDP CPU parameter offload")
    parser.add_argument("--deepspeed", default=None, help="Override DeepSpeed JSON config path")
    parser.add_argument("--ds-offload", action="store_true", help="Use ds_zero3_offload_bf16.json (CPU optimizer offload)")
    parser.add_argument(
        "--ds-param-offload",
        action="store_true",
        help="Use ds_zero3_param_offload_bf16.json (CPU parameter + optimizer offload)",
    )
    parser.add_argument(
        "--ple-cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offload frozen Layer-2 PLE N-gram embedding table (~38.15 GiB) to CPU RAM (default: enabled for FSDP, disabled for DeepSpeed; pass --no-ple-cpu-offload to disable)",
    )
    parser.add_argument("--device", choices=["auto", "npu", "cuda", "cpu"], default="auto")
    parser.add_argument("--attn-implementation", choices=["auto", "sdpa", "eager"], default="auto")
    parser.add_argument(
        "--experts-implementation",
        choices=["auto", "eager", "grouped_mm"],
        default="auto",
        help="MoE expert compute backend (default: auto; pass eager if NPU lacks grouped_mm)",
    )
    parser.add_argument("--ddp-timeout", type=int, default=7500)
    parser.add_argument("--ddp-backend", default=None)
    parser.add_argument(
        "--target-modules",
        default=None,
        help="Optional comma-separated LoRA leaf names (default: Qwen4 QSA + GDN + shared_expert discovery)",
    )
    parser.add_argument(
        "--include-qsa-indexer",
        action="store_true",
        help="Also allow LoRA on QSA self_attn.indexer.index_qk_proj (default: False, keep sparse indexer frozen)",
    )
    parser.add_argument(
        "--loss-chunk-size",
        type=int,
        default=512,
        help="Pure-PyTorch chunked CE token block size (default: 512 to cap 248K-vocab HBM peak; 0 = standard HF loss)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
