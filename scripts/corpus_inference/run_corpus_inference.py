#!/usr/bin/env python3
"""High-throughput sharded two-stage Schema 1115 KG extraction for large literature corpora.

Designed for extracting ~70k-90k deduplicated psychiatric treatment articles on Huawei
Ascend 910B NPUs (and CUDA GPUs), addressing the bottlenecks of single-doc KG-40 runs:

1. Cross-document macro-chunk batching (``--chunk-docs``, e.g. 64 for HF / 256 for vLLM):
   - Stage 1 (entities): windows all docs in the chunk -> length-sorted batched generation
     -> per-doc window merge -> Stage 1.5 deterministic canonicalization.
   - Stage 2 (relations): skips docs with < 2 grounded entities (single-entity shortcut),
     batches all Stage 2 relation windows across the chunk -> parse & assemble KG.
2. O(1) append-only JSONL shard outputs (zero O(N^2) full-file rewrites, zero small-file
   storms) with atomic fsync per macro-chunk and crash-safe ``--resume``.
3. Exact Schema 1115 prompt & contract fidelity (``--schema schema1115``,
   ``--prompt-style schema1115``, ``3200/600`` windows, ``short_source`` -> Stage 1.5
   canonicalize -> ``short_canonical``, ``enable_thinking=False``, greedy decoding).
4. Dual backend support:
   - ``--backend hf``: reuses ``benchmarks/inference/npu_generator.py`` (including Qwen4
     4-NPU no-PLE-offload asymmetric placement & Qwen4 anti-injection direct encoding).
   - ``--backend vllm``: vLLM / vLLM-Ascend offline batched inference using exact pre-encoded
     token IDs (``TokensPrompt``), supporting both dynamic LoRA (``--vllm-lora-mode dynamic``)
     and pre-merged single-stage weights (``--vllm-lora-mode merged``).
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "agent"
BENCHMARKS_DIR = ROOT / "benchmarks"
INFERENCE_DIR = BENCHMARKS_DIR / "inference"
QWEN4_SCRIPTS_DIR = ROOT / "experiments" / "qwen4_35b_schema1115_two_stage" / "scripts"

for _extra in (AGENT_DIR, BENCHMARKS_DIR, INFERENCE_DIR):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from framework.semantic import semantic_mentions
from generative.chat import render_prompt
from kg_agent.assemble import assemble_graph as assemble_icd
from kg_agent.source import SourceRouter, parse_icd_graph
from model_profiles import get_profile, resolve_profile_name
from npu_generator import (
    SemanticModelGenerator,
    check_adapter_manifest,
    configure_local_triton_cache,
)
from schema_protocol import (
    PROMPT_STYLES,
    SchemaSemanticProtocol,
    load_schema,
    summarize_dropped_records,
)
from semantic import protocol as base_protocol
from semantic.canonicalize import canonicalize_entity_result
from semantic.data import sha, source_windows
from semantic.runtime import (
    _empty_entity_result,
    _graph,
    _invalid_attempts,
    _merge_entity_windows,
    _merge_relations,
    decode_completion,
    entity_strategy_contract,
)

DEFAULT_CORPUS_INPUT = str(
    ROOT / "data" / "treatment_related_articles" / "filtering" / "rescreen_keep_review_dedup.json"
)
DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "corpus_kg_extraction"


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _record_text(rec: dict[str, Any]) -> str:
    raw = rec.get("text")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    title = str(rec.get("title") or "").strip()
    abstract = str(rec.get("abstract") or "").strip()
    if title and abstract:
        return f"{title}\n\n{abstract}"
    return title or abstract


def _normalize_input_record(rec: dict[str, Any], seq_pos: int) -> dict[str, Any]:
    doc_id = str(rec.get("id") if rec.get("id") is not None else rec.get("index", seq_pos)).strip()
    text = _record_text(rec)
    return {
        "seq_pos": seq_pos,
        "id": doc_id,
        "index": rec.get("index"),
        "source": rec.get("source"),
        "doi": rec.get("doi"),
        "title": rec.get("title"),
        "disease_codes": rec.get("disease_codes"),
        "rescreen_decision": rec.get("rescreen_decision"),
        "merged_indices": rec.get("merged_indices"),
        "merged_sources": rec.get("merged_sources"),
        "flags": rec.get("flags"),
        "text": text,
    }


def iter_corpus_records(
    input_path: Path,
    *,
    num_shards: int = 1,
    shard_id: int = 0,
    total_seen_out: list[int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream records from a JSONL file or a ``{"records": [...]}`` JSON corpus.

    Uses binary 8 MiB buffered I/O and skips ``json.loads`` for lines outside the
    requested modulo shard so large corpora load in seconds even on network filesystems.
    """
    input_path = Path(input_path)
    if input_path.suffix.lower() == ".jsonl":
        with input_path.open("rb", buffering=8 * 1024 * 1024) as handle:
            seq = 0
            for raw_line in handle:
                s = raw_line.strip()
                if not s:
                    continue
                if total_seen_out is not None:
                    total_seen_out[0] = seq + 1
                if num_shards == 1 or (seq % num_shards) == shard_id:
                    yield _normalize_input_record(json.loads(s), seq)
                seq += 1
        return

    # Fast binary line-by-line streaming path for compact-per-line "records": [...] JSON files
    in_records = False
    streamed = 0
    fallback_needed = False
    with input_path.open("rb", buffering=8 * 1024 * 1024) as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not in_records:
                if stripped.startswith(b'"records"') and b"[" in stripped:
                    in_records = True
                    after_bracket = stripped.split(b"[", 1)[1].strip()
                    if after_bracket.startswith(b"]"):
                        return
                    if after_bracket and not after_bracket.startswith(b"{"):
                        fallback_needed = True
                        break
                continue
            if stripped.startswith(b"]"):
                return
            if not stripped:
                continue
            if not stripped.startswith(b"{"):
                fallback_needed = True
                break
            if total_seen_out is not None:
                total_seen_out[0] = streamed + 1
            if num_shards == 1 or (streamed % num_shards) == shard_id:
                candidate = stripped[:-1].rstrip() if stripped.endswith(b",") else stripped
                try:
                    rec = json.loads(candidate)
                except json.JSONDecodeError:
                    fallback_needed = True
                    break
                yield _normalize_input_record(rec, streamed)
            streamed += 1

    if fallback_needed or (not in_records and streamed == 0):
        data = json.loads(input_path.read_text(encoding="utf-8"))
        rows = data.get("records") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError(f"Unsupported corpus JSON structure in {input_path}")
        for seq, rec in enumerate(rows):
            if seq < streamed:
                continue
            if total_seen_out is not None:
                total_seen_out[0] = seq + 1
            if num_shards == 1 or (seq % num_shards) == shard_id:
                yield _normalize_input_record(rec, seq)


def load_shard_records(
    input_path: Path,
    *,
    num_shards: int = 1,
    shard_id: int = 0,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Load documents belonging to ``shard_id`` via balanced modulo partitioning."""
    if num_shards < 1 or not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid sharding: shard_id={shard_id}, num_shards={num_shards}")
    selected: list[dict[str, Any]] = []
    seen_counter = [0]
    for rec in iter_corpus_records(
        input_path, num_shards=num_shards, shard_id=shard_id, total_seen_out=seen_counter
    ):
        if not rec["text"]:
            continue
        selected.append(rec)
        if limit is not None and len(selected) >= limit:
            break
    return selected, seen_counter[0]


def _load_existing_jsonl_state(
    shard_jsonl: Path,
    *,
    skip_failed: bool = False,
) -> tuple[set[str], dict[str, int]]:
    """Read completed IDs from an existing shard JSONL, safely repairing a truncated tail."""
    completed_ids: set[str] = set()
    stats = {"existing_lines": 0, "complete_ids": 0, "failed_ids": 0, "truncated_tail_repaired": 0}
    if not shard_jsonl.is_file():
        return completed_ids, stats

    valid_end_offset = 0
    latest_status: dict[str, str] = {}
    with shard_jsonl.open("rb") as handle:
        while True:
            pos = handle.tell()
            raw_line = handle.readline()
            if not raw_line:
                break
            stripped = raw_line.strip()
            if not stripped:
                valid_end_offset = handle.tell()
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                doc_id = str(obj["id"])
                latest_status[doc_id] = str(obj.get("status") or "failed")
                stats["existing_lines"] += 1
                valid_end_offset = handle.tell()
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
                # Crash mid-write on trailing line; truncate back to last clean newline
                stats["truncated_tail_repaired"] = 1
                break

    if stats["truncated_tail_repaired"]:
        with shard_jsonl.open("r+b") as handle:
            handle.truncate(valid_end_offset)
            handle.flush()
            os.fsync(handle.fileno())

    for doc_id, st in latest_status.items():
        if st == "complete":
            stats["complete_ids"] += 1
            completed_ids.add(doc_id)
        else:
            stats["failed_ids"] += 1
            if skip_failed:
                completed_ids.add(doc_id)

    return completed_ids, stats


def _load_stage1_cache_jsonl(stage1_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Load precomputed Stage 1 entity results (for ``--stage-mode relations_only``)."""
    by_id: dict[str, dict[str, Any]] = {}
    with stage1_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            doc_id = str(row["id"])
            prev = by_id.get(doc_id)
            if prev is None or row.get("entity_status") == "complete":
                by_id[doc_id] = row
    return by_id


def _count_visible_device_spec(spec: str | None) -> int | None:
    """Parse Ascend/CUDA device spec like ``'0,1,2,3'`` or ``'0-2,4'`` without initializing NPU/CUDA."""
    if not spec or not spec.strip():
        return None
    total = 0
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            if lo_s.strip().isdigit() and hi_s.strip().isdigit():
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if hi >= lo:
                    total += hi - lo + 1
                    continue
        total += 1
    return total if total > 0 else None


def _detect_vllm_device_from_env() -> tuple[str, int]:
    """Infer accelerator type & visible count purely from env vars (never touches torch.npu before spawn)."""
    for env_key in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
        cnt = _count_visible_device_spec(os.environ.get(env_key))
        if cnt is not None:
            return "npu", cnt
    cuda_cnt = _count_visible_device_spec(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if cuda_cnt is not None:
        return "cuda", cuda_cnt
    gpu_per_task = os.environ.get("GPU_PER_TASK")
    if gpu_per_task and gpu_per_task.strip().isdigit() and int(gpu_per_task.strip()) > 0:
        is_ascend = bool(os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH"))
        return ("npu" if is_ascend else "cuda"), int(gpu_per_task.strip())
    is_ascend = bool(os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH"))
    return ("npu" if is_ascend else "cuda"), 1


class VllmSemanticGenerator:
    """vLLM / vLLM-Ascend batched generator matching ``SemanticModelGenerator``'s contract.

    Pre-encodes every prompt into exact token IDs using the repository's canonical chat
    template helpers (``render_prompt`` or Qwen4 anti-injection ``encode_qwen4_prompt_direct``)
    so tokenization is bit-identical to the HF backend.
    """

    def __init__(
        self,
        base_model: str | Path,
        entity_adapter: str | Path | None = None,
        relation_adapter: str | Path | None = None,
        *,
        model_profile: str,
        lora_mode: str = "dynamic",
        max_input_tokens: int = 8192,
        max_new_tokens: int = 4096,
        batch_size: int = 64,
        tensor_parallel_size: int | None = None,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        enforce_eager: bool = False,
        enable_expert_parallel: bool = False,
        engram_cpu_offload: bool = False,
        engram_config: dict[str, Any] | None = None,
        compilation_config: dict[str, Any] | None = None,
        additional_config: dict[str, Any] | None = None,
        tokenizer_mode: str | None = None,
        trust_remote_code: bool | None = None,
        do_sample: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        stage_mode: str = "interleaved",
        clock=time.monotonic,
    ):
        if lora_mode not in ("dynamic", "merged", "base"):
            raise ValueError(f"Unsupported vllm lora_mode: {lora_mode!r}")

        base_path = Path(base_model)
        if not base_path.is_dir() or not (base_path / "config.json").is_file():
            raise FileNotFoundError(f"Base model directory not found: {base_path}")

        profile = get_profile(model_profile)
        self.profile_name = profile.name
        self.use_qwen4_encoding = profile.use_qwen4_encoding
        self.lora_mode = lora_mode
        self.stage_mode = stage_mode
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.clock = clock

        use_trust_remote = (
            profile.trust_remote_code if trust_remote_code is None else bool(trust_remote_code)
        )

        self.receipts: dict[str, dict[str, Any]] = {}
        self.adapter_paths: dict[str, str] = {}
        max_lora_rank = 16
        if lora_mode == "dynamic":
            stages_needed = (
                ("entities",) if stage_mode == "entities_only"
                else ("relations",) if stage_mode == "relations_only"
                else ("entities", "relations")
            )
            path_map = {"entities": entity_adapter, "relations": relation_adapter}
            for st in stages_needed:
                ap = path_map[st]
                if not ap:
                    raise ValueError(f"vLLM dynamic LoRA mode requires adapter for stage={st!r}")
                self.receipts[st] = check_adapter_manifest(ap, st)
                self.adapter_paths[st] = str(Path(ap).resolve())
                cfg_file = Path(ap) / "adapter_config.json"
                if cfg_file.is_file():
                    acfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    if isinstance(acfg.get("r"), int):
                        max_lora_rank = max(max_lora_rank, int(acfg["r"]))

        if self.profile_name == "qwen4-35b":
            configure_local_triton_cache()

        # Critical on Ascend NPU: vLLM V1 spawns EngineCore worker subprocesses; CANN/torch_npu
        # forbids re-initializing NPU inside a forked subprocess, so force 'spawn' BEFORE
        # importing vllm and NEVER call torch.npu.* in the parent process.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        try:
            from vllm.inputs import TokensPrompt
        except ImportError:
            TokensPrompt = None

        self._TokensPrompt = TokensPrompt
        self._SamplingParams = SamplingParams
        self._LoRARequest = None
        if lora_mode == "dynamic":
            from vllm.lora.request import LoRARequest

            self._LoRARequest = LoRARequest

        # Detect visible accelerator count from env vars without initializing NPU/CUDA runtime
        device_type, detected_count = _detect_vllm_device_from_env()
        tp = int(tensor_parallel_size) if tensor_parallel_size is not None else max(1, detected_count)

        tok_kwargs: dict[str, Any] = {"local_files_only": True}
        if use_trust_remote:
            tok_kwargs["trust_remote_code"] = True
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_path), **tok_kwargs)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if self.use_qwen4_encoding:
            if QWEN4_SCRIPTS_DIR.is_dir() and str(QWEN4_SCRIPTS_DIR) not in sys.path:
                sys.path.insert(0, str(QWEN4_SCRIPTS_DIR))
            from qwen4_encoding import resolve_prompt_encoding_mode

            resolve_prompt_encoding_mode(self.tokenizer, requested_mode="direct_chat_template")

        resolved_max_model_len = int(max_model_len or (max_input_tokens + max_new_tokens))
        resolved_max_num_seqs = int(max_num_seqs or batch_size)

        resolved_engram_config: dict[str, Any] | None = None
        if engram_config is not None:
            resolved_engram_config = dict(engram_config)
        elif engram_cpu_offload:
            resolved_engram_config = {"cpu_offload": True, "dp_shared_memory": False}

        llm_kwargs: dict[str, Any] = {
            "model": str(base_path),
            "tensor_parallel_size": tp,
            "dtype": "bfloat16",
            "trust_remote_code": use_trust_remote,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": resolved_max_model_len,
            "max_num_seqs": resolved_max_num_seqs,
            "enforce_eager": bool(enforce_eager),
        }
        if enable_expert_parallel:
            llm_kwargs["enable_expert_parallel"] = True
        if resolved_engram_config is not None:
            llm_kwargs["engram_config"] = resolved_engram_config
        if compilation_config is not None:
            llm_kwargs["compilation_config"] = dict(compilation_config)
        if additional_config is not None:
            llm_kwargs["additional_config"] = dict(additional_config)
        if tokenizer_mode:
            llm_kwargs["tokenizer_mode"] = str(tokenizer_mode)
        if lora_mode == "dynamic":
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = max_lora_rank
            # Stage 1 (entities) and Stage 2 (relations) never mix within the same batch,
            # so keeping max_loras=1 on NPU/GPU while caching all stage adapters in CPU RAM
            # halves NPU LoRA slot memory without reloading adapters from disk on stage switch.
            llm_kwargs["max_loras"] = 1
            llm_kwargs["max_cpu_loras"] = max(1, len(self.adapter_paths))

        print(
            f"[vllm:{self.profile_name}] Initializing LLM(tp={tp}, lora_mode={lora_mode}, "
            f"max_model_len={resolved_max_model_len}, max_num_seqs={resolved_max_num_seqs}, "
            f"gpu_mem_util={gpu_memory_utilization}, enforce_eager={enforce_eager}, "
            f"ep={enable_expert_parallel}, engram={resolved_engram_config}, "
            f"compilation={compilation_config}, additional={additional_config})...",
            flush=True,
        )
        t0 = time.monotonic()
        self.llm = LLM(**llm_kwargs)
        print(f"[vllm:{self.profile_name}] Ready in {time.monotonic() - t0:.1f}s", flush=True)

        self.do_sample = bool(do_sample)
        self.temperature = (0.6 if temperature is None else float(temperature)) if do_sample else 0.0
        self.top_p = (0.9 if top_p is None else float(top_p)) if do_sample else 1.0
        self.seed = seed

        import vllm as vllm_mod

        self.device_info: dict[str, Any] = {
            "backend": "vllm",
            "vllm_version": getattr(vllm_mod, "__version__", "unknown"),
            "device": device_type,
            "device_count": detected_count,
            "tensor_parallel_size": tp,
            "profile": self.profile_name,
            "base_model": str(base_path),
            "lora_mode": lora_mode,
            "max_loras": llm_kwargs.get("max_loras"),
            "max_cpu_loras": llm_kwargs.get("max_cpu_loras"),
            "max_model_len": resolved_max_model_len,
            "max_num_seqs": resolved_max_num_seqs,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "enforce_eager": bool(enforce_eager),
            "enable_expert_parallel": bool(enable_expert_parallel),
            "engram_config": resolved_engram_config,
            "compilation_config": dict(compilation_config) if compilation_config is not None else None,
            "additional_config": dict(additional_config) if additional_config is not None else None,
            "tokenizer_mode": tokenizer_mode,
        }
        self.sdpa_verification = None
        self.weight_verification = {
            st: {"mode": f"vllm:{lora_mode}", "adapter_path": self.adapter_paths.get(st)}
            for st in ("entities", "relations")
        }

    def clear_cache(self) -> None:
        gc.collect()

    def _encode_prompt_ids(self, prompt: str) -> tuple[list[int], str]:
        if self.use_qwen4_encoding:
            if QWEN4_SCRIPTS_DIR.is_dir() and str(QWEN4_SCRIPTS_DIR) not in sys.path:
                sys.path.insert(0, str(QWEN4_SCRIPTS_DIR))
            from qwen4_encoding import encode_qwen4_prompt_direct

            ids = encode_qwen4_prompt_direct(self.tokenizer, prompt)
            return ids, sha(ids)
        rendered = render_prompt(self.tokenizer, prompt)
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        return ids, sha(rendered)

    def _make_prompt_input(self, token_ids: list[int]) -> Any:
        if self._TokensPrompt is not None:
            return self._TokensPrompt(prompt_token_ids=token_ids)
        return {"prompt_token_ids": token_ids}

    def generate_many(
        self,
        prompts: list[str],
        stage: str,
        *,
        deadline=None,
        use_adapter: bool = True,
    ) -> list[dict[str, Any]]:
        del deadline
        if stage not in ("entities", "relations"):
            raise ValueError(f"Unknown semantic inference stage: {stage!r}")

        outputs: list[Any] = [None] * len(prompts)
        valid_indices: list[int] = []
        vllm_inputs: list[Any] = []
        prompt_meta: list[tuple[int, str]] = []

        for idx, prompt in enumerate(prompts):
            ids, rendered_sha = self._encode_prompt_ids(prompt)
            if len(ids) > self.max_input_tokens:
                outputs[idx] = {
                    "completion_text": "",
                    "trace": {
                        "output_contract": base_protocol.CONTRACT,
                        "stage": stage,
                        "adapter_mode": f"vllm:{self.lora_mode}:{stage}",
                        "prompt_sha256": sha(prompt),
                        "prompt_tokens": len(ids),
                        "complete": False,
                        "eos_observed": False,
                        "generated_tokens": 0,
                        "budget_exhausted": False,
                        "deadline_exhausted": False,
                        "error": "input_budget_exceeded_no_truncation",
                    },
                }
            else:
                valid_indices.append(idx)
                vllm_inputs.append(self._make_prompt_input(ids))
                prompt_meta.append((len(ids), rendered_sha))

        if not valid_indices:
            return outputs

        eos_id = int(self.tokenizer.eos_token_id)
        sp_kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "stop_token_ids": [eos_id],
            "include_stop_str_in_output": False,
            "skip_special_tokens": False,
        }
        if self.seed is not None:
            sp_kwargs["seed"] = int(self.seed)
        sampling_params = self._SamplingParams(**sp_kwargs)

        gen_kwargs: dict[str, Any] = {"use_tqdm": False}
        if use_adapter and self.lora_mode == "dynamic":
            if stage not in self.adapter_paths:
                raise RuntimeError(f"No vLLM LoRA adapter loaded for stage={stage!r}")
            lora_int_id = 1 if stage == "entities" else 2
            gen_kwargs["lora_request"] = self._LoRARequest(
                f"medicalner_{stage}", lora_int_id, self.adapter_paths[stage]
            )

        started = self.clock()
        raw_outputs = self.llm.generate(vllm_inputs, sampling_params, **gen_kwargs)
        elapsed = max(0.0, self.clock() - started)

        for idx, (plen, rendered_sha), req_out in zip(valid_indices, prompt_meta, raw_outputs):
            comp_out = req_out.outputs[0]
            token_ids = list(comp_out.token_ids)
            finish_reason = getattr(comp_out, "finish_reason", None)
            stop_reason = getattr(comp_out, "stop_reason", None)
            # vLLM may strip or include eos_id in token_ids depending on version; normalize cleanly.
            eos_observed = (eos_id in token_ids) or (
                finish_reason == "stop" and (stop_reason == eos_id or stop_reason is None)
            )
            if eos_observed and eos_id not in token_ids:
                token_ids_for_decode = token_ids + [eos_id]
            else:
                token_ids_for_decode = token_ids

            decoded = decode_completion(
                self.tokenizer,
                token_ids_for_decode,
                max_new_tokens=self.max_new_tokens,
                deadline_exhausted=False,
            )
            decoded["trace"].update(
                stage=stage,
                adapter_mode=f"vllm:{self.lora_mode}:{stage}" if use_adapter else "vllm:base",
                prompt_tokens=plen,
                prompt_sha256=sha(prompts[idx]),
                rendered_prompt_sha256=rendered_sha,
                elapsed_seconds=elapsed,
                batch_size=len(valid_indices),
                vllm_finish_reason=finish_reason,
                max_new_tokens=self.max_new_tokens,
            )
            outputs[idx] = decoded

        return outputs


def _parse_stage_run(
    job: dict[str, Any],
    output: dict[str, Any],
    stage: str,
    schema_protocol: SchemaSemanticProtocol,
    *,
    drop_invalid_records: bool = False,
) -> dict[str, Any]:
    trace = deepcopy(output.get("trace", {}))
    completion = output.get("completion_text", "")
    error = trace.get("error")
    if (
        trace.get("complete") is not True
        or trace.get("eos_observed") is not True
        or trace.get("budget_exhausted")
        or trace.get("deadline_exhausted")
    ):
        error = error or "incomplete_generation"
    parsed = None
    if not error:
        try:
            if stage == "entities":
                parsed = schema_protocol.parse_entities(
                    job["text"],
                    completion,
                    job["metadata"],
                    drop_invalid_records=drop_invalid_records,
                    sanitize_base_output=False,
                )
            else:
                parsed = schema_protocol.parse_relations(
                    job["text"],
                    job["entities"],
                    completion,
                    job["metadata"],
                    drop_invalid_records=drop_invalid_records,
                    sanitize_base_output=False,
                )
            if not parsed["valid"]:
                error = "invalid_semantic_records"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    return {
        **job,
        "stage": stage,
        "completion_text": completion,
        "generation_trace": trace,
        "parse": parsed,
        "status": "failed" if error else "complete",
        "error": error,
        "dropped_invalid_records": (
            parsed.get("dropped_record_count", 0) if isinstance(parsed, dict) else 0
        ),
        "invalid_attempt_records": _invalid_attempts(completion) if error else 0,
        "output_contract": base_protocol.CONTRACT,
        "schema_version": schema_protocol.schema.name,
    }


def _merge_dropped_summaries(
    stage1_dropped: dict[str, Any] | None,
    stage2_dropped: dict[str, Any],
) -> dict[str, Any]:
    """Combine persisted Stage 1 ``dropped_records`` with Stage 2 ``dropped_records``."""
    if not isinstance(stage1_dropped, dict) or not stage1_dropped:
        return stage2_dropped
    by_stage: Counter[str] = Counter(stage1_dropped.get("by_stage") or {})
    by_stage.update(stage2_dropped.get("by_stage") or {})
    by_reason: Counter[str] = Counter(stage1_dropped.get("by_reason") or {})
    by_reason.update(stage2_dropped.get("by_reason") or {})
    unknown_ent: Counter[str] = Counter(stage1_dropped.get("unknown_entity_types") or {})
    unknown_ent.update(stage2_dropped.get("unknown_entity_types") or {})
    unknown_rel: Counter[str] = Counter(stage1_dropped.get("unknown_or_wrong_source_relations") or {})
    unknown_rel.update(stage2_dropped.get("unknown_or_wrong_source_relations") or {})
    merged: dict[str, Any] = {
        "total_dropped_records": int(stage1_dropped.get("total_dropped_records", 0))
        + int(stage2_dropped.get("total_dropped_records", 0)),
        "by_stage": dict(by_stage),
        "by_reason": dict(by_reason),
        "unknown_entity_types": dict(unknown_ent.most_common()),
        "unknown_or_wrong_source_relations": dict(unknown_rel.most_common()),
    }
    san_tot: Counter[str] = Counter(stage1_dropped.get("base_output_sanitization") or {})
    san_tot.update(stage2_dropped.get("base_output_sanitization") or {})
    san_by_stage: dict[str, dict[str, int]] = {}
    for src_map in (
        stage1_dropped.get("base_output_sanitization_by_stage") or {},
        stage2_dropped.get("base_output_sanitization_by_stage") or {},
    ):
        for st, vals in src_map.items():
            cur = Counter(san_by_stage.get(st) or {})
            cur.update(vals or {})
            if cur:
                san_by_stage[st] = dict(cur)
    if san_tot or san_by_stage:
        merged["base_output_sanitization"] = dict(san_tot)
        merged["base_output_sanitization_by_stage"] = san_by_stage
    return merged


def process_macro_chunk(
    docs: list[dict[str, Any]],
    generator: Any,
    schema_protocol: SchemaSemanticProtocol,
    *,
    short_chars: int = 3200,
    window_overlap: int = 600,
    entity_variant: str = "short_source",
    variant: str = "short_canonical",
    drop_invalid_records: bool = False,
    strict_stage2_status: bool = True,
    canonicalize_entities: bool = True,
    filter_secondary_language: bool = True,
    use_adapter: bool = True,
    stage_mode: str = "interleaved",
    stage1_cache: dict[str, dict[str, Any]] | None = None,
    include_text: bool = False,
    include_raw_completions: bool = False,
) -> list[dict[str, Any]]:
    """Run batched two-stage extraction across a macro-chunk of documents."""
    router = SourceRouter()
    order = "canonical" if variant == "short_canonical" else "source"

    # Per-document state holders indexed by position in ``docs``
    doc_states: list[dict[str, Any]] = []
    all_entity_jobs: list[tuple[int, dict[str, Any]]] = []

    for pos, doc in enumerate(docs):
        text = doc["text"]
        routed = router.route(text)
        state: dict[str, Any] = {
            "doc": doc,
            "routed_source_type": routed.source_type,
            "entity_runs": [],
            "relation_runs": [],
            "entity_result": None,
            "entity_complete": False,
            "icd_graph": None,
            "icd_error": None,
        }
        if routed.source_type == "structured_icd":
            try:
                state["icd_graph"] = assemble_icd(parse_icd_graph(routed))
                state["entity_complete"] = True
            except Exception as exc:
                state["icd_graph"] = {"entities": [], "relations": []}
                state["icd_error"] = f"{type(exc).__name__}: {exc}"
        elif stage_mode == "relations_only":
            cached = (stage1_cache or {}).get(doc["id"])
            state["stage1_stats"] = (cached.get("stats") or {}) if isinstance(cached, dict) else {}
            if cached is not None and cached.get("entity_status") == "complete":
                state["entity_complete"] = True
                state["entity_result"] = cached["stage1_entity_result"]
            else:
                state["entity_complete"] = False
                state["entity_result"] = _empty_entity_result()
        else:
            metadata = {"source_type": routed.source_type}
            windows = (
                [(0, len(text))]
                if entity_variant == "full_source"
                else source_windows(text, short_chars, window_overlap)
            )
            for w_idx, (a, b) in enumerate(windows):
                win = {"start": a, "end": b, "index": w_idx}
                local_meta = (
                    deepcopy(metadata)
                    if entity_variant == "full_source"
                    else {
                        **deepcopy(metadata),
                        "variant": entity_variant,
                        "order": "source",
                        "source_window": {**win, "full_source_fallback": False},
                        "relation_entity_table_scope": None,
                    }
                )
                job = {
                    "id": f"{doc['id']}:entities:{w_idx}",
                    "document_id": doc["id"],
                    "window": win,
                    "text": text[a:b],
                    "metadata": local_meta,
                    "prompt": schema_protocol.build_entity_prompt(text[a:b], local_meta, "source"),
                }
                all_entity_jobs.append((pos, job))
        doc_states.append(state)

    # ---- Stage 1: Cross-document batched entity generation ----
    if stage_mode in ("interleaved", "entities_only") and all_entity_jobs:
        ent_prompts = [job["prompt"] for _, job in all_entity_jobs]
        ent_outputs = generator.generate_many(ent_prompts, "entities", use_adapter=use_adapter)
        if len(ent_outputs) != len(all_entity_jobs):
            raise RuntimeError("Generator returned wrong number of Stage 1 outputs")
        for (pos, job), out in zip(all_entity_jobs, ent_outputs):
            parsed_run = _parse_stage_run(
                job,
                out,
                "entities",
                schema_protocol,
                drop_invalid_records=drop_invalid_records,
            )
            doc_states[pos]["entity_runs"].append(parsed_run)

    # Merge Stage 1 windows & run Stage 1.5 canonicalization on CPU
    for state in doc_states:
        if state["routed_source_type"] == "structured_icd" or stage_mode == "relations_only":
            continue
        ent_runs = state["entity_runs"]
        ent_runs.sort(key=lambda r: r["window"]["index"])
        if entity_variant == "full_source":
            ent_res = (
                ent_runs[0]["parse"]
                if ent_runs and ent_runs[0]["status"] == "complete"
                else _empty_entity_result()
            )
        else:
            ent_res = _merge_entity_windows(ent_runs)

        if canonicalize_entities and ent_res.get("valid"):
            ent_res = canonicalize_entity_result(
                state["doc"]["text"],
                ent_res,
                filter_secondary_language=filter_secondary_language,
            )
        state["entity_result"] = ent_res
        state["entity_complete"] = bool(ent_runs) and all(r["status"] == "complete" for r in ent_runs)

    # ---- Stage 2: Cross-document batched relation generation ----
    all_relation_jobs: list[tuple[int, dict[str, Any]]] = []
    if stage_mode in ("interleaved", "relations_only"):
        for pos, state in enumerate(doc_states):
            if state["routed_source_type"] == "structured_icd":
                continue
            ent_res = state["entity_result"]
            table = (ent_res or {}).get("filtered_entities") or []
            # Single-entity shortcut: < 2 entities cannot have a non-self relation
            if state["entity_complete"] and (ent_res or {}).get("valid") and len(table) >= 2:
                text = state["doc"]["text"]
                metadata = {"source_type": state["routed_source_type"]}
                rel_windows = (
                    [(0, len(text))]
                    if variant == "full_source"
                    else source_windows(text, short_chars, window_overlap)
                )
                for w_idx, (a, b) in enumerate(rel_windows):
                    local_meta = {
                        **deepcopy(metadata),
                        "source_window": {"start": a, "end": b, "index": w_idx},
                        "relation_entity_table_scope": "complete_source_entities",
                    }
                    job = {
                        "id": f"{state['doc']['id']}:relations:{w_idx}",
                        "document_id": state["doc"]["id"],
                        "window": {"start": a, "end": b, "index": w_idx},
                        "text": text[a:b],
                        "metadata": local_meta,
                        "entities": deepcopy(table),
                        "prompt": schema_protocol.build_relation_prompt(text[a:b], table, local_meta, order),
                    }
                    all_relation_jobs.append((pos, job))

        if all_relation_jobs:
            rel_prompts = [job["prompt"] for _, job in all_relation_jobs]
            rel_outputs = generator.generate_many(rel_prompts, "relations", use_adapter=use_adapter)
            if len(rel_outputs) != len(all_relation_jobs):
                raise RuntimeError("Generator returned wrong number of Stage 2 outputs")
            for (pos, job), out in zip(all_relation_jobs, rel_outputs):
                parsed_run = _parse_stage_run(
                    job,
                    out,
                    "relations",
                    schema_protocol,
                    drop_invalid_records=drop_invalid_records,
                )
                doc_states[pos]["relation_runs"].append(parsed_run)

    # ---- Assemble final compact per-document records ----
    records_out: list[dict[str, Any]] = []
    for state in doc_states:
        doc = state["doc"]
        text = doc["text"]
        base_fields: dict[str, Any] = {
            "id": doc["id"],
            "index": doc.get("index"),
            "source": doc.get("source"),
            "doi": doc.get("doi"),
            "title": doc.get("title"),
            "disease_codes": doc.get("disease_codes"),
            "rescreen_decision": doc.get("rescreen_decision"),
            "merged_indices": doc.get("merged_indices"),
            "merged_sources": doc.get("merged_sources"),
            "flags": doc.get("flags"),
            "text_sha256": sha(text),
            "source_type": state["routed_source_type"],
        }
        if include_text:
            base_fields["text"] = text

        if state["routed_source_type"] == "structured_icd":
            ok = state["icd_error"] is None
            records_out.append({
                **base_fields,
                "status": "complete" if ok else "failed",
                "entity_status": "complete" if ok else "failed",
                "relation_status": "complete" if ok else "failed",
                "error": state["icd_error"],
                "graph": state["icd_graph"] if ok else None,
                "stats": {
                    "text_chars": len(text),
                    "entity_windows": 0,
                    "relation_windows": 0,
                    "entities_filtered": len((state["icd_graph"] or {}).get("entities", [])),
                    "relations_filtered": len((state["icd_graph"] or {}).get("relations", [])),
                },
            })
            continue

        ent_runs = state["entity_runs"]
        rel_runs = state["relation_runs"]
        rel_runs.sort(key=lambda r: r["window"]["index"])
        ent_res = state["entity_result"] or _empty_entity_result()
        ent_complete = bool(state["entity_complete"])

        if stage_mode == "entities_only":
            ent_runs_prompt_tok = sum(int(r["generation_trace"].get("prompt_tokens", 0)) for r in ent_runs)
            ent_runs_gen_tok = sum(int(r["generation_trace"].get("generated_tokens", 0)) for r in ent_runs)
            first_err = next((r["error"] for r in ent_runs if r["status"] != "complete"), None)
            records_out.append({
                **base_fields,
                "status": "complete" if ent_complete else "failed",
                "entity_status": "complete" if ent_complete else "failed",
                "relation_status": "pending_stage2",
                "error": first_err,
                "stage1_entity_result": ent_res if ent_complete else None,
                "stats": {
                    "text_chars": len(text),
                    "entity_windows": len(ent_runs),
                    "entities_filtered": len(ent_res.get("filtered_entities") or []),
                    "entity_prompt_tokens": ent_runs_prompt_tok,
                    "entity_gen_tokens": ent_runs_gen_tok,
                    "dropped_records": summarize_dropped_records(ent_runs),
                },
            })
            continue

        rel_ok_cnt = sum(r["status"] == "complete" for r in rel_runs)
        rel_fail_cnt = sum(r["status"] != "complete" for r in rel_runs)
        if not ent_complete:
            relation_status = "skipped_entity_failed"
            rel_complete = False
        elif not rel_runs:
            relation_status = "complete"
            rel_complete = True
        elif rel_fail_cnt == 0:
            relation_status = "complete"
            rel_complete = True
        elif rel_ok_cnt > 0:
            relation_status = "partial"
            rel_complete = False
        else:
            relation_status = "failed"
            rel_complete = False

        runs = ent_runs + rel_runs
        failed_runs = [r for r in runs if r["status"] != "complete"]
        first_err = next((r["error"] for r in failed_runs if r.get("error")), None)
        s1_stats = state.get("stage1_stats") or {}
        dropped_summary = summarize_dropped_records(runs)
        if stage_mode == "relations_only" and s1_stats:
            dropped_summary = _merge_dropped_summaries(s1_stats.get("dropped_records"), dropped_summary)

        generation_complete = ent_complete and rel_complete
        doc_complete = generation_complete if strict_stage2_status else ent_complete
        if doc_complete and generation_complete:
            error_msg = None
        elif doc_complete:
            error_msg = f"stage2_relation_{relation_status}_entities_preserved"
        else:
            error_msg = first_err or "incomplete_generation_or_invalid_semantic_records"

        filtered_graph = _graph(
            ent_res.get("filtered_entities") or [],
            _merge_relations(rel_runs, "filtered_relations"),
        )
        graph_out: dict[str, Any] | None = None
        if doc_complete:
            # Attach NER mention offsets via semantic_mentions when available
            fake_trace = {"result": {"trace": {"entity_parse": ent_res}}}
            annotated = semantic_mentions(filtered_graph, fake_trace)
            graph_out = annotated if annotated is not None else filtered_graph

        ent_windows = len(ent_runs) if ent_runs else int(s1_stats.get("entity_windows", 0))
        ent_prompt_tok = (
            sum(int(r["generation_trace"].get("prompt_tokens", 0)) for r in ent_runs)
            if ent_runs
            else int(s1_stats.get("entity_prompt_tokens", 0))
        )
        ent_gen_tok = (
            sum(int(r["generation_trace"].get("generated_tokens", 0)) for r in ent_runs)
            if ent_runs
            else int(s1_stats.get("entity_gen_tokens", 0))
        )
        rel_prompt_tok = sum(int(r["generation_trace"].get("prompt_tokens", 0)) for r in rel_runs)
        rel_gen_tok = sum(int(r["generation_trace"].get("generated_tokens", 0)) for r in rel_runs)

        rec_out: dict[str, Any] = {
            **base_fields,
            "status": "complete" if doc_complete else "failed",
            "entity_status": "complete" if ent_complete else "failed",
            "relation_status": relation_status,
            "error": error_msg,
            "graph": graph_out,
            "stats": {
                "text_chars": len(text),
                "entity_windows": ent_windows,
                "relation_windows": len(rel_runs),
                "entities_filtered": len((graph_out or {}).get("entities", [])),
                "relations_filtered": len((graph_out or {}).get("relations", [])),
                "entity_prompt_tokens": ent_prompt_tok,
                "entity_gen_tokens": ent_gen_tok,
                "relation_prompt_tokens": rel_prompt_tok,
                "relation_gen_tokens": rel_gen_tok,
                "dropped_records": dropped_summary,
            },
        }
        if include_raw_completions:
            rec_out["raw_completions"] = {
                "entities": [r["completion_text"] for r in ent_runs],
                "relations": [r["completion_text"] for r in rel_runs],
            }
        records_out.append(rec_out)

    return records_out


def _parse_optional_json_dict(raw: str | dict[str, Any] | None, flag_name: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw)
    s = str(raw).strip()
    if not s:
        return None
    parsed = json.loads(s)
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag_name} must decode to a JSON object, got {type(parsed).__name__}")
    return parsed


def build_generator_from_args(args: argparse.Namespace) -> Any:
    profile = get_profile(args.profile)
    use_adapter = args.mode == "lora"

    if args.backend == "vllm":
        lora_mode = args.vllm_lora_mode
        if not use_adapter:
            lora_mode = "base"
        return VllmSemanticGenerator(
            args.base_model,
            args.entity_adapter if lora_mode == "dynamic" else None,
            args.relation_adapter if lora_mode == "dynamic" else None,
            model_profile=profile.name,
            lora_mode=lora_mode,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            tensor_parallel_size=args.vllm_tp,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            max_model_len=args.vllm_max_model_len,
            max_num_seqs=args.vllm_max_num_seqs,
            enforce_eager=args.vllm_enforce_eager,
            enable_expert_parallel=args.vllm_enable_expert_parallel,
            engram_cpu_offload=args.vllm_engram_cpu_offload,
            engram_config=_parse_optional_json_dict(args.vllm_engram_config, "--vllm-engram-config"),
            compilation_config=_parse_optional_json_dict(
                args.vllm_compilation_config, "--vllm-compilation-config"
            ),
            additional_config=_parse_optional_json_dict(
                args.vllm_additional_config, "--vllm-additional-config"
            ),
            tokenizer_mode=args.vllm_tokenizer_mode,
            trust_remote_code=args.trust_remote_code,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            stage_mode=args.stage_mode,
        )

    # Default HF backend via SemanticModelGenerator
    entity_adapter = args.entity_adapter if use_adapter else None
    relation_adapter = args.relation_adapter if use_adapter else None
    if use_adapter:
        if not entity_adapter or not relation_adapter:
            raise ValueError("HF LoRA mode requires both --entity-adapter and --relation-adapter")
        ent_receipt = json.loads((Path(entity_adapter) / "training_manifest.json").read_text(encoding="utf-8"))
        rel_receipt = json.loads((Path(relation_adapter) / "training_manifest.json").read_text(encoding="utf-8"))
        entity_strategy_contract(
            args.entity_variant,
            ent_receipt,
            short_chars=args.short_chars,
            overlap=args.window_overlap,
        )
        if rel_receipt.get("variant") != args.variant:
            raise ValueError(
                f"Relation adapter was trained for {rel_receipt.get('variant')!r}, "
                f"but inference requested {args.variant!r}"
            )

    return SemanticModelGenerator(
        args.base_model,
        entity_adapter,
        relation_adapter,
        model_profile=profile.name,
        load_adapters=use_adapter,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=args.device,
        attn_implementation=args.attn_implementation,
        experts_implementation=args.experts_implementation,
        ple_cpu_offload=args.ple_cpu_offload,
        npu_fast_delta_rule=args.npu_fast_delta_rule,
        trust_remote_code=args.trust_remote_code,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        require_protocol_sha256=None,
        verify_weight_fingerprint=not args.skip_weight_fingerprint,
    )


def run_corpus_shard(
    args: argparse.Namespace,
    *,
    generator_factory=build_generator_from_args,
) -> dict[str, Any]:
    schema_spec = load_schema(args.schema)
    schema_protocol = SchemaSemanticProtocol(schema_spec, prompt_style=args.prompt_style)

    output_dir = Path(args.output_dir)
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"shard_{args.shard_id:04d}_of_{args.num_shards:04d}"
    if args.stage_mode == "entities_only":
        shard_jsonl = shards_dir / f"{shard_tag}.stage1.jsonl"
    else:
        shard_jsonl = shards_dir / f"{shard_tag}.jsonl"
    progress_path = shards_dir / f"{shard_tag}.progress.json"

    print(
        f"[corpus] Loading shard {args.shard_id}/{args.num_shards} from {args.input} "
        f"(limit={args.limit or 'all'})...",
        flush=True,
    )
    shard_docs, total_corpus_docs = load_shard_records(
        Path(args.input),
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        limit=args.limit,
    )
    print(
        f"[corpus] Shard {args.shard_id}/{args.num_shards}: {len(shard_docs)} docs "
        f"(out of {total_corpus_docs} total corpus docs)",
        flush=True,
    )

    if args.resume:
        completed_ids, resume_stats = _load_existing_jsonl_state(
            shard_jsonl, skip_failed=args.skip_failed
        )
        print(
            f"[corpus] Resume enabled on {shard_jsonl}: {len(completed_ids)}/{len(shard_docs)} "
            f"already done ({resume_stats})",
            flush=True,
        )
    else:
        if shard_jsonl.exists():
            raise FileExistsError(
                f"Shard output already exists: {shard_jsonl} (pass --resume or pick a new --output-dir)"
            )
        completed_ids = set()
        resume_stats = {"existing_lines": 0, "complete_ids": 0, "failed_ids": 0, "truncated_tail_repaired": 0}

    pending_docs = [d for d in shard_docs if d["id"] not in completed_ids]

    stage1_cache: dict[str, dict[str, Any]] | None = None
    if args.stage_mode == "relations_only":
        s1_path = Path(args.stage1_input) if args.stage1_input else (shards_dir / f"{shard_tag}.stage1.jsonl")
        if not s1_path.is_file():
            raise FileNotFoundError(f"--stage-mode relations_only requires Stage 1 file: {s1_path}")
        stage1_cache = _load_stage1_cache_jsonl(s1_path)
        print(f"[corpus] Loaded {len(stage1_cache)} Stage 1 entity results from {s1_path}", flush=True)

    run_started = time.monotonic()
    generator = None
    if pending_docs:
        generator = generator_factory(args)
    else:
        print("[corpus] All documents in this shard are already complete!", flush=True)

    session_done = 0
    session_complete = 0
    session_failed = 0
    session_entities = 0
    session_relations = 0
    session_prompt_tokens = 0
    session_gen_tokens = 0
    total_shard_docs = len(shard_docs)
    already_done = len(shard_docs) - len(pending_docs)

    def write_progress(finished: bool = False) -> dict[str, Any]:
        elapsed = max(1e-6, time.monotonic() - run_started)
        docs_per_sec = session_done / elapsed if session_done > 0 else 0.0
        remaining = max(0, len(pending_docs) - session_done)
        eta_hours = (remaining / docs_per_sec / 3600.0) if docs_per_sec > 0 else None
        payload = {
            "profile": args.profile,
            "backend": args.backend,
            "mode": args.mode,
            "stage_mode": args.stage_mode,
            "schema": schema_spec.name,
            "prompt_style": args.prompt_style,
            "short_chars": args.short_chars,
            "window_overlap": args.window_overlap,
            "batch_size": args.batch_size,
            "chunk_docs": args.chunk_docs,
            "input": str(args.input),
            "shard_jsonl": str(shard_jsonl),
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "total_corpus_docs": total_corpus_docs,
            "total_shard_docs": total_shard_docs,
            "resumed_done": already_done,
            "session_processed": session_done,
            "session_complete": session_complete,
            "session_failed": session_failed,
            "overall_processed": already_done + session_done,
            "remaining_docs": remaining,
            "session_entities": session_entities,
            "session_relations": session_relations,
            "session_prompt_tokens": session_prompt_tokens,
            "session_gen_tokens": session_gen_tokens,
            "session_elapsed_seconds": round(elapsed, 2),
            "docs_per_second": round(docs_per_sec, 4),
            "gen_tokens_per_second": round(session_gen_tokens / elapsed, 2),
            "eta_hours": round(eta_hours, 2) if eta_hours is not None else None,
            "finished": finished,
            "device_info": getattr(generator, "device_info", None) if generator is not None else None,
            "resume_stats": resume_stats,
            "updated_unix": time.time(),
        }
        _atomic_write_json(progress_path, payload)
        return payload

    write_progress(finished=(len(pending_docs) == 0))

    if pending_docs:
        chunk_docs = max(1, int(args.chunk_docs))
        with shard_jsonl.open("a", encoding="utf-8", newline="\n") as out_handle:
            for start in range(0, len(pending_docs), chunk_docs):
                batch_docs = pending_docs[start : start + chunk_docs]
                t_chunk = time.monotonic()
                chunk_results = process_macro_chunk(
                    batch_docs,
                    generator,
                    schema_protocol,
                    short_chars=args.short_chars,
                    window_overlap=args.window_overlap,
                    entity_variant=args.entity_variant,
                    variant=args.variant,
                    drop_invalid_records=args.drop_invalid_records,
                    strict_stage2_status=args.strict_stage2_status,
                    canonicalize_entities=args.canonicalize_entities,
                    filter_secondary_language=args.filter_secondary_language,
                    use_adapter=(args.mode == "lora"),
                    stage_mode=args.stage_mode,
                    stage1_cache=stage1_cache,
                    include_text=args.include_text,
                    include_raw_completions=args.include_raw_completions,
                )
                for row in chunk_results:
                    out_handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    session_done += 1
                    if row["status"] == "complete":
                        session_complete += 1
                    else:
                        session_failed += 1
                    st = row.get("stats") or {}
                    session_entities += int(st.get("entities_filtered", 0))
                    session_relations += int(st.get("relations_filtered", 0))
                    session_prompt_tokens += int(st.get("entity_prompt_tokens", 0)) + int(
                        st.get("relation_prompt_tokens", 0)
                    )
                    session_gen_tokens += int(st.get("entity_gen_tokens", 0)) + int(
                        st.get("relation_gen_tokens", 0)
                    )
                out_handle.flush()
                os.fsync(out_handle.fileno())
                if hasattr(generator, "clear_cache"):
                    generator.clear_cache()

                chunk_sec = max(1e-6, time.monotonic() - t_chunk)
                prog = write_progress(finished=False)
                eta_str = f"{prog['eta_hours']:.2f}h" if prog["eta_hours"] is not None else "n/a"
                print(
                    f"[shard {args.shard_id}/{args.num_shards}] "
                    f"{prog['overall_processed']}/{total_shard_docs} docs "
                    f"(chunk={len(chunk_results)} in {chunk_sec:.1f}s, "
                    f"rate={prog['docs_per_second']:.3f} doc/s, "
                    f"gen={prog['gen_tokens_per_second']:.1f} tok/s, "
                    f"ok={session_complete}, fail={session_failed}, "
                    f"ent={session_entities}, rel={session_relations}, ETA={eta_str})",
                    flush=True,
                )

    final_prog = write_progress(finished=True)
    print(
        f"[corpus] Finished shard {args.shard_id}/{args.num_shards}: "
        f"processed={final_prog['overall_processed']}/{total_shard_docs}, "
        f"session_ok={session_complete}, session_fail={session_failed}, "
        f"rate={final_prog['docs_per_second']:.3f} doc/s -> {shard_jsonl}",
        flush=True,
    )
    return final_prog


def apply_corpus_profile_defaults(args: argparse.Namespace) -> argparse.Namespace:
    profile_name = resolve_profile_name(args.profile)
    profile = get_profile(profile_name)
    args.profile = profile.name

    if args.base_model is None:
        args.base_model = profile.base_model
    if args.entity_adapter is None:
        args.entity_adapter = profile.entity_adapter
    if args.relation_adapter is None:
        args.relation_adapter = profile.relation_adapter
    if args.prompt_style is None:
        args.prompt_style = profile.prompt_style
    if args.short_chars is None:
        args.short_chars = profile.short_chars
    if args.window_overlap is None:
        args.window_overlap = 600 if profile.window_overlap is None else profile.window_overlap
    if args.experts_implementation is None:
        args.experts_implementation = profile.experts_implementation
    if args.npu_fast_delta_rule is None:
        args.npu_fast_delta_rule = profile.npu_fast_delta_rule
    if args.trust_remote_code is None:
        args.trust_remote_code = profile.trust_remote_code

    # Corpus defaults differ deliberately from 2-card KG-40 defaults:
    # - Qwen4 on 4x 910B defaults to PLE resident on NPU (--no-ple-cpu-offload) for high throughput.
    # - Cross-doc batch sizes are tuned higher for 64 GB Ascend 910B HBM.
    if args.ple_cpu_offload is None:
        args.ple_cpu_offload = False
    if args.batch_size is None:
        if args.backend == "vllm":
            args.batch_size = 64 if profile.name.startswith("qwen3-8b") else 32
        else:
            args.batch_size = 16 if profile.name.startswith("qwen3-8b") else 8
    if args.chunk_docs is None:
        if args.backend == "vllm":
            args.chunk_docs = 256 if profile.name.startswith("qwen3-8b") else 128
        else:
            args.chunk_docs = 64 if profile.name.startswith("qwen3-8b") else 32
    if args.output_dir is None:
        args.output_dir = str(DEFAULT_OUTPUT_ROOT / f"{profile.name.replace('-', '_')}_schema1115_{args.backend}")
    return args


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="qwen3-8b-v2-ep2",
        help="Model profile (e.g. qwen3-8b-v2-ep2, qwen4-35b, qwen35-9b-ep1, qwen38-27b)",
    )
    parser.add_argument(
        "--backend",
        choices=("hf", "vllm"),
        default="hf",
        help="Inference backend: 'hf' (transformers/PEFT) or 'vllm' (vLLM-Ascend)",
    )
    parser.add_argument(
        "--mode",
        choices=("lora", "base"),
        default="lora",
        help="Adapter mode (default: lora)",
    )
    parser.add_argument(
        "--stage-mode",
        choices=("interleaved", "entities_only", "relations_only"),
        default="interleaved",
        help="Run Stage 1+2 interleaved per chunk (default), or split into entities_only / relations_only",
    )
    parser.add_argument(
        "--stage1-input",
        default=None,
        help="Optional explicit Stage 1 JSONL path when using --stage-mode relations_only",
    )
    parser.add_argument("--input", default=DEFAULT_CORPUS_INPUT, help="Input corpus JSON or JSONL path")
    parser.add_argument("--output-dir", default=None, help="Output directory for shards/ and progress files")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of balanced modulo shards")
    parser.add_argument("--shard-id", type=int, default=0, help="0-based shard index to process")
    parser.add_argument("--limit", type=int, default=None, help="Optional max docs to process in this shard (smoke test)")

    parser.add_argument("--base-model", default=None, help="Local base (or merged) model directory")
    parser.add_argument("--entity-adapter", default=None, help="Local Stage 1 entity LoRA directory")
    parser.add_argument("--relation-adapter", default=None, help="Local Stage 2 relation LoRA directory")

    parser.add_argument(
        "--schema",
        choices=("schema1115", "trained", "v3.1.0"),
        default="schema1115",
        help="Target ontology schema (default: schema1115)",
    )
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default=None)
    parser.add_argument("--entity-variant", default="short_source")
    parser.add_argument("--variant", default="short_canonical")
    parser.add_argument("--short-chars", type=int, default=None)
    parser.add_argument("--window-overlap", type=int, default=None)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=None, help="Windows per forward batch (HF) or max_num_seqs (vLLM)")
    parser.add_argument("--chunk-docs", type=int, default=None, help="Documents grouped per cross-doc macro-chunk")

    parser.add_argument("--device", choices=("auto", "npu", "cuda"), default="auto")
    parser.add_argument("--attn-implementation", choices=("auto", "sdpa", "eager"), default="auto")
    parser.add_argument("--experts-implementation", choices=("auto", "grouped_mm", "eager"), default=None)
    parser.add_argument("--ple-cpu-offload", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--npu-fast-delta-rule", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=None)

    # vLLM-specific options
    parser.add_argument(
        "--vllm-lora-mode",
        choices=("dynamic", "merged", "base"),
        default="dynamic",
        help="vLLM adapter strategy: dynamic LoRA requests (default), pre-merged BF16 weights, or base",
    )
    parser.add_argument("--vllm-tp", type=int, default=None, help="vLLM tensor_parallel_size (default: all visible NPUs)")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--vllm-max-model-len", type=int, default=None)
    parser.add_argument("--vllm-max-num-seqs", type=int, default=None)
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    parser.add_argument(
        "--vllm-enable-expert-parallel",
        action="store_true",
        help="Enable vLLM Expert Parallelism (recommended for MoE models such as Qwen4-35B-A3B on multi-NPU)",
    )
    parser.add_argument(
        "--vllm-engram-cpu-offload",
        action="store_true",
        help="Offload Qwen4 PLE/Engram embedding table to CPU RAM (engram_config={'cpu_offload': True, 'dp_shared_memory': False})",
    )
    parser.add_argument(
        "--vllm-engram-config",
        default=None,
        help="Optional JSON object forwarded to vLLM LLM(engram_config=...)",
    )
    parser.add_argument(
        "--vllm-compilation-config",
        default=None,
        help="Optional JSON object forwarded to vLLM LLM(compilation_config=...), e.g. '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'",
    )
    parser.add_argument(
        "--vllm-additional-config",
        default=None,
        help="Optional JSON object forwarded to vLLM LLM(additional_config=...)",
    )
    parser.add_argument(
        "--vllm-tokenizer-mode",
        default=None,
        help="Optional vLLM tokenizer_mode override (e.g. 'auto' or 'qwen4')",
    )

    # Decoding & parsing policies
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--drop-invalid-records",
        action="store_true",
        help="Drop individual malformed/out-of-schema TSV lines while keeping valid lines in the window",
    )
    parser.add_argument(
        "--strict-stage2-status",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mark doc failed if Stage 2 fails (default: True; use --no-strict-stage2-status to preserve Stage 1 entities)",
    )
    parser.add_argument("--canonicalize-entities", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filter-secondary-language", action=argparse.BooleanOptionalAction, default=True)

    # Persistence & resume
    parser.add_argument("--resume", action="store_true", help="Resume shard from existing JSONL")
    parser.add_argument("--skip-failed", action="store_true", help="When resuming, skip previously failed docs too")
    parser.add_argument("--skip-weight-fingerprint", action="store_true")
    parser.add_argument("--include-text", action="store_true", help="Include full article text in output JSONL")
    parser.add_argument(
        "--include-raw-completions",
        action="store_true",
        help="Include raw Stage 1 / Stage 2 TSV completions in output JSONL",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    apply_corpus_profile_defaults(args)
    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        parser.error(f"Invalid --shard-id {args.shard_id} for --num-shards {args.num_shards}")
    if args.window_overlap >= args.short_chars:
        parser.error("--window-overlap must be strictly less than --short-chars")
    run_corpus_shard(args)


if __name__ == "__main__":
    main()
