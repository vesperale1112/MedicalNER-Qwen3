#!/usr/bin/env python3
"""Run two-stage semantic MedicalNER inference on KG40 (Qwen3-8B / Qwen3.8-27B / Qwen4-35B-A3B).

Supports Ascend NPU (``torch_npu``) and CUDA, Schema v3.1.0 (default) or Schema 1115 / trained,
single-model LoRA (``--mode lora``), pure base model comparison (``--mode base``), or serial
LoRA + Base on a single loaded model (``--mode both`` via ``disable_adapter()``), with atomic
per-document checkpointing and safe ``--resume`` under ``benchmarks/predictions/``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(INFERENCE_DIR))

from framework.evaluate import _records
from framework.formats import FORMAT, read_json
from framework.semantic import semantic_mentions
from kg_agent.source import SourceRouter
from semantic import protocol, runtime
from semantic.data import sha

from model_profiles import (
    ADAPTER_MODES,
    DEFAULT_INPUT,
    DEFAULT_PREDICTIONS_DIR,
    MODEL_PROFILES,
    RUN_MODES,
    get_profile,
    resolve_profile_name,
)
from npu_generator import SemanticModelGenerator
from schema_protocol import (
    DEFAULT_V310_WORKBOOK,
    PROMPT_STYLES,
    SchemaSemanticProtocol,
    load_schema,
    run_document_with_schema,
)

# Legacy default constants preserved for backward compatibility with existing callers/tests.
DEFAULT_OUTPUT = str(DEFAULT_PREDICTIONS_DIR / "kg40_medicalner_lora.json")
DEFAULT_BASE_MODEL = os.environ.get(
    "QWEN3_BASE_MODEL", MODEL_PROFILES["qwen3-8b"].base_model
)
DEFAULT_ENTITY_ADAPTER = MODEL_PROFILES["qwen3-8b"].entity_adapter
DEFAULT_RELATION_ADAPTER = MODEL_PROFILES["qwen3-8b"].relation_adapter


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


def _normalize_suffix(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = raw.strip().lstrip("_-")
    if not cleaned:
        return ""
    if any(ch in cleaned for ch in ("/", "\\", "..", " ")):
        raise ValueError(f"Invalid --run-suffix {raw!r}: avoid spaces, slashes, or '..'")
    return cleaned


def resolve_output_stem(
    profile_name: str | None,
    adapter_mode: str = "lora",
    run_suffix: str | None = None,
) -> str:
    profile = get_profile(profile_name)
    base_stem = profile.output_stem(adapter_mode)
    suffix = _normalize_suffix(run_suffix)
    return f"{base_stem}_{suffix}" if suffix else base_stem


def _resolve_paths(args, *, adapter_mode: str | None = None) -> tuple[Path, Path]:
    """Resolve ``(predictions_file, run_dir)`` for a single adapter mode (``lora`` or ``base``)."""
    mode = adapter_mode or getattr(args, "adapter_mode", None) or "lora"
    if mode not in ADAPTER_MODES:
        raise ValueError(f"Single-run path resolution requires adapter_mode in {ADAPTER_MODES}, got {mode!r}")

    output_arg = getattr(args, f"{mode}_output", None) or getattr(args, "output", None)
    run_dir_arg = getattr(args, f"{mode}_run_dir", None) or getattr(args, "run_dir", None)
    if output_arg and run_dir_arg:
        return Path(output_arg), Path(run_dir_arg)
    if output_arg:
        out_path = Path(output_arg)
        return out_path, out_path.with_name(f"{out_path.stem}_run")
    if run_dir_arg:
        run_dir = Path(run_dir_arg)
        return run_dir / "predictions.json", run_dir

    profile_name = getattr(args, "profile", None) or "qwen3-8b"
    stem = resolve_output_stem(profile_name, mode, getattr(args, "run_suffix", None))
    out_path = DEFAULT_PREDICTIONS_DIR / f"{stem}.json"
    return out_path, out_path.with_name(f"{out_path.stem}_run")


def _drop_invalid_policies(args, *, adapter_mode: str = "lora") -> tuple[bool, bool]:
    schema_name = getattr(args, "schema", "v3.1.0")
    if getattr(args, "strict_records", False):
        return False, False
    if getattr(args, "drop_invalid_records", False):
        return True, True
    if adapter_mode == "base":
        # Pure base models use tolerant per-line filtering on both stages (audited in traces/summary).
        return True, True
    # Cross-schema v3.1.0 inference drops out-of-v3.1.0 lines while auditing every dropped record.
    cross_schema = schema_name not in ("trained", "schema1115")
    return cross_schema, cross_schema


def _drop_invalid_policy(args) -> bool:
    """Backward-compatible helper returning entity/relation drop flag for LoRA mode."""
    ent, rel = _drop_invalid_policies(args, adapter_mode=getattr(args, "adapter_mode", "lora"))
    return bool(ent and rel)


def _resolve_strict_stage2(args, *, adapter_mode: str = "lora") -> bool:
    override = getattr(args, "strict_stage2_status", None)
    if override is not None:
        return bool(override)
    # LoRA runs require both stages to finish cleanly; base runs preserve Stage 1 entities if Stage 2 fails.
    return adapter_mode == "lora"


def _resolve_window_overlap(args) -> int:
    short_chars = int(getattr(args, "short_chars", 2400))
    overlap = getattr(args, "window_overlap", None)
    if overlap is None:
        return min(400, short_chars // 4)
    return int(overlap)


def _resolve_prompt_style(args) -> str:
    style = getattr(args, "prompt_style", None)
    if style:
        return str(style)
    return get_profile(getattr(args, "profile", None)).prompt_style


def load_generator(args, *, load_adapters: bool | None = None) -> SemanticModelGenerator:
    """Validate adapter variants (if loading adapters) and load the base model once."""
    profile_name = getattr(args, "profile", None) or "qwen3-8b"
    profile = get_profile(profile_name)

    if load_adapters is None:
        mode = getattr(args, "mode", None) or getattr(args, "adapter_mode", None) or "lora"
        load_adapters = mode in ("lora", "both")

    require_protocol_sha = None
    entity_adapter = getattr(args, "entity_adapter", None) if load_adapters else None
    relation_adapter = getattr(args, "relation_adapter", None) if load_adapters else None

    if load_adapters:
        if not entity_adapter or not relation_adapter:
            raise ValueError("LoRA mode requires both --entity-adapter and --relation-adapter")
        receipts = [
            read_json(Path(path) / "training_manifest.json")
            for path in (entity_adapter, relation_adapter)
        ]
        overlap = _resolve_window_overlap(args)
        runtime.entity_strategy_contract(
            args.entity_variant,
            receipts[0],
            short_chars=args.short_chars,
            overlap=overlap,
        )
        trained_variant = receipts[1].get("variant")
        if trained_variant != args.variant:
            raise ValueError(
                f"Relation adapter was trained for {trained_variant!r}, "
                f"but inference requested {args.variant!r}"
            )

        if getattr(args, "schema", "v3.1.0") in ("trained", "schema1115") and profile.name == "qwen3-8b":
            raw_protocol = Path(protocol.__file__).read_bytes()
            lf_protocol = raw_protocol.replace(b"\r\n", b"\n")
            raw_digest = runtime.sha(raw_protocol)
            lf_digest = runtime.sha(lf_protocol)
            if lf_protocol != raw_protocol and all(
                receipt.get("protocol_sha256") == lf_digest for receipt in receipts
            ):
                require_protocol_sha = lf_digest
            else:
                require_protocol_sha = raw_digest

    return SemanticModelGenerator(
        args.base_model,
        entity_adapter,
        relation_adapter,
        model_profile=profile.name,
        load_adapters=load_adapters,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=getattr(args, "device", "auto"),
        attn_implementation=getattr(args, "attn_implementation", "auto"),
        experts_implementation=getattr(args, "experts_implementation", None),
        ple_cpu_offload=getattr(args, "ple_cpu_offload", None),
        npu_fast_delta_rule=getattr(args, "npu_fast_delta_rule", None),
        trust_remote_code=getattr(args, "trust_remote_code", None),
        do_sample=bool(getattr(args, "do_sample", False)),
        temperature=getattr(args, "temperature", None),
        top_p=getattr(args, "top_p", None),
        seed=getattr(args, "seed", None),
        require_protocol_sha256=require_protocol_sha,
        verify_weight_fingerprint=not getattr(args, "skip_weight_fingerprint", False),
    )


def _aggregate_dropped_summary(records_meta: list[dict[str, Any]]) -> dict[str, Any]:
    by_stage = Counter()
    by_reason = Counter()
    unknown_entities = Counter()
    unknown_relations = Counter()
    sanitization = Counter()
    sanitization_by_stage: dict[str, Counter[str]] = {}
    for row in records_meta:
        dropped = row.get("dropped_records") or {}
        for k, v in (dropped.get("by_stage") or {}).items():
            by_stage[k] += v
        for k, v in (dropped.get("by_reason") or {}).items():
            by_reason[k] += v
        for k, v in (dropped.get("unknown_entity_types") or {}).items():
            unknown_entities[k] += v
        for k, v in (dropped.get("unknown_or_wrong_source_relations") or {}).items():
            unknown_relations[k] += v
        for k, v in (dropped.get("base_output_sanitization") or {}).items():
            sanitization[k] += v
        for st, counts in (dropped.get("base_output_sanitization_by_stage") or {}).items():
            st_counter = sanitization_by_stage.setdefault(st, Counter())
            for k, v in counts.items():
                st_counter[k] += v
    summary: dict[str, Any] = {
        "total_dropped_records": sum(by_stage.values()),
        "by_stage": dict(by_stage),
        "by_reason": dict(by_reason),
        "unknown_entity_types": dict(unknown_entities.most_common()),
        "unknown_or_wrong_source_relations": dict(unknown_relations.most_common()),
    }
    if sanitization or sanitization_by_stage:
        summary["base_output_sanitization"] = dict(sanitization)
        summary["base_output_sanitization_by_stage"] = {
            st: dict(cnt) for st, cnt in sanitization_by_stage.items() if cnt
        }
    return summary


def _build_prediction_payload(
    dataset: dict[str, Any],
    args,
    schema_spec,
    drop_entities: bool,
    drop_relations: bool,
    ordered_doc_ids: list[str],
    records_by_id: dict[str, dict[str, Any]],
    generator=None,
    *,
    adapter_mode: str = "lora",
    prompt_style: str = "legacy",
    window_overlap: int = 400,
    strict_stage2: bool = True,
    previous_runtime_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_records = []
    ner_unavailable = []
    total_entities = 0
    total_relations = 0
    complete_count = 0
    failed_count = 0
    entity_complete_count = 0
    relation_status_counts: Counter[str] = Counter()

    for doc_id in ordered_doc_ids:
        if doc_id not in records_by_id:
            continue
        rec = records_by_id[doc_id]
        output_records.append(rec)
        if rec.get("entity_status") == "complete":
            entity_complete_count += 1
        rel_st = rec.get("relation_status")
        if rel_st:
            relation_status_counts[rel_st] += 1
        if rec.get("status") == "complete" and isinstance(rec.get("graph"), dict):
            complete_count += 1
            total_entities += len(rec["graph"].get("entities", []))
            total_relations += len(rec["graph"].get("relations", []))
            if not rec.get("ner_available", False):
                ner_unavailable.append(doc_id)
        else:
            failed_count += 1

    tasks = ["graph", "ner"] if (complete_count > 0 and not ner_unavailable) else ["graph"]
    dropped_summary = _aggregate_dropped_summary(output_records)

    clean_records = []
    for rec in output_records:
        item = {k: v for k, v in rec.items() if k not in ("ner_available", "text_sha256")}
        clean_records.append(item)

    if generator is not None:
        runtime_info: dict[str, Any] = {
            "device_info": deepcopy(getattr(generator, "device_info", None)),
            "sdpa_verification": deepcopy(getattr(generator, "sdpa_verification", None)),
            "weight_verification": (
                deepcopy(getattr(generator, "weight_verification", None))
                if adapter_mode == "lora"
                else {
                    "entities": {"mode": "base", "adapter_active": False},
                    "relations": {"mode": "base", "adapter_active": False},
                }
            ),
        }
        delta_info = getattr(generator, "delta_rule_verification", None)
        if delta_info is not None:
            runtime_info["delta_rule_verification"] = deepcopy(delta_info)
        ple_info = getattr(generator, "ple_offload_report", None)
        if ple_info is not None:
            runtime_info["ple_offload_report"] = deepcopy(ple_info)
        enc_info = getattr(generator, "prompt_encoding_info", None)
        if enc_info is not None:
            runtime_info["prompt_encoding_info"] = deepcopy(enc_info)
    else:
        runtime_info = deepcopy(previous_runtime_info) or {
            "device_info": None,
            "sdpa_verification": None,
            "weight_verification": None,
        }

    profile_name = getattr(args, "profile", None) or "qwen3-8b"
    profile = get_profile(profile_name)

    return {
        "format": FORMAT,
        "dataset_id": dataset.get("dataset_id"),
        "kind": "prediction",
        "tasks": tasks,
        "model": "benchmarks/inference/run_semantic.py",
        "profile": profile.name,
        "display_name": f"{profile.display_name} ({'LoRA' if adapter_mode == 'lora' else 'Base'})",
        "adapter_mode": adapter_mode,
        "schema_version": schema_spec.name,
        "schema": schema_spec.summary(),
        "model_parameters": {
            "profile": profile.name,
            "adapter_mode": adapter_mode,
            "enable_thinking": False,
            "prompt_style": prompt_style,
            "base_model": args.base_model,
            "entity_adapter": args.entity_adapter if adapter_mode == "lora" else None,
            "relation_adapter": args.relation_adapter if adapter_mode == "lora" else None,
            "schema": schema_spec.name,
            "schema_workbook": (
                str(getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK))
                if schema_spec.name == "v3.1.0"
                else None
            ),
            "drop_invalid_records": bool(drop_entities and drop_relations),
            "drop_invalid_entity_records": bool(drop_entities),
            "drop_invalid_relation_records": bool(drop_relations),
            "sanitize_base_output": adapter_mode == "base",
            "strict_stage2_status": bool(strict_stage2),
            "canonicalize_entities": bool(getattr(args, "canonicalize_entities", True)),
            "filter_secondary_language": (
                bool(getattr(args, "filter_secondary_language", True))
                if bool(getattr(args, "canonicalize_entities", True))
                else False
            ),
            "variant": args.variant,
            "entity_variant": args.entity_variant,
            "short_chars": args.short_chars,
            "window_overlap": window_overlap,
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "timeout_seconds": args.timeout_seconds,
            "device": getattr(args, "device", "auto"),
            "attn_implementation": getattr(args, "attn_implementation", "auto"),
            "experts_implementation": getattr(args, "experts_implementation", None),
            "ple_cpu_offload": getattr(args, "ple_cpu_offload", None),
            "npu_fast_delta_rule": getattr(args, "npu_fast_delta_rule", None),
            "run_suffix": _normalize_suffix(getattr(args, "run_suffix", None)) or None,
            "do_sample": bool(getattr(args, "do_sample", False)),
            "temperature": getattr(args, "temperature", None) if getattr(args, "do_sample", False) else None,
            "top_p": getattr(args, "top_p", None) if getattr(args, "do_sample", False) else None,
            "seed": getattr(args, "seed", None),
        },
        "runtime_info": runtime_info,
        "mention_policy": "Entity-stage body anchors, including all matching source occurrences.",
        "ner_unavailable_documents": ner_unavailable,
        "summary": {
            "total_documents": len(ordered_doc_ids),
            "processed_documents": len(output_records),
            "complete_documents": complete_count,
            "failed_documents": failed_count,
            "entity_complete_documents": entity_complete_count,
            "relation_status_counts": dict(relation_status_counts),
            "total_entities": total_entities,
            "total_relations": total_relations,
        },
        "dropped_schema_records_summary": dropped_summary,
        "records": clean_records,
    }


def _prepare_resume_state(
    records: dict[str, dict[str, Any]],
    ordered_doc_ids: list[str],
    args,
    schema_spec,
    *,
    adapter_mode: str,
    prompt_style: str,
    output_path: Path,
    run_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    resume = bool(getattr(args, "resume", False))
    skip_failed = bool(getattr(args, "skip_failed", False))
    records_dir = run_dir / "records"
    progress_path = run_dir / "progress.json"

    existing_records: dict[str, dict[str, Any]] = {}
    previous_runtime_info: dict[str, Any] | None = None

    if resume and run_dir.exists():
        if progress_path.is_file():
            prev = read_json(progress_path)
            previous_runtime_info = prev.get("runtime_info")
            for key, current in (
                ("schema", schema_spec.name),
                ("adapter_mode", adapter_mode),
                ("prompt_style", prompt_style),
                ("variant", args.variant),
                ("entity_variant", args.entity_variant),
            ):
                prev_val = prev.get(key)
                if prev_val and prev_val != current:
                    raise ValueError(
                        f"Cannot --resume run_dir {run_dir}: {key} mismatch "
                        f"(existing={prev_val!r}, requested={current!r})"
                    )
            prev_decoding = prev.get("decoding")
            cur_decoding = {
                "do_sample": bool(getattr(args, "do_sample", False)),
                "temperature": getattr(args, "temperature", None) if getattr(args, "do_sample", False) else None,
                "top_p": getattr(args, "top_p", None) if getattr(args, "do_sample", False) else None,
                "seed": getattr(args, "seed", None),
            }
            if prev_decoding is not None and prev_decoding != cur_decoding:
                raise ValueError(
                    f"Cannot --resume run_dir {run_dir}: decoding mismatch "
                    f"(existing={prev_decoding}, requested={cur_decoding})"
                )
            prev_canon = prev.get("canonicalize_entities")
            cur_canon = bool(getattr(args, "canonicalize_entities", True))
            if prev_canon is not None and bool(prev_canon) != cur_canon:
                raise ValueError(
                    f"Cannot --resume run_dir {run_dir}: canonicalize_entities mismatch "
                    f"(existing={prev_canon!r}, requested={cur_canon!r})"
                )
        for index, doc_id in enumerate(ordered_doc_ids, 1):
            rec_file = records_dir / f"{index:05d}.json"
            if not rec_file.is_file():
                continue
            saved = read_json(rec_file)
            if saved.get("id") != doc_id:
                raise ValueError(
                    f"Cannot --resume: cached record {rec_file} has id={saved.get('id')!r}, "
                    f"expected {doc_id!r}"
                )
            if saved.get("text_sha256") != sha(records[doc_id]["text"]):
                raise ValueError(f"Cannot --resume: source text changed for document {doc_id!r}")
            if saved.get("status") == "complete" or skip_failed:
                existing_records[doc_id] = saved
        print(
            f"Resuming run in {run_dir}: {len(existing_records)}/{len(ordered_doc_ids)} "
            f"documents already cached.",
            flush=True,
        )
    else:
        if run_dir.exists():
            raise FileExistsError(
                f"Run directory already exists: {run_dir} (pass --resume to continue an interrupted run)"
            )
        if output_path.exists() and output_path.parent != run_dir:
            raise FileExistsError(
                f"Output prediction file already exists: {output_path} "
                "(pass --resume or choose a new --output path)"
            )
    return existing_records, previous_runtime_info


def run_benchmark(
    dataset: dict[str, Any],
    args,
    *,
    generator_factory=load_generator,
    generator=None,
    adapter_mode: str | None = None,
) -> dict[str, Any]:
    """Run a single adapter mode (``lora`` or ``base``) across the dataset."""
    records = _records(dataset, "reference")
    limit = getattr(args, "limit", None)
    if limit is not None:
        records = dict(list(records.items())[:limit])
    for doc_id, record in records.items():
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"input {doc_id}: a nonempty text field is required")

    mode = adapter_mode or getattr(args, "adapter_mode", None) or (
        getattr(args, "mode", None) if getattr(args, "mode", None) in ADAPTER_MODES else "lora"
    )
    if mode not in ADAPTER_MODES:
        raise ValueError(f"run_benchmark requires adapter_mode in {ADAPTER_MODES}, got {mode!r}")

    schema_name = getattr(args, "schema", "v3.1.0")
    schema_workbook = getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK)
    schema_spec = load_schema(schema_name, workbook_path=schema_workbook)
    prompt_style = _resolve_prompt_style(args)
    window_overlap = _resolve_window_overlap(args)
    schema_protocol = SchemaSemanticProtocol(schema_spec, prompt_style=prompt_style)
    drop_entities, drop_relations = _drop_invalid_policies(args, adapter_mode=mode)
    strict_stage2 = _resolve_strict_stage2(args, adapter_mode=mode)
    canonicalize_entities = bool(getattr(args, "canonicalize_entities", True))
    filter_secondary_language = bool(getattr(args, "filter_secondary_language", True))

    output_path, run_dir = _resolve_paths(args, adapter_mode=mode)
    sources_dir = run_dir / "sources"
    traces_dir = run_dir / "traces"
    records_dir = run_dir / "records"
    progress_path = run_dir / "progress.json"

    ordered_doc_ids = list(records.keys())
    existing_records, previous_runtime_info = _prepare_resume_state(
        records,
        ordered_doc_ids,
        args,
        schema_spec,
        adapter_mode=mode,
        prompt_style=prompt_style,
        output_path=output_path,
        run_dir=run_dir,
    )

    pending_ids = [doc_id for doc_id in ordered_doc_ids if doc_id not in existing_records]
    router = SourceRouter()
    need_model = any(
        router.route(records[doc_id]["text"]).source_type != "structured_icd"
        for doc_id in pending_ids
    )
    if need_model and generator is None:
        if mode == "lora":
            if not all((args.base_model, args.entity_adapter, args.relation_adapter)):
                raise ValueError(
                    "Free-text LoRA input requires --base-model, --entity-adapter and --relation-adapter"
                )
            print(
                f"Loading base model ({args.base_model}) and two LoRA adapters "
                f"[profile={getattr(args, 'profile', 'qwen3-8b')}, schema={schema_spec.name}, "
                f"device={getattr(args, 'device', 'auto')}]...",
                flush=True,
            )
        else:
            if not args.base_model:
                raise ValueError("Free-text base-model input requires --base-model")
            print(
                f"Loading pure base model ({args.base_model}) without LoRA adapters "
                f"[profile={getattr(args, 'profile', 'qwen3-8b')}, schema={schema_spec.name}, "
                f"device={getattr(args, 'device', 'auto')}]...",
                flush=True,
            )
        if generator_factory is load_generator:
            generator = load_generator(args, load_adapters=(mode == "lora"))
        else:
            generator = generator_factory(args)

    run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    sources_dir.mkdir(mode=0o700, exist_ok=True)
    traces_dir.mkdir(mode=0o700, exist_ok=True)
    records_dir.mkdir(mode=0o700, exist_ok=True)

    def persist_state() -> dict[str, Any]:
        payload = _build_prediction_payload(
            dataset,
            args,
            schema_spec,
            drop_entities,
            drop_relations,
            ordered_doc_ids,
            existing_records,
            generator,
            adapter_mode=mode,
            prompt_style=prompt_style,
            window_overlap=window_overlap,
            strict_stage2=strict_stage2,
            previous_runtime_info=previous_runtime_info,
        )
        _atomic_write_json(output_path, payload)
        if output_path.resolve() != (run_dir / "predictions.json").resolve():
            _atomic_write_json(run_dir / "predictions.json", payload)
        _atomic_write_json(
            progress_path,
            {
                "dataset_id": dataset.get("dataset_id"),
                "output_path": str(output_path),
                "profile": getattr(args, "profile", None) or "qwen3-8b",
                "adapter_mode": mode,
                "prompt_style": prompt_style,
                "schema": schema_spec.name,
                "schema_source": schema_spec.source,
                "variant": args.variant,
                "entity_variant": args.entity_variant,
                "short_chars": args.short_chars,
                "window_overlap": window_overlap,
                "canonicalize_entities": canonicalize_entities,
                "filter_secondary_language": filter_secondary_language if canonicalize_entities else False,
                "decoding": {
                    "do_sample": bool(getattr(args, "do_sample", False)),
                    "temperature": getattr(args, "temperature", None) if getattr(args, "do_sample", False) else None,
                    "top_p": getattr(args, "top_p", None) if getattr(args, "do_sample", False) else None,
                    "seed": getattr(args, "seed", None),
                },
                "runtime_info": payload["runtime_info"],
                "total_documents": len(ordered_doc_ids),
                "completed_ids": [
                    doc_id
                    for doc_id in ordered_doc_ids
                    if doc_id in existing_records and existing_records[doc_id].get("status") == "complete"
                ],
                "failed_ids": [
                    doc_id
                    for doc_id in ordered_doc_ids
                    if doc_id in existing_records and existing_records[doc_id].get("status") != "complete"
                ],
                "remaining_ids": [doc_id for doc_id in ordered_doc_ids if doc_id not in existing_records],
                "updated_unix": time.time(),
            },
        )
        return payload

    result = persist_state()

    for index, doc_id in enumerate(ordered_doc_ids, 1):
        if doc_id in existing_records:
            continue
        record = records[doc_id]
        text = record["text"]
        source_path = sources_dir / f"{index:05d}.txt"
        trace_path = traces_dir / f"{index:05d}.json"
        record_cache_path = records_dir / f"{index:05d}.json"
        source_path.write_bytes(text.encode("utf-8"))

        started = time.monotonic()
        deadline = (started + args.timeout_seconds) if args.timeout_seconds else None
        routed = router.route(text)
        metadata = {"source_type": routed.source_type}

        try:
            doc_result = run_document_with_schema(
                text,
                metadata,
                generator,
                schema_protocol,
                variant=args.variant,
                entity_variant=args.entity_variant,
                short_chars=args.short_chars,
                window_overlap=window_overlap,
                deadline=deadline,
                drop_invalid_entity_records=drop_entities,
                drop_invalid_relation_records=drop_relations,
                adapter_mode=mode,
                sanitize_base_entity_output=(mode == "base"),
                sanitize_base_relation_output=(mode == "base"),
                strict_stage2_status=strict_stage2,
                canonicalize_entities=canonicalize_entities,
                filter_secondary_language=filter_secondary_language,
            )
            doc_trace = doc_result["trace"]
            complete = doc_trace.get("document_status_complete") is True
            entity_complete = doc_trace.get("entity_complete") is True
            relation_status = doc_trace.get("relation_status", "unknown")
            filtered_graph = doc_result["filtered_graph"]
            trace_payload = {
                "output_contract": doc_result["output_contract"],
                "schema_version": schema_spec.name,
                "adapter_mode": mode,
                "prompt_style": prompt_style,
                "document_id": doc_id,
                "status": "complete" if complete else "failed",
                "entity_status": "complete" if entity_complete else "failed",
                "relation_status": relation_status,
                "source_type": doc_result["source_type"],
                "source_text_sha256": sha(text),
                "adapter_receipts": deepcopy(getattr(generator, "receipts", {})) if mode == "lora" else {},
                "adapter_weight_verification": (
                    deepcopy(getattr(generator, "weight_verification", {}))
                    if mode == "lora"
                    else {"mode": "base", "adapter_active": False}
                ),
                "result": doc_result,
                "exception": None,
            }
            if complete and doc_trace.get("generation_complete") is True:
                error_msg = None
            elif complete:
                error_msg = f"stage2_relation_{relation_status}_entities_preserved"
            else:
                error_msg = doc_trace.get("error") or "incomplete_generation_or_invalid_semantic_records"
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            complete = False
            entity_complete = False
            relation_status = "failed"
            filtered_graph = None
            error_msg = f"{type(exc).__name__}: {exc}"
            trace_payload = {
                "output_contract": protocol.CONTRACT,
                "schema_version": schema_spec.name,
                "adapter_mode": mode,
                "prompt_style": prompt_style,
                "document_id": doc_id,
                "status": "failed",
                "entity_status": "failed",
                "relation_status": "failed",
                "source_type": routed.source_type,
                "source_text_sha256": sha(text),
                "result": None,
                "exception": {"type": type(exc).__name__, "message": str(exc)},
            }

        _atomic_write_json(trace_path, trace_payload)
        elapsed = time.monotonic() - started

        graph = filtered_graph if complete else None
        ner_available = False
        if complete and graph is not None:
            annotated = semantic_mentions(graph, trace_payload)
            if annotated is not None:
                graph = annotated
                ner_available = True

        dropped = (
            trace_payload["result"]["trace"].get("dropped_records")
            if isinstance(trace_payload.get("result"), dict)
            else None
        )
        entry = {
            "id": doc_id,
            "text": text,
            "text_sha256": sha(text),
            "status": "complete" if complete else "failed",
            "entity_status": "complete" if entity_complete else "failed",
            "relation_status": relation_status,
            "graph": graph,
            "ner_available": ner_available,
            "error": error_msg,
            "seconds": round(elapsed, 3),
            "source_type": trace_payload["source_type"],
            "dropped_records": dropped,
            "trace_file": str(trace_path),
        }
        _atomic_write_json(record_cache_path, entry)
        existing_records[doc_id] = entry
        result = persist_state()

        ent_n = len(graph["entities"]) if isinstance(graph, dict) else 0
        rel_n = len(graph["relations"]) if isinstance(graph, dict) else 0
        drop_n = (dropped or {}).get("total_dropped_records", 0)
        err_suffix = f", err={error_msg}" if entry["status"] != "complete" and error_msg else ""
        print(
            f"[{mode} {index}/{len(ordered_doc_ids)}] {doc_id}: {entry['status']} "
            f"(ent={ent_n}, rel={rel_n}, rel_stage={entry['relation_status']}, "
            f"dropped={drop_n}, {elapsed:.1f}s{err_suffix})",
            flush=True,
        )

    return result


def run_multi_mode_benchmark(
    dataset: dict[str, Any],
    args,
    *,
    generator_factory=load_generator,
) -> dict[str, dict[str, Any]]:
    """Run ``lora`` and ``base`` serially while loading the base model at most ONCE."""
    records = _records(dataset, "reference")
    limit = getattr(args, "limit", None)
    if limit is not None:
        records = dict(list(records.items())[:limit])
    ordered_doc_ids = list(records.keys())
    schema_spec = load_schema(
        getattr(args, "schema", "v3.1.0"),
        workbook_path=getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK),
    )
    prompt_style = _resolve_prompt_style(args)
    router = SourceRouter()

    # Check pending free-text work across BOTH modes before deciding whether to load LoRAs / base.
    pending_free_text: dict[str, bool] = {}
    for mode in ("lora", "base"):
        out_path, run_dir = _resolve_paths(args, adapter_mode=mode)
        existing, _ = _prepare_resume_state(
            records,
            ordered_doc_ids,
            args,
            schema_spec,
            adapter_mode=mode,
            prompt_style=prompt_style,
            output_path=out_path,
            run_dir=run_dir,
        )
        pending_ids = [doc_id for doc_id in ordered_doc_ids if doc_id not in existing]
        pending_free_text[mode] = any(
            router.route(records[doc_id]["text"]).source_type != "structured_icd"
            for doc_id in pending_ids
        )

    shared_generator = None
    if pending_free_text["lora"] or pending_free_text["base"]:
        need_adapters = pending_free_text["lora"]
        print(
            f"=== Shared Model Load for serial LoRA + Base "
            f"[profile={getattr(args, 'profile', 'qwen3-8b')}, "
            f"load_adapters={need_adapters}, pending={pending_free_text}] ===",
            flush=True,
        )
        if generator_factory is load_generator:
            shared_generator = load_generator(args, load_adapters=need_adapters)
        else:
            shared_generator = generator_factory(args)

    results: dict[str, dict[str, Any]] = {}
    for mode in ("lora", "base"):
        print(f"===== Starting {getattr(args, 'profile', 'qwen3-8b')} [{mode.upper()}] Pass =====", flush=True)
        results[mode] = run_benchmark(
            dataset,
            args,
            generator_factory=generator_factory,
            generator=shared_generator,
            adapter_mode=mode,
        )
        if shared_generator is not None and hasattr(shared_generator, "clear_cache"):
            shared_generator.clear_cache()
    return results


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def apply_profile_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Fill unspecified arguments from the selected model profile."""
    profile_name = resolve_profile_name(getattr(args, "profile", None))
    profile = get_profile(profile_name)
    args.profile = profile.name

    if getattr(args, "mode", None) is None:
        args.mode = profile.default_mode
    if getattr(args, "base_model", None) is None:
        env_key = {
            "qwen3-8b": "QWEN3_BASE_MODEL",
            "qwen38-27b": "QWEN38_BASE_MODEL",
            "qwen4-35b": "QWEN4_BASE_MODEL",
        }.get(profile.name, "")
        args.base_model = os.environ.get(env_key, profile.base_model) if env_key else profile.base_model
    if getattr(args, "entity_adapter", None) is None:
        args.entity_adapter = profile.entity_adapter
    if getattr(args, "relation_adapter", None) is None:
        args.relation_adapter = profile.relation_adapter
    if getattr(args, "prompt_style", None) is None:
        args.prompt_style = profile.prompt_style
    if getattr(args, "short_chars", None) is None:
        args.short_chars = profile.short_chars
    if getattr(args, "window_overlap", None) is None:
        args.window_overlap = profile.window_overlap
    if getattr(args, "batch_size", None) is None:
        args.batch_size = profile.batch_size
    if getattr(args, "experts_implementation", None) is None:
        args.experts_implementation = profile.experts_implementation
    if getattr(args, "ple_cpu_offload", None) is None:
        args.ple_cpu_offload = profile.ple_cpu_offload
    if getattr(args, "npu_fast_delta_rule", None) is None:
        args.npu_fast_delta_rule = profile.npu_fast_delta_rule
    if getattr(args, "trust_remote_code", None) is None:
        args.trust_remote_code = profile.trust_remote_code
    return args


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="qwen3-8b",
        help="Model profile: qwen3-8b (default), qwen38-27b, or qwen4-35b",
    )
    parser.add_argument(
        "--mode",
        choices=RUN_MODES,
        default=None,
        help="Execution mode: 'lora', 'base', or 'both' (serial LoRA + Base sharing one loaded model)",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="medicalner-benchmark-v1 JSON; only each record's id and text are used",
    )
    parser.add_argument(
        "--output",
        help="Main predictions JSON path (for single --mode lora|base runs)",
    )
    parser.add_argument(
        "--run-dir",
        help="Directory for sources, traces, and resume checkpoints (for single --mode lora|base runs)",
    )
    parser.add_argument("--lora-output", help="Predictions JSON path for the LoRA pass in --mode both")
    parser.add_argument("--lora-run-dir", help="Run/checkpoint directory for the LoRA pass in --mode both")
    parser.add_argument("--base-output", help="Predictions JSON path for the Base pass in --mode both")
    parser.add_argument("--base-run-dir", help="Run/checkpoint directory for the Base pass in --mode both")
    parser.add_argument(
        "--run-suffix",
        help="Optional suffix (e.g. run2, ep1, smoke) appended to default output filename and run-dir",
    )
    parser.add_argument("--base-model", default=None, help="Local base model directory")
    parser.add_argument("--entity-adapter", default=None, help="Local entity LoRA directory")
    parser.add_argument("--relation-adapter", default=None, help="Local relation LoRA directory")
    parser.add_argument(
        "--schema",
        choices=("v3.1.0", "schema1115", "trained"),
        default="v3.1.0",
        help="Target inference schema for prompts and validation (default: v3.1.0)",
    )
    parser.add_argument(
        "--schema-workbook",
        default=str(DEFAULT_V310_WORKBOOK),
        help="Excel workbook for v3.1.0 schema (default: schemas/v3.1.0/schema1026.xlsx)",
    )
    parser.add_argument(
        "--prompt-style",
        choices=PROMPT_STYLES,
        default=None,
        help="Prompt header style: 'legacy' (Qwen3-8B) or 'schema1115' (Qwen3.8-27B / Qwen4-35B)",
    )
    parser.add_argument("--entity-variant", choices=runtime.ENTITY_VARIANTS, default="short_source")
    parser.add_argument(
        "--variant",
        choices=("full_source", "short_source", "short_canonical"),
        default="short_canonical",
    )
    parser.add_argument("--short-chars", type=positive_int, default=None)
    parser.add_argument("--window-overlap", type=non_negative_int, default=None)
    parser.add_argument("--max-input-tokens", type=positive_int, default=8192)
    parser.add_argument("--max-new-tokens", type=positive_int, default=4096)
    parser.add_argument("--batch-size", type=positive_int, default=None, help="Maximum windows per batch")
    parser.add_argument("--timeout-seconds", type=float, help="Optional per-document generation deadline")
    parser.add_argument(
        "--device",
        choices=("auto", "npu", "cuda"),
        default="auto",
        help="Accelerator backend (default: auto, prefers Ascend NPU when available)",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "sdpa", "eager"),
        default="auto",
        help="Attention backend (default: auto; on NPU runs SDPA self-test first)",
    )
    parser.add_argument(
        "--experts-implementation",
        choices=("auto", "grouped_mm", "eager"),
        default=None,
        help="MoE experts implementation for Qwen4-35B-A3B (default: grouped_mm on qwen4-35b)",
    )
    parser.add_argument(
        "--ple-cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offload Qwen4 Layer-2 38.15 GiB PLE embedding table to CPU RAM before NPU dispatch",
    )
    parser.add_argument(
        "--npu-fast-delta-rule",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Patch Qwen3.5/3.8 Gated DeltaNet solve_triangular on Ascend NPU",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass trust_remote_code=True when loading tokenizer/model (default: True on qwen4-35b)",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable stochastic sampling instead of greedy decoding (default: greedy)",
    )
    parser.add_argument("--temperature", type=float, help="Sampling temperature when --do-sample is set")
    parser.add_argument("--top-p", type=float, help="Nucleus sampling top-p when --do-sample is set")
    parser.add_argument("--seed", type=int, help="Optional random seed for reproducible sampled runs")
    parser.add_argument(
        "--strict-records",
        action="store_true",
        help="Fail an entire window if any single emitted line is out-of-schema or malformed",
    )
    parser.add_argument(
        "--drop-invalid-records",
        action="store_true",
        help="Keep valid lines in completed windows and log/drop invalid lines",
    )
    parser.add_argument(
        "--strict-stage2-status",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mark whole doc failed if Stage 2 fails (default: True for lora, False for base)",
    )
    parser.add_argument(
        "--canonicalize-entities",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stage 1.5 within-document entity canonicalization before Stage 2 (default: enabled)",
    )
    parser.add_argument(
        "--filter-secondary-language",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter entities grounded only in appended non-English translated abstract sections during Stage 1.5 (default: enabled)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from --run-dir, reusing completed articles and retrying remaining/failed ones",
    )
    parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="When resuming, also skip previously failed documents instead of retrying them",
    )
    parser.add_argument(
        "--skip-weight-fingerprint",
        action="store_true",
        help="Skip bit-exact LoRA SHA256 verification after loading weights",
    )
    parser.add_argument(
        "--limit",
        type=positive_int,
        help="Only run the first N articles (handy for a quick smoke test)",
    )
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        apply_profile_defaults(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.strict_records and args.drop_invalid_records:
        parser.error("Cannot combine --strict-records and --drop-invalid-records")
    if args.short_chars < 32:
        parser.error("--short-chars must be at least 32")
    overlap = _resolve_window_overlap(args)
    if overlap >= args.short_chars:
        parser.error("--window-overlap must be strictly less than --short-chars")
    if args.timeout_seconds is not None and not 0 < args.timeout_seconds < float("inf"):
        parser.error("--timeout-seconds must be finite and positive")
    if args.mode == "both" and (args.output or args.run_dir):
        parser.error(
            "In --mode both, use --lora-output/--base-output (or --run-suffix) instead of single --output/--run-dir"
        )

    try:
        dataset = read_json(args.input)
        if args.mode == "both":
            run_multi_mode_benchmark(dataset, args)
        else:
            run_benchmark(dataset, args, adapter_mode=args.mode)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Inference could not start or finish: {exc}\n")


if __name__ == "__main__":
    main()
