#!/usr/bin/env python3
"""Run Qwen3.8-27B KG40 pilot inference (Stage 1 entity LoRA + Stage 2 native base model).

Self-contained under ``benchmarks/kg40_qwen38_27b_pilot/`` so existing benchmark
directories (``benchmarks/inference``, ``benchmarks/predictions``, ``benchmarks/result``)
are never modified.

Default behavior:
- Schema: ``v3.1.0`` (``schemas/v3.1.0/schema1026.xlsx``)
- Stage 1 (entities): trained ``Qwen3.8-27B`` entity LoRA
- Stage 2 (relations): native ``Qwen3.8-27B`` base model via ``disable_adapter()``
  with auditable format sanitization and per-line fault tolerance
- Preserves Stage 1 entities even if a Stage 2 native-model window fails
- Atomic per-document checkpointing and safe ``--resume``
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

PILOT_DIR = Path(__file__).resolve().parent
ROOT = PILOT_DIR.parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(PILOT_DIR))

from framework.evaluate import _records
from framework.formats import FORMAT, read_json
from framework.semantic import semantic_mentions
from kg_agent.source import SourceRouter
from semantic import protocol as base_protocol
from semantic import runtime
from semantic.data import sha

from pilot_protocol import (
    DEFAULT_V310_WORKBOOK,
    PilotSemanticProtocol,
    load_pilot_schema,
    run_pilot_document,
)
from qwen38_npu_generator import Qwen38PilotGenerator, STAGE2_MODES

DEFAULT_INPUT = str(ROOT / "benchmarks" / "datasets" / "kg_40" / "dhy_pilot.json")
DEFAULT_BASE_MODEL = os.environ.get(
    "QWEN38_BASE_MODEL",
    "/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B",
)
DEFAULT_ENTITY_ADAPTER = str(
    ROOT / "outputs" / "qwen38_27b_schema1115_two_stage" / "entities"
)
DEFAULT_PREDICTIONS_DIR = PILOT_DIR / "predictions"

_MODE_STEM = {
    "base": "kg40_qwen38_27b_ent_lora_rel_base",
    "skip": "kg40_qwen38_27b_ent_lora_only",
    "adapter": "kg40_qwen38_27b_two_stage_lora",
}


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


def resolve_output_stem(stage2_mode: str, run_suffix: str | None = None) -> str:
    base = _MODE_STEM[stage2_mode]
    suffix = _normalize_suffix(run_suffix)
    return f"{base}_{suffix}" if suffix else base


def _resolve_paths(args) -> tuple[Path, Path]:
    output_arg = getattr(args, "output", None)
    run_dir_arg = getattr(args, "run_dir", None)
    if output_arg and run_dir_arg:
        return Path(output_arg), Path(run_dir_arg)
    if output_arg:
        out_path = Path(output_arg)
        return out_path, out_path.with_name(f"{out_path.stem}_run")
    if run_dir_arg:
        run_dir = Path(run_dir_arg)
        return run_dir / "predictions.json", run_dir
    stem = resolve_output_stem(getattr(args, "stage2_mode", "base"), getattr(args, "run_suffix", None))
    out_path = DEFAULT_PREDICTIONS_DIR / f"{stem}.json"
    return out_path, out_path.with_name(f"{out_path.stem}_run")


def _drop_invalid_policies(args) -> tuple[bool, bool]:
    if getattr(args, "strict_records", False):
        return False, False
    if getattr(args, "drop_invalid_records", False):
        return True, True
    schema_name = getattr(args, "schema", "v3.1.0")
    stage2_mode = getattr(args, "stage2_mode", "base")
    # Cross-schema v3.1.0 inference drops out-of-v3.1.0 lines (e.g. Schema 1115 labels) while auditing them.
    drop_entities = schema_name != "schema1115"
    # Native base model (stage2_mode='base') always defaults to tolerant per-line relation parsing.
    drop_relations = (schema_name != "schema1115") or (stage2_mode == "base")
    return drop_entities, drop_relations


def load_generator(args) -> Qwen38PilotGenerator:
    """Validate entity (and optional relation) adapter manifests and load Qwen3.8-27B."""
    entity_receipt = read_json(Path(args.entity_adapter) / "training_manifest.json")
    runtime.entity_strategy_contract(
        args.entity_variant,
        entity_receipt,
        short_chars=args.short_chars,
        overlap=args.window_overlap,
    )
    if args.stage2_mode == "adapter":
        if not args.relation_adapter:
            raise ValueError("--stage2-mode adapter requires --relation-adapter")
        rel_receipt = read_json(Path(args.relation_adapter) / "training_manifest.json")
        trained_variant = rel_receipt.get("variant")
        if trained_variant != args.variant:
            raise ValueError(
                f"Relation adapter was trained for {trained_variant!r}, "
                f"but inference requested {args.variant!r}"
            )

    return Qwen38PilotGenerator(
        args.base_model,
        args.entity_adapter,
        args.relation_adapter if args.stage2_mode == "adapter" else None,
        stage2_mode=args.stage2_mode,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=getattr(args, "device", "auto"),
        attn_implementation=getattr(args, "attn_implementation", "auto"),
        npu_fast_delta_rule=bool(getattr(args, "npu_fast_delta_rule", True)),
        do_sample=bool(getattr(args, "do_sample", False)),
        temperature=getattr(args, "temperature", None),
        top_p=getattr(args, "top_p", None),
        seed=getattr(args, "seed", None),
        require_protocol_sha256=None,
        verify_weight_fingerprint=not getattr(args, "skip_weight_fingerprint", False),
    )


def _aggregate_dropped_summary(records_meta: list[dict[str, Any]]) -> dict[str, Any]:
    by_stage = Counter()
    by_reason = Counter()
    unknown_entities = Counter()
    unknown_relations = Counter()
    sanitization = Counter()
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
    return {
        "total_dropped_records": sum(by_stage.values()),
        "by_stage": dict(by_stage),
        "by_reason": dict(by_reason),
        "unknown_entity_types": dict(unknown_entities.most_common()),
        "unknown_or_wrong_source_relations": dict(unknown_relations.most_common()),
        "base_output_sanitization": dict(sanitization),
    }


def _build_prediction_payload(
    dataset: dict[str, Any],
    args,
    schema_spec,
    drop_entities: bool,
    drop_relations: bool,
    ordered_doc_ids: list[str],
    records_by_id: dict[str, dict[str, Any]],
    generator=None,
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

    runtime_info = (
        {
            "device_info": deepcopy(getattr(generator, "device_info", None)),
            "sdpa_verification": deepcopy(getattr(generator, "sdpa_verification", None)),
            "delta_rule_verification": deepcopy(getattr(generator, "delta_rule_verification", None)),
            "weight_verification": deepcopy(getattr(generator, "weight_verification", None)),
        }
        if generator is not None
        else deepcopy(previous_runtime_info)
        or {
            "device_info": None,
            "sdpa_verification": None,
            "delta_rule_verification": None,
            "weight_verification": None,
        }
    )

    return {
        "format": FORMAT,
        "dataset_id": dataset.get("dataset_id"),
        "kind": "prediction",
        "tasks": tasks,
        "model": "benchmarks/kg40_qwen38_27b_pilot/run_pilot.py",
        "schema_version": schema_spec.name,
        "schema": schema_spec.summary(),
        "model_parameters": {
            "base_model": args.base_model,
            "entity_adapter": args.entity_adapter,
            "relation_adapter": args.relation_adapter if args.stage2_mode == "adapter" else None,
            "stage2_mode": args.stage2_mode,
            "schema": schema_spec.name,
            "schema_workbook": (
                str(getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK))
                if schema_spec.name == "v3.1.0"
                else None
            ),
            "drop_invalid_entity_records": drop_entities,
            "drop_invalid_relation_records": drop_relations,
            "strict_stage2_status": bool(getattr(args, "strict_stage2_status", False)),
            "variant": args.variant,
            "entity_variant": args.entity_variant,
            "short_chars": args.short_chars,
            "window_overlap": args.window_overlap,
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "timeout_seconds": args.timeout_seconds,
            "device": getattr(args, "device", "auto"),
            "attn_implementation": getattr(args, "attn_implementation", "auto"),
            "npu_fast_delta_rule": bool(getattr(args, "npu_fast_delta_rule", True)),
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


def run_benchmark(dataset: dict[str, Any], args, *, generator_factory=load_generator) -> dict[str, Any]:
    records = _records(dataset, "reference")
    limit = getattr(args, "limit", None)
    if limit is not None:
        records = dict(list(records.items())[:limit])
    for doc_id, record in records.items():
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"input {doc_id}: a nonempty text field is required")

    schema_name = getattr(args, "schema", "v3.1.0")
    schema_workbook = getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK)
    schema_spec = load_pilot_schema(schema_name, workbook_path=schema_workbook)
    pilot_protocol = PilotSemanticProtocol(schema_spec)
    drop_entities, drop_relations = _drop_invalid_policies(args)

    output_path, run_dir = _resolve_paths(args)
    resume = bool(getattr(args, "resume", False))
    skip_failed = bool(getattr(args, "skip_failed", False))

    sources_dir = run_dir / "sources"
    traces_dir = run_dir / "traces"
    records_dir = run_dir / "records"
    progress_path = run_dir / "progress.json"

    ordered_doc_ids = list(records.keys())
    existing_records: dict[str, dict[str, Any]] = {}
    previous_runtime_info: dict[str, Any] | None = None

    if resume and run_dir.exists():
        if progress_path.is_file():
            prev = read_json(progress_path)
            previous_runtime_info = prev.get("runtime_info")
            for key, current in (
                ("schema", schema_spec.name),
                ("stage2_mode", args.stage2_mode),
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

    pending_ids = [doc_id for doc_id in ordered_doc_ids if doc_id not in existing_records]
    router = SourceRouter()
    need_model = any(
        router.route(records[doc_id]["text"]).source_type != "structured_icd"
        for doc_id in pending_ids
    )
    generator = None
    if need_model:
        if not all((args.base_model, args.entity_adapter)):
            raise ValueError("Free-text input requires --base-model and --entity-adapter")
        if args.stage2_mode == "adapter" and not args.relation_adapter:
            raise ValueError("--stage2-mode adapter requires --relation-adapter")
        print(
            f"Loading Qwen3.8-27B ({args.base_model}) + entity LoRA ({args.entity_adapter}) "
            f"[stage2_mode={args.stage2_mode}, schema={schema_spec.name}, "
            f"window={args.short_chars}/{args.window_overlap}, device={getattr(args, 'device', 'auto')}]...",
            flush=True,
        )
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
                "schema": schema_spec.name,
                "schema_source": schema_spec.source,
                "stage2_mode": args.stage2_mode,
                "variant": args.variant,
                "entity_variant": args.entity_variant,
                "short_chars": args.short_chars,
                "window_overlap": args.window_overlap,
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
            doc_result = run_pilot_document(
                text,
                metadata,
                generator,
                pilot_protocol,
                stage2_mode=args.stage2_mode,
                variant=args.variant,
                entity_variant=args.entity_variant,
                short_chars=args.short_chars,
                window_overlap=args.window_overlap,
                deadline=deadline,
                drop_invalid_entity_records=drop_entities,
                drop_invalid_relation_records=drop_relations,
                strict_stage2_status=bool(getattr(args, "strict_stage2_status", False)),
            )
            doc_trace = doc_result["trace"]
            complete = doc_trace.get("document_status_complete") is True
            entity_complete = doc_trace.get("entity_complete") is True
            relation_status = doc_trace.get("relation_status", "unknown")
            filtered_graph = doc_result["filtered_graph"]
            trace_payload = {
                "output_contract": doc_result["output_contract"],
                "schema_version": schema_spec.name,
                "stage2_mode": args.stage2_mode,
                "document_id": doc_id,
                "status": "complete" if complete else "failed",
                "entity_status": "complete" if entity_complete else "failed",
                "relation_status": relation_status,
                "source_type": doc_result["source_type"],
                "source_text_sha256": sha(text),
                "adapter_receipts": deepcopy(getattr(generator, "receipts", {})),
                "adapter_weight_verification": deepcopy(getattr(generator, "weight_verification", {})),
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
                "output_contract": base_protocol.CONTRACT,
                "schema_version": schema_spec.name,
                "stage2_mode": args.stage2_mode,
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
        print(
            f"[{index}/{len(ordered_doc_ids)}] {doc_id}: status={entry['status']} "
            f"(ent_stage={entry['entity_status']}, rel_stage={entry['relation_status']}, "
            f"entities={ent_n}, relations={rel_n}, dropped={drop_n}, {elapsed:.1f}s)",
            flush=True,
        )

    return result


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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="medicalner-benchmark-v1 JSON; only each record's id and text are used",
    )
    parser.add_argument(
        "--output",
        help="Main predictions JSON path (default: benchmarks/kg40_qwen38_27b_pilot/predictions/<mode>[_<suffix>].json)",
    )
    parser.add_argument(
        "--run-suffix",
        help="Optional suffix (e.g. run2, ep1) appended to default output filename and run-dir",
    )
    parser.add_argument(
        "--run-dir",
        help="Directory for sources, per-document traces, and resume checkpoints (default: <output_stem>_run)",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="Local Qwen3.8-27B base model directory",
    )
    parser.add_argument(
        "--entity-adapter",
        default=DEFAULT_ENTITY_ADAPTER,
        help="Local Qwen3.8-27B entity LoRA directory (containing training_manifest.json)",
    )
    parser.add_argument(
        "--relation-adapter",
        default=None,
        help="Optional relation LoRA directory (only used when --stage2-mode adapter)",
    )
    parser.add_argument(
        "--stage2-mode",
        choices=STAGE2_MODES,
        default="base",
        help="Stage 2 relation mode: 'base' (native Qwen3.8-27B, default), 'skip' (entities only), or 'adapter'",
    )
    parser.add_argument(
        "--skip-relations",
        action="store_true",
        help="Shorthand for --stage2-mode skip (run Stage 1 entity LoRA only)",
    )
    parser.add_argument(
        "--schema",
        choices=("v3.1.0", "schema1115"),
        default="v3.1.0",
        help="Target inference schema for prompts and validation (default: v3.1.0)",
    )
    parser.add_argument(
        "--schema-workbook",
        default=str(DEFAULT_V310_WORKBOOK),
        help="Excel workbook for v3.1.0 schema (default: schemas/v3.1.0/schema1026.xlsx)",
    )
    parser.add_argument("--entity-variant", choices=runtime.ENTITY_VARIANTS, default="short_source")
    parser.add_argument(
        "--variant", choices=("full_source", "short_source", "short_canonical"), default="short_canonical"
    )
    parser.add_argument("--short-chars", type=positive_int, default=3200)
    parser.add_argument("--window-overlap", type=non_negative_int, default=600)
    parser.add_argument("--max-input-tokens", type=positive_int, default=8192)
    parser.add_argument("--max-new-tokens", type=positive_int, default=4096)
    parser.add_argument("--batch-size", type=positive_int, default=2, help="Maximum windows per generation batch")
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
        "--npu-fast-delta-rule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="On Ascend NPU, patch Qwen3.5/3.8 Gated DeltaNet solve_triangular with exact NPU matmuls (default: True)",
    )
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--seed", type=int)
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
        action="store_true",
        help="Mark whole document failed if any Stage 2 relation window fails (default preserves Stage 1 entities)",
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

    if args.skip_relations:
        args.stage2_mode = "skip"
    if args.strict_records and args.drop_invalid_records:
        parser.error("Cannot combine --strict-records and --drop-invalid-records")
    if args.short_chars < 32:
        parser.error("--short-chars must be at least 32")
    if args.window_overlap >= args.short_chars:
        parser.error("--window-overlap must be strictly less than --short-chars")
    if args.timeout_seconds is not None and not 0 < args.timeout_seconds < float("inf"):
        parser.error("--timeout-seconds must be finite and positive")

    try:
        run_benchmark(read_json(args.input), args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Inference could not start or finish: {exc}\n")


if __name__ == "__main__":
    main()
