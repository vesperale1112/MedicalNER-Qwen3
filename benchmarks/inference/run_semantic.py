#!/usr/bin/env python3
"""Run the two-stage semantic MedicalNER-Qwen3 LoRA model on a benchmark dataset.

Supports Ascend NPU (``torch_npu``) and CUDA, Schema v3.1.0 (default) or original
trained schema, single-file predictions output under ``benchmarks/predictions/``
with sidecar traces/progress directory, and safe ``--resume`` after interruption.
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

from npu_generator import SemanticModelGenerator
from schema_protocol import (
    DEFAULT_V310_WORKBOOK,
    SchemaSemanticProtocol,
    load_schema,
    run_document_with_schema,
)

DEFAULT_INPUT = str(ROOT / "benchmarks" / "datasets" / "kg_40" / "dhy_pilot.json")
DEFAULT_OUTPUT = str(ROOT / "benchmarks" / "predictions" / "kg40_medicalner_lora.json")
DEFAULT_BASE_MODEL = os.environ.get(
    "QWEN3_BASE_MODEL", "/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3-8B"
)
DEFAULT_ENTITY_ADAPTER = str(
    ROOT / "models" / "medicalner-lora" / "adapters" / "entity_short_complete_lr1e4_r16_e2"
)
DEFAULT_RELATION_ADAPTER = str(
    ROOT / "models" / "medicalner-lora" / "adapters" / "relation_short_canonical_complete_lr1e4_r16_e2"
)


def _atomic_write_json(path: Path, value: dict) -> None:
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


def _resolve_paths(args) -> tuple[Path, Path]:
    """Resolve (predictions_file, run_dir) supporting --output, --run-dir, and --run-suffix."""
    output_arg = getattr(args, "output", None)
    run_dir_arg = getattr(args, "run_dir", None)
    suffix = _normalize_suffix(getattr(args, "run_suffix", None))
    if output_arg and run_dir_arg:
        return Path(output_arg), Path(run_dir_arg)
    if output_arg:
        out_path = Path(output_arg)
        return out_path, out_path.with_name(f"{out_path.stem}_run")
    if run_dir_arg:
        run_dir = Path(run_dir_arg)
        return run_dir / "predictions.json", run_dir
    base_out = Path(DEFAULT_OUTPUT)
    out_path = base_out.with_name(f"{base_out.stem}_{suffix}{base_out.suffix}") if suffix else base_out
    return out_path, out_path.with_name(f"{out_path.stem}_run")


def _drop_invalid_policy(args) -> bool:
    schema_name = getattr(args, "schema", "v3.1.0")
    if getattr(args, "strict_records", False):
        return False
    if getattr(args, "drop_invalid_records", False):
        return True
    # In cross-schema v3.1.0 inference, keep valid records in completed windows
    # while auditing every dropped out-of-schema line in traces/summary.
    return schema_name != "trained"


def load_generator(args):
    """Validate adapter variants and load Qwen3-8B + two LoRA adapters once."""
    receipts = [
        read_json(Path(path) / "training_manifest.json")
        for path in (args.entity_adapter, args.relation_adapter)
    ]
    runtime.entity_strategy_contract(args.entity_variant, receipts[0], short_chars=args.short_chars)
    trained_variant = receipts[1].get("variant")
    if trained_variant != args.variant:
        raise ValueError(
            f"Relation adapter was trained for {trained_variant!r}, "
            f"but inference requested {args.variant!r}"
        )

    require_protocol_sha = None
    if getattr(args, "schema", "v3.1.0") == "trained":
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
        args.entity_adapter,
        args.relation_adapter,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        device=getattr(args, "device", "auto"),
        attn_implementation=getattr(args, "attn_implementation", "auto"),
        do_sample=bool(getattr(args, "do_sample", False)),
        temperature=getattr(args, "temperature", None),
        top_p=getattr(args, "top_p", None),
        seed=getattr(args, "seed", None),
        require_protocol_sha256=require_protocol_sha,
        verify_weight_fingerprint=not getattr(args, "skip_weight_fingerprint", False),
    )


def _aggregate_dropped_summary(records_meta: list[dict]) -> dict:
    by_stage = Counter()
    by_reason = Counter()
    unknown_entities = Counter()
    unknown_relations = Counter()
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
    return {
        "total_dropped_records": sum(by_stage.values()),
        "by_stage": dict(by_stage),
        "by_reason": dict(by_reason),
        "unknown_entity_types": dict(unknown_entities.most_common()),
        "unknown_or_wrong_source_relations": dict(unknown_relations.most_common()),
    }


def _build_prediction_payload(
    dataset: dict,
    args,
    schema_spec,
    drop_invalid: bool,
    ordered_doc_ids: list[str],
    records_by_id: dict[str, dict],
    generator=None,
    previous_runtime_info: dict | None = None,
) -> dict:
    output_records = []
    ner_unavailable = []
    total_entities = 0
    total_relations = 0
    complete_count = 0
    failed_count = 0
    for doc_id in ordered_doc_ids:
        if doc_id not in records_by_id:
            continue
        rec = records_by_id[doc_id]
        output_records.append(rec)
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
            "weight_verification": deepcopy(getattr(generator, "weight_verification", None)),
        }
        if generator is not None
        else deepcopy(previous_runtime_info)
        or {"device_info": None, "sdpa_verification": None, "weight_verification": None}
    )

    return {
        "format": FORMAT,
        "dataset_id": dataset.get("dataset_id"),
        "kind": "prediction",
        "tasks": tasks,
        "model": "benchmarks/inference/run_semantic.py",
        "schema_version": schema_spec.name,
        "schema": schema_spec.summary(),
        "model_parameters": {
            "base_model": args.base_model,
            "entity_adapter": args.entity_adapter,
            "relation_adapter": args.relation_adapter,
            "schema": schema_spec.name,
            "schema_workbook": str(getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK))
            if schema_spec.name == "v3.1.0" else None,
            "drop_invalid_records": drop_invalid,
            "variant": args.variant,
            "entity_variant": args.entity_variant,
            "short_chars": args.short_chars,
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "timeout_seconds": args.timeout_seconds,
            "device": getattr(args, "device", "auto"),
            "attn_implementation": getattr(args, "attn_implementation", "auto"),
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
            "total_entities": total_entities,
            "total_relations": total_relations,
        },
        "dropped_schema_records_summary": dropped_summary,
        "records": clean_records,
    }


def run_benchmark(dataset: dict, args, *, generator_factory=load_generator) -> dict:
    records = _records(dataset, "reference")
    limit = getattr(args, "limit", None)
    if limit is not None:
        records = dict(list(records.items())[:limit])
    for doc_id, record in records.items():
        if not isinstance(record.get("text"), str) or not record["text"].strip():
            raise ValueError(f"input {doc_id}: a nonempty text field is required")

    schema_name = getattr(args, "schema", "v3.1.0")
    schema_workbook = getattr(args, "schema_workbook", DEFAULT_V310_WORKBOOK)
    schema_spec = load_schema(schema_name, workbook_path=schema_workbook)
    schema_protocol = SchemaSemanticProtocol(schema_spec)
    drop_invalid = _drop_invalid_policy(args)

    output_path, run_dir = _resolve_paths(args)
    resume = bool(getattr(args, "resume", False))
    skip_failed = bool(getattr(args, "skip_failed", False))

    sources_dir = run_dir / "sources"
    traces_dir = run_dir / "traces"
    records_dir = run_dir / "records"
    progress_path = run_dir / "progress.json"

    ordered_doc_ids = list(records.keys())
    existing_records: dict[str, dict] = {}
    previous_runtime_info: dict | None = None

    if resume and run_dir.exists():
        if progress_path.is_file():
            prev = read_json(progress_path)
            previous_runtime_info = prev.get("runtime_info")
            prev_schema = prev.get("schema")
            if prev_schema and prev_schema != schema_spec.name:
                raise ValueError(
                    f"Cannot --resume run_dir {run_dir}: schema mismatch "
                    f"(existing={prev_schema!r}, requested={schema_spec.name!r})"
                )
            prev_variant = prev.get("variant")
            prev_ent_variant = prev.get("entity_variant")
            if (prev_variant and prev_variant != args.variant) or (
                prev_ent_variant and prev_ent_variant != args.entity_variant
            ):
                raise ValueError(
                    f"Cannot --resume run_dir {run_dir}: variant mismatch "
                    f"(existing={prev_ent_variant}/{prev_variant}, "
                    f"requested={args.entity_variant}/{args.variant})"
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
        if not all((args.base_model, args.entity_adapter, args.relation_adapter)):
            raise ValueError(
                "Free-text input requires --base-model, --entity-adapter and --relation-adapter"
            )
        print(
            f"Loading base model ({args.base_model}) and two LoRA adapters "
            f"[schema={schema_spec.name}, device={getattr(args, 'device', 'auto')}]...",
            flush=True,
        )
        generator = generator_factory(args)

    run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    sources_dir.mkdir(mode=0o700, exist_ok=True)
    traces_dir.mkdir(mode=0o700, exist_ok=True)
    records_dir.mkdir(mode=0o700, exist_ok=True)

    def persist_state() -> dict:
        payload = _build_prediction_payload(
            dataset, args, schema_spec, drop_invalid, ordered_doc_ids, existing_records,
            generator, previous_runtime_info=previous_runtime_info,
        )
        _atomic_write_json(output_path, payload)
        if output_path.resolve() != (run_dir / "predictions.json").resolve():
            _atomic_write_json(run_dir / "predictions.json", payload)
        _atomic_write_json(progress_path, {
            "dataset_id": dataset.get("dataset_id"),
            "output_path": str(output_path),
            "schema": schema_spec.name,
            "schema_source": schema_spec.source,
            "variant": args.variant,
            "entity_variant": args.entity_variant,
            "short_chars": args.short_chars,
            "decoding": {
                "do_sample": bool(getattr(args, "do_sample", False)),
                "temperature": getattr(args, "temperature", None) if getattr(args, "do_sample", False) else None,
                "top_p": getattr(args, "top_p", None) if getattr(args, "do_sample", False) else None,
                "seed": getattr(args, "seed", None),
            },
            "runtime_info": payload["runtime_info"],
            "total_documents": len(ordered_doc_ids),
            "completed_ids": [
                doc_id for doc_id in ordered_doc_ids
                if doc_id in existing_records and existing_records[doc_id].get("status") == "complete"
            ],
            "failed_ids": [
                doc_id for doc_id in ordered_doc_ids
                if doc_id in existing_records and existing_records[doc_id].get("status") != "complete"
            ],
            "remaining_ids": [doc_id for doc_id in ordered_doc_ids if doc_id not in existing_records],
            "updated_unix": time.time(),
        })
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
                deadline=deadline,
                drop_invalid_records=drop_invalid,
            )
            complete = doc_result["trace"].get("generation_complete") is True
            filtered_graph = doc_result["filtered_graph"]
            trace_payload = {
                "output_contract": doc_result["output_contract"],
                "schema_version": schema_spec.name,
                "document_id": doc_id,
                "status": "complete" if complete else "failed",
                "source_type": doc_result["source_type"],
                "source_text_sha256": sha(text),
                "adapter_receipts": deepcopy(getattr(generator, "receipts", {})),
                "adapter_weight_verification": deepcopy(getattr(generator, "weight_verification", {})),
                "result": doc_result,
                "exception": None,
            }
            error_msg = None if complete else (
                doc_result["trace"].get("error") or "incomplete_generation_or_invalid_semantic_records"
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            complete = False
            filtered_graph = None
            error_msg = f"{type(exc).__name__}: {exc}"
            trace_payload = {
                "output_contract": protocol.CONTRACT,
                "schema_version": schema_spec.name,
                "document_id": doc_id,
                "status": "failed",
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
            if isinstance(trace_payload.get("result"), dict) else None
        )
        entry = {
            "id": doc_id,
            "text": text,
            "text_sha256": sha(text),
            "status": "complete" if complete else "failed",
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
            f"[{index}/{len(ordered_doc_ids)}] {doc_id}: {entry['status']} "
            f"(entities={ent_n}, relations={rel_n}, dropped={drop_n}, {elapsed:.1f}s)",
            flush=True,
        )

    return result


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help="medicalner-benchmark-v1 JSON; only each record's id and text are used",
    )
    parser.add_argument(
        "--output",
        help="Main predictions JSON path (default: benchmarks/predictions/kg40_medicalner_lora[_<suffix>].json)",
    )
    parser.add_argument(
        "--run-suffix",
        help="Optional suffix (e.g. run2, run3) appended to default output filename and run-dir",
    )
    parser.add_argument(
        "--run-dir",
        help="Directory for sources, per-document traces, and resume checkpoints (default: <output_stem>_run)",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="Local Qwen3-8B base model directory",
    )
    parser.add_argument(
        "--entity-adapter",
        default=DEFAULT_ENTITY_ADAPTER,
        help="Local semantic entity LoRA directory (containing training_manifest.json)",
    )
    parser.add_argument(
        "--relation-adapter",
        default=DEFAULT_RELATION_ADAPTER,
        help="Local semantic relation LoRA directory (containing training_manifest.json)",
    )
    parser.add_argument(
        "--schema",
        choices=("v3.1.0", "trained"),
        default="v3.1.0",
        help="Target inference schema for prompts and validation (default: v3.1.0)",
    )
    parser.add_argument(
        "--schema-workbook",
        default=str(DEFAULT_V310_WORKBOOK),
        help="Excel workbook for v3.1.0 schema (default: schemas/v3.1.0/schema1026.xlsx)",
    )
    parser.add_argument("--entity-variant", choices=runtime.ENTITY_VARIANTS, default="short_source")
    parser.add_argument("--variant", choices=("full_source", "short_source", "short_canonical"), default="short_canonical")
    parser.add_argument("--short-chars", type=positive_int, default=2400)
    parser.add_argument("--max-input-tokens", type=positive_int, default=8192)
    parser.add_argument("--max-new-tokens", type=positive_int, default=4096)
    parser.add_argument("--batch-size", type=positive_int, default=4, help="Maximum windows per generation batch")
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
        "--do-sample",
        action="store_true",
        help="Enable stochastic sampling instead of greedy decoding (useful for multi-run consistency comparison)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature when --do-sample is set (default: 0.6)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="Nucleus sampling top-p when --do-sample is set (default: 0.9)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional random seed for reproducible sampled runs (e.g. 42, 102, 203)",
    )
    parser.add_argument(
        "--strict-records",
        action="store_true",
        help="Fail an entire window if any single emitted line is out-of-schema or malformed",
    )
    parser.add_argument(
        "--drop-invalid-records",
        action="store_true",
        help="Keep valid lines in completed windows and log/drop invalid lines (default on for v3.1.0)",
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
    args = parser.parse_args(argv)

    if args.strict_records and args.drop_invalid_records:
        parser.error("Cannot combine --strict-records and --drop-invalid-records")
    if args.short_chars < 32:
        parser.error("--short-chars must be at least 32")
    if args.timeout_seconds is not None and not 0 < args.timeout_seconds < float("inf"):
        parser.error("--timeout-seconds must be finite and positive")

    try:
        run_benchmark(read_json(args.input), args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Inference could not start or finish: {exc}\n")


if __name__ == "__main__":
    main()
