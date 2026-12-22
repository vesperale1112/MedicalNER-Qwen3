#!/usr/bin/env python3
"""Merge sharded corpus KG extraction JSONL files and compute corpus-wide KG statistics.

Reads all ``shards/shard_*_of_*.jsonl`` files under ``--run-dir``, deduplicates by document
``id`` (preferring the latest ``complete`` record if a doc was retried during ``--resume``),
sorts deterministically by numeric ``index`` (or string ``id``), writes a unified
``merged_predictions.jsonl``, and produces ``merged_summary.json`` with full entity-type,
relation-label, completion, and failure diagnostics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any


def _sort_key(rec: dict[str, Any]) -> tuple[int, int | str]:
    idx = rec.get("index")
    if type(idx) is int:
        return (0, idx)
    raw_id = str(rec.get("id", ""))
    if raw_id.isdigit():
        return (0, int(raw_id))
    return (1, raw_id)


def merge_shards(
    run_dir: Path,
    *,
    output_jsonl: Path | None = None,
    summary_json: Path | None = None,
    shard_glob: str = "shard_*_of_*.jsonl",
) -> dict[str, Any]:
    shards_dir = run_dir / "shards"
    shard_files = sorted(
        p for p in shards_dir.glob(shard_glob) if not p.name.endswith(".stage1.jsonl")
    )
    if not shard_files:
        raise FileNotFoundError(f"No shard JSONL files matching {shard_glob!r} in {shards_dir}")

    records_by_id: dict[str, dict[str, Any]] = {}
    raw_lines = 0
    bad_lines = 0

    for sf in shard_files:
        with sf.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                raw_lines += 1
                try:
                    rec = json.loads(s)
                    doc_id = str(rec["id"])
                except Exception:
                    bad_lines += 1
                    continue
                prev = records_by_id.get(doc_id)
                if prev is None:
                    records_by_id[doc_id] = rec
                else:
                    # Prefer complete over failed; otherwise prefer newer line
                    if prev.get("status") != "complete" or rec.get("status") == "complete":
                        records_by_id[doc_id] = rec

    ordered = sorted(records_by_id.values(), key=_sort_key)

    out_jsonl = output_jsonl or (run_dir / "merged_predictions.jsonl")
    out_summary = summary_json or (run_dir / "merged_summary.json")

    status_counts: Counter[str] = Counter()
    entity_status_counts: Counter[str] = Counter()
    relation_status_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    entity_label_counts: Counter[str] = Counter()
    relation_label_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    total_entities = 0
    total_relations = 0
    unique_entities: set[tuple[str, str]] = set()
    unique_triples: set[tuple[str, str, str, str, str]] = set()

    tmp_jsonl = out_jsonl.with_name(f".{out_jsonl.name}.tmp.{os.getpid()}")
    with tmp_jsonl.open("w", encoding="utf-8", newline="\n") as out_handle:
        for rec in ordered:
            out_handle.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            st = str(rec.get("status") or "unknown")
            status_counts[st] += 1
            entity_status_counts[str(rec.get("entity_status") or "unknown")] += 1
            relation_status_counts[str(rec.get("relation_status") or "unknown")] += 1
            if rec.get("source"):
                source_counts[str(rec["source"])] += 1
            if rec.get("rescreen_decision"):
                decision_counts[str(rec["rescreen_decision"])] += 1
            if st != "complete" and rec.get("error"):
                error_counts[str(rec["error"])[:120]] += 1
            graph = rec.get("graph")
            if isinstance(graph, dict):
                ents = graph.get("entities") or []
                rels = graph.get("relations") or []
                total_entities += len(ents)
                total_relations += len(rels)
                by_id = {}
                for e in ents:
                    lbl = str(e.get("label") or "")
                    name = str(e.get("name") or "")
                    entity_label_counts[lbl] += 1
                    unique_entities.add((lbl, name.casefold()))
                    by_id[e.get("id")] = (lbl, name.casefold())
                for r in rels:
                    rlbl = str(r.get("relation") or "")
                    relation_label_counts[rlbl] += 1
                    src = by_id.get(r.get("source"))
                    tgt = by_id.get(r.get("target"))
                    if src and tgt:
                        unique_triples.add((src[0], src[1], rlbl, tgt[0], tgt[1]))
        out_handle.flush()
        os.fsync(out_handle.fileno())
    os.replace(tmp_jsonl, out_jsonl)

    summary: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "merged_jsonl": str(out_jsonl),
        "shard_files_merged": [sf.name for sf in shard_files],
        "raw_lines_read": raw_lines,
        "malformed_lines_skipped": bad_lines,
        "unique_documents": len(ordered),
        "status_counts": dict(sorted(status_counts.items())),
        "entity_status_counts": dict(sorted(entity_status_counts.items())),
        "relation_status_counts": dict(sorted(relation_status_counts.items())),
        "completion_rate": round(status_counts["complete"] / len(ordered), 6) if ordered else 0.0,
        "by_source": dict(sorted(source_counts.items())),
        "by_rescreen_decision": dict(sorted(decision_counts.items())),
        "total_entity_instances": total_entities,
        "total_relation_instances": total_relations,
        "unique_entity_nodes": len(unique_entities),
        "unique_relation_triples": len(unique_triples),
        "avg_entities_per_complete_doc": (
            round(total_entities / status_counts["complete"], 2) if status_counts["complete"] else 0.0
        ),
        "avg_relations_per_complete_doc": (
            round(total_relations / status_counts["complete"], 2) if status_counts["complete"] else 0.0
        ),
        "entity_label_distribution": dict(entity_label_counts.most_common()),
        "relation_label_distribution": dict(relation_label_counts.most_common()),
        "top_errors": dict(error_counts.most_common(20)),
    }
    tmp_sum = out_summary.with_name(f".{out_summary.name}.tmp.{os.getpid()}")
    tmp_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_sum, out_summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Output directory containing shards/")
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()
    merge_shards(args.run_dir, output_jsonl=args.output_jsonl, summary_json=args.summary_json)


if __name__ == "__main__":
    main()
