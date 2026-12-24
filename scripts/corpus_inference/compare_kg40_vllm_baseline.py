#!/usr/bin/env python3
"""Compare vLLM-merged KG-40 two-stage predictions against the HF+PEFT LoRA baseline.

Accepts a corpus run directory (containing ``merged_predictions.jsonl`` or
``shards/shard_*_of_*.jsonl``), a ``.jsonl`` file, or a ``medicalner-benchmark-v1``
``.json`` prediction file, and compares every overlapping document against the HF+PEFT
baseline (default: ``benchmarks/predictions/kg40_qwen4_35b_two_stage_lora.json``).

Highlights:
  1. Document-by-document & micro/macro agreement on Stage 1 entities and Stage 2 relations.
  2. Dropped invalid record diagnostics (base Qwen4 drops ~465 invalid relation lines on
     KG-40 whereas fine-tuned LoRA drops 0, giving an instant Stage 2 fidelity signal).
  3. LoRA-vs-Base proximity check against ``kg40_qwen4_35b_base.json`` (if present).
  4. Exact overlapping-subset L1/L2/L3 evaluation against adjudicated gold
     (``benchmarks/examples/kg40_adjudicated_gold_v3.1.json``) using pure-stdlib
     ``benchmarks/framework/evaluate.py``.
  5. Optional export to ``medicalner-benchmark-v1`` JSON for ``evaluate_kg40.py``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_DIR = ROOT / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

DEFAULT_BASELINE = ROOT / "benchmarks" / "predictions" / "kg40_qwen4_35b_two_stage_lora.json"
DEFAULT_BASE_REF = ROOT / "benchmarks" / "predictions" / "kg40_qwen4_35b_base.json"
DEFAULT_GOLD = ROOT / "benchmarks" / "examples" / "kg40_adjudicated_gold_v3.1.json"


def _norm_text(val: Any) -> str:
    return " ".join(str(val or "").strip().split()).casefold()


def _sort_doc_id(doc_id: str) -> tuple[int, int | str]:
    if doc_id.isdigit():
        return (0, int(doc_id))
    return (1, doc_id)


def load_prediction_records(path: str | Path) -> tuple[dict[str, dict[str, Any]], str]:
    """Load prediction records keyed by ``id`` from a run dir, JSONL, or benchmark JSON."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Prediction path not found: {target}")

    files_to_read: list[Path] = []
    source_kind = "json"
    if target.is_dir():
        merged = target / "merged_predictions.jsonl"
        if merged.is_file():
            files_to_read = [merged]
            source_kind = "jsonl"
        else:
            shards_dir = target / "shards"
            shard_files = sorted(
                p for p in shards_dir.glob("shard_*_of_*.jsonl") if not p.name.endswith(".stage1.jsonl")
            )
            if not shard_files:
                raise FileNotFoundError(
                    f"No merged_predictions.jsonl or shard_*_of_*.jsonl found under {target}"
                )
            files_to_read = shard_files
            source_kind = "jsonl"
    elif target.suffix.lower() == ".jsonl":
        files_to_read = [target]
        source_kind = "jsonl"
    else:
        data = json.loads(target.read_text(encoding="utf-8"))
        rows = data.get("records") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError(f"Unsupported prediction JSON structure in {target}")
        by_id: dict[str, dict[str, Any]] = {}
        for rec in rows:
            doc_id = str(rec["id"])
            by_id[doc_id] = rec
        return by_id, f"json:{target}"

    by_id = {}
    for fp in files_to_read:
        with fp.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                doc_id = str(rec["id"])
                prev = by_id.get(doc_id)
                if prev is None or prev.get("status") != "complete" or rec.get("status") == "complete":
                    by_id[doc_id] = rec
    return by_id, f"{source_kind}:{','.join(str(p) for p in files_to_read)}"


def extract_entity_set(record: dict[str, Any]) -> set[tuple[str, str]]:
    graph = record.get("graph")
    if not isinstance(graph, dict):
        return set()
    out: set[tuple[str, str]] = set()
    for ent in graph.get("entities") or []:
        lbl = str(ent.get("label") or "").strip()
        name = _norm_text(ent.get("name"))
        if lbl and name:
            out.add((lbl, name))
    return out


def extract_relation_set(record: dict[str, Any]) -> set[tuple[str, str, str, str, str]]:
    graph = record.get("graph")
    if not isinstance(graph, dict):
        return set()
    ent_by_id: dict[str, tuple[str, str]] = {}
    for ent in graph.get("entities") or []:
        eid = ent.get("id")
        if eid is not None:
            ent_by_id[str(eid)] = (str(ent.get("label") or "").strip(), _norm_text(ent.get("name")))
    out: set[tuple[str, str, str, str, str]] = set()
    for rel in graph.get("relations") or []:
        src = ent_by_id.get(str(rel.get("source")))
        tgt = ent_by_id.get(str(rel.get("target")))
        rlbl = str(rel.get("relation") or "").strip()
        if src and tgt and rlbl:
            out.add((src[0], src[1], rlbl, tgt[0], tgt[1]))
    return out


def _prf(tp: int, pred_total: int, ref_total: int) -> dict[str, Any]:
    precision = (tp / pred_total) if pred_total > 0 else (1.0 if ref_total == 0 else 0.0)
    recall = (tp / ref_total) if ref_total > 0 else (1.0 if pred_total == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "candidate_total": pred_total,
        "reference_total": ref_total,
        "count_ratio": round(pred_total / ref_total, 4) if ref_total > 0 else None,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return (len(a & b) / union) if union > 0 else 1.0


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a and not b:
        return 1.0
    dot = sum(a[k] * b[k] for k in set(a) & set(b))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _extract_dropped_counts(record: dict[str, Any]) -> tuple[int, dict[str, int]]:
    stats = record.get("stats") or {}
    dropped = stats.get("dropped_records")
    if isinstance(dropped, dict):
        total = int(dropped.get("total_dropped_records", 0))
        by_stage = {str(k): int(v) for k, v in (dropped.get("by_stage") or {}).items()}
        return total, by_stage
    return 0, {}


def compare_record_sets(
    candidate_by_id: dict[str, dict[str, Any]],
    reference_by_id: dict[str, dict[str, Any]],
    doc_ids: list[str],
) -> dict[str, Any]:
    """Compute micro/macro entity & relation agreement on ``doc_ids``."""
    ent_tp = ent_cand_tot = ent_ref_tot = 0
    rel_tp = rel_cand_tot = rel_ref_tot = 0
    ent_jaccards: list[float] = []
    rel_jaccards: list[float] = []
    ent_exact_docs = 0
    rel_exact_docs = 0
    docs_with_rel_cand = 0
    docs_with_rel_ref = 0
    cand_ent_labels: Counter[str] = Counter()
    ref_ent_labels: Counter[str] = Counter()
    cand_rel_labels: Counter[str] = Counter()
    ref_rel_labels: Counter[str] = Counter()
    per_doc: list[dict[str, Any]] = []

    for doc_id in doc_ids:
        cand = candidate_by_id[doc_id]
        ref = reference_by_id[doc_id]
        c_ents = extract_entity_set(cand)
        r_ents = extract_entity_set(ref)
        c_rels = extract_relation_set(cand)
        r_rels = extract_relation_set(ref)

        e_inter = len(c_ents & r_ents)
        r_inter = len(c_rels & r_rels)
        ent_tp += e_inter
        ent_cand_tot += len(c_ents)
        ent_ref_tot += len(r_ents)
        rel_tp += r_inter
        rel_cand_tot += len(c_rels)
        rel_ref_tot += len(r_rels)

        e_jacc = _jaccard(c_ents, r_ents)
        r_jacc = _jaccard(c_rels, r_rels)
        ent_jaccards.append(e_jacc)
        rel_jaccards.append(r_jacc)
        if c_ents == r_ents:
            ent_exact_docs += 1
        if c_rels == r_rels:
            rel_exact_docs += 1
        if c_rels:
            docs_with_rel_cand += 1
        if r_rels:
            docs_with_rel_ref += 1

        for lbl, _ in c_ents:
            cand_ent_labels[lbl] += 1
        for lbl, _ in r_ents:
            ref_ent_labels[lbl] += 1
        for _, _, rlbl, _, _ in c_rels:
            cand_rel_labels[rlbl] += 1
        for _, _, rlbl, _, _ in r_rels:
            ref_rel_labels[rlbl] += 1

        dropped_tot, dropped_stage = _extract_dropped_counts(cand)
        e_doc_prf = _prf(e_inter, len(c_ents), len(r_ents))
        r_doc_prf = _prf(r_inter, len(c_rels), len(r_rels))
        per_doc.append({
            "id": doc_id,
            "candidate_status": cand.get("status"),
            "candidate_relation_status": cand.get("relation_status"),
            "baseline_status": ref.get("status"),
            "entities_baseline": len(r_ents),
            "entities_candidate": len(c_ents),
            "entities_overlap": e_inter,
            "entity_f1": e_doc_prf["f1"],
            "entity_jaccard": round(e_jacc, 4),
            "relations_baseline": len(r_rels),
            "relations_candidate": len(c_rels),
            "relations_overlap": r_inter,
            "relation_f1": r_doc_prf["f1"],
            "relation_jaccard": round(r_jacc, 4),
            "candidate_dropped_records": dropped_tot,
            "candidate_dropped_by_stage": dropped_stage,
            "sample_baseline_only_relations": [
                f"{s_l}:{s_n} --[{rl}]--> {t_l}:{t_n}"
                for s_l, s_n, rl, t_l, t_n in sorted(r_rels - c_rels)[:5]
            ],
            "sample_candidate_only_relations": [
                f"{s_l}:{s_n} --[{rl}]--> {t_l}:{t_n}"
                for s_l, s_n, rl, t_l, t_n in sorted(c_rels - r_rels)[:5]
            ],
        })

    n = max(1, len(doc_ids))
    return {
        "compared_documents": len(doc_ids),
        "entities": {
            **_prf(ent_tp, ent_cand_tot, ent_ref_tot),
            "macro_doc_jaccard": round(sum(ent_jaccards) / n, 4),
            "exact_doc_matches": ent_exact_docs,
            "label_distribution_cosine": round(_cosine_counter(cand_ent_labels, ref_ent_labels), 4),
            "candidate_label_counts": dict(cand_ent_labels.most_common()),
            "reference_label_counts": dict(ref_ent_labels.most_common()),
        },
        "relations": {
            **_prf(rel_tp, rel_cand_tot, rel_ref_tot),
            "macro_doc_jaccard": round(sum(rel_jaccards) / n, 4),
            "exact_doc_matches": rel_exact_docs,
            "docs_with_relations_candidate": docs_with_rel_cand,
            "docs_with_relations_reference": docs_with_rel_ref,
            "label_distribution_cosine": round(_cosine_counter(cand_rel_labels, ref_rel_labels), 4),
            "candidate_label_counts": dict(cand_rel_labels.most_common()),
            "reference_label_counts": dict(ref_rel_labels.most_common()),
        },
        "per_doc": per_doc,
    }


def build_benchmark_prediction_payload(
    candidate_by_id: dict[str, dict[str, Any]],
    baseline_by_id: dict[str, dict[str, Any]],
    doc_ids: list[str],
    *,
    display_name: str = "Qwen4-35B-A3B (vLLM Merged LoRA)",
) -> dict[str, Any]:
    """Convert corpus JSONL records into a ``medicalner-benchmark-v1`` payload for ``evaluate_kg40.py``."""
    records: list[dict[str, Any]] = []
    complete_cnt = 0
    ent_complete_cnt = 0
    rel_status_counts: Counter[str] = Counter()
    total_ents = 0
    total_rels = 0
    for doc_id in doc_ids:
        rec = deepcopy(candidate_by_id[doc_id])
        base = baseline_by_id.get(doc_id) or {}
        if not rec.get("text") and base.get("text"):
            rec["text"] = base["text"]
        if rec.get("status") == "complete":
            complete_cnt += 1
        if rec.get("entity_status") == "complete":
            ent_complete_cnt += 1
        rel_status_counts[str(rec.get("relation_status") or "unknown")] += 1
        graph = rec.get("graph") or {}
        total_ents += len(graph.get("entities") or [])
        total_rels += len(graph.get("relations") or [])
        records.append(rec)

    return {
        "format": "medicalner-benchmark-v1",
        "dataset_id": "kg40-dhy-pilot",
        "kind": "prediction",
        "tasks": ["graph", "ner"],
        "model": "scripts/corpus_inference/run_corpus_inference.py (vllm merged)",
        "profile": "qwen4-35b",
        "display_name": display_name,
        "adapter_mode": "lora",
        "schema_version": "v3.1.0",
        "summary": {
            "total_documents": len(records),
            "processed_documents": len(records),
            "complete_documents": complete_cnt,
            "failed_documents": len(records) - complete_cnt,
            "entity_complete_documents": ent_complete_cnt,
            "relation_status_counts": dict(rel_status_counts),
            "total_entities": total_ents,
            "total_relations": total_rels,
        },
        "records": records,
    }


def _evaluate_against_gold_subset(
    gold_path: Path,
    payloads: dict[str, dict[str, Any]],
    doc_ids: list[str],
) -> dict[str, Any] | None:
    if not gold_path.is_file():
        return None
    from framework.evaluate import evaluate
    from framework.formats import read_json

    gold_full = read_json(gold_path)
    id_set = set(doc_ids)
    gold_sub = deepcopy(gold_full)
    gold_sub["records"] = [r for r in gold_full.get("records", []) if str(r.get("id")) in id_set]
    if not gold_sub["records"]:
        return None

    tasks = ["graph", "graph_aligned", "graph_closure"]
    out: dict[str, Any] = {"gold_path": str(gold_path), "gold_documents": len(gold_sub["records"]), "models": {}}
    for label, pred_payload in payloads.items():
        sub_pred = deepcopy(pred_payload)
        sub_pred["records"] = [r for r in pred_payload.get("records", []) if str(r.get("id")) in id_set]
        ev = evaluate(gold_sub, sub_pred, tasks)
        m = ev["metrics"]
        out["models"][label] = {
            "entity_l1_f1": round(m["graph_entity"]["micro"]["f1"], 4),
            "entity_l2_f1": round(m["graph_aligned_entity"]["micro"]["f1"], 4),
            "relation_l1_f1": round(m["graph_relation"]["micro"]["f1"], 4),
            "relation_l2_f1": round(m["graph_aligned_relation"]["micro"]["f1"], 4),
            "relation_l3_f1": round(m["graph_closure_relation"]["micro"]["f1"], 4),
            "relation_tp_l1_l2_l3": [
                m["graph_relation"]["micro"]["tp"],
                m["graph_aligned_relation"]["micro"]["tp"],
                m["graph_closure_relation"]["micro"]["tp"],
            ],
        }
    if "candidate" in out["models"] and "hf_lora_baseline" in out["models"]:
        c = out["models"]["candidate"]
        b = out["models"]["hf_lora_baseline"]
        out["delta_candidate_minus_baseline"] = {
            k: round(c[k] - b[k], 4)
            for k in ("entity_l1_f1", "entity_l2_f1", "relation_l1_f1", "relation_l2_f1", "relation_l3_f1")
        }
    return out


def compare_kg40_runs(
    *,
    candidate_path: str | Path,
    baseline_path: str | Path = DEFAULT_BASELINE,
    base_ref_path: str | Path | None = DEFAULT_BASE_REF,
    gold_path: str | Path | None = DEFAULT_GOLD,
    export_benchmark_json: str | Path | None = None,
) -> dict[str, Any]:
    cand_by_id, cand_src = load_prediction_records(candidate_path)
    base_lora_by_id, lora_src = load_prediction_records(baseline_path)

    overlap_ids = sorted(set(cand_by_id) & set(base_lora_by_id), key=_sort_doc_id)
    if not overlap_ids:
        raise ValueError(
            f"No overlapping document IDs between candidate ({len(cand_by_id)} docs) "
            f"and baseline ({len(base_lora_by_id)} docs)"
        )

    vs_lora = compare_record_sets(cand_by_id, base_lora_by_id, overlap_ids)

    cand_complete = sum(cand_by_id[i].get("status") == "complete" for i in overlap_ids)
    cand_rel_complete = sum(cand_by_id[i].get("relation_status") == "complete" for i in overlap_ids)
    cand_dropped_total = 0
    cand_dropped_by_stage: Counter[str] = Counter()
    for i in overlap_ids:
        dt, ds = _extract_dropped_counts(cand_by_id[i])
        cand_dropped_total += dt
        cand_dropped_by_stage.update(ds)

    vs_base_summary: dict[str, Any] | None = None
    proximity: dict[str, Any] | None = None
    base_ref_by_id: dict[str, dict[str, Any]] | None = None
    if base_ref_path is not None and Path(base_ref_path).is_file():
        base_ref_by_id, _ = load_prediction_records(base_ref_path)
        base_overlap = sorted(set(overlap_ids) & set(base_ref_by_id), key=_sort_doc_id)
        if base_overlap:
            vs_base_raw = compare_record_sets(cand_by_id, base_ref_by_id, base_overlap)
            vs_base_summary = {
                "compared_documents": vs_base_raw["compared_documents"],
                "entity_f1_vs_base": vs_base_raw["entities"]["f1"],
                "relation_f1_vs_base": vs_base_raw["relations"]["f1"],
            }
            proximity = {
                "entity_f1_vs_hf_lora": vs_lora["entities"]["f1"],
                "entity_f1_vs_hf_base": vs_base_raw["entities"]["f1"],
                "stage1_closer_to_lora_than_base": vs_lora["entities"]["f1"] > vs_base_raw["entities"]["f1"],
                "relation_f1_vs_hf_lora": vs_lora["relations"]["f1"],
                "relation_f1_vs_hf_base": vs_base_raw["relations"]["f1"],
                "stage2_closer_to_lora_than_base": vs_lora["relations"]["f1"] > vs_base_raw["relations"]["f1"],
            }

    cand_bench_payload = build_benchmark_prediction_payload(cand_by_id, base_lora_by_id, overlap_ids)
    if export_benchmark_json is not None:
        exp_path = Path(export_benchmark_json)
        exp_path.parent.mkdir(parents=True, exist_ok=True)
        exp_path.write_text(json.dumps(cand_bench_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    gold_eval: dict[str, Any] | None = None
    if gold_path is not None and Path(gold_path).is_file():
        payloads = {
            "candidate": cand_bench_payload,
            "hf_lora_baseline": build_benchmark_prediction_payload(
                base_lora_by_id, base_lora_by_id, overlap_ids, display_name="HF+PEFT LoRA Baseline"
            ),
        }
        if base_ref_by_id is not None:
            payloads["hf_base_reference"] = build_benchmark_prediction_payload(
                base_ref_by_id, base_lora_by_id, overlap_ids, display_name="HF Base Reference"
            )
        gold_eval = _evaluate_against_gold_subset(Path(gold_path), payloads, overlap_ids)

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "candidate_source": cand_src,
        "baseline_source": lora_src,
        "overlap_documents": len(overlap_ids),
        "candidate_total_documents": len(cand_by_id),
        "baseline_total_documents": len(base_lora_by_id),
        "candidate_health": {
            "complete_documents": cand_complete,
            "relation_complete_documents": cand_rel_complete,
            "completion_rate": round(cand_complete / len(overlap_ids), 4),
            "total_dropped_invalid_records": cand_dropped_total,
            "dropped_invalid_by_stage": dict(cand_dropped_by_stage),
        },
        "vs_hf_lora_baseline": {
            "entities": vs_lora["entities"],
            "relations": vs_lora["relations"],
        },
        "vs_hf_base_reference": vs_base_summary,
        "lora_vs_base_proximity": proximity,
        "gold_evaluation": gold_eval,
        "per_doc": sorted(vs_lora["per_doc"], key=lambda r: (r["relation_f1"], r["entity_f1"], r["id"])),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    ent = report["vs_hf_lora_baseline"]["entities"]
    rel = report["vs_hf_lora_baseline"]["relations"]
    health = report["candidate_health"]
    lines = [
        "# KG-40 vLLM Merged LoRA vs HF+PEFT Baseline 对照报告",
        "",
        f"- 生成时间：`{report['created_at']}`",
        f"- Candidate：`{report['candidate_source']}`",
        f"- HF+PEFT Baseline：`{report['baseline_source']}`",
        f"- 重合篇数：**{report['overlap_documents']}**（Candidate 完成 {health['complete_documents']}/{report['overlap_documents']}，Stage 2 complete {health['relation_complete_documents']}/{report['overlap_documents']}，丢弃非法记录 {health['total_dropped_invalid_records']} 条 `{health['dropped_invalid_by_stage']}`）",
        "",
        "## 1. 候选结果 vs HF+PEFT LoRA 基线一致性",
        "",
        "| 阶段 | Baseline 总数 | Candidate 总数 | 数量比 | Micro Precision | Micro Recall | **Micro F1** | Macro Doc Jaccard | 完全一致篇数 | 标签分布余弦 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| Stage 1 实体 | {ent['reference_total']} | {ent['candidate_total']} | "
            f"{ent['count_ratio']} | {ent['precision']:.4f} | {ent['recall']:.4f} | "
            f"**{ent['f1']:.4f}** | {ent['macro_doc_jaccard']:.4f} | "
            f"{ent['exact_doc_matches']}/{report['overlap_documents']} | {ent['label_distribution_cosine']:.4f} |"
        ),
        (
            f"| Stage 2 关系 | {rel['reference_total']} | {rel['candidate_total']} | "
            f"{rel['count_ratio']} | {rel['precision']:.4f} | {rel['recall']:.4f} | "
            f"**{rel['f1']:.4f}** | {rel['macro_doc_jaccard']:.4f} | "
            f"{rel['exact_doc_matches']}/{report['overlap_documents']} | {rel['label_distribution_cosine']:.4f} |"
        ),
        "",
    ]

    prox = report.get("lora_vs_base_proximity")
    if prox:
        lines.extend([
            "## 2. LoRA vs Base 贴近度校验（确认微调权重确实生效）",
            "",
            f"- Stage 1 实体：vs HF-LoRA F1 = **{prox['entity_f1_vs_hf_lora']:.4f}** vs HF-Base F1 = `{prox['entity_f1_vs_hf_base']:.4f}` → `stage1_closer_to_lora_than_base={prox['stage1_closer_to_lora_than_base']}`",
            f"- Stage 2 关系：vs HF-LoRA F1 = **{prox['relation_f1_vs_hf_lora']:.4f}** vs HF-Base F1 = `{prox['relation_f1_vs_hf_base']:.4f}` → `stage2_closer_to_lora_than_base={prox['stage2_closer_to_lora_than_base']}`",
            "",
        ])

    gold = report.get("gold_evaluation")
    if gold and gold.get("models"):
        lines.extend([
            f"## 3. 裁决金标同子集评测（{gold['gold_documents']} 篇）",
            "",
            "| 模型 | Entity L1 F1 | Entity L2 F1 | Relation L1 F1 | Relation L2 F1 | **Relation L3 F1** | Relation TP (L1→L2→L3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for name, vals in gold["models"].items():
            tps = " → ".join(str(x) for x in vals["relation_tp_l1_l2_l3"])
            lines.append(
                f"| {name} | {vals['entity_l1_f1']:.4f} | {vals['entity_l2_f1']:.4f} | "
                f"{vals['relation_l1_f1']:.4f} | {vals['relation_l2_f1']:.4f} | "
                f"**{vals['relation_l3_f1']:.4f}** | `{tps}` |"
            )
        delta = gold.get("delta_candidate_minus_baseline")
        if delta:
            lines.append(
                f"| **Delta (cand - lora)** | {delta['entity_l1_f1']:+.4f} | {delta['entity_l2_f1']:+.4f} | "
                f"{delta['relation_l1_f1']:+.4f} | {delta['relation_l2_f1']:+.4f} | "
                f"**{delta['relation_l3_f1']:+.4f}** | — |"
            )
        lines.append("")

    lines.extend([
        "## 4. 逐篇对照（按 Stage 2 Relation F1 升序）",
        "",
        "| Doc ID | Status | Ent (Base→Cand) | Ent F1 | Rel (Base→Cand) | Rel F1 | Dropped |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in report["per_doc"]:
        lines.append(
            f"| `{row['id']}` | `{row['candidate_status']}/{row['candidate_relation_status']}` | "
            f"{row['entities_baseline']} → {row['entities_candidate']} | {row['entity_f1']:.4f} | "
            f"{row['relations_baseline']} → {row['relations_candidate']} | {row['relation_f1']:.4f} | "
            f"{row['candidate_dropped_records']} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="vLLM-merged run directory, merged_predictions.jsonl, shard JSONL, or benchmark JSON",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="HF+PEFT two-stage LoRA baseline prediction JSON",
    )
    parser.add_argument(
        "--base-reference",
        type=Path,
        default=DEFAULT_BASE_REF,
        help="Optional pure-Base prediction JSON for LoRA-vs-Base proximity check",
    )
    parser.add_argument(
        "--no-base-reference",
        action="store_true",
        help="Skip LoRA-vs-Base proximity check",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=DEFAULT_GOLD,
        help="Optional adjudicated KG-40 gold JSON for overlapping-subset L1/L2/L3 evaluation",
    )
    parser.add_argument(
        "--no-gold",
        action="store_true",
        help="Skip adjudicated gold L1/L2/L3 evaluation",
    )
    parser.add_argument(
        "--export-benchmark-json",
        type=Path,
        default=None,
        help="Optional path to export candidate records as medicalner-benchmark-v1 JSON",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    report = compare_kg40_runs(
        candidate_path=args.candidate,
        baseline_path=args.baseline,
        base_ref_path=None if args.no_base_reference else args.base_reference,
        gold_path=None if args.no_gold else args.gold,
        export_benchmark_json=args.export_benchmark_json,
    )
    md = render_markdown_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    summary_view = {k: v for k, v in report.items() if k != "per_doc"}
    print(json.dumps(summary_view, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
