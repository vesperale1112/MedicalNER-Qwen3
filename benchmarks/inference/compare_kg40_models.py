#!/usr/bin/env python3
"""Generate a cross-model KG40 comparison table under ``benchmarks/result/``.

Evaluates all available model predictions under ``benchmarks/predictions/`` (or custom
``--model Label=path`` entries) via ``benchmarks/framework/evaluate.py`` (L1/L2/L3),
writes per-model evaluation artifacts, computes LoRA-vs-Base ΔF1 gains for Qwen3.8-27B
and Qwen4-35B-A3B, and outputs:
  - ``benchmarks/result/kg40_model_comparison.md``
  - ``benchmarks/result/kg40_model_comparison.json``

Pure Python standard library (no GPU/NPU needed).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

INFERENCE_DIR = Path(__file__).resolve().parent
ROOT = INFERENCE_DIR.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(INFERENCE_DIR))

from evaluate_kg40 import evaluate_all, reference_targets
from model_profiles import DEFAULT_PREDICTIONS_DIR, DEFAULT_RESULT_DIR

DEFAULT_RULE_SUBDIR = "rule_20261221"
DEFAULT_ACTIVE_RESULT_DIR = DEFAULT_RESULT_DIR / DEFAULT_RULE_SUBDIR
DEFAULT_COMPARISON_MD = DEFAULT_ACTIVE_RESULT_DIR / "kg40_model_comparison.md"
DEFAULT_COMPARISON_JSON = DEFAULT_ACTIVE_RESULT_DIR / "kg40_model_comparison.json"


def default_model_entries(*, include_pilot: bool = False) -> list[tuple[str, str, Path]]:
    """Ordered list of ``(key, display_label, prediction_path)`` for KG40 comparison."""
    entries: list[tuple[str, str, Path]] = [
        (
            "qwen3_8b_lora",
            "Qwen3-8B (LoRA, v3.0 train)",
            DEFAULT_PREDICTIONS_DIR / "kg40_medicalner_lora.json",
        ),
        (
            "qwen3_8b_lora_run2",
            "Qwen3-8B (LoRA, v3.0 train, run2)",
            DEFAULT_PREDICTIONS_DIR / "kg40_medicalner_lora_run2.json",
        ),
        (
            "qwen3_8b_lora_run3",
            "Qwen3-8B (LoRA, v3.0 train, run3)",
            DEFAULT_PREDICTIONS_DIR / "kg40_medicalner_lora_run3.json",
        ),
        (
            "qwen3_8b_schema1019",
            "Qwen3-8B (LoRA, Schema 1019)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen3_8b_schema1019.json",
        ),
        (
            "qwen3_8b_schema1026",
            "Qwen3-8B (Two-Stage LoRA, Schema 1026)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen3_8b_schema1026.json",
        ),
        (
            "qwen3_8b_schema1115_v1",
            "Qwen3-8B (Two-Stage LoRA, Schema 1115 v1)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen3_8b_schema1115_v1.json",
        ),
        (
            "qwen3_8b_v2_ep1",
            "Qwen3-8B (Two-Stage LoRA, Schema 1115 v2 ep1)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen3_8b_schema1115_v2_fixed_ep1.json",
        ),
        (
            "qwen3_8b_v2_ep2",
            "Qwen3-8B (Two-Stage LoRA, Schema 1115 v2 ep2)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen3_8b_schema1115_v2_fixed_ep2.json",
        ),
        (
            "qwen35_9b_ep1",
            "Qwen3.5-9B (Two-Stage LoRA, Schema 1115 v2 ep1)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen35_9b_schema1115_v2_ep1.json",
        ),
        (
            "qwen35_9b_ep2",
            "Qwen3.5-9B (Two-Stage LoRA, Schema 1115 v2 ep2)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen35_9b_schema1115_v2_ep2.json",
        ),
        (
            "qwen38_27b_base",
            "Qwen3.8-27B (Base, no LoRA)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen38_27b_base.json",
        ),
        (
            "qwen38_27b_lora",
            "Qwen3.8-27B (Two-Stage LoRA)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen38_27b_two_stage_lora.json",
        ),
        (
            "qwen4_35b_base",
            "Qwen4-35B-A3B (Base, no LoRA)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen4_35b_base.json",
        ),
        (
            "qwen4_35b_lora",
            "Qwen4-35B-A3B (Two-Stage LoRA)",
            DEFAULT_PREDICTIONS_DIR / "kg40_qwen4_35b_two_stage_lora.json",
        ),
    ]
    if include_pilot:
        pilot_idx = next(
            (i for i, item in enumerate(entries) if item[0] == "qwen38_27b_lora"),
            len(entries),
        )
        entries.insert(
            pilot_idx,
            (
                "qwen38_27b_pilot",
                "Qwen3.8-27B (Pilot: Ent LoRA + Rel Base)",
                ROOT
                / "benchmarks"
                / "kg40_qwen38_27b_pilot"
                / "predictions"
                / "kg40_qwen38_27b_ent_lora_rel_base.json",
            ),
        )
    return entries


def _fmt_prf(m: dict[str, Any]) -> str:
    return f"{m['f1']:.4f} ({m['precision']*100:.1f}% / {m['recall']*100:.1f}%)"


def _fmt_delta(delta: float) -> str:
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.4f}"


def _parse_model_arg(raw: str) -> tuple[str, str, Path]:
    if "=" in raw:
        label, path_str = raw.split("=", 1)
        label = label.strip()
        path = Path(path_str.strip())
    else:
        path = Path(raw.strip())
        label = path.stem
    if not label:
        label = path.stem
    return path.stem, label, path


def compare_models(
    model_entries: list[tuple[str, str, Path]],
    *,
    result_root: str | Path = DEFAULT_RESULT_DIR,
    comparison_md_path: str | Path = DEFAULT_COMPARISON_MD,
    comparison_json_path: str | Path = DEFAULT_COMPARISON_JSON,
) -> dict[str, Any]:
    res_root = Path(result_root)
    md_path = Path(comparison_md_path)
    json_path = Path(comparison_json_path)

    evaluated_models: list[dict[str, Any]] = []
    missing_models: list[dict[str, str]] = []

    for key, label, pred_path in model_entries:
        if not pred_path.is_file():
            missing_models.append({"key": key, "label": label, "path": str(pred_path)})
            continue
        stem = pred_path.stem
        out_dir = res_root / f"{stem}_eval"
        summary_md = res_root / f"{stem}_evaluation.md"
        summary = evaluate_all(pred_path, out_dir, summary_md)
        by_ref = {row["key"]: row for row in summary["rows"]}
        evaluated_models.append({
            "key": key,
            "label": label,
            "predictions_path": str(pred_path),
            "summary_md": str(summary_md),
            "prediction_summary": summary["prediction_summary"],
            "dropped_summary": summary["dropped_summary"],
            "by_ref": by_ref,
        })

    if not evaluated_models:
        raise FileNotFoundError(
            "No KG40 prediction JSON files found to compare. Missing: "
            + ", ".join(item["path"] for item in missing_models)
        )

    by_key = {m["key"]: m for m in evaluated_models}
    delta_pairs = [
        ("Qwen3.8-27B", "qwen38_27b_base", "qwen38_27b_lora"),
        ("Qwen4-35B-A3B", "qwen4_35b_base", "qwen4_35b_lora"),
    ]
    lora_vs_base_deltas: list[dict[str, Any]] = []
    for family, base_key, lora_key in delta_pairs:
        if base_key in by_key and lora_key in by_key:
            base_gold = by_key[base_key]["by_ref"].get("gold_v3.1")
            lora_gold = by_key[lora_key]["by_ref"].get("gold_v3.1")
            if base_gold and lora_gold:
                lora_vs_base_deltas.append({
                    "family": family,
                    "base_label": by_key[base_key]["label"],
                    "lora_label": by_key[lora_key]["label"],
                    "ent_l1_delta": lora_gold["ent_l1"]["f1"] - base_gold["ent_l1"]["f1"],
                    "ent_l2_delta": lora_gold["ent_l2"]["f1"] - base_gold["ent_l2"]["f1"],
                    "rel_l1_delta": lora_gold["rel_l1"]["f1"] - base_gold["rel_l1"]["f1"],
                    "rel_l2_delta": lora_gold["rel_l2"]["f1"] - base_gold["rel_l2"]["f1"],
                    "rel_l3_delta": lora_gold["rel_l3"]["f1"] - base_gold["rel_l3"]["f1"],
                })

    # Build Markdown comparison report
    lines = [
        "# KG40 多模型评测横向对比汇总",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"> 已纳入对比模型：**{len(evaluated_models)}** 个（评测框架：`benchmarks/framework/evaluate.py`，L1 / L2 / L3 Micro F1）  ",
    ]
    if missing_models:
        missing_str = "、".join(f"`{Path(item['path']).name}`" for item in missing_models)
        lines.append(f"> 尚未生成的预测文件（已跳过）：{missing_str}  ")
    lines.append("")

    # Section 1: Adjudicated Gold v3.1.0 main comparison table
    lines.extend([
        "## 1. 主表：裁决金标 (v3.1.0, 40篇) 横向对比",
        "",
        "| 模型 | 完成篇数 | 实体/关系数 | 实体 L1 F1 (P/R) | 实体 L2 对齐 F1 (P/R) | 关系 L1 F1 (P/R) | 关系 L2 F1 (P/R) | 关系 L3 闭包 F1 (P/R) |",
        "| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |",
    ])
    for item in evaluated_models:
        ps = item["prediction_summary"]
        comp = f"{ps.get('complete_documents', '?')}/{ps.get('total_documents', '?')}"
        counts = f"{ps.get('total_entities', '?')} / {ps.get('total_relations', '?')}"
        gold = item["by_ref"].get("gold_v3.1")
        if not gold:
            continue
        lines.append(
            f"| {item['label']} | {comp} | {counts} | {_fmt_prf(gold['ent_l1'])} | "
            f"**{_fmt_prf(gold['ent_l2'])}** | {_fmt_prf(gold['rel_l1'])} | "
            f"{_fmt_prf(gold['rel_l2'])} | **{_fmt_prf(gold['rel_l3'])}** |"
        )

    sec_no = 2
    # Section 2: LoRA vs Base delta gains
    if lora_vs_base_deltas:
        lines.extend([
            "",
            f"## {sec_no}. LoRA 微调相对纯基模的收益（裁决金标 v3.1.0，ΔF1 = LoRA − Base）",
            "",
            "| 基座家族 | 实体 L1 ΔF1 | 实体 L2 ΔF1 | 关系 L1 ΔF1 | 关系 L2 ΔF1 | 关系 L3 ΔF1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in lora_vs_base_deltas:
            lines.append(
                f"| {row['family']} | `{_fmt_delta(row['ent_l1_delta'])}` | "
                f"**`{_fmt_delta(row['ent_l2_delta'])}`** | `{_fmt_delta(row['rel_l1_delta'])}` | "
                f"`{_fmt_delta(row['rel_l2_delta'])}` | **`{_fmt_delta(row['rel_l3_delta'])}`** |"
            )
        sec_no += 1

    # Secondary references (DHY, Youya, Annotator, Codex v3.1, GPT-6.1-sol)
    lines.extend([
        "",
        f"## {sec_no}. 各对照参考分表（实体 L2 F1 / 关系 L3 F1）",
        "",
    ])
    sec_no += 1
    for ref_key, ref_label, _, _ in reference_targets():
        if ref_key == "gold_v3.1":
            continue
        present = [item for item in evaluated_models if ref_key in item["by_ref"]]
        if not present:
            continue
        lines.extend([
            f"### {ref_label}",
            "",
            "| 模型 | 篇数 | 实体 L1 F1 | 实体 L2 对齐 F1 | 关系 L1 F1 | 关系 L2 F1 | 关系 L3 闭包 F1 | 关系 TP (L1→L2→L3) |",
            "| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |",
        ])
        for item in present:
            r = item["by_ref"][ref_key]
            tp_chain = f"`{r['rel_l1']['tp']} → {r['rel_l2']['tp']} → {r['rel_l3']['tp']}`"
            lines.append(
                f"| {item['label']} | {r['documents']} | {_fmt_prf(r['ent_l1'])} | "
                f"**{_fmt_prf(r['ent_l2'])}** | {_fmt_prf(r['rel_l1'])} | "
                f"{_fmt_prf(r['rel_l2'])} | **{_fmt_prf(r['rel_l3'])}** | {tp_chain} |"
            )
        lines.append("")

    # Dropped records & base sanitization summary
    lines.extend([
        f"## {sec_no}. 过滤记录与格式清洗对比",
        "",
        "| 模型 | 丢弃行总数 | 按阶段分布 | 纯基模格式清洗统计 | 单模型报告 |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ])
    for item in evaluated_models:
        dr = item["dropped_summary"] or {}
        san = dr.get("base_output_sanitization") or {}
        lines.append(
            f"| {item['label']} | {dr.get('total_dropped_records', 0)} | "
            f"`{dr.get('by_stage', {})}` | `{san or '-'}` | `{Path(item['summary_md']).name}` |"
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "evaluated_models": evaluated_models,
        "missing_models": missing_models,
        "lora_vs_base_deltas": lora_vs_base_deltas,
        "comparison_md": str(md_path),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Optional custom prediction entry in 'Label=/path/to/pred.json' format (repeatable)",
    )
    parser.add_argument(
        "--include-pilot",
        action="store_true",
        help="Also include the earlier Qwen3.8-27B Ent-LoRA + Rel-Base pilot prediction if present",
    )
    parser.add_argument(
        "--result-root",
        default=str(DEFAULT_ACTIVE_RESULT_DIR),
        help="Root directory for per-model eval outputs (default: benchmarks/result/rule_20261221)",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Comparison Markdown output path (default: <result-root>/kg40_model_comparison.md)",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Comparison JSON output path (default: <result-root>/kg40_model_comparison.json)",
    )
    args = parser.parse_args(argv)
    res_root_path = Path(args.result_root)
    output_md = args.output_md or str(res_root_path / "kg40_model_comparison.md")
    output_json = args.output_json or str(res_root_path / "kg40_model_comparison.json")

    entries = (
        [_parse_model_arg(raw) for raw in args.models]
        if args.models
        else default_model_entries(include_pilot=args.include_pilot)
    )
    report = compare_models(
        entries,
        result_root=res_root_path,
        comparison_md_path=output_md,
        comparison_json_path=output_json,
    )
    print(f"Comparison Markdown written to: {report['comparison_md']}")
    print(f"Comparison JSON written to    : {output_json}")
    for item in report["evaluated_models"]:
        gold = item["by_ref"].get("gold_v3.1")
        if gold:
            print(
                f"  {item['label']}: Gold Ent L2 F1={gold['ent_l2']['f1']:.4f}, "
                f"Rel L3 F1={gold['rel_l3']['f1']:.4f}"
            )


if __name__ == "__main__":
    main()
