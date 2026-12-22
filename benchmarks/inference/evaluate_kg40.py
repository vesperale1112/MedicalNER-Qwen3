#!/usr/bin/env python3
"""Evaluate KG40 predictions (Qwen3-8B / Qwen3.8-27B / Qwen4-35B-A3B, LoRA or Base).

Runs L1 (``graph``), L2 (``graph_aligned``), and L3 (``graph_closure``) via
``benchmarks/framework/evaluate.py`` against adjudicated gold, three human pilots,
Codex v3.1, and 20-doc GPT-6.1-sol, writing detailed JSON outputs and a Markdown
summary under ``benchmarks/result/``. Pure Python standard library (no GPU/NPU needed).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

INFERENCE_DIR = Path(__file__).resolve().parent
ROOT = INFERENCE_DIR.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(INFERENCE_DIR))

from framework.evaluate import evaluate
from framework.formats import import_project, read_json
from model_profiles import ADAPTER_MODES, DEFAULT_PREDICTIONS_DIR, DEFAULT_RESULT_DIR, get_profile

DEFAULT_ACTIVE_RESULT_DIR = DEFAULT_RESULT_DIR / "rule_20261221"
DEFAULT_PREDICTIONS = DEFAULT_PREDICTIONS_DIR / "kg40_medicalner_lora.json"
DEFAULT_OUT_DIR = DEFAULT_ACTIVE_RESULT_DIR / "kg40_medicalner_lora_eval"
DEFAULT_SUMMARY_MD = DEFAULT_ACTIVE_RESULT_DIR / "kg40_medicalner_lora_evaluation.md"

TASKS = ["graph", "graph_aligned", "graph_closure"]


def reference_targets() -> list[tuple[str, str, Path, str | None]]:
    return [
        ("gold_v3.1", "裁决金标 (v3.1.0, 40篇)", ROOT / "benchmarks/examples/kg40_adjudicated_gold_v3.1.json", None),
        ("dhy", "DHY 人工试标 (v3.1.0, 40篇)", ROOT / "benchmarks/datasets/kg_40/dhy_pilot.json", None),
        ("youya", "尤雅 人工试标 (v3.1.0, 40篇)", ROOT / "benchmarks/datasets/kg_40/youya_pilot.json", None),
        ("annotator", "标注员 人工试标 (v3.1.0, 40篇)", ROOT / "benchmarks/datasets/kg_40/annotator_in_progress_pilot.json", None),
        ("codex_v3.1", "Codex/GPT 银标 (v3.1.0, 40篇)", ROOT / "benchmarks/examples/kg40_codex_v3.1.json", "silver"),
        ("gpt61sol_20", "GPT-6.1-sol 银标 (v3.0.0, 前20篇)", ROOT / "benchmarks/predictions/kg_pilot_20_gpt61sol.json", "import_silver"),
    ]


def _write_json_overwrite(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _subset_predictions(predictions: dict[str, Any], ref_ids: set[str]) -> dict[str, Any]:
    sub = deepcopy(predictions)
    sub["records"] = [rec for rec in predictions.get("records", []) if rec.get("id") in ref_ids]
    return sub


def _fmt_prf(m: dict[str, Any]) -> str:
    return f"{m['f1']:.4f} ({m['precision']*100:.1f}% / {m['recall']*100:.1f}%)"


def _infer_display_title(predictions: dict[str, Any], pred_path: Path) -> str:
    if isinstance(predictions.get("display_name"), str) and predictions["display_name"].strip():
        return predictions["display_name"].strip()
    model_params = predictions.get("model_parameters") or {}
    profile = predictions.get("profile") or model_params.get("profile")
    mode = predictions.get("adapter_mode") or model_params.get("adapter_mode")
    if profile:
        try:
            label = get_profile(profile).display_name
            if mode == "base":
                return f"{label} (Base)"
            if mode == "lora":
                return f"{label} (LoRA)"
            return label
        except ValueError:
            pass
    stem = pred_path.stem
    if "qwen4_35b" in stem:
        return "Qwen4-35B-A3B (Base)" if stem.endswith("_base") else "Qwen4-35B-A3B (LoRA)"
    if "qwen38_27b" in stem:
        return "Qwen3.8-27B (Base)" if stem.endswith("_base") else "Qwen3.8-27B (LoRA)"
    if "qwen35_9b" in stem:
        return "Qwen3.5-9B (Base)" if stem.endswith("_base") else "Qwen3.5-9B (LoRA)"
    if "qwen3_8b_schema1115_v2" in stem:
        return "Qwen3-8B (Schema 1115 v2 LoRA)"
    return "MedicalNER-Qwen3 LoRA"


def evaluate_all(
    predictions_path: str | Path = DEFAULT_PREDICTIONS,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    summary_md_path: str | Path = DEFAULT_SUMMARY_MD,
) -> dict[str, Any]:
    pred_path = Path(predictions_path)
    out_root = Path(out_dir)
    md_path = Path(summary_md_path)
    out_root.mkdir(parents=True, exist_ok=True)

    predictions = read_json(pred_path)
    pred_ids = {rec["id"] for rec in predictions.get("records", [])}

    rows = []
    detailed_files: dict[str, str] = {}
    for key, label, ref_path, mode in reference_targets():
        if not ref_path.is_file():
            continue
        if mode == "import_silver":
            ref = import_project(ref_path, dataset_id=f"{key}-silver", kind="silver")
        else:
            ref = read_json(ref_path)
            if mode == "silver":
                ref = deepcopy(ref)
                ref["kind"] = "silver"

        ref_ids = {r["id"] for r in ref.get("records", [])}
        overlap_ids = ref_ids & pred_ids
        if not overlap_ids:
            continue
        ref_eval = deepcopy(ref)
        ref_eval["records"] = [r for r in ref["records"] if r["id"] in overlap_ids]
        pred_eval = _subset_predictions(predictions, overlap_ids)

        report = evaluate(ref_eval, pred_eval, TASKS, include_errors=True)
        out_json = out_root / f"{pred_path.stem}_vs_{key}.json"
        _write_json_overwrite(out_json, report)
        detailed_files[key] = str(out_json)

        m = report["metrics"]
        rows.append({
            "key": key,
            "label": label,
            "documents": report["documents"],
            "complete": report["prediction_status"].get("complete", 0),
            "failed": report["prediction_status"].get("failed", 0),
            "ent_l1": m["graph_entity"]["micro"],
            "ent_l2": m["graph_aligned_entity"]["micro"],
            "rel_l1": m["graph_relation"]["micro"],
            "rel_l2": m["graph_aligned_relation"]["micro"],
            "rel_l3": m["graph_closure_relation"]["micro"],
            "json_file": out_json.name,
        })

    # Render Markdown report
    display_title = _infer_display_title(predictions, pred_path)
    pred_summary = predictions.get("summary") or {}
    model_params = predictions.get("model_parameters") or {}
    dropped = predictions.get("dropped_schema_records_summary") or {}
    runtime_info = predictions.get("runtime_info") or {}
    raw_schema = predictions.get("schema")
    schema_version = predictions.get("schema_version") or (
        raw_schema.get("name")
        if isinstance(raw_schema, dict)
        else (raw_schema if isinstance(raw_schema, str) else "unknown")
    )
    schema_source = raw_schema.get("source", "unknown") if isinstance(raw_schema, dict) else "unknown"
    adapter_mode = predictions.get("adapter_mode") or model_params.get("adapter_mode") or "lora"
    short_chars = model_params.get("short_chars", "?")
    window_overlap = model_params.get("window_overlap")
    window_desc = f"{short_chars}/{window_overlap}" if window_overlap is not None else str(short_chars)
    prompt_style = model_params.get("prompt_style", "legacy")

    lines = [
        f"# {display_title} KG40 推理与一致性评测报告",
        "",
        f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"> 预测文件：`{pred_path}`  ",
        f"> 底座模型：`{model_params.get('base_model', 'unknown')}`  ",
    ]
    if adapter_mode == "base":
        lines.append("> 推理模式：纯基模无 Adapter（`enable_thinking=False`，与 LoRA 逐字一致 Prompt）  ")
    else:
        lines.append(
            f"> 推理模式：两阶段 LoRA（`entities`: `{model_params.get('entity_adapter', 'unknown')}`，"
            f"`relations`: `{model_params.get('relation_adapter', 'unknown')}`）  "
        )
    lines.append(
        f"> 推理 Schema：`{schema_version}`（来源：`{schema_source}`，prompt_style=`{prompt_style}`，切窗：`{window_desc}`）  "
    )
    rel_status_counts = pred_summary.get("relation_status_counts")
    extra_status = (
        f"（实体完成 {pred_summary.get('entity_complete_documents', '?')} 篇，关系状态 `{rel_status_counts}`）"
        if rel_status_counts
        else ""
    )
    lines.extend([
        f"> 完成情况：{pred_summary.get('complete_documents', '?')} / {pred_summary.get('total_documents', '?')} 篇 complete，"
        f"失败 {pred_summary.get('failed_documents', '?')} 篇{extra_status}，"
        f"共抽取 {pred_summary.get('total_entities', '?')} 个实体、{pred_summary.get('total_relations', '?')} 条关系。",
        "",
        "## 1. 一致性对比汇总（Micro F1，括号内为 Precision / Recall）",
        "",
        "| 对照参考 | 篇数 | 实体 L1 硬匹配 F1 | 实体 L2 对齐 F1 | 关系 L1 硬匹配 F1 | 关系 L2 对齐 F1 | 关系 L3 本体闭包 F1 | 关系 TP (L1→L2→L3) |",
        "| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: |",
    ])
    for row in rows:
        tp_chain = f"`{row['rel_l1']['tp']} → {row['rel_l2']['tp']} → {row['rel_l3']['tp']}`"
        lines.append(
            f"| {row['label']} | {row['documents']} | {_fmt_prf(row['ent_l1'])} | "
            f"**{_fmt_prf(row['ent_l2'])}** | {_fmt_prf(row['rel_l1'])} | "
            f"{_fmt_prf(row['rel_l2'])} | **{_fmt_prf(row['rel_l3'])}** | {tp_chain} |"
        )

    lines.extend([
        "",
        "## 2. 被过滤记录与格式清洗诊断",
        "",
        f"- 被丢弃的非法/超纲行总数：**{dropped.get('total_dropped_records', 0)}**（按阶段：`{dropped.get('by_stage', {})}`）",
    ])
    if dropped.get("by_reason"):
        lines.append(f"- 按原因分布：`{dropped['by_reason']}`")
    if dropped.get("unknown_entity_types"):
        lines.append(f"- 尝试输出的超纲实体类型：`{dropped['unknown_entity_types']}`")
    if dropped.get("unknown_or_wrong_source_relations"):
        top_rels = dict(list(dropped["unknown_or_wrong_source_relations"].items())[:20])
        lines.append(f"- 尝试输出的超纲/源类型不匹配关系标签（Top 20）：`{top_rels}`")
    if dropped.get("base_output_sanitization"):
        lines.append(f"- 纯基模输出格式清洗汇总：`{dropped['base_output_sanitization']}`")
    if dropped.get("base_output_sanitization_by_stage"):
        lines.append(f"- 纯基模输出格式清洗（分阶段）：`{dropped['base_output_sanitization_by_stage']}`")

    dev_info = runtime_info.get("device_info") or {}
    sdpa_info = runtime_info.get("sdpa_verification") or {}
    delta_info = runtime_info.get("delta_rule_verification") or {}
    ple_info = runtime_info.get("ple_offload_report") or {}
    enc_info = runtime_info.get("prompt_encoding_info") or {}
    if any((dev_info, sdpa_info, delta_info, ple_info, enc_info)):
        lines.extend([
            "",
            "## 3. 硬件与推理环境记录",
            "",
        ])
        if dev_info:
            lines.append(f"- Device：`{dev_info}`")
        if sdpa_info:
            lines.append(
                f"- NPU SDPA 自检：`recommended={sdpa_info.get('recommended_attn_implementation')}`, "
                f"`patched={sdpa_info.get('patched')}`, `bool_mode={sdpa_info.get('bool_mask_mode')}`, "
                f"`gqa_mode={sdpa_info.get('gqa_mode')}`"
            )
        if delta_info:
            lines.append(
                f"- NPU Gated DeltaNet 补丁：`patched={delta_info.get('patched')}`, "
                f"`bound_layers={delta_info.get('bound_layer_instances')}`"
            )
        if ple_info:
            lines.append(
                f"- Qwen4 PLE CPU 卸载：`offloaded={ple_info.get('offloaded')}`, "
                f"`offloaded_gb={ple_info.get('offloaded_gb')}`, `modules={ple_info.get('sample_modules')}`"
            )
        if enc_info:
            lines.append(f"- Qwen4 防注入编码：`{enc_info}`")

    lines.extend([
        "",
        "## 4. 详细评测 JSON 文件",
        "",
    ])
    for row in rows:
        lines.append(f"- {row['label']}：`{out_root.name}/{row['json_file']}`")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "display_title": display_title,
        "predictions_path": str(pred_path),
        "rows": rows,
        "summary_md": str(md_path),
        "detailed_files": detailed_files,
        "prediction_summary": pred_summary,
        "dropped_summary": dropped,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="qwen3-8b",
        help="Model profile to resolve default prediction/result paths (qwen3-8b | qwen38-27b | qwen4-35b)",
    )
    parser.add_argument(
        "--mode",
        choices=ADAPTER_MODES,
        default="lora",
        help="Adapter mode for default path resolution: 'lora' or 'base'",
    )
    parser.add_argument("--run-suffix", help="Optional suffix (e.g. run2, ep1) to resolve default paths")
    parser.add_argument("--predictions", help="Predictions JSON to evaluate")
    parser.add_argument("--out-dir", help="Directory for detailed per-reference JSONs")
    parser.add_argument("--summary-md", help="Markdown summary report path")
    args = parser.parse_args(argv)

    suffix = (args.run_suffix or "").strip().lstrip("_-")
    tag = f"_{suffix}" if suffix else ""
    if args.predictions:
        predictions_path = args.predictions
        pred_stem = Path(predictions_path).stem
    else:
        profile = get_profile(args.profile)
        pred_stem = f"{profile.output_stem(args.mode)}{tag}"
        predictions_path = str(DEFAULT_PREDICTIONS_DIR / f"{pred_stem}.json")

    out_dir = args.out_dir or str(DEFAULT_ACTIVE_RESULT_DIR / f"{pred_stem}_eval")
    summary_md = args.summary_md or str(DEFAULT_ACTIVE_RESULT_DIR / f"{pred_stem}_evaluation.md")

    summary = evaluate_all(predictions_path, out_dir, summary_md)
    print(f"Summary report written to: {summary['summary_md']}")
    for row in summary["rows"]:
        print(
            f"  {row['label']}: Ent L2 F1={row['ent_l2']['f1']:.4f}, "
            f"Rel L3 F1={row['rel_l3']['f1']:.4f} "
            f"(TP {row['rel_l1']['tp']}->{row['rel_l2']['tp']}->{row['rel_l3']['tp']})"
        )


if __name__ == "__main__":
    main()
