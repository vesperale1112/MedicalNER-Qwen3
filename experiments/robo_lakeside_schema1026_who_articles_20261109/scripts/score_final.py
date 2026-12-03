"""Full development validation and matched old/halfway/final comparisons."""
from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path

from build_combined import parse_target, sha256_file, write_json
from comparison_common import complete_jsonl_records, metrics, score_case
from score_comparison import aggregate, bootstrap_delta

RUN = Path(__file__).resolve().parents[1]
MODELS = ("previous_sft750", "new_halfway", "new_final")
NAMES = {"previous_sft750": "临时参考 SFT-750", "new_halfway": "新版半程-250", "new_final": "新版完整训练"}
GROUPS = (("overall", "总体", None), ("who", "WHO", "who_icd11"), ("articles", "论文", "research_article"))


def score_predictions(predictions, by_id):
    result = {}
    for prediction in predictions:
        case_id = prediction["case_id"]
        assert case_id not in result, "duplicate prediction case: " + case_id
        case = by_id[case_id]
        evaluation = score_case(parse_target(case["row"]), prediction["response"], case["row"])
        result[case_id] = {"case_id": case_id, "source_type": case["metadata"]["source_type"],
                           "stop_reason": prediction["stop_reason"], "generated_tokens": prediction["generated_tokens"], **evaluation}
    return result


def main():
    directory = RUN / "full_evaluation"
    contract = json.loads((directory / "EVALUATION_CONTRACT.json").read_text())
    assert sha256_file(directory / "cases.json") == contract["cases_sha256"]
    cases = json.loads((directory / "cases.json").read_text())
    by_id = {case["case_id"]: case for case in cases}
    training = json.loads((directory / "TRAINING_RESULT.json").read_text())
    predictions = []
    for shard in (0, 1):
        records = complete_jsonl_records(directory / f"new_final.shard{shard}.predictions.jsonl")
        expected = {case["case_id"] for offset in range(shard * 4, len(cases), 8) for case in cases[offset:offset + 4]}
        for record in records:
            assert record["case_id"] in expected, "case assigned to incorrect GPU shard"
            assert record["cases_sha256"] == contract["cases_sha256"]
            assert record["adapter_sha256"] == training["adapter_sha256"]
        predictions.extend(records)
    final_scores = score_predictions(predictions, by_id)
    write_json(directory / "final_case_scores.json", final_scores)
    if not final_scores:
        write_json(directory / "final_metrics.json", {"status": "awaiting_outputs", "evaluated_cases": 0, "expected_cases": 294})
        print("FINAL_EVALUATION_AWAITING_OUTPUTS", flush=True)
        return
    scores = {"new_final": final_scores}
    pilot_contract = json.loads((RUN / "comparison/EVALUATION_CONTRACT.json").read_text())
    baseline = json.loads((RUN / "baselines/previous_sft_checkpoint750/BASELINE_MANIFEST.json").read_text())
    pause = json.loads((RUN / "comparison/PAUSE_RECORD.json").read_text())
    expected_adapters = {"previous_sft750": baseline["files"]["adapter_model.safetensors"], "new_halfway": pause["files_sha256"]["adapter_model.safetensors"]}
    for model in MODELS[:2]:
        records = complete_jsonl_records(RUN / "comparison" / (model + ".predictions.jsonl"))
        assert len(records) == 48
        assert all(record["cases_sha256"] == pilot_contract["cases_sha256"] for record in records)
        assert all(record["adapter_sha256"] == expected_adapters[model] for record in records)
        scores[model] = score_predictions(records, by_id)
    paired_ids = [case_id for case_id in contract["pilot_case_ids"] if case_id in final_scores]
    report = {"status": "complete" if len(final_scores) == len(cases) else "partial", "evaluated_cases": len(final_scores), "expected_cases": len(cases),
              "matched_pilot_cases": len(paired_ids), "contract": contract, "training": training,
              "full_development_set": {}, "matched_pilot": {}, "external_api_requests": 0,
              "baseline_status": "SFT-750 is a provisional reference; the user's designated previous LoRA has not yet been supplied; formal old/new comparison remains pending"}
    for group, _, origin in GROUPS:
        full = [record for record in final_scores.values() if origin is None or record["source_type"] == origin]
        report["full_development_set"][group] = aggregate(full)
        selected = [case_id for case_id in paired_ids if origin is None or by_id[case_id]["metadata"]["source_type"] == origin]
        compared = {model: aggregate([scores[model][case_id] for case_id in selected]) for model in MODELS}
        for baseline in MODELS[:2]:
            delta = compared["new_final"]["relation_aligned"]["f1"] - compared[baseline]["relation_aligned"]["f1"]
            interval = bootstrap_delta({"previous_sft750": scores[baseline], "new_halfway": final_scores}, selected) if selected else None
            compared["final_minus_" + baseline] = {"relation_aligned_f1_delta": delta, "paired_bootstrap_95_interval": interval}
        report["matched_pilot"][group] = compared
    error_counts = Counter(error for record in final_scores.values() for error in record["schema_errors"])
    parse_errors = Counter((record["parse_error"] or "").split(":", 1)[0] for record in final_scores.values() if not record["parseable"])
    report["diagnostics"] = {"parse_failure_reasons": dict(parse_errors), "schema_errors_top20": error_counts.most_common(20),
                             "final_stop_reasons": dict(Counter(record["stop_reason"] for record in final_scores.values()))}
    deltas = []
    for case_id in paired_ids:
        old, final = scores["previous_sft750"][case_id], final_scores[case_id]
        difference = metrics(final["counts"]["relation_aligned"])["f1"] - metrics(old["counts"]["relation_aligned"])["f1"]
        deltas.append({"case_id": case_id, "source_type": final["source_type"], "relation_f1_delta": difference})
    deltas.sort(key=lambda record: record["relation_f1_delta"])
    example_ids = list(dict.fromkeys(record["case_id"] for record in [*deltas[:3], *reversed(deltas[-3:])]))
    raw_final = {record["case_id"]: record for record in predictions}
    examples = [{"case_id": case_id, "metadata": by_id[case_id]["metadata"], "reference": parse_target(by_id[case_id]["row"]),
                 "source_user_input": by_id[case_id]["row"]["messages"][1]["content"], "final_response": raw_final[case_id]["response"],
                 "scores": {model: scores[model][case_id] for model in MODELS}} for case_id in example_ids]
    write_json(directory / "review_examples.json", {"selection": "three largest relation-F1 regressions and improvements against previous model; all selected mechanically", "deltas": deltas, "examples": examples})
    report["examples_to_review"] = example_ids
    write_json(directory / "final_metrics.json", report)
    fields = ["scope", "group", "model", "n", "entity_f1", "relation_raw_f1", "relation_aligned_f1", "property_f1", "json_parseable", "wrapper_complete", "schema_valid", "schema_source_valid"]
    with (directory / "final_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for group, _, _ in GROUPS:
            rows = [("all_dev", "new_final", report["full_development_set"][group])]
            rows.extend(("matched48", model, report["matched_pilot"][group][model]) for model in MODELS)
            for scope, model, value in rows:
                writer.writerow([scope, group, model, value["n"], *(value[key]["f1"] for key in ("entity", "relation_raw", "relation_aligned", "property")),
                                 *(value[key] for key in ("parseable", "complete_output_wrapper", "strict_schema_valid", "schema_and_source_valid"))])
    pct = lambda value: f"{value * 100:.1f}%"
    lines = ["# MedicalNER 完整训练与最终推理", "", f"训练已完成 {training['global_step']}/504 步（3 epochs）；按开发集 eval loss 选用 checkpoint-{training['selected_checkpoint_step']}，已冻结 adapter 并记录 SHA256。",
             "", "基线说明：SFT-750 是已有的临时参考模型；用户指定的旧版 LoRA 尚待提供，本报告中的参考对比不等同于指定旧版的正式测评。",
             "", f"完整开发集推理：{len(final_scores)}/294 条；固定三模型对照：{len(paired_ids)}/48 条。WHO 与论文训练样本按 1:1 配置。", "",
             "| 全部开发集 | 条数 | 实体 F1 | 关系 F1（原词表） | 关系 F1（映射后） | JSON 可解析 | 新 schema 合规 | schema 与原文检查均通过 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, title, _ in GROUPS:
        value = report["full_development_set"][group]
        lines.append("| " + " | ".join([title, str(value["n"]), pct(value["entity"]["f1"]), pct(value["relation_raw"]["f1"]), pct(value["relation_aligned"]["f1"]), pct(value["parseable"]), pct(value["strict_schema_valid"]), pct(value["schema_and_source_valid"])]) + " |")
    lines += ["", "| 固定配对样本 | 模型 | 实体 F1 | 关系 F1（映射后） | JSON 可解析 | 新 schema 合规 |",
              "|---|---|---:|---:|---:|---:|"]
    for group, title, _ in GROUPS:
        for model in MODELS:
            value = report["matched_pilot"][group][model]
            lines.append("| " + " | ".join([title, NAMES[model], pct(value["entity"]["f1"]), pct(value["relation_aligned"]["f1"]), pct(value["parseable"]), pct(value["strict_schema_valid"])]) + " |")
    lines += ["", "可用于汇报的阶段结论："]
    for group, title, _ in GROUPS:
        matched = report["matched_pilot"][group]
        for baseline in MODELS[:2]:
            delta = matched["final_minus_" + baseline]
            interval = delta["paired_bootstrap_95_interval"]
            uncertainty = f"；配对 bootstrap 95% 区间 {interval['lower'] * 100:+.1f} 至 {interval['upper'] * 100:+.1f} 个百分点" if interval else ""
            lines.append(f"- {title}：最终模型相对{NAMES[baseline]}，映射后关系 F1 {delta['relation_aligned_f1_delta'] * 100:+.1f} 个百分点{uncertainty}。")
    lines += ["", "方法与范围：完整推理使用同一新版 schema 提示词、关闭 thinking、贪心生成、4-bit NF4 与 BF16；每条最多 4096 新 token，每批最多 120 秒。固定48条的输入与批次邻居保留，两个相同型号 GPU 分配完整批次。非法 JSON 作为空预测计入漏检，超时与截断保留；实体按 label 与归一化名称匹配，关系按有向语义端点匹配；关系名映射对三个模型对称应用，不按实体 ID 打分。",
              "", "这294条是训练时用于 eval loss 和 checkpoint 选择的开发集，参考为清洗后的银标，因此结果属于开发验证，不能称为独立测试集或临床金标结果。旧版、半程、最终模型的训练数据和 schema 不同，不能把差异归因于单一改动，也不能直接比较跨数据集训练 loss。",
              "", "诊断：" + json.dumps(report["diagnostics"], ensure_ascii=False),
              "", "完整证据：final_metrics.json / CSV、final_case_scores.json、review_examples.json、两个 GPU 的原始 predictions.jsonl 与 provenance.json、EVALUATION_CONTRACT.json、TRAINING_RESULT.json。所有模型推理和评分均在 robo-lakeside 本地执行，无外部标注 API 请求。", ""]
    (directory / "FINAL_REPORT.md").write_text("\n".join(lines))
    def table(values, columns):
        return "<table><tr>" + "".join("<th>" + html.escape(column) + "</th>" for column in columns) + "</tr>" + "".join("<tr>" + "".join("<td>" + html.escape(str(cell)) + "</td>" for cell in row) + "</tr>" for row in values) + "</table>"
    page = "<!doctype html><html lang='zh'><meta charset='utf-8'><title>MedicalNER 完整训练结果</title><style>body{font:17px system-ui;max-width:1150px;margin:45px auto;color:#15263b;padding:0 24px;line-height:1.65}table{border-collapse:collapse;width:100%;margin:22px 0}th,td{padding:12px;border-bottom:1px solid #dce2eb;text-align:right}th:first-child,td:first-child{text-align:left}h1{font-size:30px}h2{font-size:22px;margin-top:32px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#f3f6fa;padding:16px}.note{color:#53647c}</style>"
    page += f"<h1>MedicalNER 完整训练与最终推理</h1><p>已完成 504/504 步 · 3 epochs · 训练样本 WHO:论文 = 1:1 · 最终选用 checkpoint-{training['selected_checkpoint_step']}</p>"
    page += "<p class='note'>基线说明：SFT-750 为临时参考；用户指定旧版 LoRA 尚待提供，正式旧新对比仍待补充。</p>"
    page += f"<h2>全部开发集：{len(final_scores)}/294 条</h2>"
    rows = []
    for group, title, _ in GROUPS:
        value = report["full_development_set"][group]
        rows.append([title, value["n"], pct(value["entity"]["f1"]), pct(value["relation_aligned"]["f1"]), pct(value["parseable"]), pct(value["strict_schema_valid"])])
    page += table(rows, ["数据", "条数", "实体 F1", "映射后关系 F1", "JSON 可解析", "新 schema 合规"])
    page += f"<h2>同一批输入的三模型对照：{len(paired_ids)}/48 条</h2>"
    rows = []
    for group, title, _ in GROUPS:
        for model in MODELS:
            value = report["matched_pilot"][group][model]
            rows.append([title, NAMES[model], pct(value["entity"]["f1"]), pct(value["relation_aligned"]["f1"]), pct(value["parseable"]), pct(value["strict_schema_valid"])])
    page += table(rows, ["数据", "模型", "实体 F1", "映射后关系 F1", "JSON 可解析", "新 schema 合规"])
    page += "<p class='note'>开发集已参与训练中的 checkpoint 选择；参考是清洗银标。结果支持阶段性开发验证，不能当作独立测试集或临床验证结果。相同生成预算，非法 JSON、超时、截断均计入；关系按有向语义端点评分并对称映射旧词表。</p>"
    page += "<h2>机械选取的改进与退步案例</h2>"
    for example in examples:
        page += "<details><summary>" + html.escape(example["case_id"] + " · " + example["metadata"]["source_type"]) + "</summary><pre>" + html.escape(json.dumps(example, ensure_ascii=False, indent=2)) + "</pre></details>"
    page += "</html>"
    (directory / "FINAL_REPORT.html").write_text(page)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
        for ax, metric, title in zip(axes, ("entity", "relation_aligned"), ("Entity F1", "Relation F1 (legacy aligned)")):
            for index, model, color in ((0, "previous_sft750", "#8995a8"), (1, "new_halfway", "#79b6c3"), (2, "new_final", "#156d91")):
                values = [report["matched_pilot"][group][model][metric]["f1"] * 100 for group, _, _ in GROUPS]
                bars = ax.bar([i + (index - 1) * .26 for i in range(3)], values, width=.25, label=["Reference-750", "Halfway", "Final"][index], color=color)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
            ax.set_xticks(range(3), ["Overall", "WHO", "Articles"])
            ax.set_ylim(0, 108)
            ax.set_title(title)
            ax.set_ylabel("F1 (%)")
            ax.legend(fontsize=8)
        fig.suptitle(f"Matched silver development pilot: {len(paired_ids)}/48; final training 504 steps")
        fig.savefig(directory / "final_comparison.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"status": report["status"], "evaluated_cases": len(final_scores), "matched_pilot_cases": len(paired_ids),
                      "full_relation_f1": report["full_development_set"]["overall"]["relation_aligned"]["f1"]}), flush=True)


if __name__ == "__main__":
    main()
