"""Produce paired pilot metrics and a short Chinese report, including failures."""
from __future__ import annotations

import csv
import html
import json
import random
from collections import Counter
from pathlib import Path

from build_combined import parse_target, write_json
from comparison_common import complete_jsonl_records, metrics, score_case

RUN = Path(__file__).resolve().parents[1]
LABELS = ("previous_sft750", "new_halfway")
NAMES = {"previous_sft750": "旧版 SFT-750", "new_halfway": "新版半程 LoRA"}


def aggregate(records):
    result = {"n": len(records)}
    for key in ("entity", "relation_raw", "relation_aligned", "property"):
        result[key] = metrics({field: sum(record["counts"][key][field] for record in records) for field in ("tp", "fp", "fn")})
    for key in ("parseable", "complete_output_wrapper", "strict_schema_valid", "schema_and_source_valid"):
        result[key] = sum(bool(record[key]) for record in records) / len(records) if records else 0.0
    result["stop_reasons"] = dict(Counter(record["stop_reason"] for record in records))
    return result


def bootstrap_delta(scores, case_ids):
    rng, deltas = random.Random(20261109), []
    groups = [[case_id for case_id in case_ids if scores[LABELS[0]][case_id]["source_type"] == origin] for origin in ("who_icd11", "research_article")]
    for _ in range(2000):
        draw = [rng.choice(group) for group in groups if group for _ in range(len(group))]
        values = []
        for label in LABELS:
            counts = {key: sum(scores[label][case_id]["counts"]["relation_aligned"][key] for case_id in draw) for key in ("tp", "fp", "fn")}
            values.append(metrics(counts)["f1"])
        deltas.append(values[1] - values[0])
    deltas.sort()
    return {"method": "2000 paired bootstrap resamples, stratified by origin; descriptive pilot interval", "lower": deltas[49], "upper": deltas[1949]}


def main():
    directory = RUN / "comparison"
    contract = json.loads((directory / "EVALUATION_CONTRACT.json").read_text())
    cases = json.loads((directory / "cases.json").read_text())
    by_id = {case["case_id"]: case for case in cases}
    scores = {}
    for label in LABELS:
        path = directory / (label + ".predictions.jsonl")
        predictions = {}
        for prediction in complete_jsonl_records(path):
            assert prediction["cases_sha256"] == contract["cases_sha256"]
            assert prediction["case_id"] not in predictions, "duplicate prediction case"
            predictions[prediction["case_id"]] = prediction
        scores[label] = {}
        for case_id, prediction in predictions.items():
            case = by_id[case_id]
            evaluation = score_case(parse_target(case["row"]), prediction["response"], case["row"])
            scores[label][case_id] = {"case_id": case_id, "source_type": case["metadata"]["source_type"],
                                     "stop_reason": prediction["stop_reason"], "generated_tokens": prediction["generated_tokens"], **evaluation}
    paired = [case["case_id"] for case in cases if all(case["case_id"] in scores[label] for label in LABELS)]
    write_json(directory / "case_scores.json", scores)
    if not paired:
        write_json(directory / "metrics.json", {"status": "awaiting paired outputs", "completed_by_model": {label: len(scores[label]) for label in LABELS}})
        print("NO_PAIRED_OUTPUTS_YET", flush=True)
        return
    report = {"status": "complete" if len(paired) == len(cases) else "partial", "paired_cases": len(paired),
              "expected_cases": len(cases), "completed_by_model": {label: len(scores[label]) for label in LABELS},
              "contract": contract, "groups": {}, "external_api_requests": 0}
    for group, origin in (("overall", None), ("who", "who_icd11"), ("articles", "research_article")):
        selected = [case_id for case_id in paired if origin is None or by_id[case_id]["metadata"]["source_type"] == origin]
        report["groups"][group] = {label: aggregate([scores[label][case_id] for case_id in selected]) for label in LABELS}
        old, new = (report["groups"][group][label] for label in LABELS)
        report["groups"][group]["relation_aligned_f1_delta_new_minus_old"] = new["relation_aligned"]["f1"] - old["relation_aligned"]["f1"]
        if selected:
            report["groups"][group]["paired_bootstrap_95_interval"] = bootstrap_delta(scores, selected)
    pause_file = directory / "PAUSE_RECORD.json"
    report["pause"] = json.loads(pause_file.read_text()) if pause_file.exists() else None
    examples = []
    for case_id in paired:
        old, new = (scores[label][case_id] for label in LABELS)
        delta = metrics(new["counts"]["relation_aligned"])["f1"] - metrics(old["counts"]["relation_aligned"])["f1"]
        examples.append({"case_id": case_id, "source_type": by_id[case_id]["metadata"]["source_type"], "delta": delta,
                         "previous_relation_f1": metrics(old["counts"]["relation_aligned"])["f1"], "new_relation_f1": metrics(new["counts"]["relation_aligned"])["f1"],
                         "metadata": by_id[case_id]["metadata"]})
    examples.sort(key=lambda item: item["delta"])
    report["examples_to_review"] = {"largest_regressions": examples[:3], "largest_improvements": list(reversed(examples[-3:]))}
    write_json(directory / "metrics.json", report)
    with (directory / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "model", "cases", "entity_f1", "relation_raw_f1", "relation_aligned_f1", "property_f1", "json_rate", "wrapper_rate", "schema_rate", "schema_source_rate"])
        for group in report["groups"]:
            for label in LABELS:
                value = report["groups"][group][label]
                writer.writerow([group, label, value["n"], *(value[key]["f1"] for key in ("entity", "relation_raw", "relation_aligned", "property")),
                                 *(value[key] for key in ("parseable", "complete_output_wrapper", "strict_schema_valid", "schema_and_source_valid"))])
    pct = lambda value: f"{value * 100:.1f}%"
    lines = ["# MedicalNER 半程推理对比", "", f"固定留出样本：{len(paired)}/{len(cases)} 条配对完成；WHO 与论文各计划 24 条。参考标注为清洗后的银标。", ""]
    if report["pause"]:
        pause = report["pause"]
        lines.append(f"新版保存于 step {pause['checkpoint_step']}/504（{pause['checkpoint_step'] / 504:.1%}），训练已暂停并保留完整续训状态。旧版为既有最佳 SFT checkpoint-750。")
        lines.append("")
    lines += ["| 数据 | 模型 | 实体 F1 | 关系 F1（原词表） | 关系 F1（映射后） | JSON 完整可解析 | 新 schema 合规 | schema 与原文检查均通过 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group, title in (("overall", "总体"), ("who", "WHO"), ("articles", "论文")):
        for label in LABELS:
            value = report["groups"][group][label]
            lines.append("| " + " | ".join([title, NAMES[label], pct(value["entity"]["f1"]), pct(value["relation_raw"]["f1"]), pct(value["relation_aligned"]["f1"]),
                                            pct(value["parseable"]), pct(value["strict_schema_valid"]), pct(value["schema_and_source_valid"])]) + " |")
    lines += ["", "可汇报结论："]
    for group, title in (("overall", "总体"), ("who", "WHO"), ("articles", "论文")):
        value = report["groups"][group]
        delta = value["relation_aligned_f1_delta_new_minus_old"] * 100
        interval = value.get("paired_bootstrap_95_interval")
        interval_text = f"；配对 bootstrap 95% 区间 {interval['lower'] * 100:+.1f} 至 {interval['upper'] * 100:+.1f} 个百分点" if interval else ""
        lines.append(f"- {title}：新版映射后关系 F1 相比旧版 {delta:+.1f} 个百分点{interval_text}。")
    lines += ["", "比较方式：同一底座、同一新版 schema 提示词、同一批来源隔离的留出输入；关闭 thinking，贪心生成，4-bit NF4、BF16，每条最多 4096 新 token，每批最多 120 秒。只对两模型均已完成的配对样本计分；超时和截断保留，不能解析的输出按空预测计入漏检。实体按 label 与名称匹配，关系按有向语义端点匹配，忽略任意实体 ID；关系名映射同样应用于两模型。",
              "", "范围：这是一组 48 条样本的阶段性验证，不是完整临床金标评估。新版约半程、旧版已完成训练，训练数据和 schema 同时变化；不能把结果归因于某一项变更，也不能直接比较两次训练的 loss。",
              "", "证据文件：metrics.json、metrics.csv、case_scores.json、两份 predictions.jsonl、EVALUATION_CONTRACT.json、PAUSE_RECORD.json。所有推理均在 robo-lakeside 本地执行，未调用外部标注 API。", ""]
    (directory / "REPORT.md").write_text("\n".join(lines))
    table_rows = []
    for group, title in (("overall", "总体"), ("who", "WHO"), ("articles", "论文")):
        for label in LABELS:
            value = report["groups"][group][label]
            cells = [title, NAMES[label], pct(value["entity"]["f1"]), pct(value["relation_aligned"]["f1"]), pct(value["parseable"]), pct(value["strict_schema_valid"])]
            table_rows.append("<tr>" + "".join("<td>" + html.escape(cell) + "</td>" for cell in cells) + "</tr>")
    page = "<!doctype html><html lang='zh'><meta charset='utf-8'><title>MedicalNER 半程对比</title><style>body{font:17px system-ui;max-width:1100px;margin:48px auto;color:#15263b}h1{font-size:30px}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{padding:13px;border-bottom:1px solid #dce2eb;text-align:right}th:first-child,td:first-child{text-align:left}p{line-height:1.7}.note{color:#53647c}</style><h1>MedicalNER 半程推理对比</h1>"
    page += f"<p>配对完成 {len(paired)}/{len(cases)} 条；WHO 与论文各计划 24 条。新旧模型共用新版 schema 提示词。</p>"
    page += "<table><tr><th>数据</th><th>模型</th><th>实体 F1</th><th>映射后关系 F1</th><th>JSON 可解析</th><th>新 schema 合规</th></tr>" + "".join(table_rows) + "</table>"
    page += "<p class='note'>参考为清洗后的银标；新版约半程，旧版完成训练。48 条小样本仅支持阶段性汇报。完整判定、原始输出、映射规则与续训断点均有文件留存。</p></html>"
    (directory / "REPORT.html").write_text(page)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        for ax, metric, title in zip(axes, ("entity", "relation_aligned"), ("Entity F1", "Relation F1 (legacy aligned)")):
            for offset, label, color in ((-.18, LABELS[0], "#7b8ba5"), (.18, LABELS[1], "#167d9a")):
                values = [report["groups"][group][label][metric]["f1"] * 100 for group in ("overall", "who", "articles")]
                bars = ax.bar([i + offset for i in range(3)], values, width=.36, label="Previous SFT-750" if label == LABELS[0] else "New halfway", color=color)
                ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            ax.set_xticks(range(3), ["Overall", "WHO", "Articles"])
            ax.set_ylim(0, 108)
            ax.set_title(title)
            ax.set_ylabel("F1 (%)")
            ax.legend(fontsize=8)
        fig.suptitle(f"Frozen paired pilot: {len(paired)} / {len(cases)} silver held-outs")
        fig.savefig(directory / "comparison.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps({"status": report["status"], "paired_cases": len(paired), "groups": report["groups"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
