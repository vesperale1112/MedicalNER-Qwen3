"""Compare matched 1026/1115 predictions and run focused two-stage 1115 diagnostics."""

import argparse
from collections import Counter
import csv
import json
import os
import subprocess
import sys
import time

from build_release import ONTOLOGY, PREVIOUS, RELEASE, SIGNATURES, checked, protocol, read_json, sha, write_json
from build_balanced_long_tail import BALANCED
from plan_long_tail_evaluation import CASE_PATH, EVALUATION, PLAN_PATH
from run_long_tail_training import OUT, STATUS, verify


BASELINE = PREVIOUS / "evaluation/sequence_eos_recovered"
OLD_ONTOLOGY = read_json(PREVIOUS / "implementation/agent/kg_agent/ontology.json")
COMMON_LABELS = set(ONTOLOGY["node_labels"]) & set(OLD_ONTOLOGY["node_labels"])


def canonical_edge(source, relation, target):
    if relation in ("is_core_symptom_of", "is_associated_symptom_of"):
        relation = "is_symptom_of"
    elif relation == "required_for_diagnosis_of":
        relation = "required_for"
    elif relation == "supports_diagnostic_criterion":
        relation = "supports_Diagnostic Criterion_of"
    elif relation == "has_diagnostic_criterion" and (source[0], target[0]) == ("Disease", "Diagnostic Criterion"):
        return target, "required_for", source
    elif relation == "rules_out" and source[0] == target[0] == "Disease":
        relation = "differentiates_from"
    elif relation == "supports_diagnosis_of" and (source[0], target[0]) == ("Symptom", "Disease"):
        relation = "suggests"
    elif relation == "causes" and (source[0], target[0]) == ("Etiology", "Disease"):
        relation = "contributes_to"
    elif relation == "associated_with_poor_prognosis" and source[0] == target[0] == "Disease":
        relation = "associated_with_prognosis"
    elif relation == "combined_with" and (source[0], target[0]) == ("Treatment", "Medication"):
        return target, relation, source
    return source, relation, target


def edge_signature(edge):
    return edge[0][0], edge[1], edge[2][0]


OLD_PAIRS = {edge_signature(canonical_edge((row["source_label"], ""), row["relation"], (target, "")))
             for row in OLD_ONTOLOGY["source_relations"] for target in row["target_labels"]}
NEW_ONLY = set(SIGNATURES) - OLD_PAIRS


def graph_atoms(graph, aliases=None):
    aliases = aliases or {}
    entity_map = {entry["id"]: (entry["label"], protocol.normalize_name(entry["name"])) for entry in graph["entities"]}
    entity_map = {key: aliases.get(value, value) for key, value in entity_map.items()}
    entities = set(entity_map.values())
    edges = {canonical_edge(entity_map[row["source"]], row["relation"], entity_map[row["target"]])
             for row in graph["relations"] if row["source"] in entity_map and row["target"] in entity_map}
    return entities, edges


def scope_atoms(atoms, labels, signature_filter):
    entities, edges = atoms
    return {entity for entity in entities if entity[0] in labels}, {edge for edge in edges if signature_filter(edge_signature(edge))}


def common_atoms(atoms):
    return scope_atoms(atoms, COMMON_LABELS, lambda key: key[0] in COMMON_LABELS and key[2] in COMMON_LABELS and key not in NEW_ONLY)


def manual_atoms(case):
    reference = case["references"]["schema_aligned"]["union_pairwise_intersections"]
    return {tuple(row) for row in reference["entities"]}, {canonical_edge(tuple(a), r, tuple(b)) for a, r, b in reference["relations"]}


def focus_atoms(case):
    entities = [(label, protocol.normalize_name(name)) for label, name, *_ in case["entities"]]
    edges = {(entities[source], relation, entities[target]) for source, relation, target in case["edges"]}
    aliases = {(label, protocol.normalize_name(name)): entities[index]
               for index, (label, _, *names) in enumerate(case["entities"]) for name in names}
    return (set(entities), edges), aliases


def tally(gold, pred, invalid=0):
    return {"tp": len(gold & pred), "fp": len(pred - gold) + invalid, "fn": len(gold - pred)}


def metric(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else 0,
                recall=tp / (tp + fn) if tp + fn else 0, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)


def completion(prediction):
    trace = prediction["trace"]
    relation = bool(trace["generation_complete"])
    return bool(trace.get("entity_complete", relation)), relation


def evaluate_case(case, prediction, view):
    entity_complete, relation_complete = completion(prediction)
    gold = graph_atoms(case["gold"]) if case["cohort"] == "development" else manual_atoms(case)
    gold_e, gold_r = common_atoms(gold)
    pred_e, pred_r = common_atoms(graph_atoms(prediction[view]))
    trace = prediction["trace"]
    raw_view = view == "raw_graph"
    return dict(id=case["id"], origin=case["source_type"], entity_complete=entity_complete, relation_complete=relation_complete,
                entity=tally(gold_e, pred_e if entity_complete else set(), trace.get("invalid_entity_attempts", 0) if raw_view else 0),
                relation=tally(gold_r, pred_r if relation_complete else set(), trace.get("invalid_relation_attempts", 0) if raw_view else 0))


def focus_case(case, prediction):
    (gold_e, gold_r), aliases = focus_atoms(case)
    signatures = {edge_signature(edge) for edge in gold_r}
    pred_e, pred_r = scope_atoms(graph_atoms(prediction["filtered_graph"], aliases), {node[0] for node in gold_e}, signatures.__contains__)
    entity_complete, relation_complete = completion(prediction)
    if not entity_complete:
        pred_e = set()
    if not relation_complete:
        pred_r = set()
    # Medication coadministration is symmetric within the same entity type.
    pred_r = {next((edge for edge in gold_r if edge == (target, relation, source)), (source, relation, target))
              if relation == "combined_with" and source[0] == target[0] == "Medication" else (source, relation, target)
              for source, relation, target in pred_r}
    return dict(id=case["id"], origin=case["source_type"], entity_complete=entity_complete, relation_complete=relation_complete,
                entity=tally(gold_e, pred_e), relation=tally(gold_r, pred_r),
                signatures_expected=sorted(signatures), signatures_found=sorted({edge_signature(edge) for edge in pred_r}),
                relation_matched=sorted(gold_r & pred_r), relation_missed=sorted(gold_r - pred_r), relation_extra=sorted(pred_r - gold_r))


def aggregate(rows):
    return dict(n=len(rows), **{kind: metric([row[kind] for row in rows]) for kind in ("entity", "relation")},
                entity_complete=sum(row["entity_complete"] for row in rows), relation_complete=sum(row["relation_complete"] for row in rows))


def read_predictions(path):
    if not path.exists():
        return []
    content = path.read_bytes().split(b"\n")
    if content[-1]:
        raise ValueError(f"Prediction file ends in an incomplete record: {path}")
    return [json.loads(line) for line in content[:-1] if line]


def receipt_inputs(plan):
    result = read_json(STATUS)
    if result["status"] != "complete":
        raise ValueError("Both formal adapters must be verified before inference")
    manifest_path = checked(BALANCED / "STAGE_RELEASE.json", plan["training_release_sha256"])
    manifest = read_json(manifest_path)
    for stage, saved in result["stages"].items():
        actual = verify(manifest, stage, False)
        if actual["weights_sha256"] != saved["weights_sha256"]:
            raise ValueError(f"Saved {stage} weights do not match the orchestrator receipt")
    return result["stages"]


def load_plan():
    plan = read_json(PLAN_PATH)
    return plan, read_json(checked(CASE_PATH, plan["case_sha256"]))


def infer_shard(shard):
    from semantic.runtime import SemanticGenerator, run_documents

    plan, cases = load_plan()
    receipts = receipt_inputs(plan)
    outputs = EVALUATION / f"predictions_{shard}.jsonl"
    batches = plan["batches"][shard::2]
    finished = {(row["id"], row["mode"]) for row in read_predictions(outputs)}
    generator = SemanticGenerator(str(RELEASE.parents[2] / "models/Qwen3-8B"), receipts["entities"]["output"],
                                  receipts["relations"]["output"], max_input_tokens=plan["max_input"],
                                  max_new_tokens=plan["max_output"], batch_size=plan["batch"])
    weights = {stage: receipt["weights_sha256"] for stage, receipt in receipts.items()}
    write_json(EVALUATION / f"provenance_{shard}.json", dict(weights_sha256=weights, case_sha256=plan["case_sha256"],
               batch_size=plan["batch"], deadline_seconds=plan["deadline_seconds"], devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               weight_verification=generator.weight_verification))
    with outputs.open("a", encoding="utf-8", buffering=1) as stream:
        for batch_index, batch in enumerate(batches, start=1):
            modes = ("live", "oracle") if cases[batch[0]]["cohort"] == "focus1115" else ("live",)
            for mode in modes:
                if all((key, mode) in finished for key in batch):
                    continue
                documents = [{field: cases[key][field] for field in ("id", "text", "metadata")} for key in batch]
                if mode == "oracle":
                    for document in documents:
                        document["oracle_entities"] = [{"id": protocol.entity_id(label, name), "label": label, "name": name,
                                                       "grounding_verified": True} for label, name, *_ in cases[document["id"]]["entities"]]
                start = time.monotonic()
                rows = run_documents(documents, generator, variant="full_source", entity_variant="full_source", mode=mode,
                                     deadline=start + plan["deadline_seconds"])
                if [row["id"] for row in rows] != batch:
                    raise ValueError("Inference returned wrong document IDs")
                for row in rows:
                    key = row["id"], mode
                    if key in finished:
                        continue
                    record = dict(id=row["id"], mode=mode, prediction=row, adapter_weights_sha256=weights)
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    finished.add(key)
                stream.flush()
                os.fsync(stream.fileno())
                print(f"GPU {shard} batch {batch_index}/{len(batches)} {mode} {time.monotonic()-start:.1f}s", flush=True)


def old_predictions(all_ids):
    expected = {stage: value["weights_sha256"] for stage, value in read_json(PREVIOUS / "TRAINING_RESULTS.json").items()}
    baseline = {}
    for path in sorted(BASELINE.glob("predictions.shard*.jsonl")):
        for row in read_predictions(path):
            if row["id"] in all_ids:
                if row["id"] in baseline or row["adapter_weights_sha256"] != expected:
                    raise ValueError("Baseline prediction identity or weights mismatch")
                baseline[row["id"]] = row["prediction"]
    if baseline.keys() != all_ids:
        raise ValueError("Missing paired baseline predictions")
    return baseline


def score():
    plan, cases = load_plan()
    expected = {key for key, row in cases.items() if row["cohort"] != "focus1115"}
    baseline = old_predictions(expected)
    receipts = receipt_inputs(plan)
    actual_weights = {stage: item["weights_sha256"] for stage, item in receipts.items()}
    predictions = {}
    for path in sorted(EVALUATION.glob("predictions_*.jsonl")):
        for row in read_predictions(path):
            key = row["id"], row["mode"]
            if key in predictions or row["adapter_weights_sha256"] != actual_weights:
                raise ValueError("Duplicate evaluation result or different model weights")
            predictions[key] = row["prediction"]
    expected_keys = {(key, "live") for key in cases} | {(key, "oracle") for key in cases if key not in expected}
    if predictions.keys() != expected_keys:
        raise ValueError("Evaluation result population is incomplete")
    benchmark, by_case = {}, {}
    for version, run in (("1026", baseline), ("1115", {key: predictions[key, "live"] for key in expected})):
        benchmark[version], by_case[version] = {}, {}
        for cohort in ("development", "manual20"):
            benchmark[version][cohort], by_case[version][cohort] = {}, {}
            members = [key for key in cases if cases[key]["cohort"] == cohort]
            for view in ("raw_graph", "filtered_graph"):
                rows = [evaluate_case(cases[key], run[key], view) for key in members]
                benchmark[version][cohort][view] = aggregate(rows)
                by_case[version][cohort][view] = rows
    focus, focus_breakdown = {}, {}
    for mode in ("live", "oracle"):
        rows = [focus_case(case, predictions[key, mode]) for key, case in cases.items() if case["cohort"] == "focus1115"]
        focus[mode] = aggregate(rows)
        focus_breakdown[mode] = rows
        hits = {tuple(value) for row in rows for value in row["signatures_found"]}
        total = {tuple(value) for row in rows for value in row["signatures_expected"]}
        focus[mode].update(signatures_found=len(hits), signatures_expected=len(total))
    result = dict(status="complete", cases=len(cases), case_sha256=plan["case_sha256"], weights_sha256=actual_weights,
                  benchmark=benchmark, focus1115=focus, external_api_requests=0)
    write_json(EVALUATION / "metrics.json", result)
    write_json(EVALUATION / "case_scores.json", dict(paired=by_case, focus1115=focus_breakdown))
    with (EVALUATION / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["version", "cohort", "view", "samples", "entity_p", "entity_r", "entity_f1", "relation_p", "relation_r", "relation_f1", "both_stages_completed"])
        for version, cohorts in benchmark.items():
            for cohort, views in cohorts.items():
                for view, value in views.items():
                    writer.writerow([version, cohort, view, value["n"],
                                     *(value[kind][field] for kind in ("entity", "relation") for field in ("precision", "recall", "f1")),
                                     value["relation_complete"]])
    write_report(result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def write_report(result):
    percent = lambda x: f"{x:.2%}"
    lines = ["# Schema 1115 双阶段评测", "", "冻结开发集抽取 64 条，共 32 条 WHO 文本与 32 篇论文，保留原批次与生成预算。人标集用 20 篇论文中至少两人一致的参考。",
             "共享词表评分采用标签、完整名称及有向边的精确匹配。对两处 schema 迁移使用相同映射。原始生成失败计入漏检，非法尝试计入误检。",
             "", "| 评测集 | 版本 | 实体 F1 | 端到端关系 F1 | 两阶段完成 |", "| --- | --- | ---: | ---: | ---: |"]
    for cohort, title in (("development", "冻结开发集"), ("manual20", "人工标注集")):
        for version, cohorts in result["benchmark"].items():
            value = cohorts[cohort]["raw_graph"]
            lines.append(f"| {title} | {version} | {percent(value['entity']['f1'])} | {percent(value['relation']['f1'])} | {value['relation_complete']}/{value['n']} |")
    focus = result["focus1115"]
    live, oracle = focus["live"], focus["oracle"]
    lines.extend(["", "## 1115 长尾探针", "",
                  f"12 条未参加训练的公开原文摘录覆盖 {live['signatures_expected']} 种关系签名。端到端实体 F1 为 {percent(live['entity']['f1'])}，关系命中 {live['relation']['tp']}/{live['relation']['tp']+live['relation']['fn']} 条，关系 F1 为 {percent(live['relation']['f1'])}。",
                  f"向关系阶段提供正确实体后，关系命中 {oracle['relation']['tp']}/{oracle['relation']['tp']+oracle['relation']['fn']} 条，F1 为 {percent(oracle['relation']['f1'])}。",
                  "长尾探针按预先标定的类型和签名计分。关系每条都要求方向和端点匹配，同型药物联合按对称语义匹配。探针用于诊断新增类型与关系的识别能力，样本规模有限。",
                  "", "[逐例分数](case_scores.json) · [全部指标](metrics.json)", ""])
    (EVALUATION / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def launch():
    plan, _ = load_plan()
    receipt_inputs(plan)
    jobs = []
    for shard in range(2):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard), OMP_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false",
                   PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        with (EVALUATION / f"gpu_{shard}.log").open("a", encoding="utf-8") as log:
            jobs.append(subprocess.Popen([sys.executable, __file__, "--shard", str(shard)], stdout=log, stderr=subprocess.STDOUT, env=env))
    status_path = EVALUATION / "STATUS.json"
    write_json(status_path, dict(status="running", pids=[job.pid for job in jobs]))
    print("Evaluation workers launched", [job.pid for job in jobs], flush=True)
    codes = [job.wait() for job in jobs]
    if any(codes):
        write_json(status_path, dict(status="failed", exit_codes=codes))
        raise RuntimeError("Evaluation worker failed")
    score()
    write_json(status_path, dict(status="complete", exit_codes=codes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    launch() if args.shard is None else infer_shard(args.shard)
