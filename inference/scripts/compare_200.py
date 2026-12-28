"""Measure agreement with GPT silver labels, keeping the targeted cases separate."""
import csv
import json
import random
from collections import Counter, defaultdict

from audit_qwen import BASE, Q3, Q4
from benchmarks.framework.evaluate import FORMAT, evaluate

OUT = BASE / "outputs/gpt62_sol_200"
MODELS = {"Qwen3-8B": Q3, "Qwen4-35B": Q4}


def compare(articles, reference, edge_writer):
    groups = {"random": [], "targeted": []}
    text = {a["id"]:a["text"] for a in articles}
    for a in reference:
        groups["random" if a["sample_group"] == "random" else "targeted"].append(a)
    for a in reference:
        write_edges(edge_writer, a, a["model"], a["graph"])
    results = {}
    for model, path in MODELS.items():
        with path.open() as stream:
            preds = {p["id"]:p for line in stream if (p:=json.loads(line))["id"] in text}
        for a in reference:
            write_edges(edge_writer, a, model, preds[a["id"]]["graph"])
        for group, items in groups.items():
            refs = [dict(id=a["id"],text=text[a["id"]],graph=a["graph"]) for a in items]
            proposals = [preds[a["id"]] for a in items]
            result = evaluate(
                dict(format=FORMAT, tasks=["graph"], kind="silver", dataset_id="gpt-6.2-sol_"+group, records=refs),
                dict(format=FORMAT, tasks=["graph"], model=model, dataset_id=model+"_"+group, records=proposals),
                ["graph","graph_aligned"], include_errors=True)
            results[(group,model)] = result
    return results


def write_edges(writer, article, model, graph):
    if not graph:
        return
    entities = {e["id"]:e for e in graph["entities"]}
    for r in graph["relations"]:
        s, t = entities[r["source"]], entities[r["target"]]
        evidence = r["evidence"]
        writer.writerow([article["id"], article["sample_group"], model, s["label"], s["name"],
                         r["relation"], t["label"], t["name"],
                         evidence if isinstance(evidence,str) else " | ".join(evidence)])


def paired_intervals(articles, results):
    # Paired stratified document bootstrap on the random sample, not on individual triples.
    strata = defaultdict(list)
    for a in articles:
        if a["sample_group"] == "random":
            strata[(a["source"],a["flags"]["is_registry_summary"],len(a["text"])>3200)].append(a["id"])
    q3, q4 = (results["random",key] for key in MODELS)
    rng = random.Random(20261228)
    draws = [[i for ids in strata.values() for i in rng.choices(ids, k=len(ids))] for _ in range(2000)]
    estimates = {}
    for metric in q3["metrics"]:
        def fold(result):
            rows = {x["id"]:x["metrics"][metric] for x in result["per_document"]}
            num = {i:2*v["tp"] for i,v in rows.items()}
            den = {i:num[i]+v["fp"]+v["fn"] for i,v in rows.items()}
            return [sum(num[i] for i in ids) / sum(den[i] for i in ids) for ids in draws]
        differences = sorted(v-u for u,v in zip(fold(q3),fold(q4)))
        estimates[metric] = dict(delta=q4["metrics"][metric]["micro"]["f1"]-q3["metrics"][metric]["micro"]["f1"],
                                 p025=differences[49], p975=differences[1949])
    return estimates


def write_missed_edges(results):
    """Attribute reference-only L2 edges to endpoint or relation disagreement."""
    with (OUT/"missed_relations.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("group model id reason source_type source relation target_type target".split())
        for (group,model), result in results.items():
            reasons = Counter()
            for doc in result["per_document"]:
                metrics = doc["metrics"]
                missing = {tuple(e[1:]) for e in metrics["graph_aligned_entity"]["false_negatives"]}
                for edge in metrics["graph_aligned_relation"]["false_negatives"]:
                    n = int(tuple(edge[1:3]) in missing) + int(tuple(edge[4:6]) in missing)
                    reason = ("both_aligned", "one_unmatched", "both_unmatched")[n]
                    if doc["prediction_status"] != "complete":
                        reason = "failed"
                    reasons[reason] += 1
                    writer.writerow([group,model,doc["id"],reason,*edge[1:]])
            print(group, model, dict(reasons))


def main():
    articles = json.loads((OUT/"sample_200.json").read_text())["records"]
    reference = json.loads((OUT/"annotated_200.json").read_text())["records"]
    with (OUT/"relations_200.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("id group model source_type source relation target_type target evidence".split())
        results = compare(articles, reference, writer)
    write_missed_edges(results)
    (OUT/"random_delta_f1.json").write_text(json.dumps(paired_intervals(articles, results), indent=2)+"\n")
    with (OUT/"agreement.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("group model docs complete metric tp fp fn precision recall f1".split())
        for (group,model), result in results.items():
            for metric, scores in result["metrics"].items():
                s = scores["micro"]
                writer.writerow([group, model, result["documents"], result["prediction_status"].get("complete",0),
                                 metric, s["tp"],s["fp"],s["fn"],s["precision"],s["recall"],s["f1"]])
            (OUT/f"{group}_{model}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
