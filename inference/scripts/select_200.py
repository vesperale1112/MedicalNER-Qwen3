"""Draw a stratified sample and a separate error-analysis set without training/KG40 flags."""
import csv
import json
import random
from collections import Counter, defaultdict

from audit_qwen import BASE, OUT, read_corpus

DEST = BASE / "outputs/gpt62_sol_200"
SEED = 20261228


def main():
    rng = random.Random(SEED)
    with (OUT/"documents.csv").open() as f:
        eligible = [x for x in csv.DictReader(f) if not x["excluded"]]
    strata = defaultdict(list)
    for row in eligible:
        key = (row["source"], row["registry"], int(row["chars"]) > 3200)
        strata[key].append(row["id"])
    # Allocate 160 by largest remainder, without conditioning on prediction success.
    quotas = {k: 160 * len(v) / len(eligible) for k,v in strata.items()}
    counts = {k: int(n) for k,n in quotas.items()}
    for k in sorted(quotas, key=lambda k: quotas[k]-counts[k], reverse=True)[:160-sum(counts.values())]:
        counts[k] += 1
    chosen = {}
    for k, ids in sorted(strata.items()):
        for aid in rng.sample(ids, counts[k]):
            chosen[aid] = "random"
    flags = defaultdict(set)
    with (OUT/"review_edges.csv").open() as f:
        for r in csv.DictReader(f):
            for reason in r["reason"].split("|"):
                flags[reason].add(r["id"])
    complete = [x for x in eligible if x["q3_status"] == x["q4_status"] == "complete"]

    def add(reason, rows, n):
        ids = [x["id"] for x in rows if x["id"] not in chosen]
        for aid in rng.sample(ids, n):
            chosen[aid] = reason

    add("indication_disagreement", [x for x in complete if int(x["same_pair_different_indication"])], 10)
    add("negative_phrase", [x for x in complete if x["id"] in flags["negative_phrase"]], 8)
    add("abstract_quote_check", [x for x in complete if x["id"] in flags["no_exact_abstract_quote"]], 8)
    add("q3_zero_relations", [x for x in complete if x["q3_edges"] == "0" and int(x["q4_edges"]) >= 2], 4)
    add("q4_zero_relations", [x for x in complete if x["q4_edges"] == "0" and int(x["q3_edges"]) >= 2], 4)
    for model,other in [("q3","q4"),("q4","q3")]:
        add(model+"_failed", [x for x in eligible if x[model+"_status"]!="complete" and x[other+"_status"]=="complete"], 3)
    selected = [dict(a, sample_group=chosen[a["id"]]) for a in read_corpus() if a["id"] in chosen]
    rng.shuffle(selected)
    print(Counter(x["sample_group"] for x in selected))
    print("sources", Counter(x["source"] for x in selected), "longest",max(len(x["text"]) for x in selected))
    print("registry",sum(x["flags"]["is_registry_summary"] for x in selected),"decisions",Counter(x["rescreen_decision"] for x in selected))
    print("pilot",selected[0]["id"],selected[0]["title"],len(selected[0]["abstract"]))
    print("unique titles",len({x["title"].casefold() for x in selected}),"empty abstracts",sum(not x["abstract"] for x in selected))
    DEST.mkdir(exist_ok=True, parents=True)
    meta = {"seed":SEED, "eligible":len(eligible), "strata":[dict(source=k[0],registry=int(k[1]),long_text=k[2],
            available=len(v),selected=counts[k]) for k,v in strata.items()]}
    (DEST/"sample_200.json").write_text(json.dumps(dict(sampling=meta, records=selected), ensure_ascii=False, indent=2)+"\n")
    with (DEST/"selection.csv").open("w", newline="") as f:
        audit = {x["id"]:x for x in eligible}
        writer = csv.DictWriter(f,["sample_group",*eligible[0],"title","doi"])
        writer.writeheader()
        for a in selected:
            writer.writerow(dict(audit[a["id"]],sample_group=a["sample_group"],title=a["title"],doi=a["doi"]))


if __name__ == "__main__":
    main()
