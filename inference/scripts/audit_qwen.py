"""Check both final Schema 1115 JSONL files against the deduplicated corpus in corpus order."""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
sys.path.insert(0, str(ROOT))
from scripts.schema1115_gpt62.annotate_gpt62_schema1115 import LEGAL_SIGNATURES, SCHEMA_LABELS
from data_repair.text_normalization import find_mentions

CORPUS = ROOT / "data/treatment_related_articles/filtering/rescreen_keep_review_dedup.json"
OUT = BASE / "outputs/qwen_audit"
RUNS = ROOT / "outputs/corpus_kg_extraction"
Q3 = RUNS / "qwen3_8b_v2_ep2_schema1115_vllm/merged_predictions.jsonl"
Q4 = RUNS / "qwen4_35b_schema1115_vllm/merged_predictions.jsonl"
ESTABLISHED = "therapeutically_indicated_for"
TRIAL = "investigational_treatment_for"
NEGATIVE = re.compile(r"\b(?:no (?:statistically )?(?:significant|difference|effect|benefit|improvement|evidence)|not (?:statistically )?(?:significant|effective|superior|improve|reduce)|failed to (?:improve|reduce|demonstrate))\b", re.I)
COMPARATOR = re.compile(r"placebo|sham(?: [^,;]+)?|wait[- ]?list(?: control)?|healthy controls?", re.I)


def read_corpus():
    with CORPUS.open() as f:
        for line in f:
            if line.strip() == '"records": [':
                break
        for line in f:
            if line.strip() == ']':
                break
            yield json.loads(line.strip().rstrip(','))


def graph_sets(graph):
    nodes = {e["id"]: (e["label"], " ".join(e["name"].casefold().split()))
             for e in graph["entities"]}
    edges = {(nodes[r["source"]], r["relation"], nodes[r["target"]]) for r in graph["relations"]
             if r["source"] in nodes and r["target"] in nodes}
    return set(nodes.values()), edges


def inspect(a, p, model, counts, flags):
    totals = counts["totals"]
    totals["documents"] += 1
    totals[p["status"]] += 1
    counts["source_type"][p["source_type"]] += 1
    if len(a["text"]) != p["stats"]["text_chars"] or a["title"] != p["title"]:
        totals["input_mismatch"] += 1
    dropped = p["stats"]["dropped_records"]
    if dropped["total_dropped_records"]:
        totals[p["status"] + "_with_drops"] += 1
        totals[p["status"] + "_drops"] += dropped["total_dropped_records"]
        counts["drop_reasons"].update(dropped["by_reason"])
    if p["status"] != "complete":
        counts["failures"][p["error"]] += 1
        counts["relation_stage_on_failure"][p["relation_status"]] += 1
        return set(), set()
    g = p["graph"]
    text = a["text"]
    abstract = a["abstract"]
    nodes = {e["id"]: e for e in g["entities"]}
    issues = Counter()
    totals["entities"] += len(g["entities"])
    totals["relations"] += len(g["relations"])
    totals["zero_entities"] += not nodes
    totals["zero_relations"] += not g["relations"]
    if len(nodes) != len(g["entities"]):
        issues["duplicate_entity_id"] += 1
    for e in g["entities"]:
        counts["entity_labels"][e["label"]] += 1
        if e["label"] not in SCHEMA_LABELS:
            issues["bad_entity_label"] += 1
        if not e["mentions"]:
            issues["no_mentions"] += 1
        if e["label"] != "Evidence" and e["mentions"] and all(m["end"] <= len(a["title"]) for m in e["mentions"]):
            issues["clinical_mentions_title_only"] += 1
        for m in e["mentions"]:
            totals["mentions"] += 1
            if not (0 <= m["start"] < m["end"] <= len(text)) or text[m["start"]:m["end"]] != m["text"]:
                issues["bad_offset"] += 1
    used = set()
    for r in g["relations"]:
        s, label, t = r["source"], r["relation"], r["target"]
        counts["relation_labels"][label] += 1
        if s not in nodes or t not in nodes:
            issues["dangling"] += 1
            continue
        used.update([s, t])
        if s == t:
            issues["self_edge"] += 1
        sig = (nodes[s]["label"], label, nodes[t]["label"])
        counts["signatures"]["|".join(sig)] += 1
        if sig not in LEGAL_SIGNATURES:
            issues["bad_signature"] += 1
        if not r["evidence"] or any(not q.strip() for q in r["evidence"]):
            issues["empty_evidence"] += 1
        for q in r["evidence"]:
            totals["evidence_spans"] += 1
            if q not in text:
                issues["evidence_not_exact"] += 1
                if not find_mentions(q, text):
                    issues["evidence_unmatched_after_normalization"] += 1
        reasons = []
        if not any(q in abstract for q in r["evidence"]):
            reasons.append("no_exact_abstract_quote")
            if not any(find_mentions(q, abstract) for q in r["evidence"]):
                reasons.append("no_normalized_abstract_quote")
        if any(q not in text for q in r["evidence"]):
            reasons.append("not_verbatim")
        if label in (ESTABLISHED, "improved_by", "relieved_by"):
            if any(NEGATIVE.search(q) for q in r["evidence"]):
                reasons.append("negative_phrase")
            if COMPARATOR.fullmatch(nodes[s if label == ESTABLISHED else t]["name"]):
                reasons.append("comparator")
            if a["flags"]["is_registry_summary"]:
                reasons.append("registry_positive")
        if reasons:
            issues.update(reasons)
            flags.writerow([a["id"], model, "|".join(reasons), nodes[s]["name"], label,
                            nodes[t]["name"], " | ".join(r["evidence"])])
    totals["isolated"] += len(nodes.keys() - used)
    counts["checks"].update(issues)
    counts["docs_with_check"].update(issues.keys())
    return graph_sets(g)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    q3, q4 = defaultdict(Counter), defaultdict(Counter)
    groups = defaultdict(Counter)
    seen = set()
    with Q3.open() as left, Q4.open() as right, (OUT/"documents.csv").open("w", newline="") as docs, (OUT/"review_edges.csv").open("w", newline="") as edges:
        flags = csv.writer(edges)
        flags.writerow("id model reason source relation target evidence".split())
        rows = csv.writer(docs)
        rows.writerow("id source decision registry chars excluded q3_status q4_status q3_drops q4_drops q3_entities q4_entities common_entities q3_edges q4_edges common_edges same_pair_different_indication".split())
        for a, p, q in zip(read_corpus(), map(json.loads, left), map(json.loads, right), strict=True):
            aid = a["id"]
            if aid in seen or not aid == p["id"] == q["id"]:
                raise ValueError(f"ID mismatch or duplicate at {aid}")
            seen.add(aid)
            e3, r3 = inspect(a, p, "q3", q3, flags)
            e4, r4 = inspect(a, q, "q4", q4, flags)
            reg = int(a["flags"]["is_registry_summary"])
            exclude = [k for k in ("in_train_base","in_train_gpt62","in_kg40") if a["flags"][k]]
            both = p["status"] == q["status"] == "complete"
            same_e, same_r = len(e3 & e4), len(r3 & r4)
            flip = sum((s, TRIAL if v == ESTABLISHED else ESTABLISHED, t) in r4
                       for s, v, t in r3 if v in (ESTABLISHED, TRIAL))
            drops = [x["stats"]["dropped_records"]["total_dropped_records"] for x in (p, q)]
            rows.writerow([aid,a["source"],a["rescreen_decision"],reg,len(a["text"]),"|".join(exclude),
                           p["error"] or p["status"],q["error"] or q["status"],*drops,
                           len(e3),len(e4),same_e,len(r3),len(r4),same_r,flip])
            for key in ("all", "overlap" if exclude else "eligible", "registry" if reg else "other",
                        "multiwindow" if len(a["text"]) > 3200 else "one_window", a["source"]):
                c = groups[key]
                c["docs"] += 1
                c["q3_failed"] += p["status"] != "complete"
                c["q4_failed"] += q["status"] != "complete"
                if both:
                    c.update(dict(both=1, e3=len(e3), e4=len(e4), common_e=same_e, r3=len(r3), r4=len(r4),
                                  common_r=same_r, same_edges=int(r3==r4), no_common_nonempty=int(bool(r3 or r4) and not same_r),
                                  indication_flips=flip, docs_flip=bool(flip), both_empty=not (r3 or r4)))
    summary = dict(q3=q3, q4=q4, groups=groups)
    (OUT/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(q3["totals"], q4["totals"], groups["all"])


if __name__ == "__main__":
    main()
