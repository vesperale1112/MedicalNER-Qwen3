"""Find existing positives and rank public corpus records for targeted re-annotation."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

from build_release import CORPUS, RELEASE, checked, graph, read_json, sha


WORK = RELEASE / "long_tail"
PLAN = WORK / "candidates.json"
GOAL_GROUPS = 5
NODE_GOAL_GROUPS = 12
NEW_NODES = ("Predisposing Factor", "Prognosis")
NODE_PATTERNS = {
    "Predisposing Factor": r"childhood (?:maltreatment|adversit\w*|trauma|abus\w*)|family history|familial risk|genetic predisposition|predispos\w*|adverse childhood experiences|early life adversit\w*",
    "Prognosis": r"prognos\w*|relapse|recurren\w*|remission|mortality|survival|poorer outcomes|long.term outcomes|sustained recovery|persistent impairment",
}
RELATION_PATTERNS = {
    "relapses_to": r"relaps\w*|recurren\w*|again met (?:the )?criteria",
    "associated_with_prognosis": NODE_PATTERNS["Prognosis"],
    "has_clinical_guideline": r"practice guideline|national guideline|clinical guideline|treatment guideline|NICE guideline|clinical practice recommendation",
    "relieved_by": r"reliev\w*|alleviat\w*|reduc\w*|improv\w*",
    "contraindicated_for": r"contraindicat\w*|should not (?:be |receive|use)|must not|do not (?:recommend|offer|use|provide)|unsuitable",
    "diagnosed_with": r"diagnosed with|met (?:the )?(?:DSM.{0,20} |diagnostic )?criteria for|diagnosis of",
    "combined_with": r"combin\w+ with|in combination with|adjunct\w*|augmentation|coadministr\w*|concomitant use",
    "contraindicated_in": r"contraindicat\w*|should not (?:be |receive|use)|must not|do not (?:recommend|offer|use|provide)|unsuitable",
    "avoid_with": r"avoid\w*|do not \w+|should not (?:be |use)|recommend\w* against",
    "recommends": r"recommend\w*|should use|should provide|offer\w*",
    "updated_from": r"replac\w*|revision of|updates? (?:and replace\w* )?(?:the )?(?:previous|prior|guideline)|update to the",
    "recommended_by": r"guideline.{0,100}(?:cit\w*|based on|recommend\w*)|(?:cit\w*|recommend\w*) by.{0,100}guideline",
    "improved_by": r"(?:significantly |greater )?improv\w*|beneficial effect|greater gains|increase\w*",
    "increases_probability_of": r"higher risk|risk factors? for|increase\w* (?:the )?(?:risk|likelihood|odds)|predispos\w*|predict\w*|associated with",
    "affects_patient": r"famil(?:ial|y) history|maltreatment|adversit\w*|traum\w*|predispos\w*",
    "causes_side_effect": r"adverse (?:effect|event|reaction)|side effect|induced|treatment emergent",
    "requires_action": r"high risk|monitor\w*|requir\w*|prophylaxis|prevent\w*|was indicated",
}
TYPES_HINTS = {
    "Guideline": r"guideline|NICE |guidance|practice parameter",
    "Communication Strategy": r"communicat\w*|language|shared decision|counsel\w*|interpreter|explain\w*",
    "Medication": r"drug|medicine|medication|antidepressant|antipsychotic|pharmac\w+",
    "Treatment Plan": r"treatment (?:plan|regimen|protocol|strateg\w+)|multimodal|stepped.care|multicomponent|integrated (?:care|treatment)|combined (?:care|therapy|treatment)",
    **NODE_PATTERNS,
}


def signature(row):
    return row["source_type"], row["label"], row["target_type"]


def body_for(record, origin):
    user = record["messages"][1]["content"]
    if origin.startswith("public_"):
        return user
    delimiter = "\n\nAbstract:\n" if origin == "research_article" else "\n\nSource text:\n"
    return user.split(delimiter, 1)[1].strip()


def source_for(record, origin):
    user = record["messages"][1]["content"]
    if origin.startswith("public_"):
        return user
    section = "Bibliographic metadata:\n" if origin == "research_article" else "Canonical WHO metadata:\n"
    delimiter = "\n\nAbstract:\n" if origin == "research_article" else "\n\nSource text:\n"
    fields = json.loads(user.split(delimiter, 1)[0].split(section, 1)[1])
    additions = [f"{key}: {value}" for key, value in fields.items()
                 if isinstance(value, str) and value and value not in user]
    if additions:
        user += "\n\nVerbatim decoded fields from the supplied input metadata:\n" + "\n".join(additions)
    return re.sub(r"(Brief Summary|Detailed Description)(?=[A-Z])", r"\1\n", user)


def pool_records(release):
    train = release["source_pool"]["train"]
    excluded = {item["group_id"] for item in train["manual20_excluded_from_train_coverage"]}
    metadata = {item["sample_sha256"]: item for item in read_json(CORPUS / "data/sample_manifest.json")
                if item["split"] == "train"}
    for record in read_json(checked(CORPUS / "data/train.json", train["sha256"])):
        item = metadata[sha(record)]
        if item["group_id"] not in excluded:
            yield record, item


def external_sources():
    path = WORK / "public_sources.json"
    if not path.exists():
        return
    samples = set()
    for item in read_json(path):
        sample = item["sample_id"]
        if sample in samples or not item["source_url"].startswith(("https://www.nice.org.uk/", "https://pubmed.ncbi.nlm.nih.gov/")):
            raise ValueError("Duplicate or unexpected public source")
        samples.add(sample)
        record = {"messages": [{"role": "system", "content": "Public clinical source excerpt."},
                               {"role": "user", "content": item["text"]},
                               {"role": "assistant", "content": '<output>{"entities":[],"relations":[]}</output>'}],
                  "source_url": item["source_url"]}
        group = item.get("group_id", sample)
        meta = dict(sample_id=sample, group_id=group, source_type=item["source_type"],
                    source_url=item["source_url"], sample_sha256=sha(record))
        if item.get("proposals"):
            meta["proposals"] = item["proposals"]
        yield record, meta, [tuple(key) for key in item["targets"]]


def rank_records(release, needs):
    groups = defaultdict(dict)
    patterns = {key: re.compile(value, re.I) for key, value in RELATION_PATTERNS.items()}
    hints = {key: re.compile(value, re.I) for key, value in TYPES_HINTS.items()}
    for record, meta in pool_records(release):
        body = body_for(record, meta["source_type"])
        if len(body) < 120 or len(body.encode()) > 9_000:
            continue
        label_counts = Counter(entity["label"] for entity in graph(record)["entities"])
        group = meta["group_id"]
        matches = {key: len(pattern.findall(body)) for key, pattern in patterns.items()}
        mentions = {key: len(pattern.findall(body)) for key, pattern in hints.items()}
        for key in needs:
            source, relation, target = key
            trigger = mentions[source] if not relation else matches[relation]
            if not trigger:
                continue
            endpoints = (source, target) if relation else (source,)
            expected = [min(3, label_counts[label]) + min(3, mentions.get(label, 0)) for label in endpoints]
            if not all(expected):
                continue
            if relation == "combined_with" and source == target and label_counts[source] < 2:
                continue
            score = 3 * min(trigger, 4) + 3 * sum(expected) + int(meta["source_type"] == "who_icd11")
            candidate = (score, -len(body), meta["sample_id"])
            if group not in groups[key] or candidate > groups[key][group]:
                groups[key][group] = candidate
    return {key: sorted(groups[key].values(), reverse=True) for key in needs}


def build_plan():
    release = read_json(RELEASE / "STAGE_RELEASE.json")
    with checked(RELEASE / "coverage.csv", release["coverage_sha256"]).open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    reuse, needs = defaultdict(list), {}
    for row in rows:
        if row["kind"] == "entity" and row["source_type"] in NEW_NODES:
            needs[(row["source_type"], "", "")] = NODE_GOAL_GROUPS
        if row["kind"] != "relation":
            continue
        key = signature(row)
        if row["priority"] in {"P0_annotate", "P1_add_sources"}:
            needs[key] = GOAL_GROUPS - int(row["stage_source_groups"])
        if row["priority"] == "P1_review_pool":
            for sample in row["additional_pool_sample_ids"].split(" | ")[:GOAL_GROUPS - int(row["stage_source_groups"])]:
                if sample:
                    reuse[sample].append(key)
    ranked = rank_records(release, needs)
    proposed = defaultdict(set)
    # Stage the strongest six per signature first, then expand only for remaining gaps.
    for key, candidates in ranked.items():
        limit = 30 if not key[1] else 24
        for rank, (score, _, sample_id) in enumerate(candidates[:limit]):
            proposed[sample_id].add((rank, -score, key))
    candidates = [{"sample_id": sample_id, "tasks": [{"rank": rank, "key": key} for rank, _, key in sorted(tasks)]}
                  for sample_id, tasks in proposed.items()]
    candidates.sort(key=lambda row: (row["tasks"][0]["rank"], -len(row["tasks"]), row["sample_id"]))
    WORK.mkdir(exist_ok=True)
    result = {"baseline_coverage_sha256": release["coverage_sha256"],
              "targets": [{"key": key, "groups": count, "candidate_groups": len(ranked[key])} for key, count in needs.items()],
              "reuse": dict(reuse), "api_candidates": candidates}
    PLAN.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(reuse)} reusable source records and {len(candidates)} ranked API candidates for {len(needs)} targets", flush=True)


if __name__ == "__main__":
    build_plan()
