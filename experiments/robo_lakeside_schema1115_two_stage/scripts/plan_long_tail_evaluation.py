"""Freeze paired legacy batches and a source-disjoint, focused 1115 probe."""

from collections import Counter

from build_release import CORPUS, PREVIOUS, RELEASE, SIGNATURES, checked, normalized_doi, protocol, read_json, sha, write_json
from build_balanced_long_tail import BALANCED, load_stage
from long_tail_candidates import WORK, external_sources


EVALUATION = WORK / "evaluation"
FOCUS = WORK / "focus_1115.json"
PLAN_PATH = EVALUATION / "PLAN.json"
CASE_PATH = EVALUATION / "cases.json"
BATCH = 4
DEADLINE = 240
MAX_NEW = 4096


def title_key(value):
    return protocol.normalize_name(value).strip(".")


def frozen_cases():
    old = read_json(PREVIOUS / "STAGE_RELEASE.json")
    reference = read_json(PREVIOUS / "manual20/REFERENCE_CONTRACT.json")
    dev_path = checked(PREVIOUS / "data/evaluation_294.json", old["evaluation_file_sha256"])
    human_path = checked(PREVIOUS / "manual20/REFERENCES.json", reference["reference_sha256"])
    dev = [dict(row, cohort="development") for row in read_json(dev_path)]
    human = [dict(row, cohort="manual20") for row in read_json(human_path)]
    if len(dev) != 294 or len(human) != 20:
        raise ValueError("Unexpected frozen baseline population")
    batches = [dev[index:index + BATCH] for index in range(0, len(dev), BATCH)]
    mixed = [batch for batch in batches if len(batch) == 4 and sum(c["source_type"] == "who_icd11" for c in batch) == 2]
    mixed.sort(key=lambda batch: sum(len(case["text"]) for case in batch))
    selected = []
    for quartile in range(4):
        stratum = [batch for rank, batch in enumerate(mixed) if rank * 4 // len(mixed) == quartile]
        stratum.sort(key=lambda batch: sha(["paired-1115", *(case["id"] for case in batch)]))
        selected.extend(stratum[:4])
    human_batches = [human[index:index + BATCH] for index in range(0, len(human), BATCH)]
    return human_batches + selected, {"dev": sha(dev_path.read_bytes()), "manual20": sha(human_path.read_bytes())}


def focus_cases(train_manifest):
    probes = read_json(FOCUS)
    training_rows = [row for item in train_manifest["stages"].values() for row in load_stage(BALANCED, item).values()]
    training_groups = {row["group_id"] for row in training_rows}
    historical = read_json(CORPUS / "data/sample_manifest.json")
    manual = read_json(PREVIOUS / "manual20/REFERENCES.json")
    source_metadata = historical + [row["source"] for row in manual]
    titles = {title_key(row["title"]) for row in source_metadata if row.get("title")}
    dois = {normalized_doi(row["doi"]) for row in source_metadata if row.get("doi")}
    public_training_groups = {meta["group_id"] for _, meta, _ in external_sources()}
    sentinels = {probe["id"]: [protocol.normalize_name(line) for line in probe["text"].splitlines() if len(line.split()) >= 8]
                 for probe in probes}
    text_hits = Counter()
    for row in training_rows:
        body = protocol.normalize_name(row["task_input"]["text"])
        for probe_id, phrases in sentinels.items():
            text_hits[probe_id] += any(phrase in body for phrase in phrases)
    for probe in probes:
        key = probe["id"]
        if (probe["group_id"] in (training_groups | public_training_groups) or text_hits[key]
                or (probe.get("title") and title_key(probe["title"]) in titles)
                or (probe.get("doi") and normalized_doi(probe["doi"]) in dois)):
            raise ValueError(f"Focus probe overlaps an existing source or train excerpt: {key}")
        if any(alias not in probe["text"] for _, *names in probe["entities"] for alias in names):
            raise ValueError(f"Focus entity is ungrounded: {key}")
        for source, relation, target in probe["edges"]:
            if (probe["entities"][source][0], relation, probe["entities"][target][0]) not in SIGNATURES:
                raise ValueError(f"Undeclared focus edge: {key}")
        origin = "public_guideline" if probe["group_id"].startswith("nice:") else "public_article_excerpt"
        probe.update(cohort="focus1115", source_type=origin,
                     metadata=dict(source_type=origin, source_group_id=probe["group_id"]))
    return probes


def main():
    training = read_json(BALANCED / "STAGE_RELEASE.json")
    batches, source_hashes = frozen_cases()
    focus = focus_cases(training)
    focus_batches = [focus[index:index + BATCH] for index in range(0, len(focus), BATCH)]
    batches = focus_batches + batches
    cases = {case["id"]: case for batch in batches for case in batch}
    if len(cases) != sum(map(len, batches)) or Counter(case["cohort"] for case in cases.values()) != {
        "development": 64, "manual20": 20, "focus1115": 12
    }:
        raise ValueError("Unexpected evaluation sample count")
    EVALUATION.mkdir(exist_ok=True)
    write_json(CASE_PATH, cases)
    plan = {"batches": [[case["id"] for case in batch] for batch in batches],
            "source_hashes": {**source_hashes, "focus": sha(FOCUS.read_bytes())}, "case_sha256": sha(CASE_PATH.read_bytes()),
            "training_release_sha256": sha((BALANCED / "STAGE_RELEASE.json").read_bytes()),
            "batch": BATCH, "max_input": 8192, "max_output": MAX_NEW, "deadline_seconds": DEADLINE,
            "paired_selection": "16 intact prior batches with 2 WHO and 2 papers each; four per input-length quartile",
            "focus_scope": "manually specified exact source excerpts and typed edges; entity and relation metrics count only explicitly probed labels/signatures"}
    write_json(PLAN_PATH, plan)
    print(f"Frozen {len(cases)} cases in {len(batches)} batches; 12 also assigned an oracle-entity diagnostic", flush=True)


if __name__ == "__main__":
    main()
