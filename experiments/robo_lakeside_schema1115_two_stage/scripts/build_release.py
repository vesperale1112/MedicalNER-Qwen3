"""Migrate the frozen two-stage training files and audit the full annotation pool."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from compile_schema import CORPUS, ONTOLOGY_FILE, PREVIOUS, RELEASE, WORKBOOK

AGENT = RELEASE / "implementation/agent"
sys.path.insert(0, str(AGENT))
from generative.chat import render_prompt
from kg_agent.contracts import ONTOLOGY
from semantic import protocol
from semantic.data import sha, validate_row


STAGES = ("entities", "relations")
STAGE_KINDS = {"entities": "entity", "relations": "relation"}
CUTOFF = 8192
RENAMED = ("Disease", "associated_with_poor_prognosis", "Disease")
REVERSED = ("Treatment", "combined_with", "Medication")
SIGNATURES = {(row["source_label"], row["relation"], target): row
              for row in ONTOLOGY["source_relations"] for target in row["target_labels"]}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def checked(path, digest):
    if sha(path.read_bytes()) != digest:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def migrate_edge(edge, labels):
    signature = labels[edge["source"]], edge["relation"], labels[edge["target"]]
    if signature == RENAMED:
        return {**edge, "relation": "associated_with_prognosis"}, "renamed_poor_prognosis"
    if signature == REVERSED:
        return {**edge, "source": edge["target"], "target": edge["source"]}, "reversed_combined_with"
    if signature not in SIGNATURES:
        raise ValueError(f"Unsupported 1026 edge: {signature}")
    return edge, None


class Coverage:
    def __init__(self):
        self.counts = Counter()
        self.groups = defaultdict(set)
        self.by_origin = defaultdict(Counter)
        self.candidates = defaultdict(dict)

    def add(self, key, group_id, origin, sample_id=None):
        self.counts[key] += 1
        self.groups[key].add(group_id)
        self.by_origin[key][origin] += 1
        if sample_id and len(self.candidates[key]) < 5:
            self.candidates[key].setdefault(group_id, sample_id)


def count_stage_targets(row, coverage):
    origin, group = row["metadata"]["source_type"], row["group_id"]
    if row["stage"] == "entities":
        for entity in row["target"]:
            coverage.add(("entity", entity["label"]), group, origin)
    else:
        labels = {item["id"]: item["label"] for item in row["task_input"]["entities"]}
        for edge in row["target"]:
            coverage.add(("relation", labels[edge["source"]], edge["relation"], labels[edge["target"]]), group, origin)


def migrate_stage(stage, baseline, destination, tokenizer, coverage):
    receipt = baseline["stages"][stage]
    path = checked(PREVIOUS / receipt["file"], receipt["sha256"])
    result_path = destination / path.name
    counts, changes = Counter(), Counter()
    lengths, sample_ids = [], set()
    with path.open(encoding="utf-8") as source, result_path.open("w", encoding="utf-8") as output:
        for line in source:
            row = json.loads(line)
            metadata = row["metadata"]
            if (row["stage"], row["split"], metadata["schema_source_sha256"]) != (
                stage, "train", baseline["schema_source_sha256"]
            ) or row["source_sample_id"] in sample_ids:
                raise ValueError(f"Unexpected baseline stage, split, schema or duplicate ID: {row['id']}")
            sample_ids.add(row["source_sample_id"])
            metadata.update(schema_version=ONTOLOGY["version"], schema_source_sha256=ONTOLOGY["source_sha256"])
            inputs = row["task_input"]
            inputs["metadata"] = metadata
            text, order = inputs["text"], metadata["order"]
            origin = metadata["source_type"]
            if stage == "entities":
                row["prompt"] = protocol.build_entity_prompt(text, metadata, order)
            else:
                entities = inputs["entities"]
                labels = {item["id"]: item["label"] for item in entities}
                revised = []
                seen = set()
                for edge in row["target"]:
                    edge, change = migrate_edge(edge, labels)
                    if change:
                        changes[change] += 1
                    identity = edge["source"], edge["relation"], edge["target"], edge["evidence"]
                    if identity in seen:
                        changes["converged_duplicate"] += 1
                        continue
                    seen.add(identity)
                    revised.append(edge)
                row["target"] = revised
                row["prompt"] = protocol.build_relation_prompt(text, entities, metadata, order)
                row["completion"] = protocol.render_relations(revised, entities)
            row.update(input_sha256=sha(inputs), target_sha256=sha(row["target"]), target_count=len(row["target"]))
            validate_row(row)
            prompt_tokens = tokenizer.encode(render_prompt(tokenizer, row["prompt"]), add_special_tokens=False)
            target_tokens = tokenizer.encode(row["completion"], add_special_tokens=False)
            if tokenizer.eos_token_id in target_tokens or len(prompt_tokens) + len(target_tokens) + 1 > CUTOFF:
                raise ValueError(f"Unsafe token budget for {row['id']}")
            count_stage_targets(row, coverage)
            lengths.append((len(prompt_tokens) + len(target_tokens) + 1, len(target_tokens) + 1, row["id"]))
            counts[origin] += 1
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    if counts != {"who_icd11": receipt["who"], "research_article": receipt["articles"]}:
        raise ValueError(f"Baseline population drift in {stage}: {counts}")
    middle, longest = sorted(lengths)[len(lengths) // 2][2], max(lengths)[2]
    smoke_path = destination / f"smoke_{stage}.jsonl"
    with result_path.open(encoding="utf-8") as source, smoke_path.open("w", encoding="utf-8") as output:
        for line in source:
            if json.loads(line)["id"] in {middle, longest}:
                output.write(line)
    return {"file": f"data/{path.name}", "sha256": sha(result_path.read_bytes()), "rows": len(lengths),
            "who": counts["who_icd11"], "articles": counts["research_article"], "completion_columns": receipt["completion_columns"],
            "positive_annotation_records_per_pass": sum(count for key, count in coverage.counts.items()
                                                          if key[0] == STAGE_KINDS[stage]),
            "max_tokens": max(lengths)[0], "max_target_tokens": max(item[1] for item in lengths),
            "smoke_file": f"data/{smoke_path.name}", "smoke_sha256": sha(smoke_path.read_bytes()),
            "source_sha256": receipt["sha256"], "relation_migrations": dict(changes)}, sample_ids


def graph(row):
    response = row["messages"][-1]["content"]
    return json.loads(response.split("<output>", 1)[1].split("</output>", 1)[0])


def normalized_doi(value):
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", protocol.normalize_name(value))


def manual20_matches(rows, index, heldout_trials):
    reference_path, = (PREVIOUS / "manual20/raw").glob("MedicalNER_DHY*.json")
    reference_contract = read_json(PREVIOUS / "manual20/REFERENCE_CONTRACT.json")
    reference = read_json(checked(reference_path, reference_contract["source_files_sha256"]["DHY"]))["records"]
    dois = {normalized_doi(item["doi"]) for item in reference if item.get("doi")}
    titles = {protocol.normalize_name(item["title"]) for item in reference if item.get("title")}
    abstracts = {sha(item["abstract"]) for item in reference if item.get("abstract")}
    trial_pattern = re.compile(r"\bNCT\d{8}\b", re.I)
    matches = {}
    for digest, row in rows:
        meta = index[digest]
        trials = sorted({trial.upper() for trial in trial_pattern.findall(row["messages"][1]["content"])} & heldout_trials)
        reasons = [f"trial:{trial}" for trial in trials]
        if normalized_doi(meta.get("doi", "")) in dois:
            reasons.append("doi")
        if protocol.normalize_name(meta.get("title", "")) in titles:
            reasons.append("title")
        if meta.get("abstract_sha256") in abstracts:
            reasons.append("abstract_sha256")
        if reasons:
            matches.setdefault(meta["group_id"], {})[meta["sample_id"]] = reasons
    return matches


def audit_pool(train_ids, heldout_trials, selected):
    manifest = read_json(CORPUS / "data/training_manifest.json")
    source_manifest = read_json(CORPUS / "data/sample_manifest.json")
    index = {item["sample_sha256"]: item for item in source_manifest}
    if len(index) != len(source_manifest):
        raise ValueError("Source manifest has duplicate hash entries")
    coverage = {split: Coverage() for split in ("train", "dev")}
    stats, seen_groups, seen_hashes, eligible_train_ids = {}, {}, set(), set()
    for split, cov in coverage.items():
        groups, origins, excluded = set(), Counter(), []
        path = checked(CORPUS / f"data/{split}.json", manifest[split + "_sha256"])
        records = [(sha(row), row) for row in read_json(path)]
        matches = manual20_matches(records, index, heldout_trials)
        for digest, row in records:
            meta = index[digest]
            if meta["split"] != split or digest in seen_hashes:
                raise ValueError(f"Unexpected corpus split or duplicate: {meta['sample_id']}")
            seen_hashes.add(digest)
            sample_id, group, origin = (meta[key] for key in ("sample_id", "group_id", "source_type"))
            groups.add(group)
            origins[origin] += 1
            if split == "dev" and any(sample_id in ids for ids in train_ids.values()):
                raise ValueError(f"Selected stage row appears in dev: {sample_id}")
            if split == "train" and group in matches:
                excluded.append(dict(sample_id=sample_id, group_id=group,
                                     matches=matches[group].get(sample_id, ["shared_source_group"])))
                continue
            if split == "train":
                eligible_train_ids.add(sample_id)
            value = graph(row)
            labels = {entity["id"]: entity["label"] for entity in value["entities"]}
            for entity in value["entities"]:
                label = entity["label"]
                key = "entity", label
                candidate = sample_id if split == "train" and group not in selected.groups[key] else None
                cov.add(key, group, origin, candidate)
                for key, prop in entity["properties"].items():
                    if prop is not None and prop != "" and prop != [] and prop != {}:
                        cov.add(("property", label, key), group, origin)
            for edge in value["relations"]:
                edge, _ = migrate_edge(edge, labels)
                key = "relation", labels[edge["source"]], edge["relation"], labels[edge["target"]]
                candidate = sample_id if split == "train" and group not in selected.groups[key] else None
                cov.add(key, group, origin, candidate)
        if sum(origins.values()) != manifest[split + "_samples"]:
            raise ValueError(f"Source pool row count drift in {split}")
        seen_groups[split] = groups
        stats[split] = {"sha256": manifest[split + "_sha256"], "samples": sum(origins.values()),
                        "groups": len(groups), "source_counts": dict(origins), "coverage_samples": sum(origins.values()) - len(excluded),
                        "manual20_matches_by_group": matches,
                        "manual20_excluded_from_train_coverage": excluded}
    if seen_groups["train"] & seen_groups["dev"] or seen_hashes != index.keys():
        raise ValueError("Source pool split overlap or manifest coverage drift")
    if any(ids - eligible_train_ids for ids in train_ids.values()):
        raise ValueError("Selected stage IDs outside the eligible full training pool")
    return coverage, stats


def coverage_rows(selected, train, dev):
    def row(key, sheet_row, source, label="", target="", description=""):
        groups = len(selected.groups[key])
        pool_groups = len(train.groups[key])
        additional_groups = len(train.groups[key] - selected.groups[key])
        if key[0] == "property":
            priority = "property_absent_in_pool" if not pool_groups else "property_outside_stage_contract"
        elif not pool_groups:
            priority = "P0_annotate"
        elif not groups:
            priority = "P0_reuse_pool"
        elif groups < 5:
            priority = "P1_review_pool" if additional_groups else "P1_add_sources"
        else:
            priority = "covered"
        return dict(kind=key[0], priority=priority, source_type=source, label=label, target_type=target,
                    description=description, workbook_row=sheet_row,
                    stage_annotations=selected.counts[key] if key[0] != "property" else "",
                    stage_source_groups=groups if key[0] != "property" else "",
                    stage_who_annotations=selected.by_origin[key]["who_icd11"] if key[0] != "property" else "",
                    stage_article_annotations=selected.by_origin[key]["research_article"] if key[0] != "property" else "",
                    pool_train_annotations=train.counts[key], pool_train_source_groups=pool_groups,
                    pool_train_who_annotations=train.by_origin[key]["who_icd11"],
                    pool_train_article_annotations=train.by_origin[key]["research_article"],
                    pool_dev_annotations=dev.counts[key], pool_dev_source_groups=len(dev.groups[key]),
                    additional_pool_source_groups=additional_groups if key[0] != "property" else "",
                    additional_pool_sample_ids=" | ".join(train.candidates[key].values()))

    rows = [row(("entity", label), spec["workbook_row"], label, description=spec["description"])
            for label, spec in ONTOLOGY["node_types"].items()]
    for (source, label, target), spec in SIGNATURES.items():
        rows.append(row(("relation", source, label, target), spec["workbook_row"], source, label, target, spec["description"]))
    for label, spec in ONTOLOGY["node_types"].items():
        rows.extend(row(("property", label, prop), spec["workbook_row"], label, prop) for prop in spec["properties"])
    return sorted(rows, key=lambda item: (item["kind"], not item["priority"].startswith("P"),
                                         item["stage_source_groups"], item["pool_train_source_groups"], item["workbook_row"]))


def write_coverage(manifest, selected, train_ids, destination):
    pool, pool_stats = audit_pool(train_ids, set(manifest["manual20_trial_ids"]), selected)
    rows = coverage_rows(selected, pool["train"], pool["dev"])
    path = destination / "coverage.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest.update(source_pool=pool_stats, coverage_sha256=sha(path.read_bytes()),
                    coverage_counts={kind: dict(Counter(item["priority"] for item in rows if item["kind"] == kind))
                                     for kind in ("entity", "relation", "property")})


def main():
    from transformers import AutoTokenizer

    baseline = read_json(PREVIOUS / "STAGE_RELEASE.json")
    checked(WORKBOOK, ONTOLOGY["source_sha256"])
    ontology_sha = sha(ONTOLOGY_FILE.read_bytes())
    checked(AGENT / "kg_agent/ontology.json", ontology_sha)
    for name in ("data", "coverage.csv", "STAGE_RELEASE.json"):
        if (RELEASE / name).exists():
            raise FileExistsError(f"Move the prior release output before rebuilding: {name}")
    tokenizer = AutoTokenizer.from_pretrained(RELEASE.parents[2] / "models/Qwen3-8B", local_files_only=True)
    selected, train_ids, stages = Coverage(), {}, {}
    with TemporaryDirectory(dir=RELEASE) as path:
        temporary = Path(path)
        data = temporary / "data"
        data.mkdir()
        for stage in STAGES:
            stages[stage], train_ids[stage] = migrate_stage(stage, baseline, data, tokenizer, selected)
            print(f"Validated {stages[stage]['rows']} {stage} rows", flush=True)
        manifest = {"repository": baseline["repository"], "commit": baseline["commit"],
                    "training_entry": "implementation/agent/semantic/train.py", "contract": protocol.CONTRACT,
                    "schema_version": ONTOLOGY["version"], "schema_source_sha256": ONTOLOGY["source_sha256"],
                    "ontology_sha256": ontology_sha, "stages": stages,
                    "manual20_trial_ids": baseline["manual20_trial_ids"],
                    "token_length_audit_passed": True, "cutoff_len": CUTOFF, "targets_truncated": 0,
                    "training_status": "prepared"}
        write_coverage(manifest, selected, train_ids, temporary)
        write_json(temporary / "STAGE_RELEASE.json", manifest)
        for name in ("data", "coverage.csv", "STAGE_RELEASE.json"):
            (temporary / name).rename(RELEASE / name)
    print(json.dumps(manifest["coverage_counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
