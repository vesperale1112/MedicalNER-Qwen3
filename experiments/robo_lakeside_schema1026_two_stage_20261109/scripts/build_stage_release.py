"""Compile the audited current graphs to the repository's separate TAB tasks."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import re
import shutil

from common import RUN, OLD, graph, sha, source_text, write_json, write_jsonl
from semantic import protocol as p
from semantic.data import DATA_VERSION, SUPERVISION, validate_row
from kg_agent.contracts import ONTOLOGY


def metadata_for(row, meta, split, index):
    return {"source_group_id": meta["group_id"], "source_record_sha256": sha(row),
            "source_index": index, "source_type": meta["source_type"], "variant": "full_source", "order": "source",
            "supervision": SUPERVISION, "human_adjudicated": False,
            "unannotated_pair_policy": "UNKNOWN_NOT_EXPLICITLY_SUPERVISED",
            "eos_semantics": "end_of_supplied_annotations_not_exhaustive_negative_claim",
            "schema_version": ONTOLOGY["version"], "schema_source_sha256": ONTOLOGY["source_sha256"],
            "original_user_sha256": sha(row["messages"][1]["content"].encode()),
            "source_text_sha256": sha(source_text(row).encode()),
            "input_view": "original user source, plus literal decoded original metadata fields when JSON escaping hides their source strings",
            "split": split}


def compile_graph(row, meta, split, index):
    original, text = graph(row), source_text(row)
    metadata = metadata_for(row, meta, split, index)
    entities, ids, keys, merges = [], {}, {}, []
    for entity in original["entities"]:
        key = entity["label"], p.normalize_name(entity["name"])
        if key in keys:
            ids[entity["id"]] = keys[key]
            merges.append({"from": entity["id"], "to": keys[key], "reason": "repository semantic identity is label plus normalized complete name", "original_properties": entity["properties"]})
            continue
        entity_id = p.entity_id(entity["label"], entity["name"])
        keys[key], ids[entity["id"]] = entity_id, entity_id
        entities.append({"id": entity_id, "label": entity["label"], "name": entity["name"], "mention": entity["name"]})
    parsed = p.parse_entities(text, p.render_entities(entities), metadata)
    if not parsed["valid"] or len(parsed["filtered_entities"]) != len(entities):
        reason = {"reason": "full_record_entity_grounding_quarantine", "errors": parsed["errors"],
                  "rejected_entities": parsed["rejected_entities"]}
        return {}, {"sample_id": meta["sample_id"], "source_type": meta["source_type"], "split": split,
                    "semantic_identity_merges": merges, "quarantine": [{"stage": stage, **reason} for stage in ("entities", "relations")],
                    "original_entities": len(original["entities"]), "original_relations": len(original["relations"])}
    grounded = {entity["id"]: entity for entity in parsed["filtered_entities"]}
    for entity in entities:
        entity.update(mentions=grounded[entity["id"]]["mentions"], grounding_verified=True)
    targets, seen = [], set()
    for relation in original["relations"]:
        record = {**relation, "source": ids[relation["source"]], "target": ids[relation["target"]]}
        key = record["source"], record["relation"], record["target"], record["evidence"]
        if key not in seen:
            seen.add(key)
            targets.append(record)
    rows, quarantine = {}, []
    for stage, target in (("entities", entities), ("relations", targets)):
        if not target:
            quarantine.append({"stage": stage, "reason": "no_positive_silver_target_no_empty_negative_supervision"})
            continue
        task_input = {"text": text, "entities": entities if stage == "relations" else [], "metadata": metadata}
        prompt = p.build_entity_prompt(text, metadata) if stage == "entities" else p.build_relation_prompt(text, entities, metadata)
        completion = p.render_entities(target) if stage == "entities" else p.render_relations(target, entities)
        record = {"data_version": DATA_VERSION, "id": meta["sample_id"] + ":" + stage,
                  "split": "train" if split == "train" else "tune", "stage": stage, "variant": "full_source",
                  "group_id": meta["group_id"], "metadata": metadata, "task_input": task_input,
                  "prompt": prompt, "completion": completion, "target": deepcopy(target), "target_count": len(target),
                  "input_sha256": sha(task_input), "target_sha256": sha(target), "source_sample_id": meta["sample_id"]}
        try:
            validate_row(record, require_train=split == "train")
        except ValueError as error:
            quarantine.append({"stage": stage, "reason": "full_record_semantic_protocol_quarantine", "error": str(error)})
        else:
            rows[stage] = record
    return rows, {"sample_id": meta["sample_id"], "source_type": meta["source_type"], "split": split,
                  "semantic_identity_merges": merges, "quarantine": quarantine,
                  "original_entities": len(original["entities"]), "original_relations": len(original["relations"]),
                  "properties_scope": "original graph retained unchanged; repository models predict semantic entity names and relations, not property JSON"}


def select(records, count, seed):
    if len(records) == count:
        return list(records)
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    features = []
    for row in ordered:
        if row["stage"] == "entities":
            features.append({"node:" + e["label"] for e in row["target"]})
        else:
            labels = {e["id"]: e["label"] for e in row["task_input"]["entities"]}
            features.append({"edge:" + "|".join((labels[e["source"]], e["relation"], labels[e["target"]])) for e in row["target"]})
    frequency = Counter(feature for values in features for feature in values)
    missing, selected, used = set(frequency), [], set()
    while missing and len(selected) < count:
        scored = [(sum(1 / frequency[f] for f in values & missing), index) for index, values in enumerate(features) if index not in used]
        score, index = max(scored)
        if score == 0:
            break
        used.add(index);selected.append(ordered[index]);missing -= features[index]
    for index, row in enumerate(ordered):
        if len(selected) == count:
            break
        if index not in used:
            selected.append(row)
    return selected


def main():
    source_contract = json.loads((OLD / "TRAINING_CONTRACT.json").read_text())
    metadata = {item["sample_sha256"]: item for item in json.loads((OLD / "data/balanced_sample_manifest.json").read_text())}
    manual = OLD / "manual20_evaluation/raw"
    destination = RUN / "manual20/raw"
    if not destination.exists():
        shutil.copytree(manual, destination)
    manual_records = json.loads(next(manual.glob("MedicalNER_DHY*.json")).read_text())["records"]
    trial_ids = {value.upper() for item in manual_records for value in re.findall(r"\bNCT\d{8}\b", "\n".join(str(item.get(key, "")) for key in ("input", "title", "abstract", "doi")), re.I)}
    audits, family_exclusions, sources = [], [], {}
    all_stage_rows = {stage: {origin: [] for origin in ("who_icd11", "research_article")} for stage in ("entities", "relations")}
    eval_cases = []
    for split in ("train", "dev"):
        path = OLD / source_contract[split + "_file"]
        assert sha(path.read_bytes()) == source_contract[split + "_sha256"]
        sources[split] = source_contract[split + "_sha256"]
        for index, row in enumerate(json.loads(path.read_text())):
            meta = metadata[sha(row)]
            text = source_text(row)
            overlap = sorted(trial_ids & {value.upper() for value in re.findall(r"\bNCT\d{8}\b", text, re.I)})
            if split == "train" and overlap:
                family_exclusions.append({"sample_id": meta["sample_id"], "group_id": meta["group_id"], "shared_manual20_trial_ids": overlap})
                continue
            compiled, audit = compile_graph(row, meta, split, index)
            audits.append(audit)
            if split == "train":
                for stage, record in compiled.items():
                    all_stage_rows[stage][meta["source_type"]].append(record)
            else:
                eval_cases.append({"id": meta["sample_id"], "source_type": meta["source_type"], "source_group_id": meta["group_id"],
                                   "text": text, "metadata": metadata_for(row, meta, split, index), "gold": graph(row),
                                   "original_record": row, "original_record_sha256": sha(row), "shared_manual20_trial_ids": overlap})
    manifest = {"repository": "https://github.com/Da1suKE66/MedicalNER-Qwen3", "commit": "eb12f74d38fcba2acef075d6d6b88201590b272d",
                "training_entry": "implementation/agent/semantic/train.py", "contract": p.CONTRACT,
                "schema_version": ONTOLOGY["version"], "schema_source_sha256": ONTOLOGY["source_sha256"],
                "source_files_sha256": sources, "source_sample_ratio": "WHO:articles=1:1 independently for each stage",
                "manual20_trial_ids": sorted(trial_ids), "manual20_trial_family_training_exclusions": family_exclusions,
                "stages": {}, "evaluation_cases": len(eval_cases), "external_api_requests": 0}
    for index, stage in enumerate(("entities", "relations")):
        candidates = all_stage_rows[stage]
        count = min(map(len, candidates.values()))
        selected = select(candidates["who_icd11"], count, 42) + select(candidates["research_article"], count, 43)
        random.Random(42).shuffle(selected)
        path = RUN / "data" / ("train_" + stage + ".jsonl")
        write_jsonl(path, selected)
        manifest["stages"][stage] = {"file": str(path.relative_to(RUN)), "sha256": sha(path.read_bytes()), "rows": len(selected),
                                     "who": count, "articles": count, "eligible_by_origin": {key: len(value) for key, value in candidates.items()},
                                     "completion_columns": list(p.ENTITY_COLUMNS if stage == "entities" else p.RELATION_COLUMNS),
                                     "positive_annotation_records_per_pass": sum(row["target_count"] for row in selected)}
    assert len(eval_cases) == 294
    write_json(RUN / "data/evaluation_294.json", eval_cases)
    manifest["evaluation_file_sha256"] = sha((RUN / "data/evaluation_294.json").read_bytes())
    write_jsonl(RUN / "reports/stage_compilation_audit.jsonl", audits)
    write_json(RUN / "STAGE_RELEASE.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
