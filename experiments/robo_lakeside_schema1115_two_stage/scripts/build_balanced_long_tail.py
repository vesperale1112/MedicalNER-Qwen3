"""Admit source-backed long-tail positives and preserve independent stage balance."""

from collections import Counter, defaultdict
from copy import deepcopy
import csv
from itertools import chain
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from build_release import (AGENT, CUTOFF, ONTOLOGY, ONTOLOGY_FILE, RELEASE, STAGES, STAGE_KINDS, SIGNATURES,
                           checked, graph, migrate_edge, protocol, read_json, render_prompt, sha, validate_row, write_json)
from label_long_tail import LABELS, grounded, task_key
from long_tail_candidates import GOAL_GROUPS, NEW_NODES, PLAN, WORK, body_for, external_sources, pool_records, source_for
from semantic.data import DATA_VERSION, SUPERVISION


BALANCED = WORK / "balanced"
PRIMARY_ORIGINS = ("who_icd11", "research_article")


def load_stage(path, item):
    with checked(path / item["file"], item["sha256"]).open(encoding="utf-8") as source:
        return {row["source_sample_id"]: row for line in source if (row := json.loads(line))}


def metadata(meta, record, text):
    value = {"source_group_id": meta["group_id"], "source_record_sha256": meta["sample_sha256"],
            "source_type": meta["source_type"], "source_index": meta["source_index"],
            "variant": "full_source", "order": "source", "supervision": SUPERVISION, "human_adjudicated": False,
            "unannotated_pair_policy": "UNKNOWN_NOT_EXPLICITLY_SUPERVISED",
            "eos_semantics": "end_of_supplied_annotations_not_exhaustive_negative_claim",
            "schema_version": ONTOLOGY["version"], "schema_source_sha256": ONTOLOGY["source_sha256"],
            "original_user_sha256": sha(record["messages"][1]["content"]), "source_text_sha256": sha(text),
            "input_view": "source-grounded long-tail annotation with frozen original text", "split": "train"}
    if "source_url" in meta:
        value["source_url"] = meta["source_url"]
    return value


def make_entity(label, name):
    return {"id": protocol.entity_id(label, name), "label": label, "name": name, "mention": name}


def fields_for(edge, lookup):
    return lookup[edge["source"]]["label"], edge["relation"], lookup[edge["target"]]["label"]


def edge_id(edge):
    return edge["source"], edge["relation"], edge["target"], edge["evidence"]


def make_row(stage, base, meta, record, text, entities, targets, receipt):
    row = deepcopy(base) if base else dict(data_version=DATA_VERSION, id=f"{meta['sample_id']}:{stage}", split="train",
                                          stage=stage, variant="full_source", group_id=meta["group_id"],
                                          source_sample_id=meta["sample_id"], metadata=metadata(meta, record, text))
    context = row["metadata"]
    context["long_tail_annotation"] = receipt
    inputs = {"text": text, "entities": entities if stage == "relations" else [], "metadata": context}
    if stage == "entities":
        prompt = protocol.build_entity_prompt(text, context)
        completion = protocol.render_entities(targets)
    else:
        prompt = protocol.build_relation_prompt(text, entities, context)
        completion = protocol.render_relations(targets, entities)
    row.update(prompt=prompt, completion=completion, task_input=inputs, target=targets, target_count=len(targets),
               input_sha256=sha(inputs), target_sha256=sha(targets))
    validate_row(row)
    return row


def compile_supplement(record, meta, base, reuse, annotation):
    """Combine positive-only supplements with the original graph and token input."""
    origin = meta["source_type"]
    text, body = source_for(record, origin), body_for(record, origin)
    if any(row and row["task_input"]["text"] != text for row in base.values()):
        raise ValueError("Original source differs from baseline stage input")
    original = graph(record)
    old_labels = {entity["id"]: entity["label"] for entity in original["entities"]}
    original_ids, entities = {}, {}
    for entity in original["entities"]:
        entry = make_entity(entity["label"], entity["name"])
        original_ids[entity["id"]] = entry["id"]
        entities.setdefault(entry["id"], entry)

    for stage, row in base.items():
        if row:
            for entity in row["target"] if stage == "entities" else row["task_input"]["entities"]:
                entities[entity["id"]] = entity

    additions, new_entities = {}, set()
    if annotation:
        if annotation["source_record_sha256"] != meta["sample_sha256"] or annotation["group_id"] != meta["group_id"]:
            raise ValueError("Annotation provenance differs from the frozen source")
        proposed = {"entities": [row for row in annotation["accepted"] if "relation" not in row],
                    "relations": [row for row in annotation["accepted"] if "relation" in row]}
        for item in grounded(body, proposed, {tuple(key) for key in annotation["evaluated_keys"]}):
            endpoints = [(item["label"], item["name"])] if "relation" not in item else [
                (item["source_type"], item["source_name"]), (item["target_type"], item["target_name"])]
            endpoints = [make_entity(label, name) for label, name in endpoints]
            for entity in endpoints:
                entities.setdefault(entity["id"], entity)
                if entity["label"] in NEW_NODES:
                    new_entities.add(entity["id"])
            if "relation" in item:
                edge = dict(source=endpoints[0]["id"], target=endpoints[1]["id"], relation=item["relation"], evidence=item["evidence"])
                additions[edge_id(edge)] = edge

    parsed = protocol.parse_entities(text, protocol.render_entities(list(entities.values())))
    admitted = {}
    for entity in parsed["filtered_entities"]:
        entity_id = entity["id"]
        admitted[entity_id] = {**entities[entity_id], "mentions": entity["mentions"], "grounding_verified": True}
    rows = {}
    if new_entities & admitted.keys():
        previous = {row["id"]: row for row in base["entities"]["target"]} if base["entities"] else admitted
        positives = {**previous, **{entity_id: admitted[entity_id] for entity_id in sorted(new_entities & admitted.keys())}}
        rows["entities"] = make_row("entities", base["entities"], meta, record, text, [], list(positives.values()),
                                    {"new_1115_entities": len(new_entities & admitted.keys())})

    if not additions and not reuse:
        return rows
    prior = {}
    if base["relations"]:
        prior = {edge_id(edge): edge for edge in base["relations"]["target"]}
    else:
        for old in original["relations"]:
            old, _ = migrate_edge(old, old_labels)
            edge = {**old, "source": original_ids[old["source"]], "target": original_ids[old["target"]]}
            if edge["source"] in admitted and edge["target"] in admitted and edge["source"] != edge["target"]:
                prior.setdefault(edge_id(edge), edge)
    proposed = {key: edge for key, edge in {**prior, **additions}.items()
                if edge["source"] in admitted and edge["target"] in admitted}
    entity_table = list(admitted.values())
    completion = protocol.render_relations(list(proposed.values()), entity_table)
    verified = protocol.parse_relations(text, entity_table, completion)["filtered_relations"]
    accepted = {(edge["source"], edge["relation"], edge["target"], quote)
                for edge in verified for quote in edge["evidence_texts"]}
    added = accepted & additions.keys()
    reused = {key for key in accepted & prior.keys() if fields_for(prior[key], admitted) in reuse}
    if not added and not reused:
        return rows
    if base["relations"] and set(prior) - accepted:
        raise ValueError("A baseline relation failed re-admission when supplementing")
    targets = [edge for key, edge in proposed.items() if key in accepted]
    rows["relations"] = make_row("relations", base["relations"], meta, record, text, entity_table, targets,
                                 {"new_1115_relations": len(added), "reused_long_tail_relations": len(reused)})
    return rows


def features(row):
    if row["stage"] == "entities":
        return {("entity", entity["label"]) for entity in row["target"]}
    labels = {entity["id"]: entity for entity in row["task_input"]["entities"]}
    return {("relation", *fields_for(edge, labels)) for edge in row["target"]}


def group_counts(rows):
    groups = defaultdict(set)
    for row in rows:
        for key in features(row):
            groups[key].add(row["group_id"])
    return {key: len(values) for key, values in groups.items()}


def balance(original, additions):
    merged = {**original, **additions}
    per_row = {sample: features(row) for sample, row in merged.items()}
    group_support = Counter((key, row["group_id"]) for sample, row in merged.items() for key in per_row[sample])
    groups = Counter(key for key, _ in group_support)
    floors = {key: min(GOAL_GROUPS, amount) for key, amount in groups.items()}
    values = Counter(key for keys in per_row.values() for key in keys)
    quota = Counter(row["metadata"]["source_type"] for row in original.values())
    populations = Counter(row["metadata"]["source_type"] for row in merged.values())
    dropped = []
    for origin in PRIMARY_ORIGINS:
        overflow = populations[origin] - quota[origin]
        removable = [sample for sample, row in merged.items() if sample not in additions and row["metadata"]["source_type"] == origin]
        removable.sort(key=lambda sample: (sum(1 / values[key] for key in sorted(per_row[sample])), sample))
        for sample in removable:
            if not overflow:
                break
            group = merged[sample]["group_id"]
            final_in_group = {key for key in per_row[sample] if group_support[key, group] == 1}
            if any(groups[key] <= floors[key] for key in final_in_group):
                continue
            for key in per_row[sample]:
                group_support[key, group] -= 1
                if key in final_in_group:
                    groups[key] -= 1
            dropped.append(sample)
            del merged[sample]
            overflow -= 1
        if overflow:
            raise ValueError(f"Cannot balance {origin} without losing protected long-tail group coverage")
    rows = list(merged.values())
    random.Random(1115).shuffle(rows)
    return rows, dropped


def token_lengths(rows, tokenizer):
    lengths = []
    for offset in range(0, len(rows), 48):
        current = rows[offset:offset + 48]
        prompts = [render_prompt(tokenizer, row["prompt"]) for row in current]
        targets = [row["completion"] for row in current]
        p = tokenizer(prompts, add_special_tokens=False, return_length=True)["length"]
        c = tokenizer(targets, add_special_tokens=False)["input_ids"]
        for row, prompt, target in zip(current, p, c, strict=True):
            if len(target) + prompt + 1 > CUTOFF or not target or tokenizer.eos_token_id in target:
                raise ValueError(f"Invalid Qwen target or token length for {row['id']}")
            lengths.append((len(target) + prompt + 1, len(target) + 1))
    return lengths


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return sha(path.read_bytes())


def write_stage(stage, original, supplements, directory, tokenizer):
    rows, dropped = balance(original, supplements)
    lengths = token_lengths(rows, tokenizer)
    path, smoke_path = directory / f"train_{stage}.jsonl", directory / f"smoke_{stage}.jsonl"
    order = sorted(range(len(rows)), key=lengths.__getitem__)
    smoke = [rows[order[-1]], rows[order[len(order) // 2]]]
    if supplements and not any(row["source_sample_id"] in supplements for row in smoke):
        index = next(index for index in reversed(order) if rows[index]["source_sample_id"] in supplements)
        smoke[1] = rows[index]
    origins = Counter(row["metadata"]["source_type"] for row in rows)
    manifest = dict(file=path.name, sha256=write_jsonl(path, rows), smoke_file=smoke_path.name,
                    smoke_sha256=write_jsonl(smoke_path, smoke), rows=len(rows), sources=dict(origins),
                    new_rows=len(set(supplements) - set(original)), updated_rows=len(set(supplements) & original.keys()),
                    replaced_common_rows=len(dropped), longest_tokens=max(total for total, _ in lengths),
                    max_target_tokens=max(target for _, target in lengths), positive_annotations=sum(row["target_count"] for row in rows),
                    source_groups=len({row["group_id"] for row in rows}))
    return manifest, group_counts(original.values()), group_counts(rows), dropped


def build():
    from transformers import AutoTokenizer

    if BALANCED.exists():
        raise FileExistsError("Balanced release already exists")
    release = read_json(RELEASE / "STAGE_RELEASE.json")
    plan = read_json(PLAN)
    checked(AGENT / "kg_agent/ontology.json", release["ontology_sha256"])
    if plan["baseline_coverage_sha256"] != release["coverage_sha256"]:
        raise ValueError("Long-tail plan and baseline differ")
    original = {stage: load_stage(RELEASE, release["stages"][stage]) for stage in STAGES}
    supplements = {stage: {} for stage in STAGES}
    reuse = {sample: set(map(tuple, keys)) for sample, keys in plan["reuse"].items()}
    annotations = {row["sample_id"]: row for path in LABELS.glob("*.json") if (row := read_json(path))["accepted"]}
    wanted = {*reuse, *annotations}
    audit = {"admitted": {}, "quarantine": {}}
    tokenizer = AutoTokenizer.from_pretrained(RELEASE.parents[2] / "models/Qwen3-8B", local_files_only=True)
    external = ((record, meta) for record, meta, _ in external_sources())
    for source_index, (record, meta) in enumerate(chain(pool_records(release), external)):
        sample = meta["sample_id"]
        if sample not in wanted:
            continue
        base = {stage: original[stage].get(sample) for stage in STAGES}
        try:
            rows = compile_supplement(record, {**meta, "source_index": source_index}, base, reuse.get(sample, ()), annotations.get(sample))
        except ValueError as exc:
            audit["quarantine"][sample] = str(exc)
            continue
        admitted = {}
        for stage, row in rows.items():
            try:
                token_lengths([row], tokenizer)
            except ValueError as exc:
                audit["quarantine"][f"{sample}:{stage}"] = str(exc)
                continue
            supplements[stage][sample] = row
            admitted[stage] = row["metadata"]["long_tail_annotation"]
        if admitted:
            audit["admitted"][sample] = admitted
    if not all(supplements.values()):
        raise ValueError("Both stages need admitted long-tail supervision")
    before, after, stages = {}, {}, {}
    with TemporaryDirectory(dir=WORK) as tmp:
        path = Path(tmp) / "balanced"
        path.mkdir()
        audit["dropped_common_samples"] = {}
        for stage in STAGES:
            item, base_groups, group_after, dropped = write_stage(stage, original[stage], supplements[stage], path, tokenizer)
            stages[stage] = item
            before.update(base_groups)
            after.update(group_after)
            audit["dropped_common_samples"][stage] = dropped
            print(f"{stage}: {item['rows']} rows, {item['new_rows']} new and {item['updated_rows']} updated", flush=True)
        with (path / "coverage_before_after.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["kind", "source_type", "relation", "target_type", "source_groups_before", "source_groups_after"])
            known = [("entity", label, "", "") for label in ONTOLOGY["node_labels"]] + [("relation", *key) for key in SIGNATURES]
            keys = sorted(known, key=lambda key: (after.get(key if key[0] == "relation" else key[:2], 0), key))
            for key in keys:
                metric = key if key[0] == "relation" else key[:2]
                writer.writerow([*key, before.get(metric, 0), after.get(metric, 0)])
        src_receipts = read_json(WORK / "api_summary.json")
        manifest = {"schema_version": ONTOLOGY["version"], "schema_source_sha256": ONTOLOGY["source_sha256"],
                    "ontology_sha256": sha(ONTOLOGY_FILE.read_bytes()), "cutoff_len": CUTOFF,
                    "token_length_audit_passed": True, "targets_truncated": 0, "stages": stages,
                    "baseline_release_sha256": sha((RELEASE / "STAGE_RELEASE.json").read_bytes()),
                    "balance": "keep each stage's WHO/research quota; preserve supplemental rows and up to five groups per signature",
                    "api": src_receipts, "coverage_sha256": sha((path / "coverage_before_after.csv").read_bytes())}
        write_json(path / "STAGE_RELEASE.json", manifest)
        write_json(path / "audit.json", audit)
        path.rename(BALANCED)


if __name__ == "__main__":
    build()
