"""Freeze and align existing WHO annotations plus reviewed articles to schema1026."""
from __future__ import annotations

import argparse
import collections
import copy
import gzip
import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
sys.path.insert(0, str(RUN / "code/src"))
from kg_lora.extraction_schema import (
    EXTRACTION_SCHEMA_VERSION, EXTRACTION_SYSTEM_PROMPT, NODE_TYPES, RELATION_TYPES,
    SCHEMA_SOURCE_SHA256, realign_typographic_source_spans, validate_generated_graph,
)

OLD = ROOT / "data/llamafactory/relations_v2_output_only"
ARTICLES = ROOT / "data/llamafactory/article_schema1026_cleaned_20261109"
CORRECTIONS = json.loads((RUN / "code/schemas/v2.0.0/schema.json").read_text())["text_corrections"]
BAD_WORDS = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(CORRECTIONS, key=len, reverse=True))) + r")\b", re.I)
RENAMES = {
    "is_core_symptom_of": "is_symptom_of",
    "is_associated_symptom_of": "is_symptom_of",
    "required_for_diagnosis_of": "required_for",
    "supports_diagnostic_criterion": "supports_Diagnostic Criterion_of",
}
SYSTEM = EXTRACTION_SYSTEM_PROMPT.replace(
    "8. Return strict JSON with exactly entities and relations at the top level.",
    "8. Return exactly one <output>...</output> block containing strict JSON with exactly entities and relations at the top level.",
) + """

Input-specific grounding:
- For a WHO ICD-11 record chunk, the supplied canonical title and ICD-11 code are
  authoritative metadata. Preserve one main Disease with that title and code.
  Extract only the supplied source chunk; do not infer the omitted record fields.
- For a research article, clinical facts come only from the complete Abstract.
  Bibliographic metadata may supply only an Evidence node's name and DOI.
  Never expand clinical abbreviations from an article title.
- Preserve distinct doses/populations. Omit unsupported and negated relations.
- Emit the complete graph without reasoning, Markdown or text outside <output>.
"""


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def repair_clinical_words(value, changes, path="$"):
    if isinstance(value, str):
        def replace(match):
            old = match.group()
            new = CORRECTIONS[old.lower()]
            if old.isupper(): new = new.upper()
            elif old[0].isupper(): new = new[0].upper() + new[1:]
            changes.append({"kind": "known_clinical_word_corruption", "path": path, "from": old, "to": new})
            return new
        return BAD_WORDS.sub(replace, value)
    if isinstance(value, list):
        return [repair_clinical_words(v, changes, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {k: repair_clinical_words(v, changes, f"{path}.{k}") for k, v in value.items()}
    return value


def parse_target(row):
    messages = row["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    target = messages[-1]["content"].strip()
    assert target.startswith("<output>") and target.endswith("</output>") and "<think>" not in target
    return json.loads(target[len("<output>"):-len("</output>")])


def deduplicate_graph(graph, changes):
    retained, seen, redirect = [], {}, {}
    for entity in graph["entities"]:
        key = fingerprint({k: entity[k] for k in ("label", "name", "properties")})
        if key in seen:
            redirect[entity["id"]] = seen[key]
            changes.append({"kind": "merge_identical_entity", "from_id": entity["id"], "to_id": seen[key]})
        else:
            seen[key] = entity["id"]
            retained.append(entity)
    graph["entities"] = retained
    relations, seen = [], set()
    for relation in graph["relations"]:
        relation = dict(relation)
        for key in ("source", "target"):
            relation[key] = redirect.get(relation[key], relation[key])
        digest = fingerprint(relation)
        if digest in seen or relation["source"] == relation["target"]:
            changes.append({"kind": "drop_exact_duplicate_or_self_relation", "relation": relation})
        else:
            seen.add(digest)
            relations.append(relation)
    graph["relations"] = relations


def migrate_graph(original, context):
    changes = []
    graph = repair_clinical_words(copy.deepcopy(original), changes)
    for entity in graph["entities"]:
        if "Category" in entity["properties"] and "Category" not in NODE_TYPES[entity["label"]]["properties"]:
            changes.append({"kind": "removed_schema_classification_property", "entity_id": entity["id"], "property": "Category", "old_value": entity["properties"].pop("Category")})
    entities = {e["id"]: e for e in graph["entities"]}
    for relation in graph["relations"]:
        before = dict(relation)
        name = relation["relation"]
        source_label = entities[relation["source"]]["label"]
        if name == "has_diagnostic_criterion":
            relation["source"], relation["target"] = relation["target"], relation["source"]
            relation["relation"] = "required_for"
        elif name == "rules_out" and source_label == "Disease":
            relation["relation"] = "differentiates_from"
        elif name == "supports_diagnosis_of" and source_label == "Symptom":
            relation["relation"] = "suggests"
        elif name == "causes" and source_label == "Etiology":
            relation["relation"] = "contributes_to"
        else:
            relation["relation"] = RENAMES.get(name, name)
        if before != relation:
            changes.append({"kind": "schema_relation_mapping", "before": before, "after": dict(relation)})
    corrections = realign_typographic_source_spans(graph, **context)
    changes.extend({"kind": "source_typography_alignment", **change} for change in corrections)
    corpus = "\n".join(context.get(key, "") for key in ("source_title", "source_code", "source_context"))
    def exact(value, path):
        if not isinstance(value, str) or value in corpus:
            return value
        pattern = re.compile(r"\s+".join(re.escape(part) for part in value.split()), re.I)
        match = pattern.search(corpus) if value.strip() else None
        if match:
            replacement = match.group()
            changes.append({"kind": "source_case_whitespace_alignment", "path": path, "from": value, "to": replacement})
            return replacement
        return value
    for entity in graph["entities"]:
        entity["name"] = exact(entity["name"], entity["id"] + ".name")
        for key, value in list(entity["properties"].items()):
            entity["properties"][key] = [exact(v, entity["id"] + "." + key) for v in value] if isinstance(value, list) else exact(value, entity["id"] + "." + key)
    deduplicate_graph(graph, changes)
    return graph, changes


def graph_errors(graph, context):
    errors = validate_generated_graph(graph, **context)
    if not context.get("metadata_context"):
        corpus = "\n".join(context.get(key, "") for key in ("source_title", "source_code", "source_context"))
        for entity in graph["entities"]:
            values = [entity["name"]]
            for value in entity["properties"].values():
                values.extend(value if isinstance(value, list) else [value])
            if any(isinstance(value, str) and value not in corpus for value in values):
                errors.append("WHO entity name/property is not an exact source span: " + entity["id"])
    entities = [(e["label"], e["name"], fingerprint(e["properties"])) for e in graph["entities"]]
    if len(set(entities)) != len(entities): errors.append("duplicate entities")
    if len({fingerprint(r) for r in graph["relations"]}) != len(graph["relations"]): errors.append("duplicate relations")
    if any(r["source"] == r["target"] for r in graph["relations"]): errors.append("self relation")
    return errors


def prepare():
    raw_path = ROOT / "data/raw/mental_disorders_20251125_165535.json"
    raw_payload = json.loads(raw_path.read_text())
    raw = {r["id"]: r for r in raw_payload["entities"]}
    provenance_path = ROOT / "data/snapshots/deepseek_watermark_20260804_182312/chunks.json"
    chunks = json.loads(provenance_path.read_text())
    by_input = collections.defaultdict(list)
    for chunk in chunks: by_input[chunk.get("input_used") or chunk["input"]].append(chunk)
    sources = {str(raw_path): sha256_file(raw_path), str(provenance_path): sha256_file(provenance_path)}
    records, summary = [], {}
    for split in ("train", "dev"):
        path = OLD / f"deepseek_watermark_20260804_182312_output_only_full_groupdisjoint_{split}_relations_v2.json"
        sources[str(path)] = sha256_file(path)
        rows = json.loads(path.read_text())
        seen, groups, duplicates = set(), set(), 0
        for index, row in enumerate(rows):
            key = fingerprint(row)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            original = parse_target(row)
            text = row["messages"][1]["content"].split("\nMedical text:\n", 1)[1]
            candidates = by_input[text]
            codes = {e["properties"].get("ICD-11 Code") for e in original["entities"] if e["label"] == "Disease"}
            selected = [c for c in candidates if c["snapshot_provenance"]["source_code"] in codes] or candidates
            assert selected and len({c["snapshot_provenance"]["source_id"] for c in selected}) == 1, (split, index, "ambiguous source provenance")
            provenance = selected[0]["snapshot_provenance"]
            source = raw[provenance["source_id"]]
            groups.add(source["id"])
            text_changes = []
            text = repair_clinical_words(text, text_changes, "source_text")
            title = repair_clinical_words(source["title"], text_changes, "source_title")
            context = {"source_context": text, "source_title": title, "source_code": source["code"]}
            graph, changes = migrate_graph(original, context)
            identifier = fingerprint({"split": split, "source": source["id"], "chunk": provenance["chunk_id"], "old_row": key})[:24]
            records.append({"sample_id": identifier, "split": split, "source_type": "who_icd11", "original_row_index": index,
                            "source_id": source["id"], "source_code": source["code"], "source_title": title,
                            "chunk_id": provenance["chunk_id"], "source_fields": [f["source_field"] for f in provenance["fields"]],
                            "source_parent_ids": [parent for parent in source.get("parent", []) if isinstance(parent, str) and parent in text],
                            "context": context, "original_graph": original,
                            "graph": graph, "changes": text_changes + changes, "errors": graph_errors(graph, context)})
        summary[split] = {"input_rows": len(rows), "unique_rows": len(seen), "duplicate_oversampling_removed": duplicates, "source_groups": len(groups)}
    (RUN / "inputs").mkdir(exist_ok=True)
    with gzip.open(RUN / "inputs/who_prepared.jsonl.gz", "wt", encoding="utf-8") as stream:
        for record in records: stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary["needs_review"] = sum(bool(r["errors"]) for r in records)
    summary["total_who_samples"] = len(records)
    summary["raw_source_records"] = len(raw)
    summary["raw_metadata_json_nulls"] = sum(r.get("excel_metadata", {}).get("browser_link", "missing") is None for r in raw.values())
    write_json(RUN / "reports/who_preparation.json", {"schema_version": EXTRACTION_SCHEMA_VERSION, "schema_sha256": SCHEMA_SOURCE_SHA256, "sources": sources, "summary": summary})
    (RUN / "prompts").mkdir(exist_ok=True)
    (RUN / "prompts/system_schema1026.txt").write_text(SYSTEM + "\n")
    print(json.dumps(summary), flush=True)


def prepared_records():
    with gzip.open(RUN / "inputs/who_prepared.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


REVIEW_SYSTEM = EXTRACTION_SYSTEM_PROMPT.split("\n8. Return strict JSON", 1)[0] + """

Review a legacy WHO annotation being migrated to this ontology. Correct only the
listed remaining schema violations. Retain all already valid entities, allowed
properties and valid relations with their IDs and exact evidence unchanged.
Parent properties removed by this schema may be represented as supported
subtype_of or has_subsymptom relations, with broader -> narrower for has_subsymptom.
Do not reinterpret an unsupported Disease -> Disease causal predicate as increased
susceptibility merely to fit the new vocabulary. If no allowed predicate states
the same source-supported meaning, omit that old edge and explicitly document why.
All entity names/property values/quotes must remain grounded in the supplied text,
canonical WHO title and canonical WHO code. Preserve the main Disease and code.
Do not change supported clinical facts or invent missing evidence.
Return strict JSON with exactly graph, decisions, needs_review, review_reason.
graph has exactly entities and relations. decisions is a list of short explanations
of each modification or omission. needs_review is boolean; use true only when a
clinical ambiguity prevents a safe corrected graph. review_reason is string/null.
No reasoning or Markdown. This is a bounded ontology migration, not full regeneration.
"""


def retained_valid_facts(before, after):
    entities = {e["id"]: e for e in after["entities"]}
    for old in before["entities"]:
        assert old["id"] in entities, "review removed an existing grounded entity"
        new = entities[old["id"]]
        assert (new["label"], new["name"]) == (old["label"], old["name"]), "review changed an existing entity identity"
        for key, value in old["properties"].items():
            if key in NODE_TYPES[old["label"]]["properties"]:
                assert new["properties"].get(key) == value, "review changed an already valid property"
    old_entities = {e["id"]: e for e in before["entities"]}
    new_edges = {fingerprint(r) for r in after["relations"]}
    for relation in before["relations"]:
        name = relation["relation"]
        pair = (old_entities[relation["source"]]["label"], old_entities[relation["target"]]["label"])
        if name in RELATION_TYPES and pair in RELATION_TYPES[name].allowed_pairs:
            assert fingerprint(relation) in new_edges, "review removed an already valid relation"


def local_schema_projection(record, raw):
    """Apply only the source-checked schema decisions enumerated for this batch.

    This is local ontology alignment, not a fresh clinical annotation or an API
    review. Disease causality has no exact predicate in schema1026 and is audited
    as unrepresentable rather than relabeled as susceptibility.
    """
    graph = copy.deepcopy(record["graph"])
    decisions = []
    entities = {e["id"]: e for e in graph["entities"]}
    retained = []
    for relation in graph["relations"]:
        source = entities[relation["source"]]
        target = entities[relation["target"]]
        name = relation["relation"]
        old = dict(relation)
        if name == "causes" and source["label"] == target["label"] == "Disease":
            decisions.append({"action": "omit_out_of_schema_edge", "before": old,
                              "reason": "schema1026 has no Disease-to-Disease causal predicate; both entities and the complete source are retained; no causal-to-susceptibility inference"})
            continue
        if name == "recommended_examination":
            assert record["source_code"] == "6A04" and "assessed" in relation["evidence"] and "tests" in relation["evidence"]
            assert (source["label"], target["label"]) == ("Disease", "Examination")
            relation["source"], relation["target"] = relation["target"], relation["source"]
            relation["relation"] = "supports_diagnosis_of"
        elif name == "recommended_assessment":
            assert record["source_code"] == "6A25.5" and "based on the results" in relation["evidence"]
            assert (source["label"], target["label"]) == ("Disease", "Assessment")
            relation["source"], relation["target"] = relation["target"], relation["source"]
            relation["relation"] = "assesses_for"
        elif name == "recommended_for" and source["label"] == "Medication":
            assert target["label"] == "Disease" and "are indicated for" in relation["evidence"]
            relation["relation"] = "therapeutically_indicated_for"
        if relation != old:
            decisions.append({"action": "source_checked_relation_mapping", "before": old, "after": dict(relation),
                              "reason": "explicit WHO assessment/indication statement; new source/target direction checked"})
        retained.append(relation)
    graph["relations"] = retained
    # Parent properties were removed by schema1026. Preserve supported hierarchy
    # as edges, using existing nodes wherever possible and exact source quotes.
    text = record["context"]["source_context"]
    corpus = "\n".join((record["source_title"], record["source_code"], text))
    normal = lambda value: " ".join(str(value).casefold().split())
    for entity in list(graph["entities"]):
        for key in ("Parent Disease", "Parent Symptom"):
            if key not in entity["properties"]: continue
            parent_name = entity["properties"].pop(key)
            decision = {"action": "project_parent_property", "entity_id": entity["id"], "property": key, "old_value": parent_name}
            parents = [e for e in graph["entities"] if e["label"] == entity["label"] and normal(e["name"]) == normal(parent_name)]
            if key == "Parent Disease":
                represented = any(r["source"] == entity["id"] and r["relation"] == "subtype_of" and any(p["id"] == r["target"] for p in parents) for r in graph["relations"])
                if represented:
                    decision["reason"] = "hierarchy already represented by retained subtype_of edge"
                else:
                    parent_ids = [pid for pid in record.get("source_parent_ids", []) if pid in raw and normal(raw[pid]["title"]) == normal(parent_name)]
                    if not parent_ids:
                        decision["reason"] = "legacy parent classification is outside the new property vocabulary and is not the verified parent in this supplied WHO chunk; no hierarchy edge is inferred"
                        decisions.append(decision)
                        continue
                    if not parents:
                        assert parent_name in corpus
                        used = {e["id"] for e in graph["entities"]}
                        index = 1
                        while "D" + str(index) in used: index += 1
                        parent = {"id": "D" + str(index), "label": "Disease", "name": parent_name, "properties": {}}
                        graph["entities"].append(parent)
                    else: parent = parents[0]
                    edge = {"source": entity["id"], "target": parent["id"], "relation": "subtype_of", "evidence": parent_ids[0]}
                    assert edge["evidence"] in text
                    graph["relations"].append(edge)
                    decision.update(reason="WHO parent identifier is explicitly present in this structural chunk and resolves to the exact parent name", added_edge=edge)
            else:
                assert len(parents) == 1, "parent symptom must already be a grounded entity"
                parent = parents[0]
                sentences = re.split(r"(?<=[.!?])\s+", text)
                quotes = [q.strip() for q in sentences if normal(parent["name"]) in normal(q) and normal(entity["name"]) in normal(q)]
                assert quotes, "no shared source clause for parent/child symptom relation"
                quote = min(quotes, key=len)
                edge = {"source": parent["id"], "target": entity["id"], "relation": "has_subsymptom", "evidence": quote}
                graph["relations"].append(edge)
                decision.update(reason="source explicitly lists narrower symptom within the broader symptom; broader-to-narrower direction", added_edge=edge)
            decisions.append(decision)
    cleanup = []
    deduplicate_graph(graph, cleanup)
    decisions.extend(cleanup)
    retained_valid_facts(record["graph"], graph)
    errors = graph_errors(graph, record["context"])
    assert not errors, errors
    return {"graph": graph, "decisions": decisions, "needs_review": False, "review_reason": None}


def review(limit, workers):
    raw = {r["id"]: r for r in json.loads((ROOT / "data/raw/mental_disorders_20251125_165535.json").read_text())["entities"]}
    pending = [r for r in prepared_records() if r["errors"]]
    if limit: pending = pending[:limit]
    cache = RUN / "reports/who_schema_review"
    cache.mkdir(exist_ok=True)
    for record in pending:
        result = local_schema_projection(record, raw)
        assert result["decisions"]
        request = {"schema": SCHEMA_SOURCE_SHA256, "prompt": fingerprint(REVIEW_SYSTEM), "sample": fingerprint(record)}
        write_json(cache / (record["sample_id"] + ".json"), {
            "request": request, "sample_id": record["sample_id"], "source_code": record["source_code"],
            "review_method": "local source-checked schema adjudication by Codex; not an independent clinical gold review",
            "external_api_requests": 0, "result": result,
        })
        print(json.dumps({"sample_id": record["sample_id"], "status": "local_schema_reviewed", "decisions": len(result["decisions"])}), flush=True)


def target_row(user, graph):
    target = "<output>\n" + json.dumps(graph, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n</output>"
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}, {"role": "assistant", "content": target}]}


def build():
    out = RUN / "data"
    out.mkdir(exist_ok=True)
    rows = {"train": [], "dev": []}
    metadata, audits, groups, exclusions = [], [], {"train": set(), "dev": set()}, []
    counts = collections.Counter()
    for record in prepared_records():
        graph = record["graph"]
        review_result = None
        if record["errors"]:
            path = RUN / "reports/who_schema_review" / (record["sample_id"] + ".json")
            if not path.exists(): raise ValueError(f"WHO review is incomplete: {record['sample_id']}")
            cached = json.loads(path.read_text())
            assert cached["request"] == {"schema": SCHEMA_SOURCE_SHA256, "prompt": fingerprint(REVIEW_SYSTEM), "sample": fingerprint(record)}, "stale WHO schema review"
            review_result = cached["result"]
            if review_result["needs_review"]:
                exclusions.append({"sample_id": record["sample_id"], "reason": review_result["review_reason"]})
                continue
            graph = review_result["graph"]
        errors = graph_errors(graph, record["context"])
        assert not errors, errors
        canonical = {"source_id": record["source_id"], "title": record["source_title"], "ICD-11 Code": record["source_code"], "chunk_id": record["chunk_id"], "source_fields": record["source_fields"]}
        if record["source_parent_ids"]:
            canonical["parent_ids_in_this_chunk"] = record["source_parent_ids"]
        user = "Extract the supported graph from this WHO ICD-11 record chunk. Return one <output>...</output> block.\n\nCanonical WHO metadata:\n" + json.dumps(canonical, ensure_ascii=False) + "\n\nSource text:\n" + record["context"]["source_context"]
        row = target_row(user, graph)
        rows[record["split"]].append(row)
        group = "who:" + record["source_id"]
        groups[record["split"]].add(group)
        counts["who_" + record["split"]] += 1
        metadata.append({"sample_id": record["sample_id"], "source_type": "who_icd11", "split": record["split"], "group_id": group, "source_code": record["source_code"], "chunk_id": record["chunk_id"], "sample_sha256": fingerprint(row)})
        audits.append({"sample_id": record["sample_id"], "source_code": record["source_code"], "original_graph": record["original_graph"], "migrated_graph": graph, "changes": record["changes"], "review": review_result})
    source_manifest = json.loads((ARTICLES / "training_manifest.json").read_text())
    assert source_manifest["schema_sha256"] == SCHEMA_SOURCE_SHA256
    sidecar = json.loads((ARTICLES / "sample_manifest.json").read_text())
    by_hash = {record["sample_sha256"]: record for record in sidecar}
    for split in ("train", "dev"):
        path = ARTICLES / (split + ".json")
        assert sha256_file(path) == source_manifest[split + "_file_sha256"], "article export changed since its audit"
        article_rows = json.loads(path.read_text())
        for old in article_rows:
            provenance = by_hash[fingerprint(old)]
            assert provenance["split"] == split
            graph = parse_target(old)
            user = old["messages"][1]["content"]
            front, abstract = user.split("\n\nAbstract:\n", 1)
            bibliography = json.loads(front.split("Bibliographic metadata:\n", 1)[1])
            context = {"source_context": abstract, "metadata_context": "\n".join((str(bibliography.get("title") or ""), str(bibliography.get("DOI") or "")))}
            errors = graph_errors(graph, context)
            assert not errors, (provenance["article_index"], errors)
            row = target_row(user, graph)
            rows[split].append(row)
            group = "article:" + provenance["group_id"]
            groups[split].add(group)
            counts["articles_" + split] += 1
            metadata.append({"sample_id": "article:" + str(provenance["article_index"]), "source_type": "research_article", "split": split, "group_id": group, "doi": provenance["doi"], "title": provenance["title"], "abstract_sha256": provenance["abstract_sha256"], "sample_sha256": fingerprint(row)})
    assert not (groups["train"] & groups["dev"]), "source/paper group leaked between train and dev"
    assert not ({fingerprint(r) for r in rows["train"]} & {fingerprint(r) for r in rows["dev"]}), "sample leaked between train and dev"
    for split in ("train", "dev"):
        random.Random(42).shuffle(rows[split])
        write_json(out / (split + ".json"), rows[split])
    registry = {"medicalner_combined_schema1026_" + split: {"file_name": split + ".json", "formatting": "sharegpt", "columns": {"messages": "messages"}, "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}} for split in ("train", "dev")}
    write_json(out / "dataset_info.json", registry)
    write_json(out / "sample_manifest.json", metadata)
    with gzip.open(RUN / "reports/who_migration_audit.jsonl.gz", "wt", encoding="utf-8") as stream:
        for record in audits: stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    report = {"schema_version": EXTRACTION_SCHEMA_VERSION, "schema_source_sha256": SCHEMA_SOURCE_SHA256, "system_prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(), "counts": dict(counts), "train_samples": len(rows["train"]), "dev_samples": len(rows["dev"]), "source_or_paper_groups_shared_between_splits": 0, "identical_samples_shared_between_splits": 0, "schema_or_source_validation_errors": 0, "who_exclusions": exclusions, "article_exclusions_retained_from_original_review": 439, "relation_oversampling": False, "merge_requested_by_user": True, "train_sha256": sha256_file(out / "train.json"), "dev_sha256": sha256_file(out / "dev.json"), "who_migration": "Deterministic mappings plus source-checked local schema adjudication of remaining incompatibilities; full change audit", "annotation_status": "Prior WHO and reviewed article annotations; not independent clinical gold"}
    write_json(out / "training_manifest.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "review", "build"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "prepare": prepare()
    elif args.stage == "review": review(args.limit, args.workers)
    else: build()
