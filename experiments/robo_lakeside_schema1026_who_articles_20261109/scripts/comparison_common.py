"""Shared, ID-independent scoring for the frozen half-run pilot."""
from __future__ import annotations

import json
import re
from collections import Counter

from build_combined import NODE_TYPES, RELATION_TYPES, graph_errors


def normalize(value):
    return " ".join(str("" if value is None else value).casefold().split())


def complete_jsonl_records(path):
    """Readers may run during append: only consume complete newline records."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().split(b"\n")[:-1] if line.strip()]


def parse_response(text):
    text = text.strip()
    wrapped = text.startswith("<output>") and text.endswith("</output>") and text.count("<output>") == text.count("</output>") == 1
    candidate = text
    if "<output>" in text and "</output>" in text:
        candidate = text.split("<output>", 1)[1].split("</output>", 1)[0]
    else:
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate).strip()
    try:
        graph = json.loads(candidate, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        if not isinstance(graph, dict) or not isinstance(graph.get("entities"), list) or not isinstance(graph.get("relations"), list):
            return None, wrapped, "not an entities/relations graph"
        return graph, wrapped, None
    except (ValueError, TypeError) as error:
        return None, wrapped, str(error)


def source_context(row):
    user = row["messages"][1]["content"]
    if "\n\nSource text:\n" in user:
        head, source = user.split("\n\nSource text:\n", 1)
        metadata = json.loads(head.split("Canonical WHO metadata:\n", 1)[1])
        return dict(source_context=source, source_title=metadata["title"], source_code=metadata["ICD-11 Code"])
    head, source = user.split("\n\nAbstract:\n", 1)
    metadata = json.loads(head.split("Bibliographic metadata:\n", 1)[1])
    return dict(source_context=source, metadata_context="\n".join((metadata["title"], metadata["DOI"])))


def intrinsic_errors(graph):
    """Schema structure and domain/range checks, separately from grounding."""
    if graph is None:
        return ["unparseable graph"]
    errors = []
    if set(graph) != {"entities", "relations"}:
        errors.append("unexpected top-level keys")
    by_id = {}
    for index, entity in enumerate(graph["entities"]):
        if not isinstance(entity, dict):
            errors.append(f"invalid entity {index}")
            continue
        if set(entity) != {"id", "label", "name", "properties"}:
            errors.append(f"entity {index} keys")
        entity_id = str(entity.get("id") or "")
        if not entity_id or entity_id in by_id:
            errors.append(f"empty/duplicate entity id {entity_id}")
        by_id[entity_id] = entity
        label = entity.get("label") if isinstance(entity.get("label"), str) else "__invalid_label__"
        if label not in NODE_TYPES:
            errors.append(f"unknown label {label}")
        if not isinstance(entity.get("name"), str) or not entity.get("name", "").strip():
            errors.append(f"empty entity name {index}")
        props = entity.get("properties")
        if not isinstance(props, dict):
            errors.append(f"entity properties {index}")
        elif label in NODE_TYPES:
            if set(props) - set(NODE_TYPES[label]["properties"]):
                errors.append(f"unsupported properties {index}")
            if any(value in (None, "", [], {}) for value in props.values()):
                errors.append(f"empty properties {index}")
    for index, relation in enumerate(graph["relations"]):
        if not isinstance(relation, dict):
            errors.append(f"invalid relation {index}")
            continue
        if set(relation) != {"source", "target", "relation", "evidence"}:
            errors.append(f"relation {index} keys")
        source, target = by_id.get(str(relation.get("source"))), by_id.get(str(relation.get("target")))
        predicate = relation.get("relation") if isinstance(relation.get("relation"), str) else "__invalid_predicate__"
        spec = RELATION_TYPES.get(predicate)
        if source is None or target is None:
            errors.append(f"dangling relation {index}")
        elif str(relation.get("source")) == str(relation.get("target")):
            errors.append(f"self relation {index}")
        if spec is None:
            errors.append(f"unknown relation {relation.get('relation')}")
        elif source is not None and target is not None and (source.get("label"), target.get("label")) not in spec.allowed_pairs:
            errors.append(f"domain/range {index}")
        if not isinstance(relation.get("evidence"), str) or not relation.get("evidence", "").strip():
            errors.append(f"empty evidence {index}")
    for key in ("entities", "relations"):
        serialized = [json.dumps(value, sort_keys=True, ensure_ascii=False) for value in graph[key]]
        if len(serialized) != len(set(serialized)):
            errors.append("duplicate " + key)
    return errors


def canonical_relation(source, predicate, target):
    """Apply only declared legacy mappings, symmetrically to both models."""
    if predicate in {"is_core_symptom_of", "is_associated_symptom_of"}:
        predicate = "is_symptom_of"
    elif predicate == "required_for_diagnosis_of":
        predicate = "required_for"
    elif predicate == "supports_diagnostic_criterion":
        predicate = "supports_Diagnostic Criterion_of"
    elif predicate == "has_diagnostic_criterion" and source[0] == "Disease" and target[0] == "Diagnostic Criterion":
        source, target, predicate = target, source, "required_for"
    elif predicate == "rules_out" and source[0] == target[0] == "Disease":
        predicate = "differentiates_from"
    elif predicate == "supports_diagnosis_of" and source[0] == "Symptom" and target[0] == "Disease":
        predicate = "suggests"
    elif predicate == "causes" and source[0] == "Etiology" and target[0] == "Disease":
        predicate = "contributes_to"
    return source, predicate, target


def graph_counters(graph):
    counters = {key: Counter() for key in ("entity", "relation_raw", "relation_aligned", "property")}
    if graph is None:
        return counters
    ids = Counter(str(entity.get("id")) for entity in graph["entities"] if isinstance(entity, dict))
    by_id = {}
    for index, entity in enumerate(graph["entities"]):
        if not isinstance(entity, dict) or not entity.get("label") or not entity.get("name"):
            counters["entity"][("__invalid_entity__", index)] += 1
            continue
        key = str(entity["label"]), normalize(entity["name"])
        counters["entity"][key] += 1
        entity_id = str(entity.get("id"))
        if ids[entity_id] == 1:
            by_id[entity_id] = key
        props = entity.get("properties")
        if isinstance(props, dict):
            for name, value in props.items():
                # Property names stay literal; old icdcode is not silently upgraded.
                for scalar in value if isinstance(value, list) else [value]:
                    counters["property"][(key, name, normalize(scalar))] += 1
    for index, relation in enumerate(graph["relations"]):
        if not isinstance(relation, dict):
            triple = (("__invalid_relation__", str(index)), "", ("", ""))
        else:
            source_id, target_id = str(relation.get("source")), str(relation.get("target"))
            source = by_id.get(source_id, ("__missing_or_ambiguous_id__", source_id))
            target = by_id.get(target_id, ("__missing_or_ambiguous_id__", target_id))
            triple = source, str(relation.get("relation") or ""), target
        counters["relation_raw"][triple] += 1
        counters["relation_aligned"][canonical_relation(*triple)] += 1
    return counters


def counts(target, prediction):
    tp = sum((target & prediction).values())
    return dict(tp=tp, fp=sum(prediction.values()) - tp, fn=sum(target.values()) - tp)


def metrics(value):
    tp, fp, fn = (value[key] for key in ("tp", "fp", "fn"))
    return {**value, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def score_case(reference, response, row):
    prediction, wrapped, error = parse_response(response)
    target_counters, predicted_counters = graph_counters(reference), graph_counters(prediction)
    schema_errors = intrinsic_errors(prediction)
    try:
        grounding_errors = graph_errors(prediction, source_context(row)) if prediction is not None else ["unparseable graph"]
    except (TypeError, ValueError, KeyError, AttributeError) as exception:
        grounding_errors = ["invalid graph structure: " + str(exception)]
    return {"parseable": prediction is not None, "complete_output_wrapper": wrapped,
            "strict_schema_valid": not schema_errors,
            "schema_and_source_valid": not grounding_errors and not schema_errors,
            "parse_error": error, "schema_errors": schema_errors, "schema_source_errors": grounding_errors,
            "counts": {key: counts(target_counters[key], predicted_counters[key]) for key in target_counters}}
