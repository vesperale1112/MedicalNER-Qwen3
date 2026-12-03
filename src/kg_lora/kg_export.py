"""Lossless knowledge-graph exports for Gemini extraction results.

The exporter deliberately keeps entity identity record-scoped.  It does not merge
same-named medical concepts across source records, rewrite relations, or normalize
properties.  Those operations require a separate, audited semantic-cleaning step.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote
from xml.etree import ElementTree as ET

from .schema_v2 import load_json, sha256_file, write_json


EXPORT_CONTRACT_VERSION = "1.0.0"
DATASET_ID = "gemini-pro-cot-858-schema0413"
GRAPHML_NS = "http://graphml.graphdrawing.org/xmlns"
JSON_LD_CONTEXT = {
    "kg": "urn:medicalkg:",
    "schema": "https://schema.org/",
    "name": "schema:name",
    "entityType": "kg:entityType",
    "properties": "kg:properties",
    "sourceRecord": {"@id": "kg:sourceRecord", "@type": "@id"},
    "source": {"@id": "kg:source", "@type": "@id"},
    "target": {"@id": "kg:target", "@type": "@id"},
    "predicate": {"@id": "kg:predicate", "@type": "@id"},
    "relationType": "kg:relationType",
    "relationName": "kg:relationName",
    "evidence": "kg:evidence",
    "evidenceMatch": "kg:evidenceMatch",
    "sourceCode": "kg:sourceCode",
    "sourceTitle": "kg:sourceTitle",
    "recordIndex": "kg:recordIndex",
    "localId": "kg:localId",
}


class ExportValidationError(ValueError):
    """Raised when source graph structure cannot be exported without data loss."""

    def __init__(self, findings: list[dict[str, Any]]) -> None:
        self.findings = findings
        summary = Counter(item["code"] for item in findings)
        super().__init__(f"source graph has structural errors: {dict(summary)}")


def _compact_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _record_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload["records"]
    raise TypeError("expected a JSON list or an object containing a records list")


def _graph(record: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(record.get("output"), dict):
        return record["output"]
    if isinstance(record.get("entities"), list) and isinstance(
        record.get("relations"), list
    ):
        return record
    return None


def _source_hash(source_id: str) -> str:
    return hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:16]


def global_entity_id(source_id: str, local_id: str) -> str:
    """Return a stable, JSON-LD-compatible record-scoped entity identifier."""

    return f"urn:medicalkg:entity:{_source_hash(source_id)}:{quote(local_id, safe='')}"


def _global_edge_id(
    source_id: str, relation: dict[str, Any], occurrence: int
) -> str:
    signature = _compact_json(
        {
            "source": relation.get("source"),
            "target": relation.get("target"),
            "relation": relation.get("relation"),
            "relation_type": relation.get("relation_type"),
            "relation_name": relation.get("relation_name"),
            "evidence": relation.get("evidence"),
        }
    )
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    return f"urn:medicalkg:edge:{_source_hash(source_id)}:{digest}:{occurrence}"


def _source_record_id(source_id: str) -> str:
    return f"urn:medicalkg:record:{_source_hash(source_id)}"


def _evidence_location(
    relation: dict[str, Any], input_text: str
) -> tuple[str, dict[str, Any] | None]:
    existing = relation.get("evidence_span")
    if isinstance(existing, dict):
        return "provided", existing
    evidence = _text(relation.get("evidence"))
    if not evidence:
        return "missing", None
    start = input_text.find(evidence) if input_text else -1
    if start < 0:
        return "not_found", None
    return (
        "exact",
        {
            "basis": "source_records.input_text",
            "text": evidence,
            "start": start,
            "end": start + len(evidence),
        },
    )


def build_property_graph(
    payload: Any,
    *,
    source_sha256: str,
    source_path: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a lossless property graph and return graph, records, findings."""

    raw_records = _record_list(payload)
    source_records: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen_source_ids: set[str] = set()

    for record_index, record in enumerate(raw_records):
        if not isinstance(record, dict):
            errors.append(
                {"code": "record_not_object", "record_index": record_index}
            )
            continue
        graph = _graph(record)
        if graph is None:
            errors.append(
                {"code": "graph_missing", "record_index": record_index}
            )
            continue

        # The wrapper fields identify the original WHO record.  Gemini's nested
        # output.source_id is blank in most rows and is occasionally duplicated, so
        # it is only a fallback for direct-graph input files.
        source_id = _text(record.get("source_id") or graph.get("source_id")).strip()
        source_code = _text(record.get("code") or graph.get("code")).strip()
        source_title = _text(record.get("title") or graph.get("title")).strip()
        if not source_id:
            errors.append(
                {"code": "source_id_missing", "record_index": record_index}
            )
            continue
        if source_id in seen_source_ids:
            errors.append(
                {
                    "code": "duplicate_source_id",
                    "record_index": record_index,
                    "source_id": source_id,
                }
            )
            continue
        seen_source_ids.add(source_id)

        input_text = _text(record.get("input") or record.get("input_used"))
        source_records.append(
            {
                "record_index": record_index,
                "id": _source_record_id(source_id),
                "source_id": source_id,
                "code": source_code,
                "title": source_title,
                "global_idx": record.get("global_idx"),
                "input_text": input_text,
                "input_sha256": hashlib.sha256(input_text.encode("utf-8")).hexdigest(),
                "extraction_success": record.get("success"),
                "cot_style": record.get("cot_style"),
            }
        )

        raw_entities = graph.get("entities")
        raw_relations = graph.get("relations")
        if not isinstance(raw_entities, list):
            errors.append(
                {
                    "code": "entities_not_list",
                    "record_index": record_index,
                    "source_id": source_id,
                }
            )
            continue
        if not isinstance(raw_relations, list):
            errors.append(
                {
                    "code": "relations_not_list",
                    "record_index": record_index,
                    "source_id": source_id,
                }
            )
            continue

        local_to_global: dict[str, str] = {}
        local_labels: dict[str, str] = {}
        for entity_index, entity in enumerate(raw_entities):
            location = {
                "record_index": record_index,
                "source_id": source_id,
                "entity_index": entity_index,
            }
            if not isinstance(entity, dict):
                errors.append({"code": "entity_not_object", **location})
                continue
            local_id = _text(entity.get("id")).strip()
            if not local_id:
                errors.append({"code": "entity_id_missing", **location})
                continue
            if local_id in local_to_global:
                errors.append(
                    {"code": "duplicate_local_entity_id", "local_id": local_id, **location}
                )
                continue
            label = _text(entity.get("label")).strip()
            name = _text(entity.get("name")).strip()
            if not label:
                findings.append({"severity": "warning", "code": "entity_label_missing", **location})
            if not name:
                findings.append({"severity": "warning", "code": "entity_name_missing", **location})
            properties = entity.get("properties", {})
            if not isinstance(properties, dict):
                findings.append(
                    {
                        "severity": "warning",
                        "code": "entity_properties_not_object",
                        "original_type": type(properties).__name__,
                        **location,
                    }
                )
                properties = {"_raw_value": properties}

            node_id = global_entity_id(source_id, local_id)
            local_to_global[local_id] = node_id
            local_labels[local_id] = label
            nodes.append(
                {
                    "id": node_id,
                    "local_id": local_id,
                    "label": label,
                    "name": name,
                    "properties": properties,
                    "record_index": record_index,
                    "source_id": source_id,
                    "source_code": source_code,
                    "source_title": source_title,
                }
            )

        edge_occurrences: Counter[str] = Counter()
        for relation_index, relation in enumerate(raw_relations):
            location = {
                "record_index": record_index,
                "source_id": source_id,
                "relation_index": relation_index,
            }
            if not isinstance(relation, dict):
                errors.append({"code": "relation_not_object", **location})
                continue
            local_source = _text(relation.get("source")).strip()
            local_target = _text(relation.get("target")).strip()
            relation_key = _text(relation.get("relation")).strip()
            if local_source not in local_to_global:
                errors.append(
                    {
                        "code": "relation_source_missing",
                        "local_source": local_source,
                        **location,
                    }
                )
                continue
            if local_target not in local_to_global:
                errors.append(
                    {
                        "code": "relation_target_missing",
                        "local_target": local_target,
                        **location,
                    }
                )
                continue
            if not relation_key:
                errors.append({"code": "relation_key_missing", **location})
                continue

            signature = _compact_json(
                {
                    key: relation.get(key)
                    for key in (
                        "source",
                        "target",
                        "relation",
                        "relation_type",
                        "relation_name",
                        "evidence",
                    )
                }
            )
            occurrence = edge_occurrences[signature]
            edge_occurrences[signature] += 1
            evidence_match, evidence_span = _evidence_location(relation, input_text)
            edges.append(
                {
                    "id": _global_edge_id(source_id, relation, occurrence),
                    "source": local_to_global[local_source],
                    "target": local_to_global[local_target],
                    "source_local_id": local_source,
                    "target_local_id": local_target,
                    "source_label": local_labels[local_source],
                    "target_label": local_labels[local_target],
                    "relation": relation_key,
                    "relation_type": _text(relation.get("relation_type")),
                    "relation_name": _text(relation.get("relation_name")),
                    "evidence": _text(relation.get("evidence")),
                    "evidence_span": evidence_span,
                    "evidence_match": evidence_match,
                    "record_index": record_index,
                    "source_id": source_id,
                    "source_code": source_code,
                    "source_title": source_title,
                }
            )

    if errors:
        raise ExportValidationError(errors)

    metadata = {
        "export_contract_version": EXPORT_CONTRACT_VERSION,
        "dataset_id": DATASET_ID,
        "source_path": source_path,
        "source_sha256": source_sha256,
        "source_record_count": len(source_records),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "directed": True,
        "identity_policy": "record-scoped; no cross-record entity merge",
        "content_policy": "Gemini entity properties and relations preserved; only global IDs and exact evidence offsets added",
    }
    return {"metadata": metadata, "nodes": nodes, "edges": edges}, source_records, findings


def audit_schema(
    graph: dict[str, Any], schema: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit the raw export against Schema v2 without changing graph content."""

    entity_types = schema.get("entity_types", {})
    property_aliases = schema.get("property_aliases", {})
    relation_types = schema.get("relation_types", {})
    counters: dict[str, Counter[str]] = {
        "entity_labels": Counter(),
        "unknown_entity_labels": Counter(),
        "canonical_properties": Counter(),
        "legacy_property_aliases": Counter(),
        "unknown_properties": Counter(),
        "relation_types": Counter(),
        "unknown_relation_types": Counter(),
        "relations_needing_medical_review": Counter(),
        "domain_range_mismatches": Counter(),
        "evidence_match": Counter(),
    }
    findings: list[dict[str, Any]] = []

    for node in graph["nodes"]:
        label = node["label"]
        counters["entity_labels"][label] += 1
        entity_contract = entity_types.get(label)
        if entity_contract is None:
            counters["unknown_entity_labels"][label] += 1
        allowed_properties = set((entity_contract or {}).get("properties", []))
        for key in node["properties"]:
            if key in allowed_properties:
                counters["canonical_properties"][f"{label}.{key}"] += 1
            elif key in property_aliases:
                counters["legacy_property_aliases"][f"{key}->{property_aliases[key]}"] += 1
            else:
                counters["unknown_properties"][f"{label}.{key}"] += 1

    for edge in graph["edges"]:
        relation = edge["relation"]
        counters["relation_types"][relation] += 1
        counters["evidence_match"][edge["evidence_match"]] += 1
        contract = relation_types.get(relation)
        if contract is None:
            counters["unknown_relation_types"][relation] += 1
            findings.append(
                {
                    "severity": "warning",
                    "code": "unknown_relation_type",
                    "edge_id": edge["id"],
                    "record_index": edge["record_index"],
                    "source_id": edge["source_id"],
                    "relation": relation,
                }
            )
            continue
        if contract.get("status") != "active":
            counters["relations_needing_medical_review"][relation] += 1
            findings.append(
                {
                    "severity": "warning",
                    "code": "relation_needs_medical_review",
                    "edge_id": edge["id"],
                    "record_index": edge["record_index"],
                    "source_id": edge["source_id"],
                    "relation": relation,
                }
            )

        pair = [edge["source_label"], edge["target_label"]]
        allowed_pairs = contract.get("allowed_pairs")
        if allowed_pairs is None and contract.get("source") and contract.get("target"):
            allowed_pairs = [
                [source, target]
                for source in contract["source"]
                for target in contract["target"]
            ]
        if allowed_pairs is not None and pair not in allowed_pairs:
            key = f"{relation}:{pair[0]}->{pair[1]}"
            counters["domain_range_mismatches"][key] += 1
            findings.append(
                {
                    "severity": "warning",
                    "code": "relation_domain_range_mismatch",
                    "edge_id": edge["id"],
                    "record_index": edge["record_index"],
                    "source_id": edge["source_id"],
                    "relation": relation,
                    "actual_pair": pair,
                    "allowed_pairs": allowed_pairs,
                }
            )

    summary = {
        key: dict(sorted(counter.items())) for key, counter in counters.items()
    }
    summary["finding_count"] = len(findings)
    summary["quality_scope"] = (
        "Structural and frozen-vocabulary audit only; it does not establish medical correctness."
    )
    return summary, findings


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(_compact_json(row) + "\n")


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _node_csv_rows(nodes: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for node in nodes:
        yield {
            **node,
            "properties_json": _compact_json(node["properties"]),
        }


def _edge_csv_rows(edges: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    for edge in edges:
        yield {
            **edge,
            "evidence_span_json": _compact_json(edge["evidence_span"]),
        }


def _neo4j_token(value: str, *, uppercase: bool = False) -> str:
    token = re.sub(r"[^0-9A-Za-z_]+", "_", value.strip()).strip("_") or "Unknown"
    if token[0].isdigit():
        token = f"_{token}"
    return token.upper() if uppercase else token


def write_csv_exports(output_dir: Path, graph: dict[str, Any]) -> None:
    node_fields = [
        "id",
        "local_id",
        "label",
        "name",
        "properties_json",
        "record_index",
        "source_id",
        "source_code",
        "source_title",
    ]
    edge_fields = [
        "id",
        "source",
        "target",
        "source_local_id",
        "target_local_id",
        "source_label",
        "target_label",
        "relation",
        "relation_type",
        "relation_name",
        "evidence",
        "evidence_span_json",
        "evidence_match",
        "record_index",
        "source_id",
        "source_code",
        "source_title",
    ]
    _write_csv(output_dir / "nodes.csv", node_fields, _node_csv_rows(graph["nodes"]))
    _write_csv(output_dir / "edges.csv", edge_fields, _edge_csv_rows(graph["edges"]))

    neo4j_nodes = []
    for node in _node_csv_rows(graph["nodes"]):
        neo4j_nodes.append(
            {
                "node_id:ID": node["id"],
                "name": node["name"],
                "entity_label": node["label"],
                "properties_json": node["properties_json"],
                "source_id": node["source_id"],
                "source_code": node["source_code"],
                "source_title": node["source_title"],
                "record_index:int": node["record_index"],
                "local_id": node["local_id"],
                ":LABEL": _neo4j_token(node["label"]),
            }
        )
    _write_csv(
        output_dir / "neo4j" / "nodes.csv",
        [
            "node_id:ID",
            "name",
            "entity_label",
            "properties_json",
            "source_id",
            "source_code",
            "source_title",
            "record_index:int",
            "local_id",
            ":LABEL",
        ],
        neo4j_nodes,
    )

    neo4j_edges = []
    for edge in _edge_csv_rows(graph["edges"]):
        neo4j_edges.append(
            {
                "edge_id:ID": edge["id"],
                ":START_ID": edge["source"],
                ":END_ID": edge["target"],
                "relation": edge["relation"],
                "relation_type": edge["relation_type"],
                "relation_name": edge["relation_name"],
                "evidence": edge["evidence"],
                "evidence_span_json": edge["evidence_span_json"],
                "evidence_match": edge["evidence_match"],
                "source_id": edge["source_id"],
                "source_code": edge["source_code"],
                "source_title": edge["source_title"],
                "record_index:int": edge["record_index"],
                ":TYPE": _neo4j_token(edge["relation"], uppercase=True),
            }
        )
    _write_csv(
        output_dir / "neo4j" / "relationships.csv",
        [
            "edge_id:ID",
            ":START_ID",
            ":END_ID",
            "relation",
            "relation_type",
            "relation_name",
            "evidence",
            "evidence_span_json",
            "evidence_match",
            "source_id",
            "source_code",
            "source_title",
            "record_index:int",
            ":TYPE",
        ],
        neo4j_edges,
    )


def write_graphml(path: Path, graph: dict[str, Any]) -> None:
    ET.register_namespace("", GRAPHML_NS)
    root = ET.Element(f"{{{GRAPHML_NS}}}graphml")
    node_keys = {
        "label": "string",
        "name": "string",
        "local_id": "string",
        "properties_json": "string",
        "record_index": "int",
        "source_id": "string",
        "source_code": "string",
        "source_title": "string",
    }
    edge_keys = {
        "relation": "string",
        "relation_type": "string",
        "relation_name": "string",
        "evidence": "string",
        "evidence_span_json": "string",
        "evidence_match": "string",
        "record_index": "int",
        "source_id": "string",
        "source_code": "string",
        "source_title": "string",
    }
    for scope, keys in (("node", node_keys), ("edge", edge_keys)):
        for name, value_type in keys.items():
            ET.SubElement(
                root,
                f"{{{GRAPHML_NS}}}key",
                {
                    "id": f"{scope[0]}_{name}",
                    "for": scope,
                    "attr.name": name,
                    "attr.type": value_type,
                },
            )
    graph_element = ET.SubElement(
        root,
        f"{{{GRAPHML_NS}}}graph",
        {"id": DATASET_ID, "edgedefault": "directed"},
    )
    for node in graph["nodes"]:
        element = ET.SubElement(
            graph_element, f"{{{GRAPHML_NS}}}node", {"id": node["id"]}
        )
        values = {**node, "properties_json": _compact_json(node["properties"])}
        for name in node_keys:
            child = ET.SubElement(
                element, f"{{{GRAPHML_NS}}}data", {"key": f"n_{name}"}
            )
            child.text = _text(values.get(name))
    for edge in graph["edges"]:
        element = ET.SubElement(
            graph_element,
            f"{{{GRAPHML_NS}}}edge",
            {"id": edge["id"], "source": edge["source"], "target": edge["target"]},
        )
        values = {
            **edge,
            "evidence_span_json": _compact_json(edge["evidence_span"]),
        }
        for name in edge_keys:
            child = ET.SubElement(
                element, f"{{{GRAPHML_NS}}}data", {"key": f"e_{name}"}
            )
            child.text = _text(values.get(name))
    tree = ET.ElementTree(root)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_json_ld(path: Path, graph: dict[str, Any], records: list[dict[str, Any]]) -> None:
    items: list[dict[str, Any]] = []
    for record in records:
        items.append(
            {
                "@id": record["id"],
                "@type": "kg:SourceRecord",
                "sourceRecord": {"@id": record["source_id"]},
                "sourceCode": record["code"],
                "sourceTitle": record["title"],
                "recordIndex": record["record_index"],
            }
        )
    for node in graph["nodes"]:
        items.append(
            {
                "@id": node["id"],
                "@type": "kg:Entity",
                "name": node["name"],
                "entityType": node["label"],
                "localId": node["local_id"],
                "properties": node["properties"],
                "sourceRecord": _source_record_id(node["source_id"]),
                "sourceCode": node["source_code"],
                "sourceTitle": node["source_title"],
                "recordIndex": node["record_index"],
            }
        )
    for edge in graph["edges"]:
        items.append(
            {
                "@id": edge["id"],
                "@type": "kg:Relationship",
                "source": edge["source"],
                "target": edge["target"],
                "predicate": f"urn:medicalkg:relation-type:{quote(edge['relation'], safe='')}",
                "relationType": edge["relation_type"],
                "relationName": edge["relation_name"],
                "evidence": edge["evidence"],
                "evidenceMatch": edge["evidence_match"],
                "sourceRecord": _source_record_id(edge["source_id"]),
                "sourceCode": edge["source_code"],
                "sourceTitle": edge["source_title"],
                "recordIndex": edge["record_index"],
            }
        )
    write_json(path, {"@context": JSON_LD_CONTEXT, "@graph": items})


def write_sqlite(
    path: Path,
    graph: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            """
            PRAGMA foreign_keys = ON;
            PRAGMA user_version = 1;

            CREATE TABLE export_metadata (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            CREATE TABLE source_records (
                record_index INTEGER PRIMARY KEY,
                record_id TEXT NOT NULL UNIQUE,
                source_id TEXT NOT NULL UNIQUE,
                code TEXT,
                title TEXT,
                global_idx INTEGER,
                input_text TEXT NOT NULL,
                input_sha256 TEXT NOT NULL,
                extraction_success INTEGER,
                cot_style TEXT
            );
            CREATE TABLE nodes (
                id TEXT PRIMARY KEY,
                record_index INTEGER NOT NULL REFERENCES source_records(record_index),
                local_id TEXT NOT NULL,
                label TEXT NOT NULL,
                name TEXT NOT NULL,
                properties_json TEXT NOT NULL,
                source_id TEXT NOT NULL,
                source_code TEXT,
                source_title TEXT,
                UNIQUE(record_index, local_id)
            );
            CREATE TABLE node_properties (
                node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                property_key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                value_text TEXT,
                PRIMARY KEY(node_id, property_key)
            );
            CREATE TABLE edges (
                id TEXT PRIMARY KEY,
                record_index INTEGER NOT NULL REFERENCES source_records(record_index),
                source TEXT NOT NULL REFERENCES nodes(id),
                target TEXT NOT NULL REFERENCES nodes(id),
                source_local_id TEXT NOT NULL,
                target_local_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                relation_type TEXT,
                relation_name TEXT,
                evidence TEXT,
                evidence_span_json TEXT NOT NULL,
                evidence_match TEXT NOT NULL,
                source_id TEXT NOT NULL,
                source_code TEXT,
                source_title TEXT
            );
            CREATE INDEX idx_nodes_label ON nodes(label);
            CREATE INDEX idx_nodes_name ON nodes(name COLLATE NOCASE);
            CREATE INDEX idx_node_properties_key_value ON node_properties(property_key, value_text);
            CREATE INDEX idx_edges_source ON edges(source);
            CREATE INDEX idx_edges_target ON edges(target);
            CREATE INDEX idx_edges_relation ON edges(relation);
            CREATE INDEX idx_edges_record ON edges(record_index);

            CREATE VIEW triples AS
            SELECT source, relation AS predicate, target, id AS edge_id,
                   evidence, source_id, record_index
            FROM edges;
            """
        )
        connection.executemany(
            "INSERT INTO export_metadata(key, value_json) VALUES (?, ?)",
            [(key, _compact_json(value)) for key, value in graph["metadata"].items()],
        )
        connection.executemany(
            """
            INSERT INTO source_records(
                record_index, record_id, source_id, code, title, global_idx,
                input_text, input_sha256, extraction_success, cot_style
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    item["record_index"],
                    item["id"],
                    item["source_id"],
                    item["code"],
                    item["title"],
                    item["global_idx"],
                    item["input_text"],
                    item["input_sha256"],
                    None
                    if item["extraction_success"] is None
                    else int(bool(item["extraction_success"])),
                    item["cot_style"],
                )
                for item in records
            ],
        )
        connection.executemany(
            """
            INSERT INTO nodes(
                id, record_index, local_id, label, name, properties_json,
                source_id, source_code, source_title
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    node["id"],
                    node["record_index"],
                    node["local_id"],
                    node["label"],
                    node["name"],
                    _compact_json(node["properties"]),
                    node["source_id"],
                    node["source_code"],
                    node["source_title"],
                )
                for node in graph["nodes"]
            ],
        )
        property_rows = []
        for node in graph["nodes"]:
            for key, value in node["properties"].items():
                value_text = value if isinstance(value, str) else _compact_json(value)
                property_rows.append(
                    (node["id"], key, _compact_json(value), value_text)
                )
        connection.executemany(
            """
            INSERT INTO node_properties(node_id, property_key, value_json, value_text)
            VALUES (?, ?, ?, ?)
            """,
            property_rows,
        )
        connection.executemany(
            """
            INSERT INTO edges(
                id, record_index, source, target, source_local_id, target_local_id,
                relation, relation_type, relation_name, evidence, evidence_span_json,
                evidence_match, source_id, source_code, source_title
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    edge["id"],
                    edge["record_index"],
                    edge["source"],
                    edge["target"],
                    edge["source_local_id"],
                    edge["target_local_id"],
                    edge["relation"],
                    edge["relation_type"],
                    edge["relation_name"],
                    edge["evidence"],
                    _compact_json(edge["evidence_span"]),
                    edge["evidence_match"],
                    edge["source_id"],
                    edge["source_code"],
                    edge["source_title"],
                )
                for edge in graph["edges"]
            ],
        )
        connection.commit()
        connection.execute("ANALYZE")
        connection.commit()
    finally:
        connection.close()


def graph_json_schema() -> dict[str, Any]:
    source_fields = {
        "record_index": {"type": "integer", "minimum": 0},
        "source_id": {"type": "string", "minLength": 1},
        "source_code": {"type": "string"},
        "source_title": {"type": "string"},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "urn:medicalkg:schema:property-graph:1.0.0",
        "title": "Medical KG property graph export",
        "type": "object",
        "required": ["metadata", "nodes", "edges"],
        "properties": {
            "metadata": {"type": "object"},
            "nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "id",
                        "local_id",
                        "label",
                        "name",
                        "properties",
                        *source_fields,
                    ],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "local_id": {"type": "string", "minLength": 1},
                        "label": {"type": "string"},
                        "name": {"type": "string"},
                        "properties": {"type": "object"},
                        **source_fields,
                    },
                },
            },
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "id",
                        "source",
                        "target",
                        "relation",
                        "evidence_match",
                        *source_fields,
                    ],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "source": {"type": "string", "minLength": 1},
                        "target": {"type": "string", "minLength": 1},
                        "relation": {"type": "string", "minLength": 1},
                        "evidence_match": {
                            "enum": ["provided", "exact", "missing", "not_found"]
                        },
                        **source_fields,
                    },
                },
            },
        },
    }


def _read_csv_count(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _graphml_counts(path: Path) -> tuple[int, int]:
    root = ET.parse(path).getroot()
    graph = root.find(f"{{{GRAPHML_NS}}}graph")
    if graph is None or graph.get("edgedefault") != "directed":
        raise ValueError("GraphML export is missing directed graph metadata")
    return (
        len(root.findall(f".//{{{GRAPHML_NS}}}node")),
        len(root.findall(f".//{{{GRAPHML_NS}}}edge")),
    )


def validate_written_exports(output_dir: Path, expected: dict[str, int]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, actual: Any, wanted: Any) -> None:
        checks.append(
            {"check": name, "passed": actual == wanted, "expected": wanted, "actual": actual}
        )

    graph = load_json(output_dir / "graph.json")
    check("graph_json_nodes", len(graph["nodes"]), expected["nodes"])
    check("graph_json_edges", len(graph["edges"]), expected["edges"])
    node_ids = {node["id"] for node in graph["nodes"]}
    check("graph_json_unique_node_ids", len(node_ids), expected["nodes"])
    edge_ids = {edge["id"] for edge in graph["edges"]}
    check("graph_json_unique_edge_ids", len(edge_ids), expected["edges"])
    dangling = sum(
        1
        for edge in graph["edges"]
        if edge["source"] not in node_ids or edge["target"] not in node_ids
    )
    check("graph_json_dangling_edges", dangling, 0)
    check("nodes_csv_rows", _read_csv_count(output_dir / "nodes.csv"), expected["nodes"])
    check("edges_csv_rows", _read_csv_count(output_dir / "edges.csv"), expected["edges"])
    check(
        "neo4j_nodes_csv_rows",
        _read_csv_count(output_dir / "neo4j" / "nodes.csv"),
        expected["nodes"],
    )
    check(
        "neo4j_relationships_csv_rows",
        _read_csv_count(output_dir / "neo4j" / "relationships.csv"),
        expected["edges"],
    )
    graphml_nodes, graphml_edges = _graphml_counts(output_dir / "graph.graphml")
    check("graphml_nodes", graphml_nodes, expected["nodes"])
    check("graphml_edges", graphml_edges, expected["edges"])

    json_ld = load_json(output_dir / "graph.jsonld")
    json_ld_types = Counter(item.get("@type") for item in json_ld["@graph"])
    check("jsonld_records", json_ld_types["kg:SourceRecord"], expected["records"])
    check("jsonld_nodes", json_ld_types["kg:Entity"], expected["nodes"])
    check("jsonld_edges", json_ld_types["kg:Relationship"], expected["edges"])

    connection = sqlite3.connect(output_dir / "knowledge_graph.sqlite")
    try:
        for table, wanted in (
            ("source_records", expected["records"]),
            ("nodes", expected["nodes"]),
            ("edges", expected["edges"]),
        ):
            actual = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            check(f"sqlite_{table}", actual, wanted)
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        check("sqlite_foreign_key_check", foreign_key_errors, [])
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        check("sqlite_integrity_check", integrity, "ok")
        cross_record_edges = connection.execute(
            """
            SELECT COUNT(*)
            FROM edges AS e
            JOIN nodes AS source_node ON source_node.id = e.source
            JOIN nodes AS target_node ON target_node.id = e.target
            WHERE source_node.record_index != e.record_index
               OR target_node.record_index != e.record_index
            """
        ).fetchone()[0]
        check("sqlite_cross_record_edge_endpoints", cross_record_edges, 0)
    finally:
        connection.close()

    failed = [item for item in checks if not item["passed"]]
    return {"status": "pass" if not failed else "fail", "checks": checks, "failed": failed}


def _package_readme(counts: dict[str, int]) -> str:
    return f"""# Gemini Pro mental-health knowledge graph export

This package is a lossless application-facing export of the current complete
Gemini Pro CoT extraction set ({counts['records']} source records,
{counts['nodes']} record-scoped nodes, {counts['edges']} directed edges).

## Files

- `graph.json`: canonical property-graph JSON; contract in `graph.schema.json`.
- `nodes.csv`, `edges.csv`: flat UTF-8 CSV for pandas, Gephi, and custom apps.
- `graph.graphml`: directed GraphML for Gephi, Cytoscape, and NetworkX.
- `graph.jsonld`: JSON-LD with reified relationship nodes so evidence is retained.
- `neo4j/`: Neo4j bulk-import CSV files.
- `knowledge_graph.sqlite`: self-contained local query and validation database.
- `source_records.jsonl`: source identity and text used for evidence checks.
- `quality_findings.jsonl`: schema/review findings; no automatic semantic fixes.
- `validation_report.json`: source/schema audit and cross-format parity checks.
- `manifest.json`: source hash, file hashes, counts, and identity policy.
- `checksums.sha256`: command-line-friendly file hashes for local verification.

## Local checks

From the repository root:

```bash
PYTHONPATH=src python3 scripts/validate_knowledge_graph_export.py
PYTHONPATH=src python3 scripts/query_knowledge_graph.py stats
PYTHONPATH=src python3 scripts/query_knowledge_graph.py search "depressive"
```

Raw SQL also works:

```bash
sqlite3 knowledge_graph.sqlite \\
  'SELECT label, COUNT(*) FROM nodes GROUP BY label ORDER BY COUNT(*) DESC;'
```

## Neo4j import

For a fresh database, run from this package directory (adjust the database name
for your Neo4j installation):

```bash
neo4j-admin database import full \\
  --nodes=neo4j/nodes.csv \\
  --relationships=neo4j/relationships.csv \\
  medicalkg
```

## Important scope

Entity IDs are globally unique but record-scoped. Same-named entities from
different ICD records are intentionally not merged. Gemini properties and
relations are preserved verbatim; relation rewrites, ICD normalization,
deduplication, and medical adjudication belong to the later semantic-cleaning
workflow. This export is suitable for application integration testing, not as a
clinically validated decision-support knowledge base.

The package also contains the source text used for evidence lookup. Confirm the
source-data redistribution terms before posting the ZIP publicly.
"""


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _file_manifest(output_dir: Path, relative_paths: Iterable[Path]) -> list[dict[str, Any]]:
    result = []
    for relative_path in sorted(relative_paths, key=lambda item: item.as_posix()):
        path = output_dir / relative_path
        result.append(
            {
                "path": relative_path.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return result


def create_archive(output_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(path, Path(output_dir.name) / path.relative_to(output_dir))


def export_knowledge_graph(
    *,
    input_path: Path,
    schema_path: Path,
    output_dir: Path,
    repo_root: Path,
    archive_path: Path | None = None,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Generate every export in a temporary directory, then publish atomically."""

    if output_dir.exists() and not replace_existing:
        raise FileExistsError(f"output directory already exists: {output_dir}")
    source_sha256 = sha256_file(input_path)
    payload = load_json(input_path)
    graph, records, source_findings = build_property_graph(
        payload,
        source_sha256=source_sha256,
        source_path=_display_path(input_path, repo_root),
    )
    schema = load_json(schema_path)
    schema_audit, schema_findings = audit_schema(graph, schema)
    counts = {
        "records": len(records),
        "nodes": len(graph["nodes"]),
        "edges": len(graph["edges"]),
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent)
    )
    try:
        write_json(temporary_root / "graph.json", graph)
        write_json(temporary_root / "graph.schema.json", graph_json_schema())
        _write_jsonl(temporary_root / "source_records.jsonl", records)
        all_findings = [*source_findings, *schema_findings]
        _write_jsonl(temporary_root / "quality_findings.jsonl", all_findings)
        write_csv_exports(temporary_root, graph)
        write_graphml(temporary_root / "graph.graphml", graph)
        write_json_ld(temporary_root / "graph.jsonld", graph, records)
        write_sqlite(temporary_root / "knowledge_graph.sqlite", graph, records)
        parity = validate_written_exports(temporary_root, counts)
        if parity["status"] != "pass":
            raise AssertionError(f"cross-format validation failed: {parity['failed']}")

        warning_counts = Counter(item["code"] for item in all_findings)
        validation_report = {
            "status": "pass" if not warning_counts else "pass_with_warnings",
            "exportable": True,
            "source": {
                "path": _display_path(input_path, repo_root),
                "sha256": source_sha256,
                "record_count": counts["records"],
                "structural_error_count": 0,
                "warning_counts": dict(sorted(warning_counts.items())),
            },
            "counts": counts,
            "schema_version_checked": schema.get("schema_version"),
            "schema_audit": schema_audit,
            "cross_format_validation": parity,
            "medical_validation": "not performed; warnings require semantic/clinical review",
        }
        write_json(temporary_root / "validation_report.json", validation_report)
        (temporary_root / "README.md").write_text(
            _package_readme(counts), encoding="utf-8"
        )

        checksum_paths = [
            path.relative_to(temporary_root)
            for path in temporary_root.rglob("*")
            if path.is_file() and path.name not in {"manifest.json", "checksums.sha256"}
        ]
        (temporary_root / "checksums.sha256").write_text(
            "".join(
                f"{sha256_file(temporary_root / path)}  {path.as_posix()}\n"
                for path in sorted(checksum_paths, key=lambda item: item.as_posix())
            ),
            encoding="utf-8",
        )

        manifest_paths = [
            path.relative_to(temporary_root)
            for path in temporary_root.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        ]
        manifest = {
            "export_contract_version": EXPORT_CONTRACT_VERSION,
            "dataset_id": DATASET_ID,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": {
                "path": _display_path(input_path, repo_root),
                "sha256": source_sha256,
                "source_stage": "gemini_raw",
                "provenance": "complete Gemini Pro CoT extraction, 858/858 successful records",
            },
            "schema_audit_source": {
                "path": _display_path(schema_path, repo_root),
                "sha256": sha256_file(schema_path),
                "schema_version": schema.get("schema_version"),
            },
            "counts": counts,
            "identity_policy": graph["metadata"]["identity_policy"],
            "semantic_mutations": [],
            "clinical_readiness": "application integration testing only; not medically validated",
            "deterministic_enrichments": [
                "record-scoped global URN identifiers",
                "exact evidence offsets when evidence is a literal source-text substring",
                "Neo4j-safe label and relationship-type tokens in neo4j CSV only",
            ],
            "validation_status": validation_report["status"],
            "files": _file_manifest(temporary_root, manifest_paths),
        }
        write_json(temporary_root / "manifest.json", manifest)
        backup_dir: Path | None = None
        if output_dir.exists():
            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".{output_dir.name}-backup-", dir=output_dir.parent)
            )
            backup_dir.rmdir()
            output_dir.replace(backup_dir)
        try:
            temporary_root.replace(output_dir)
        except Exception:
            if backup_dir is not None and not output_dir.exists():
                backup_dir.replace(output_dir)
            raise
        if backup_dir is not None:
            shutil.rmtree(backup_dir)
        if archive_path is not None:
            create_archive(output_dir, archive_path)
        return manifest
    except Exception:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise


def verify_export_package(output_dir: Path) -> dict[str, Any]:
    """Verify manifest hashes, counts, cross-format parity, and SQLite integrity."""

    manifest = load_json(output_dir / "manifest.json")
    checks: list[dict[str, Any]] = []
    for item in manifest["files"]:
        path = output_dir / item["path"]
        exists = path.is_file()
        checks.append(
            {
                "check": f"file_exists:{item['path']}",
                "passed": exists,
                "expected": True,
                "actual": exists,
            }
        )
        if not exists:
            continue
        checks.append(
            {
                "check": f"file_size:{item['path']}",
                "passed": path.stat().st_size == item["size_bytes"],
                "expected": item["size_bytes"],
                "actual": path.stat().st_size,
            }
        )
        actual_hash = sha256_file(path)
        checks.append(
            {
                "check": f"file_sha256:{item['path']}",
                "passed": actual_hash == item["sha256"],
                "expected": item["sha256"],
                "actual": actual_hash,
            }
        )

    checksum_path = output_dir / "checksums.sha256"
    if checksum_path.is_file():
        for line_number, line in enumerate(
            checksum_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line:
                continue
            try:
                expected_hash, relative_path = line.split("  ", 1)
                target = output_dir / relative_path
                actual_hash = sha256_file(target) if target.is_file() else None
                checks.append(
                    {
                        "check": f"checksums_sha256:{relative_path}",
                        "passed": actual_hash == expected_hash,
                        "expected": expected_hash,
                        "actual": actual_hash,
                    }
                )
            except ValueError:
                checks.append(
                    {
                        "check": f"checksums_sha256_line:{line_number}",
                        "passed": False,
                        "expected": "<sha256>  <relative-path>",
                        "actual": line,
                    }
                )
    parity = validate_written_exports(output_dir, manifest["counts"])
    checks.extend(parity["checks"])
    failed = [item for item in checks if not item["passed"]]
    return {
        "status": "pass" if not failed else "fail",
        "dataset_id": manifest["dataset_id"],
        "counts": manifest["counts"],
        "checks": checks,
        "failed": failed,
    }
