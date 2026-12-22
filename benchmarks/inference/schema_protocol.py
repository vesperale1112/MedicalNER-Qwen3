"""Schema-parameterized semantic-text-v1 prompt builder, parser, and document runner.

Preserves the exact TAB-separated record contract (``semantic-text-v1``) across:
- Legacy Qwen3-8B LoRA (``prompt_style="legacy"``, ``short_chars=2400``)
- Schema 1115 two-stage models (Qwen3.8-27B and Qwen4-35B-A3B,
  ``prompt_style="schema1115"``, ``short_chars=3200``, ``window_overlap=600``)
- Pure base model comparison runs (``adapter_mode="base"``) using the EXACT same
  prompts as LoRA runs, with auditable lightweight TSV format sanitization and
  per-line fault tolerance on both Stage 1 (entities) and Stage 2 (relations).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys
from typing import Any
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from data_repair.text_normalization import find_mentions
from kg_agent.contracts import ONTOLOGY as SCHEMA1115_ONTOLOGY
from semantic import protocol as base_protocol
from semantic.canonicalize import canonicalize_entity_result
from semantic.data import VARIANTS, source_windows
from semantic.runtime import (
    ENTITY_VARIANTS,
    _empty_entity_result,
    _graph,
    _invalid_attempts,
    _merge_entity_windows,
    _merge_relations,
    entity_strategy_contract,
)

DEFAULT_V310_WORKBOOK = ROOT / "schemas" / "v3.1.0" / "schema1026.xlsx"
PROMPT_STYLES = ("legacy", "schema1115")
_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_SOURCE_ALIASES = {
    "TreatmentPlan": "Treatment Plan",
    "Communication": "Communication Strategy",
}
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NONE_ENTITY_RE = re.compile(
    r"^(?:none|n/?a|no\s+(?:entities|entity)(?:\s+(?:found|supported|extracted))?\.?)$",
    re.IGNORECASE,
)
_NONE_RELATION_RE = re.compile(
    r"^(?:none|n/?a|no\s+relations?(?:\s+(?:found|supported|extracted))?\.?)$",
    re.IGNORECASE,
)
_ENTITY_HEADER_SETS = frozenset({
    ("full_type", "source_mention", "full_name"),
    ("label", "mention", "name"),
    ("entity_type", "source_mention", "full_name"),
    ("type", "source_mention", "full_name"),
})
_RELATION_HEADER_FIELDS = tuple(col.lower() for col in base_protocol.RELATION_COLUMNS)


@dataclass(frozen=True)
class SchemaSpec:
    """Declarative entity/relation schema for semantic-text-v1 inference."""

    name: str
    source: str
    entity_labels: tuple[str, ...]
    source_relations: dict[str, frozenset[str]]
    target_type_rules: dict[tuple[str, str], tuple[str, ...]]
    workbook_sha256: str | None = None
    schema_tag: str | None = None
    authority_sha256: str | None = None

    @property
    def resolved_schema_tag(self) -> str:
        if self.schema_tag:
            return self.schema_tag
        if self.name == "v3.1.0":
            return "medical-kg-extraction-v3.1.0"
        return str(SCHEMA1115_ONTOLOGY.get("version", f"medical-kg-extraction-{self.name}"))

    @property
    def resolved_authority_sha256(self) -> str:
        return self.authority_sha256 or self.workbook_sha256 or "unknown"

    def summary(self) -> dict[str, Any]:
        triples = sum(len(targets) for targets in self.target_type_rules.values())
        return {
            "name": self.name,
            "schema_tag": self.resolved_schema_tag,
            "source": self.source,
            "workbook_sha256": self.workbook_sha256,
            "authority_sha256": self.resolved_authority_sha256,
            "entity_label_count": len(self.entity_labels),
            "entity_labels": list(self.entity_labels),
            "relation_rule_count": len(self.target_type_rules),
            "valid_triple_count": triples,
        }


def _read_xlsx_sheets(path: Path) -> list[dict[str, Any]]:
    sheets = []
    with ZipFile(path) as archive:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = [
                "".join(node.text or "" for node in entry.findall(".//m:t", _XLSX_NS))
                for entry in root
            ]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        for sheet in workbook.find("m:sheets", _XLSX_NS):
            rel_id = sheet.attrib[
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            ]
            target = targets[rel_id]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            worksheet = ET.fromstring(archive.read(target))
            rows = []
            for row in worksheet.findall("m:sheetData/m:row", _XLSX_NS):
                cells = {}
                for cell in row.findall("m:c", _XLSX_NS):
                    value_node = cell.find("m:v", _XLSX_NS)
                    value = value_node.text or "" if value_node is not None else ""
                    if cell.attrib.get("t") == "s":
                        value = strings[int(value)]
                    elif cell.attrib.get("t") == "inlineStr":
                        value = "".join(node.text or "" for node in cell.findall(".//m:t", _XLSX_NS))
                    if value:
                        column = re.sub(r"\d", "", cell.attrib["r"])
                        cells[column] = value
                if cells:
                    rows.append({"row": int(row.attrib["r"]), "cells": cells})
            sheets.append({"name": sheet.attrib["name"], "rows": rows})
    return sheets


def load_v310_schema(workbook_path: str | Path = DEFAULT_V310_WORKBOOK) -> SchemaSpec:
    """Load Schema v3.1.0 directly from ``schemas/v3.1.0/schema1026.xlsx``."""
    path = Path(workbook_path)
    if not path.is_file():
        raise FileNotFoundError(f"Schema v3.1.0 workbook not found: {path}")
    raw_bytes = path.read_bytes()
    sheets = _read_xlsx_sheets(path)
    if len(sheets) < 2:
        raise ValueError(f"Expected at least 2 sheets (nodes, relations) in {path}")
    node_sheet, relation_sheet = sheets[0], sheets[1]

    entity_labels: list[str] = []
    for row in node_sheet["rows"][1:]:
        label = row["cells"].get("A", "").strip()
        if label and label not in entity_labels:
            entity_labels.append(label)
    if not entity_labels:
        raise ValueError(f"No entity labels found in {path}")
    label_set = set(entity_labels)

    source_relations_mut: dict[str, set[str]] = {}
    target_rules_mut: dict[tuple[str, str], list[str]] = {}
    for row in relation_sheet["rows"][1:]:
        cells = row["cells"]
        raw_source = (cells.get("I") or cells.get("A") or "").strip()
        relation = cells.get("B", "").strip()
        target_text = cells.get("D", "").strip()
        if not raw_source or not relation or not target_text.startswith("["):
            continue
        source = _SOURCE_ALIASES.get(raw_source, raw_source)
        if source not in label_set:
            raise ValueError(f"Schema v3.1.0 row {row['row']}: unknown source label {source!r}")
        targets = [t.strip() for t in json.loads(target_text.replace("，", ","))]
        for target in targets:
            if target not in label_set:
                raise ValueError(f"Schema v3.1.0 row {row['row']}: unknown target label {target!r}")
        source_relations_mut.setdefault(source, set()).add(relation)
        key = (source, relation)
        existing = target_rules_mut.setdefault(key, [])
        for target in targets:
            if target not in existing:
                existing.append(target)

    try:
        rel_source = str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        rel_source = str(path)

    digest = hashlib.sha256(raw_bytes).hexdigest()
    return SchemaSpec(
        name="v3.1.0",
        source=rel_source,
        entity_labels=tuple(entity_labels),
        source_relations={k: frozenset(v) for k, v in source_relations_mut.items()},
        target_type_rules={k: tuple(v) for k, v in target_rules_mut.items()},
        workbook_sha256=digest,
        schema_tag="medical-kg-extraction-v3.1.0",
        authority_sha256=digest,
    )


def load_schema1115(name: str = "schema1115") -> SchemaSpec:
    """Load Schema 1115 ontology from ``agent/kg_agent/ontology.json``."""
    return SchemaSpec(
        name=name,
        source="agent/kg_agent/ontology.json",
        entity_labels=tuple(base_protocol.SCHEMA_LABELS),
        source_relations={k: frozenset(v) for k, v in base_protocol.SOURCE_RELATIONS.items()},
        target_type_rules={k: tuple(v) for k, v in base_protocol.TARGET_TYPE_RULES.items()},
        workbook_sha256=None,
        schema_tag=str(SCHEMA1115_ONTOLOGY.get("version", "medical-kg-extraction-schema1115")),
        authority_sha256=str(SCHEMA1115_ONTOLOGY.get("source_sha256", "")),
    )


def load_trained_schema() -> SchemaSpec:
    """Load the original trained ontology from ``agent/semantic/protocol.py``."""
    return load_schema1115(name="trained")


def load_schema(
    schema_name: str = "v3.1.0", *, workbook_path: str | Path = DEFAULT_V310_WORKBOOK
) -> SchemaSpec:
    if schema_name == "v3.1.0":
        return load_v310_schema(workbook_path)
    if schema_name == "schema1115":
        return load_schema1115(name="schema1115")
    if schema_name == "trained":
        return load_trained_schema()
    raise ValueError(
        f"Unsupported schema: {schema_name!r} (expected 'v3.1.0', 'schema1115', or 'trained')"
    )


def _sanitize_base_tsv(
    completion: str,
    *,
    prefix_token: str,
    none_re: re.Pattern[str],
    header_matcher,
) -> tuple[str, dict[str, Any]]:
    """Auditable lightweight cleanup for unfinetuned base-model TSV completions.

    Strips optional ``<think>...</think>`` blocks, markdown fences, blank lines,
    literal section prefix echoes, TSV header echoes, and ``NONE`` placeholders
    while never fabricating or rewriting entity/relation fields.
    """
    if not isinstance(completion, str):
        raise TypeError("Completion must be a string")

    stats: dict[str, Any] = {
        "applied": True,
        "cr_normalized": "\r" in completion,
        "think_blocks_stripped": 0,
        "fences_stripped": 0,
        "blank_lines_removed": 0,
        "header_lines_removed": 0,
        "none_lines_removed": 0,
        "prefix_lines_removed": 0,
    }
    normalized = completion.replace("\r\n", "\n").replace("\r", "\n")
    normalized, think_n = _THINK_BLOCK_RE.subn("", normalized)
    stats["think_blocks_stripped"] = int(think_n)

    kept: list[str] = []
    for line in normalized.split("\n"):
        stripped = line.strip()
        if not stripped:
            stats["blank_lines_removed"] += 1
            continue
        if stripped.startswith("```"):
            stats["fences_stripped"] += 1
            continue
        if stripped.upper() == prefix_token:
            stats["prefix_lines_removed"] += 1
            continue
        if none_re.match(stripped):
            stats["none_lines_removed"] += 1
            continue
        cols = tuple(c.strip().lower() for c in line.split("\t"))
        if header_matcher(cols):
            stats["header_lines_removed"] += 1
            continue
        kept.append(line)

    cleaned = ("\n".join(kept) + "\n") if kept else ""
    stats["kept_lines"] = len(kept)
    stats["changed"] = cleaned != completion
    return cleaned, stats


def sanitize_base_entity_completion(completion: str) -> tuple[str, dict[str, Any]]:
    """Auditable cleanup for unfinetuned base-model Stage 1 entity TSV completions."""
    return _sanitize_base_tsv(
        completion,
        prefix_token="ENTITY RECORDS:",
        none_re=_NONE_ENTITY_RE,
        header_matcher=lambda cols: cols in _ENTITY_HEADER_SETS,
    )


def sanitize_base_relation_completion(completion: str) -> tuple[str, dict[str, Any]]:
    """Auditable cleanup for unfinetuned base-model Stage 2 relation TSV completions."""
    return _sanitize_base_tsv(
        completion,
        prefix_token="RELATION RECORDS:",
        none_re=_NONE_RELATION_RE,
        header_matcher=lambda cols: cols == _RELATION_HEADER_FIELDS,
    )


class SchemaSemanticProtocol:
    """Two-stage semantic-text-v1 prompt builder & parser bound to a SchemaSpec."""

    def __init__(self, schema: SchemaSpec, *, prompt_style: str = "legacy"):
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(
                f"Unsupported prompt_style={prompt_style!r}; expected one of {PROMPT_STYLES}"
            )
        self.schema = schema
        self.prompt_style = prompt_style
        self.label_set = frozenset(schema.entity_labels)

    def _input_entities(self, entities: Sequence[Mapping[str, Any]]):
        if not isinstance(entities, Sequence) or isinstance(entities, (str, bytes)):
            raise TypeError("entities must be a sequence of entity mappings")
        by_key, by_id = {}, {}
        for entity in entities:
            if not isinstance(entity, Mapping):
                raise ValueError("Each entity must be a mapping")
            label, name, ref = entity.get("label"), entity.get("name"), entity.get("id")
            if label not in self.label_set or not isinstance(name, str) or not name.strip():
                raise ValueError("Each entity needs a literal known label and complete name")
            if not isinstance(ref, str) or not ref:
                raise ValueError("Each entity needs a unique program-owned ID")
            key = label, base_protocol.normalize_name(name)
            if key in by_key or ref in by_id:
                raise ValueError(
                    "Entity type/name and IDs must each be unique; ambiguous references are forbidden"
                )
            by_key[key], by_id[ref] = dict(entity), dict(entity)
        return by_key, by_id

    def build_entity_prompt(self, text: str, metadata=None, order: str = "source") -> str:
        base_protocol._ordered([], order)
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)
        lines = [
            "Extract medical entities from the source text and its explicitly supplied source title.",
        ]
        if self.prompt_style == "schema1115":
            lines.extend([
                f"Schema: {self.schema.resolved_schema_tag}; authority source SHA256: {self.schema.resolved_authority_sha256}",
                "For research_article input, clinical entity names must come from the Abstract; bibliographic title and DOI may supply only Evidence nodes. WHO canonical metadata is authoritative for the main Disease title and ICD-11 code.",
            ])
        lines.extend([
            "Write three TAB-separated fields per entity: full_type<TAB>source_mention<TAB>full_name.",
            "Copy source_mention and full_name from the text or supplied title. Preserve the full supported name including all qualifiers, subtype, severity, duration, negation, digits and punctuation.",
            "A title entity remains available even when its full name is absent from the body. Never invent abbreviations, aliases or missing disease names.",
            "Use these literal types: " + "; ".join(self.schema.entity_labels),
            "Prefer source order." if order == "source" else "Prefer type then name order.",
            "No JSON, numeric actions, headings, explanations, fences or NONE. If no entity is supported, end with no records.",
            base_protocol._ESCAPES,
            base_protocol._context(text, metadata),
            "ENTITY RECORDS:",
            "",
        ])
        return "\n".join(lines)

    def parse_entities(
        self,
        text: str,
        completion: str,
        metadata=None,
        *,
        drop_invalid_records: bool = False,
        sanitize_base_output: bool = False,
    ) -> dict[str, Any]:
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)

        sanitization_report = None
        text_to_parse = completion
        if sanitize_base_output:
            text_to_parse, sanitization_report = sanitize_base_entity_completion(completion)

        rows, errors = base_protocol.decode_records(text_to_parse, base_protocol.ENTITY_COLUMNS)
        groups = {}
        for number, row in rows:
            label, mention, name = (row[key] for key in base_protocol.ENTITY_COLUMNS)
            if label not in self.label_set:
                errors.append({"line": number, "reason": "unknown_entity_type", "value": label})
                continue
            anchors = base_protocol._anchors(mention, text, metadata)
            canonical = base_protocol._anchors(name, text, metadata)
            source = (
                "copied" if any(a["context"] == "body" for a in canonical)
                else "input_title" if canonical else "model_inferred"
            )
            key = label, base_protocol.normalize_name(name)
            entity = groups.setdefault(key, {
                "id": base_protocol.entity_id(label, name),
                "label": label,
                "name": name,
                "mention": mention,
                "mentions": [],
                "canonical_name_source": source,
                "canonical_name_anchors": canonical,
                "grounding_verified": bool(anchors and canonical),
                "source_lines": [],
                "rule_rejections": [],
            })
            entity["source_lines"].append(number)
            for anchor in anchors:
                if anchor not in entity["mentions"]:
                    entity["mentions"].append(anchor)
            if not anchors:
                entity["rule_rejections"].append({"line": number, "reason": "mention_not_in_input"})
            if not canonical:
                entity["rule_rejections"].append({"line": number, "reason": "canonical_name_not_in_input"})
            entity["grounding_verified"] = bool(entity["mentions"] and entity["canonical_name_anchors"])

        parsed = base_protocol._ordered(list(groups.values()), "source")
        valid = True if drop_invalid_records else (not errors)
        entities = parsed if valid else []
        filtered = [deepcopy(e) for e in entities if e["grounding_verified"]]
        rejected = [
            {"entity": deepcopy(e), "reasons": deepcopy(e["rule_rejections"])}
            for e in entities if not e["grounding_verified"]
        ]
        return {
            "output_contract": base_protocol.CONTRACT,
            "schema_version": self.schema.name,
            "valid": valid,
            "drop_invalid_records": bool(drop_invalid_records),
            "dropped_record_count": len(errors),
            "raw_completion": completion,
            "sanitized_completion": text_to_parse if sanitize_base_output else None,
            "base_output_sanitization": sanitization_report,
            "entities": entities,
            "raw_entities": deepcopy(entities),
            "filtered_entities": filtered,
            "validated_entities": deepcopy(filtered),
            "rejected_entities": rejected,
            "errors": errors,
            "trace": {
                "input_records": len(rows),
                "parsed_entities": parsed,
                "accepted_entities": len(entities),
                "filtered_entities": len(filtered),
                "dropped_invalid_records": len(errors),
                "unverified_canonical_names": sum(
                    e["canonical_name_source"] == "model_inferred" for e in entities
                ),
                "input_title_supplied": "title_context" in metadata,
                "metadata": deepcopy(metadata),
                "requires_external_eos_check": True,
                "eos_checked": False,
                "name_grounding_is_not_concept_equivalence": True,
            },
        }

    def build_relation_prompt(self, text: str, entities, metadata=None, order: str = "source") -> str:
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)
        _, by_id = self._input_entities(entities)
        lines = [
            "Extract only explicitly supported directed relations between the supplied entities.",
        ]
        if self.prompt_style == "schema1115":
            lines.extend([
                f"Schema: {self.schema.resolved_schema_tag}; authority source SHA256: {self.schema.resolved_authority_sha256}",
                "For research_article input, clinical facts and evidence must come from the Abstract, not the bibliographic title. Preserve distinct population, dose and negation context.",
                "Write six TAB-separated fields: source_type<TAB>source_name<TAB>relation_label<TAB>target_type<TAB>target_name<TAB>evidence_text.",
                "Copy the full entity types and names exactly from the entity table. Use a literal relation label with its allowed source and target types.",
            ])
        else:
            lines.extend([
                "Write six TAB-separated fields: source_type<TAB>source_name<TAB>relation_label<TAB>target_type<TAB>target_name<TAB>evidence_text.",
                "Copy the full entity types and names exactly from the entity table. Copy a literal full relation label from the vocabulary for its source type.",
            ])
        lines.extend([
            "Copy evidence_text from the body. Co-mention alone does not establish a relation. Preserve negation, direction, qualifiers and specificity.",
            "The supplied title may identify the subject of body statements. Do not invent facts from a title alone.",
            "Emit every supported relation: one pair may have multiple different labels, and one relation may have multiple evidence records. Output order is unrestricted.",
            "No JSON, numeric actions, reference hashes, headings, explanations, fences or NONE. If no relation is supported, end with no records.",
            base_protocol._ESCAPES,
            "ENTITY TABLE (type<TAB>complete name):",
        ])
        lines.extend(
            base_protocol.escape_field(e["label"]) + "\t" + base_protocol.escape_field(e["name"])
            for e in base_protocol._ordered(list(by_id.values()), order)
        )
        vocab_heading = (
            "RELATION VOCABULARY AND ALLOWED TARGET TYPES:"
            if self.prompt_style == "schema1115"
            else "RELATION VOCABULARY AND OPTIONAL TARGET-TYPE GUARDS:"
        )
        lines.append(vocab_heading)
        for label in sorted({e["label"] for e in entities}):
            for relation in sorted(self.schema.source_relations.get(label, ())):
                allowed = self.schema.target_type_rules.get((label, relation))
                rule = (
                    "; target types: " + ", ".join(allowed)
                    if allowed else "; target type requires semantic judgment"
                )
                lines.append(f"{label}: {relation}" + rule)
        lines.extend((base_protocol._context(text, metadata), "RELATION RECORDS:", ""))
        return "\n".join(lines)

    def parse_relations(
        self,
        text: str,
        entities,
        completion: str,
        metadata=None,
        *,
        drop_invalid_records: bool = False,
        sanitize_base_output: bool = False,
    ) -> dict[str, Any]:
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)
        by_key, by_id = self._input_entities(entities)

        sanitization_report = None
        text_to_parse = completion
        if sanitize_base_output:
            text_to_parse, sanitization_report = sanitize_base_relation_completion(completion)

        rows, errors = base_protocol.decode_records(text_to_parse, base_protocol.RELATION_COLUMNS)
        groups = {}
        for number, row in rows:
            source = by_key.get((row["source_type"], base_protocol.normalize_name(row["source_name"])))
            target = by_key.get((row["target_type"], base_protocol.normalize_name(row["target_name"])))
            label = row["relation_label"]
            if source is None or target is None:
                errors.append({"line": number, "reason": "unknown_entity_reference", "record": row})
                continue
            if label not in self.schema.source_relations.get(source["label"], ()):
                errors.append({"line": number, "reason": "unknown_or_wrong_source_relation", "record": row})
                continue
            evidence = row["evidence_text"]
            key = source["id"], label, target["id"]
            relation = groups.setdefault(key, {
                "source": source["id"],
                "target": target["id"],
                "relation": label,
                "evidence": "",
                "evidence_texts": [],
                "evidence_spans": [],
                "source_lines": [],
            })
            relation["source_lines"].append(number)
            if evidence not in relation["evidence_texts"]:
                relation["evidence_texts"].append(evidence)
            for a, b in find_mentions(evidence, text):
                anchor = {"text": text[a:b], "start": a, "end": b, "query": evidence}
                if anchor not in relation["evidence_spans"]:
                    relation["evidence_spans"].append(anchor)
            relation["evidence"] = "\n".join(relation["evidence_texts"])

        parsed = list(groups.values())
        valid = True if drop_invalid_records else (not errors)
        relations = parsed if valid else []
        filtered, rejected, unreviewed = [], [], []
        for relation in relations:
            source, target = by_id[relation["source"]], by_id[relation["target"]]
            reasons = []
            allowed = self.schema.target_type_rules.get((source["label"], relation["relation"]))
            if allowed is not None and target["label"] not in allowed:
                reasons.append({
                    "reason": "target_type_mismatch",
                    "allowed_target_types": list(allowed),
                    "actual_target_type": target["label"],
                })
            if allowed is None:
                unreviewed.append({"source_type": source["label"], "relation": relation["relation"]})
            if source["id"] == target["id"]:
                reasons.append({"reason": "self_relation"})
            if not all(find_mentions(evidence, text) for evidence in relation["evidence_texts"]):
                reasons.append({"reason": "evidence_not_in_body"})
            for endpoint, entity in (("source", source), ("target", target)):
                if entity.get("grounding_verified") is False:
                    reasons.append({"reason": "endpoint_entity_not_grounded", "endpoint": endpoint})
            if reasons:
                rejected.append({"relation": deepcopy(relation), "reasons": reasons})
            else:
                filtered.append(deepcopy(relation))

        return {
            "output_contract": base_protocol.CONTRACT,
            "schema_version": self.schema.name,
            "valid": valid,
            "drop_invalid_records": bool(drop_invalid_records),
            "dropped_record_count": len(errors),
            "raw_completion": completion,
            "sanitized_completion": text_to_parse if sanitize_base_output else None,
            "base_output_sanitization": sanitization_report,
            "relations": relations,
            "raw_relations": deepcopy(relations),
            "filtered_relations": filtered,
            "rejected_relations": rejected,
            "errors": errors,
            "trace": {
                "input_records": len(rows),
                "parsed_relations": parsed,
                "accepted_relations": len(relations),
                "filtered_relations": len(filtered),
                "dropped_invalid_records": len(errors),
                "target_constraints_unreviewed": unreviewed,
                "target_rule_authority": self.schema.source,
                "entity_count": len(entities),
                "pair_list_materialized": False,
                "requires_external_eos_check": True,
                "eos_checked": False,
                "evidence_copy_is_not_entailment": True,
            },
        }


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _run_stage_jobs(
    jobs: list[dict[str, Any]],
    generator: Any,
    stage: str,
    schema_protocol: SchemaSemanticProtocol,
    *,
    deadline: float | None = None,
    drop_invalid_records: bool = False,
    sanitize_base_output: bool = False,
    use_adapter: bool = True,
) -> list[dict[str, Any]]:
    if not jobs:
        return []
    runs: list[Any] = [None] * len(jobs)
    ordered = sorted(range(len(jobs)), key=lambda index: (len(jobs[index]["prompt"]), index))
    batch_size = max(1, int(getattr(generator, "batch_size", 2)))

    def consume(index: int, output: dict[str, Any]) -> None:
        job = jobs[index]
        trace = deepcopy(output.get("trace", {}))
        completion = output.get("completion_text", "")
        error = trace.get("error")
        if (
            trace.get("complete") is not True
            or trace.get("eos_observed") is not True
            or trace.get("budget_exhausted")
            or trace.get("deadline_exhausted")
        ):
            error = error or "incomplete_generation"
        parsed = None
        if not error:
            try:
                if stage == "entities":
                    parsed = schema_protocol.parse_entities(
                        job["text"],
                        completion,
                        job["metadata"],
                        drop_invalid_records=drop_invalid_records,
                        sanitize_base_output=sanitize_base_output,
                    )
                else:
                    parsed = schema_protocol.parse_relations(
                        job["text"],
                        job["entities"],
                        completion,
                        job["metadata"],
                        drop_invalid_records=drop_invalid_records,
                        sanitize_base_output=sanitize_base_output,
                    )
                if not parsed["valid"]:
                    error = "invalid_semantic_records"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        runs[index] = {
            **deepcopy(job),
            "stage": stage,
            "completion_text": completion,
            "generation_trace": trace,
            "parse": parsed,
            "status": "failed" if error else "complete",
            "error": error,
            "dropped_invalid_records": (
                parsed.get("dropped_record_count", 0) if isinstance(parsed, dict) else 0
            ),
            "invalid_attempt_records": _invalid_attempts(completion) if error else 0,
            "output_contract": base_protocol.CONTRACT,
            "schema_version": schema_protocol.schema.name,
        }

    for start in range(0, len(ordered), batch_size):
        indices = ordered[start : start + batch_size]
        prompts = [jobs[index]["prompt"] for index in indices]
        try:
            if hasattr(generator, "generate_many"):
                fn = generator.generate_many
                call_kwargs: dict[str, Any] = {"deadline": deadline}
                if _accepts_kwarg(fn, "use_adapter"):
                    call_kwargs["use_adapter"] = use_adapter
                generated = fn(prompts, stage, **call_kwargs)
            else:
                fn = generator.generate
                call_kwargs = {"deadline": deadline}
                if _accepts_kwarg(fn, "use_adapter"):
                    call_kwargs["use_adapter"] = use_adapter
                generated = [fn(prompt, stage, **call_kwargs) for prompt in prompts]
            if len(generated) != len(indices):
                raise ValueError("Generator must return exactly one result per job")
        except Exception as exc:
            generated = [
                {
                    "completion_text": "",
                    "trace": {
                        "complete": False,
                        "eos_observed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                }
                for _ in indices
            ]
        for index, output in zip(indices, generated):
            consume(index, output)
    return runs


def summarize_dropped_records(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate dropped out-of-schema/malformed lines and base sanitization stats."""
    by_stage = Counter()
    by_reason = Counter()
    unknown_entity_types = Counter()
    unknown_relations = Counter()
    sanitization_totals = Counter()
    sanitization_by_stage: dict[str, Counter[str]] = {}
    for run in runs:
        parsed = run.get("parse")
        if not isinstance(parsed, dict):
            continue
        stage = run.get("stage", "unknown")
        san = parsed.get("base_output_sanitization")
        if isinstance(san, dict):
            stage_counter = sanitization_by_stage.setdefault(stage, Counter())
            if san.get("changed"):
                sanitization_totals["windows_modified"] += 1
                stage_counter["windows_modified"] += 1
            for key in (
                "think_blocks_stripped",
                "fences_stripped",
                "blank_lines_removed",
                "header_lines_removed",
                "none_lines_removed",
                "prefix_lines_removed",
            ):
                if san.get(key):
                    val = int(san[key])
                    sanitization_totals[key] += val
                    stage_counter[key] += val
        for err in parsed.get("errors", []):
            by_stage[stage] += 1
            reason = err.get("reason", "unknown")
            by_reason[f"{stage}:{reason}"] += 1
            if reason == "unknown_entity_type" and err.get("value"):
                unknown_entity_types[err["value"]] += 1
            elif reason == "unknown_or_wrong_source_relation":
                rec = err.get("record") or {}
                src = rec.get("source_type", "?")
                rel = rec.get("relation_label", "?")
                unknown_relations[f"{src}::{rel}"] += 1
    summary: dict[str, Any] = {
        "total_dropped_records": sum(by_stage.values()),
        "by_stage": dict(by_stage),
        "by_reason": dict(by_reason),
        "unknown_entity_types": dict(unknown_entity_types.most_common()),
        "unknown_or_wrong_source_relations": dict(unknown_relations.most_common()),
    }
    if sanitization_totals or sanitization_by_stage:
        summary["base_output_sanitization"] = dict(sanitization_totals)
        summary["base_output_sanitization_by_stage"] = {
            stage: dict(counter) for stage, counter in sanitization_by_stage.items() if counter
        }
    return summary


def run_document_with_schema(
    text: str,
    metadata: dict[str, Any],
    generator: Any,
    schema_protocol: SchemaSemanticProtocol,
    *,
    variant: str = "short_canonical",
    entity_variant: str = "short_source",
    short_chars: int = 2400,
    window_overlap: int | None = None,
    deadline: float | None = None,
    drop_invalid_records: bool = False,
    drop_invalid_entity_records: bool | None = None,
    drop_invalid_relation_records: bool | None = None,
    adapter_mode: str = "lora",
    sanitize_base_entity_output: bool | None = None,
    sanitize_base_relation_output: bool | None = None,
    strict_stage2_status: bool | None = None,
    canonicalize_entities: bool = True,
    filter_secondary_language: bool = True,
) -> dict[str, Any]:
    """Run two-stage entity -> relation extraction on one document with a target schema."""
    if adapter_mode not in ("lora", "base"):
        raise ValueError(f"Unknown adapter_mode: {adapter_mode!r} (expected 'lora' or 'base')")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown semantic relation variant: {variant!r}")
    if entity_variant not in ENTITY_VARIANTS:
        raise ValueError(f"Unknown semantic entity variant: {entity_variant!r}")

    overlap = min(400, short_chars // 4) if window_overlap is None else int(window_overlap)
    if overlap < 0 or overlap >= short_chars:
        raise ValueError(f"window_overlap ({overlap}) must satisfy 0 <= overlap < short_chars ({short_chars})")

    use_adapter = adapter_mode == "lora"
    drop_ent = drop_invalid_records if drop_invalid_entity_records is None else bool(drop_invalid_entity_records)
    drop_rel = drop_invalid_records if drop_invalid_relation_records is None else bool(drop_invalid_relation_records)
    san_ent = (adapter_mode == "base") if sanitize_base_entity_output is None else bool(sanitize_base_entity_output)
    san_rel = (adapter_mode == "base") if sanitize_base_relation_output is None else bool(sanitize_base_relation_output)
    strict_s2 = (adapter_mode == "lora") if strict_stage2_status is None else bool(strict_stage2_status)

    from kg_agent.assemble import assemble_graph as assemble_icd
    from kg_agent.source import SourceRouter, parse_icd_graph

    routed = SourceRouter().route(text)
    if routed.source_type == "structured_icd":
        try:
            graph = assemble_icd(parse_icd_graph(routed))
            error = None
        except Exception as exc:
            graph = {"entities": [], "relations": []}
            error = f"{type(exc).__name__}: {exc}"
        return {
            "id": "document",
            "mode": "live",
            "adapter_mode": adapter_mode,
            "variant": variant,
            "entity_variant": entity_variant,
            "output_contract": base_protocol.CONTRACT,
            "schema_version": schema_protocol.schema.name,
            "source_type": "structured_icd",
            "raw_graph": graph,
            "filtered_graph": deepcopy(graph),
            "generations": [],
            "trace": {
                "entity_source": "deterministic_structured_icd",
                "adapter_mode": adapter_mode,
                "entity_complete": error is None,
                "relation_complete": error is None,
                "relation_status": "complete" if error is None else "failed",
                "generation_complete": error is None,
                "document_status_complete": error is None,
                "generation_calls": 0,
                "failed_calls": int(error is not None),
                "error": error,
                "invalid_entity_attempts": 0,
                "invalid_relation_attempts": 0,
                "dropped_records": summarize_dropped_records([]),
                "budget_exhaustions": 0,
                "deadline_exhausted": False,
                "chunks": [],
            },
        }

    receipt = (getattr(generator, "receipts", None) or {}).get("entities")
    if use_adapter and receipt is not None:
        entity_contract = entity_strategy_contract(
            entity_variant, receipt, short_chars=short_chars, overlap=overlap
        )
    else:
        entity_contract = {
            "entity_training_input_view": (
                "base_no_adapter" if not use_adapter else "unverified_custom_generator"
            ),
            "entity_short_chars": short_chars,
            "entity_window_overlap": overlap,
        }
    order = "canonical" if variant == "short_canonical" else "source"

    # Stage 1: Entities
    entity_windows = (
        [(0, len(text))]
        if entity_variant == "full_source"
        else source_windows(text, short_chars, overlap)
    )
    entity_jobs = []
    for window_index, (a, b) in enumerate(entity_windows):
        window = {"start": a, "end": b, "index": window_index}
        local_metadata = (
            deepcopy(metadata)
            if entity_variant == "full_source"
            else {
                **deepcopy(metadata),
                "variant": entity_variant,
                "order": "source",
                "source_window": {**window, "full_source_fallback": False},
                "relation_entity_table_scope": None,
            }
        )
        suffix = "" if entity_variant == "full_source" else f":{window_index}"
        entity_jobs.append({
            "id": f"document:entities{suffix}",
            "document_index": 0,
            "document_id": "document",
            "window": window,
            "text": text[a:b],
            "metadata": local_metadata,
            "entity_variant": entity_variant,
            "prompt": schema_protocol.build_entity_prompt(text[a:b], local_metadata, "source"),
        })

    entity_runs = _run_stage_jobs(
        entity_jobs,
        generator,
        "entities",
        schema_protocol,
        deadline=deadline,
        drop_invalid_records=drop_ent,
        sanitize_base_output=san_ent,
        use_adapter=use_adapter,
    )
    if entity_variant == "full_source":
        entity_result = (
            entity_runs[0]["parse"]
            if entity_runs and entity_runs[0]["status"] == "complete"
            else _empty_entity_result()
        )
    else:
        entity_result = _merge_entity_windows(entity_runs)

    if canonicalize_entities and entity_result.get("valid"):
        entity_result = canonicalize_entity_result(
            text,
            entity_result,
            filter_secondary_language=filter_secondary_language,
        )

    entity_complete = bool(entity_runs) and all(run["status"] == "complete" for run in entity_runs)

    # Stage 2: Relations
    relation_jobs: list[dict[str, Any]] = []
    table = entity_result["filtered_entities"]
    if entity_complete and entity_result["valid"] and table:
        rel_windows = (
            [(0, len(text))]
            if variant == "full_source"
            else source_windows(text, short_chars, overlap)
        )
        for window_index, (a, b) in enumerate(rel_windows):
            local_meta = {
                **deepcopy(metadata),
                "source_window": {"start": a, "end": b, "index": window_index},
                "relation_entity_table_scope": "complete_source_entities",
            }
            relation_jobs.append({
                "id": f"document:relations:{window_index}",
                "document_index": 0,
                "document_id": "document",
                "window": {"start": a, "end": b, "index": window_index},
                "text": text[a:b],
                "metadata": local_meta,
                "entities": deepcopy(table),
                "prompt": schema_protocol.build_relation_prompt(text[a:b], table, local_meta, order),
            })

    relation_runs = _run_stage_jobs(
        relation_jobs,
        generator,
        "relations",
        schema_protocol,
        deadline=deadline,
        drop_invalid_records=drop_rel,
        sanitize_base_output=san_rel,
        use_adapter=use_adapter,
    )

    rel_successes = sum(run["status"] == "complete" for run in relation_runs)
    rel_failed = sum(run["status"] != "complete" for run in relation_runs)
    if not entity_complete:
        relation_status = "skipped_entity_failed"
        relation_complete = False
    elif not relation_runs:
        relation_status = "complete"
        relation_complete = True
    elif rel_failed == 0:
        relation_status = "complete"
        relation_complete = True
    elif rel_successes > 0:
        relation_status = "partial"
        relation_complete = False
    else:
        relation_status = "failed"
        relation_complete = False

    runs = entity_runs + relation_runs
    failed = [run for run in runs if run["status"] != "complete"]
    first_error = next((run["error"] for run in failed if run.get("error")), None)
    dropped_summary = summarize_dropped_records(runs)

    generation_complete = entity_complete and relation_complete
    document_status_complete = generation_complete if strict_s2 else entity_complete

    return {
        "id": "document",
        "mode": "live",
        "adapter_mode": adapter_mode,
        "variant": variant,
        "entity_variant": entity_variant,
        "output_contract": base_protocol.CONTRACT,
        "schema_version": schema_protocol.schema.name,
        "source_type": routed.source_type,
        "raw_graph": _graph(entity_result["entities"], _merge_relations(relation_runs, "relations")),
        "filtered_graph": _graph(
            entity_result["filtered_entities"],
            _merge_relations(relation_runs, "filtered_relations"),
        ),
        "trace": {
            "entity_source": "live",
            "adapter_mode": adapter_mode,
            "prompt_style": schema_protocol.prompt_style,
            "entity_context": entity_variant,
            **entity_contract,
            "schema_version": schema_protocol.schema.name,
            "schema_tag": schema_protocol.schema.resolved_schema_tag,
            "schema_source": schema_protocol.schema.source,
            "drop_invalid_records": bool(drop_ent and drop_rel),
            "drop_invalid_entity_records": bool(drop_ent),
            "drop_invalid_relation_records": bool(drop_rel),
            "sanitize_base_entity_output": bool(san_ent),
            "sanitize_base_relation_output": bool(san_rel),
            "strict_stage2_status": bool(strict_s2),
            "canonicalize_entities": bool(canonicalize_entities),
            "filter_secondary_language": bool(filter_secondary_language) if canonicalize_entities else False,
            "relation_order": order,
            "entity_strategy_applied": True,
            "entity_window_count": len(entity_runs),
            "entity_successful_windows": sum(run["status"] == "complete" for run in entity_runs),
            "entity_complete": entity_complete,
            "relation_window_count": len(relation_runs),
            "relation_successful_windows": rel_successes,
            "relation_failed_windows": rel_failed,
            "relation_complete": relation_complete,
            "relation_status": relation_status,
            "relation_entity_table_scope": "complete_filtered_entity_stage_table",
            "generation_calls": len(runs),
            "failed_calls": len(failed),
            "error": first_error if not document_status_complete else None,
            "generation_complete": generation_complete,
            "document_status_complete": document_status_complete,
            "invalid_entity_attempts": sum(run["invalid_attempt_records"] for run in entity_runs),
            "invalid_relation_attempts": sum(run["invalid_attempt_records"] for run in relation_runs),
            "dropped_records": dropped_summary,
            "budget_exhaustions": sum(bool(run["generation_trace"].get("budget_exhausted")) for run in runs),
            "deadline_exhausted": any(run["generation_trace"].get("deadline_exhausted") for run in runs),
            "chunks": [
                {
                    "window": run["window"],
                    "stage": run["stage"],
                    "status": run["status"],
                    "dropped_invalid_records": run["dropped_invalid_records"],
                    "relation_errors": [run["error"]] if run["error"] else [],
                }
                for run in runs
            ],
            "entity_parse": entity_result,
            "relation_run_ids": [run["id"] for run in relation_runs],
        },
        "generations": runs,
    }
