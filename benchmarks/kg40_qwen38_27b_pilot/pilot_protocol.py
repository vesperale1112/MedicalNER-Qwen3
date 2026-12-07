"""Schema v3.1.0 (and optional Schema 1115) two-stage semantic-text-v1 protocol for the Qwen3.8-27B KG40 pilot.

Key design points:
- Preserves the exact prompt prefix structure that the Qwen3.8-27B entity LoRA was trained
  on (``Schema: ...; authority source SHA256: ...`` and abstract/WHO instruction line) while
  constraining entity labels and relation vocabulary strictly to Schema v3.1.0
  (``schemas/v3.1.0/schema1026.xlsx``) by default.
- Uses the trained windowing geometry (``short_chars=3200, overlap=600`` by default).
- Supports three Stage 2 modes:
  * ``base`` (default): native Qwen3.8-27B without LoRA, with auditable output sanitization
    (stripping markdown fences / optional headers / blank lines / literal NONE) and tolerant
    per-line record filtering.
  * ``skip``: entities-only extraction (Stage 2 skipped; empty relations).
  * ``adapter``: trained relation LoRA (for future reuse once relations training finishes).
- Preserves verified Stage 1 entities even if an unfinetuned Stage 2 window fails so entity
  benchmarking across all 40 articles is never wiped out by a Stage 2 formatting failure.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hashlib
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
_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_SOURCE_ALIASES = {
    "TreatmentPlan": "Treatment Plan",
    "Communication": "Communication Strategy",
}
_NONE_RE = re.compile(
    r"^(?:none|n/?a|no\s+relations?(?:\s+(?:found|supported|extracted))?\.?)$",
    re.IGNORECASE,
)
_RELATION_HEADER_FIELDS = tuple(col.lower() for col in base_protocol.RELATION_COLUMNS)


@dataclass(frozen=True)
class PilotSchemaSpec:
    """Declarative entity/relation schema for semantic-text-v1 pilot inference."""

    name: str
    schema_tag: str
    source: str
    entity_labels: tuple[str, ...]
    source_relations: dict[str, frozenset[str]]
    target_type_rules: dict[tuple[str, str], tuple[str, ...]]
    authority_sha256: str | None = None

    def summary(self) -> dict[str, Any]:
        triples = sum(len(targets) for targets in self.target_type_rules.values())
        return {
            "name": self.name,
            "schema_tag": self.schema_tag,
            "source": self.source,
            "authority_sha256": self.authority_sha256,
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


def load_v310_schema(workbook_path: str | Path = DEFAULT_V310_WORKBOOK) -> PilotSchemaSpec:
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

    return PilotSchemaSpec(
        name="v3.1.0",
        schema_tag="medical-kg-extraction-v3.1.0",
        source=rel_source,
        entity_labels=tuple(entity_labels),
        source_relations={k: frozenset(v) for k, v in source_relations_mut.items()},
        target_type_rules={k: tuple(v) for k, v in target_rules_mut.items()},
        authority_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def load_schema1115() -> PilotSchemaSpec:
    """Load Schema 1115 from ``agent/kg_agent/ontology.json``."""
    return PilotSchemaSpec(
        name="schema1115",
        schema_tag=str(SCHEMA1115_ONTOLOGY.get("version", "medical-kg-extraction-schema1115")),
        source="agent/kg_agent/ontology.json",
        entity_labels=tuple(base_protocol.SCHEMA_LABELS),
        source_relations={k: frozenset(v) for k, v in base_protocol.SOURCE_RELATIONS.items()},
        target_type_rules={k: tuple(v) for k, v in base_protocol.TARGET_TYPE_RULES.items()},
        authority_sha256=str(SCHEMA1115_ONTOLOGY.get("source_sha256", "")),
    )


def load_pilot_schema(
    schema_name: str = "v3.1.0", *, workbook_path: str | Path = DEFAULT_V310_WORKBOOK
) -> PilotSchemaSpec:
    if schema_name == "v3.1.0":
        return load_v310_schema(workbook_path)
    if schema_name in ("schema1115", "trained"):
        return load_schema1115()
    raise ValueError(f"Unsupported schema: {schema_name!r} (expected 'v3.1.0' or 'schema1115')")


def sanitize_base_relation_completion(completion: str) -> tuple[str, dict[str, Any]]:
    """Light, fully audited cleanup for unfinetuned base-model Stage 2 TSV completions.

    Strips markdown code fences, blank lines, literal ``RELATION RECORDS:`` echoes,
    TSV header echoes, and ``NONE`` placeholders while never fabricating or rewriting
    relation fields. Always returns ``(cleaned_text, audit_report)``.
    """
    if not isinstance(completion, str):
        raise TypeError("Completion must be a string")

    stats = {
        "applied": True,
        "cr_normalized": "\r" in completion,
        "fences_stripped": 0,
        "blank_lines_removed": 0,
        "header_lines_removed": 0,
        "none_lines_removed": 0,
        "prefix_lines_removed": 0,
    }
    normalized = completion.replace("\r\n", "\n").replace("\r", "\n")
    kept: list[str] = []
    for line in normalized.split("\n"):
        stripped = line.strip()
        if not stripped:
            stats["blank_lines_removed"] += 1
            continue
        if stripped.startswith("```"):
            stats["fences_stripped"] += 1
            continue
        if stripped.upper() == "RELATION RECORDS:":
            stats["prefix_lines_removed"] += 1
            continue
        if _NONE_RE.match(stripped):
            stats["none_lines_removed"] += 1
            continue
        cols = [c.strip().lower() for c in line.split("\t")]
        if tuple(cols) == _RELATION_HEADER_FIELDS:
            stats["header_lines_removed"] += 1
            continue
        kept.append(line)

    cleaned = ("\n".join(kept) + "\n") if kept else ""
    stats["kept_lines"] = len(kept)
    stats["changed"] = cleaned != completion
    return cleaned, stats


class PilotSemanticProtocol:
    """Two-stage semantic-text-v1 prompt builder & parser aligned to Qwen3.8-27B training."""

    def __init__(self, schema: PilotSchemaSpec):
        self.schema = schema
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
                raise ValueError("Entity type/name and IDs must each be unique")
            by_key[key], by_id[ref] = dict(entity), dict(entity)
        return by_key, by_id

    def build_entity_prompt(self, text: str, metadata=None, order: str = "source") -> str:
        base_protocol._ordered([], order)
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)
        return "\n".join([
            "Extract medical entities from the source text and its explicitly supplied source title.",
            f"Schema: {self.schema.schema_tag}; authority source SHA256: {self.schema.authority_sha256 or 'unknown'}",
            "For research_article input, clinical entity names must come from the Abstract; bibliographic title and DOI may supply only Evidence nodes. WHO canonical metadata is authoritative for the main Disease title and ICD-11 code.",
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

    def parse_entities(
        self, text: str, completion: str, metadata=None, *, drop_invalid_records: bool = False
    ) -> dict[str, Any]:
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)
        rows, errors = base_protocol.decode_records(completion, base_protocol.ENTITY_COLUMNS)
        groups = {}
        for number, row in rows:
            label, mention, name = (row[key] for key in base_protocol.ENTITY_COLUMNS)
            if label not in self.label_set:
                errors.append({"line": number, "reason": "unknown_entity_type", "value": label})
                continue
            anchors = base_protocol._anchors(mention, text, metadata)
            canonical = base_protocol._anchors(name, text, metadata)
            source = (
                "copied"
                if any(a["context"] == "body" for a in canonical)
                else ("input_title" if canonical else "model_inferred")
            )
            key = label, base_protocol.normalize_name(name)
            entity = groups.setdefault(
                key,
                {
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
                },
            )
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
            for e in entities
            if not e["grounding_verified"]
        ]
        return {
            "output_contract": base_protocol.CONTRACT,
            "schema_version": self.schema.name,
            "valid": valid,
            "drop_invalid_records": bool(drop_invalid_records),
            "dropped_record_count": len(errors),
            "raw_completion": completion,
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

    def build_relation_prompt(self, text: str, entities, metadata=None, order: str = "canonical") -> str:
        text = base_protocol._text(text)
        metadata = base_protocol._metadata(metadata)
        _, by_id = self._input_entities(entities)
        lines = [
            "Extract only explicitly supported directed relations between the supplied entities.",
            f"Schema: {self.schema.schema_tag}; authority source SHA256: {self.schema.authority_sha256 or 'unknown'}",
            "For research_article input, clinical facts and evidence must come from the Abstract, not the bibliographic title. Preserve distinct population, dose and negation context.",
            "Write six TAB-separated fields: source_type<TAB>source_name<TAB>relation_label<TAB>target_type<TAB>target_name<TAB>evidence_text.",
            "Copy the full entity types and names exactly from the entity table. Use a literal relation label with its allowed source and target types.",
            "Copy evidence_text from the body. Co-mention alone does not establish a relation. Preserve negation, direction, qualifiers and specificity.",
            "The supplied title may identify the subject of body statements. Do not invent facts from a title alone.",
            "Emit every supported relation: one pair may have multiple different labels, and one relation may have multiple evidence records. Output order is unrestricted.",
            "No JSON, numeric actions, reference hashes, headings, explanations, fences or NONE. If no relation is supported, end with no records.",
            base_protocol._ESCAPES,
            "ENTITY TABLE (type<TAB>complete name):",
        ]
        lines.extend(
            base_protocol.escape_field(e["label"]) + "\t" + base_protocol.escape_field(e["name"])
            for e in base_protocol._ordered(list(by_id.values()), order)
        )
        lines.append("RELATION VOCABULARY AND ALLOWED TARGET TYPES:")
        for label in sorted({e["label"] for e in entities}):
            for relation in sorted(self.schema.source_relations.get(label, ())):
                allowed = self.schema.target_type_rules.get((label, relation))
                rule = (
                    "; target types: " + ", ".join(allowed)
                    if allowed
                    else "; target type requires semantic judgment"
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
            relation = groups.setdefault(
                key,
                {
                    "source": source["id"],
                    "target": target["id"],
                    "relation": label,
                    "evidence": "",
                    "evidence_texts": [],
                    "evidence_spans": [],
                    "source_lines": [],
                },
            )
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


def _run_stage_jobs(
    jobs: list[dict[str, Any]],
    generator: Any,
    stage: str,
    pilot_protocol: PilotSemanticProtocol,
    *,
    deadline: float | None = None,
    drop_invalid_records: bool = True,
    sanitize_base_output: bool = False,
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
                    parsed = pilot_protocol.parse_entities(
                        job["text"],
                        completion,
                        job["metadata"],
                        drop_invalid_records=drop_invalid_records,
                    )
                else:
                    parsed = pilot_protocol.parse_relations(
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
            "schema_version": pilot_protocol.schema.name,
        }

    for start in range(0, len(ordered), batch_size):
        indices = ordered[start : start + batch_size]
        prompts = [jobs[index]["prompt"] for index in indices]
        try:
            if hasattr(generator, "generate_many"):
                generated = generator.generate_many(prompts, stage, deadline=deadline)
            else:
                generated = [generator.generate(prompt, stage, deadline=deadline) for prompt in prompts]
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
    """Aggregate dropped out-of-schema or malformed lines for diagnostics."""
    by_stage = Counter()
    by_reason = Counter()
    unknown_entity_types = Counter()
    unknown_relations = Counter()
    sanitization_totals = Counter()
    for run in runs:
        parsed = run.get("parse")
        if not isinstance(parsed, dict):
            continue
        stage = run.get("stage", "unknown")
        san = parsed.get("base_output_sanitization")
        if isinstance(san, dict):
            if san.get("changed"):
                sanitization_totals["windows_modified"] += 1
            for key in (
                "fences_stripped",
                "blank_lines_removed",
                "header_lines_removed",
                "none_lines_removed",
                "prefix_lines_removed",
            ):
                if san.get(key):
                    sanitization_totals[key] += int(san[key])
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
    return {
        "total_dropped_records": sum(by_stage.values()),
        "by_stage": dict(by_stage),
        "by_reason": dict(by_reason),
        "unknown_entity_types": dict(unknown_entity_types.most_common()),
        "unknown_or_wrong_source_relations": dict(unknown_relations.most_common()),
        "base_output_sanitization": dict(sanitization_totals),
    }


def run_pilot_document(
    text: str,
    metadata: dict[str, Any],
    generator: Any,
    pilot_protocol: PilotSemanticProtocol,
    *,
    stage2_mode: str = "base",
    variant: str = "short_canonical",
    entity_variant: str = "short_source",
    short_chars: int = 3200,
    window_overlap: int = 600,
    deadline: float | None = None,
    drop_invalid_entity_records: bool = True,
    drop_invalid_relation_records: bool = True,
    strict_stage2_status: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 (entities LoRA) + Stage 2 (base / skip / adapter) on one document."""
    if stage2_mode not in ("base", "skip", "adapter"):
        raise ValueError(f"Unknown stage2_mode: {stage2_mode!r}")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown semantic relation variant: {variant!r}")
    if entity_variant not in ENTITY_VARIANTS:
        raise ValueError(f"Unknown semantic entity variant: {entity_variant!r}")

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
            "stage2_mode": stage2_mode,
            "variant": variant,
            "entity_variant": entity_variant,
            "output_contract": base_protocol.CONTRACT,
            "schema_version": pilot_protocol.schema.name,
            "source_type": "structured_icd",
            "raw_graph": graph,
            "filtered_graph": deepcopy(graph),
            "generations": [],
            "trace": {
                "entity_source": "deterministic_structured_icd",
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

    receipt = getattr(generator, "receipts", {}).get("entities")
    entity_contract = entity_strategy_contract(
        entity_variant, receipt, short_chars=short_chars, overlap=window_overlap
    )
    order = "canonical" if variant == "short_canonical" else "source"

    # Stage 1: Entities (trained Qwen3.8-27B entities LoRA)
    entity_windows = (
        [(0, len(text))]
        if entity_variant == "full_source"
        else source_windows(text, short_chars, window_overlap)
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
            "prompt": pilot_protocol.build_entity_prompt(text[a:b], local_metadata, "source"),
        })

    entity_runs = _run_stage_jobs(
        entity_jobs,
        generator,
        "entities",
        pilot_protocol,
        deadline=deadline,
        drop_invalid_records=drop_invalid_entity_records,
        sanitize_base_output=False,
    )
    if entity_variant == "full_source":
        entity_result = (
            entity_runs[0]["parse"]
            if entity_runs and entity_runs[0]["status"] == "complete"
            else _empty_entity_result()
        )
    else:
        entity_result = _merge_entity_windows(entity_runs)

    entity_complete = bool(entity_runs) and all(run["status"] == "complete" for run in entity_runs)

    # Stage 2: Relations (native base Qwen3.8-27B / skip / trained adapter)
    relation_jobs: list[dict[str, Any]] = []
    relation_runs: list[dict[str, Any]] = []
    table = entity_result["filtered_entities"]
    if stage2_mode != "skip" and entity_complete and entity_result["valid"] and table:
        rel_windows = (
            [(0, len(text))]
            if variant == "full_source"
            else source_windows(text, short_chars, window_overlap)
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
                "prompt": pilot_protocol.build_relation_prompt(text[a:b], table, local_meta, order),
            })

        relation_runs = _run_stage_jobs(
            relation_jobs,
            generator,
            "relations",
            pilot_protocol,
            deadline=deadline,
            drop_invalid_records=drop_invalid_relation_records,
            sanitize_base_output=(stage2_mode == "base"),
        )

    rel_successes = sum(run["status"] == "complete" for run in relation_runs)
    rel_failed = sum(run["status"] != "complete" for run in relation_runs)
    if stage2_mode == "skip":
        relation_status = "skipped"
        relation_complete = True
    elif not entity_complete:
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
    failed_runs = [run for run in runs if run["status"] != "complete"]
    dropped_summary = summarize_dropped_records(runs)

    # Preserve Stage 1 entities when entity stage succeeded (unless strict_stage2_status=True).
    generation_complete = entity_complete and relation_complete
    document_status_complete = (
        generation_complete if strict_stage2_status else entity_complete
    )

    return {
        "id": "document",
        "mode": "live",
        "stage2_mode": stage2_mode,
        "variant": variant,
        "entity_variant": entity_variant,
        "output_contract": base_protocol.CONTRACT,
        "schema_version": pilot_protocol.schema.name,
        "source_type": routed.source_type,
        "raw_graph": _graph(entity_result["entities"], _merge_relations(relation_runs, "relations")),
        "filtered_graph": _graph(
            entity_result["filtered_entities"],
            _merge_relations(relation_runs, "filtered_relations"),
        ),
        "trace": {
            "entity_source": "live",
            "entity_context": entity_variant,
            **entity_contract,
            "stage2_mode": stage2_mode,
            "schema_version": pilot_protocol.schema.name,
            "schema_tag": pilot_protocol.schema.schema_tag,
            "schema_source": pilot_protocol.schema.source,
            "drop_invalid_entity_records": bool(drop_invalid_entity_records),
            "drop_invalid_relation_records": bool(drop_invalid_relation_records),
            "strict_stage2_status": bool(strict_stage2_status),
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
            "failed_calls": len(failed_runs),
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
                    "errors": [run["error"]] if run["error"] else [],
                }
                for run in runs
            ],
            "entity_parse": entity_result,
            "relation_run_ids": [run["id"] for run in relation_runs],
        },
        "generations": runs,
    }
