"""Compile the supplied ontology workbook without changing its source cells."""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile


SCHEMA_VERSION = "medical-kg-extraction-v3.2.0"
PREFIXES = {
    "Disease": "D", "Symptom": "S", "Diagnostic Criterion": "DC",
    "Assessment": "A", "Patient": "P", "Medication": "M", "Treatment": "T",
    "Treatment Plan": "TP", "Examination": "E", "Assessment Scale": "AS",
    "Etiology": "ET", "Risk": "R", "Communication Strategy": "CS",
    "Guideline": "G", "Evidence": "EV", "Assessment Dimension": "AD",
}
MODULE_ALIASES = {"TreatmentPlan": "Treatment Plan", "Communication": "Communication Strategy"}


def read_workbook_tables(path: Path) -> dict[str, list[dict[str, str]]]:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    tables = {}
    with ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            strings = [
                "".join(t.text or "" for t in item.findall(".//s:t", ns))
                for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))
            ]
        links = {item.attrib["Id"]: item.attrib["Target"] for item in
                 ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))}
        for sheet in ET.fromstring(archive.read("xl/workbook.xml")).find("s:sheets", ns):
            target = links[sheet.attrib[rid]]
            entry = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rows = []
            for row in ET.fromstring(archive.read(entry)).findall("s:sheetData/s:row", ns):
                cells = {}
                for cell in row:
                    value = cell.find("s:v", ns)
                    if cell.attrib.get("t") == "s":
                        text = strings[int(value.text)] if value is not None else ""
                    elif cell.attrib.get("t") == "inlineStr":
                        text = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
                    else:
                        text = value.text if value is not None else ""
                    if text:
                        cells[cell.attrib["r"]] = text
                if cells:
                    rows.append(cells)
            tables[sheet.attrib["name"]] = rows
    return tables


def split_properties(text: str) -> list[str]:
    """Commas inside the Dimension Type examples do not delimit properties."""
    result, token, depth = [], [], 0
    for char in text:
        if char in "(（":
            depth += 1
        elif char in ")）":
            depth -= 1
        if char in "、," and depth == 0:
            result.append("".join(token).strip())
            token = []
        else:
            token.append(char)
    if token:
        result.append("".join(token).strip())
    return result


def compile_workbook(path: Path) -> dict:
    tables = read_workbook_tables(path)
    nodes, relations, normalizations = {}, [], []
    for row in tables["节点表"][1:]:
        values = {re.sub(r"\d+", "", cell): value for cell, value in row.items()}
        label = values["A"]
        properties, descriptions = [], {}
        for prop in split_properties(values["C"]):
            if prop.startswith("Dimension Type ("):
                descriptions["Dimension Type"] = prop[len("Dimension Type "):]
                normalizations.append({"sheet": "节点表", "cell": next(c for c in row if c.startswith("C")),
                                       "kind": "property_examples", "raw": prop, "canonical": "Dimension Type"})
                prop = "Dimension Type"
            properties.append(prop)
        if label in nodes:
            raise ValueError(f"duplicate node label: {label}")
        nodes[label] = {"node": values["B"], "properties": properties,
                        "properties_raw": values["C"], "property_descriptions": descriptions,
                        "description": values.get("D", ""), "prefix": PREFIXES[label]}
    for row in tables["关系表"][1:]:
        values = {re.sub(r"\d+", "", cell): value for cell, value in row.items()}
        module = values["A"]
        source_label = MODULE_ALIASES.get(module, module)
        raw_targets = values["D"]
        target_text = raw_targets.replace("，", ",")
        if target_text != raw_targets:
            normalizations.append({"sheet": "关系表", "cell": next(c for c in row if c.startswith("D")),
                                   "kind": "fullwidth_json_comma", "raw": raw_targets, "canonical": target_text})
        targets = json.loads(target_text)
        if source_label not in nodes or not targets or any(t not in nodes for t in targets):
            raise ValueError(f"unknown relation endpoint: {values}")
        relations.append({"module": module, "source_label": source_label, "relation": values["B"],
                          "chinese": values["C"], "target_labels": targets,
                          "workbook_row": int(re.search(r"\d+", next(iter(row))).group())})
    return {"schema_version": SCHEMA_VERSION, "source_file": path.name,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "node_types": nodes, "relation_rows": relations, "module_aliases": MODULE_ALIASES,
            "source_tables": tables, "normalizations": normalizations}
