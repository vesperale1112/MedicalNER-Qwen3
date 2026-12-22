"""Compile the 1115 workbook into the two-stage runtime ontology."""

import hashlib
import json
from pathlib import Path
import re
import sys


RELEASE = Path(__file__).resolve().parents[1]
REPO = RELEASE.parents[1]
PREVIOUS = RELEASE.parent / "robo_lakeside_schema1026_two_stage_20261109"
CORPUS = RELEASE.parent / "robo_lakeside_schema1026_who_articles_20261109"
SCHEMA_DIR = REPO / "schemas/1115"
WORKBOOK = SCHEMA_DIR / "schema1115.xlsx"
ONTOLOGY_FILE = SCHEMA_DIR / "ontology.json"
sys.path.insert(0, str(REPO / "src"))
if (CORPUS / "code/src").is_dir():
    sys.path.insert(0, str(CORPUS / "code/src"))
from kg_lora.workbook_schema import read_workbook_tables, split_properties


def compile_schema(path):
    sheets = read_workbook_tables(path)
    nodes, relations, corrections = {}, [], []

    def canonical(sheet, cell, raw, value):
        if raw != value:
            corrections.append(dict(sheet=sheet, cell=cell, raw=raw, canonical=value))
        return value

    for row in sheets["节点表"][1:]:
        number = re.search(r"\d+", next(iter(row))).group()
        label = row[f"A{number}"]
        raw = row[f"C{number}"]
        properties = []
        for prop in split_properties(raw):
            key = "Dimension Type" if prop.startswith("Dimension Type (") else prop
            properties.append(canonical("节点表", f"C{number}", prop, key))
        if label in nodes or len(set(properties)) != len(properties):
            raise ValueError(f"Duplicate node or property at 节点表 row {number}")
        nodes[label] = {"node": row[f"B{number}"], "description": row[f"D{number}"],
                        "properties": properties, "properties_raw": raw, "workbook_row": int(number)}

    keys = set()
    for row in sheets["关系表"][1:]:
        number = re.search(r"\d+", next(iter(row))).group()
        module, relation, description, raw = (row[f"{column}{number}"] for column in "ABCD")
        source = canonical("关系表", f"A{number}", module,
                           "Predisposing Factor" if module == "Predisposing factor" else module)
        target_text = raw.replace("，", ",")
        target_text = re.sub(r"\]\s*、\s*\[", ", ", target_text)
        target_text = target_text.replace('"TreatmentPlan"', '"Treatment Plan"')
        targets = json.loads(canonical("关系表", f"D{number}", raw, target_text))
        key = source, relation
        if source not in nodes or not targets or any(target not in nodes for target in targets):
            raise ValueError(f"Unknown relation endpoint at 关系表 row {number}")
        if key in keys or len(set(targets)) != len(targets):
            raise ValueError(f"Duplicate relation or target at 关系表 row {number}")
        keys.add(key)
        relations.append(dict(source_label=source, relation=relation, description=description,
                              target_labels=targets, workbook_row=int(number)))

    return dict(version="medical-kg-extraction-schema1115", authority=path.name,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                node_labels=list(nodes), node_types=nodes, source_relations=relations,
                normalizations=corrections)


if __name__ == "__main__":
    ontology = compile_schema(WORKBOOK)
    ONTOLOGY_FILE.write_text(json.dumps(ontology, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Compiled {len(ontology['node_labels'])} nodes and {len(ontology['source_relations'])} relation rows to {ONTOLOGY_FILE}")
