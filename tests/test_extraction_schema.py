from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kg_lora.extraction_schema import (
    EXTRACTION_SCHEMA_VERSION, EXTRACTION_SYSTEM_PROMPT, MODULE_TO_NODE_LABEL,
    NODE_TYPES, RELATION_ROWS, RELATION_TYPES, SCHEMA_SOURCE_SHA256,
    realign_typographic_source_spans, validate_generated_graph,
)
from kg_lora.workbook_schema import compile_workbook, split_properties


class ExtractionSchemaTests(unittest.TestCase):
    def test_new_workbook_replaces_old_vocabulary_and_retains_source(self) -> None:
        self.assertEqual(EXTRACTION_SCHEMA_VERSION, "medical-kg-extraction-v3.2.0")
        source = ROOT / "schemas/v3.2.0/schema1026.xlsx"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), SCHEMA_SOURCE_SHA256)
        self.assertEqual(len(NODE_TYPES), 16)
        self.assertIn("Assessment Dimension", NODE_TYPES)
        self.assertEqual(NODE_TYPES["Symptom"]["properties"],
                         ["Name", "Description", "Severity", "Duration", "Frequency", "Risk Factor"])
        self.assertIn("Administration Route", NODE_TYPES["Medication"]["properties"])
        self.assertNotIn("Side Effects", NODE_TYPES["Medication"]["properties"])
        self.assertNotIn("Subtype", NODE_TYPES["Disease"]["properties"])
        self.assertEqual(len(RELATION_ROWS), 60)
        self.assertEqual(len(RELATION_TYPES), 50)
        self.assertNotIn("is_core_symptom_of", RELATION_TYPES)
        self.assertNotIn("is_associated_symptom_of", RELATION_TYPES)
        self.assertEqual(RELATION_TYPES["is_symptom_of"].allowed_pairs, (("Symptom", "Disease"),))
        self.assertIn(("Assessment Scale", "Assessment Dimension"), RELATION_TYPES["measures"].allowed_pairs)
        self.assertEqual(MODULE_TO_NODE_LABEL["TreatmentPlan"], "Treatment Plan")
        self.assertEqual(MODULE_TO_NODE_LABEL["Communication"], "Communication Strategy")
        schema = compile_workbook(source)
        self.assertEqual(schema["node_types"], NODE_TYPES)
        self.assertEqual(len(schema["normalizations"]), 3)
        self.assertTrue((ROOT / "schemas/v3.1.1/extraction_schema_snapshot.py").exists())

    def test_prompt_includes_explicit_targets_and_article_grounding(self) -> None:
        self.assertIn("| Symptom | is_symptom_of | 症状 | Disease |", EXTRACTION_SYSTEM_PROMPT)
        self.assertIn("Allowed Target Labels", EXTRACTION_SYSTEM_PROMPT)
        self.assertIn("investigational_treatment_for", EXTRACTION_SYSTEM_PROMPT)
        self.assertIn("article title is bibliographic metadata", EXTRACTION_SYSTEM_PROMPT)
        self.assertNotIn('"relation":"is_core_symptom_of"', EXTRACTION_SYSTEM_PROMPT)

    def test_dimension_property_examples_do_not_create_fake_keys(self) -> None:
        props = split_properties("Name, Dimension Type (Cognition / Emotion, etc.), Reference")
        self.assertEqual(props, ["Name", "Dimension Type (Cognition / Emotion, etc.)", "Reference"])
        self.assertEqual(NODE_TYPES["Assessment Dimension"]["properties"],
                         ["Name", "Definition", "Dimension Type", "Measurable", "Associated Symptom Set", "Reference"])

    def test_validator_accepts_grounded_graph(self) -> None:
        text = "Depressed mood is a symptom of Depressive disorder."
        graph = {
        "entities": [
            {
                "id": "D1",
                "label": "Disease",
                "name": "Depressive disorder",
                "properties": {"ICD-11 Code": "6A70"},
            },
            {
                "id": "S1",
                "label": "Symptom",
                "name": "Depressed mood",
                "properties": {"Name": "Depressed mood", "Description": "symptom"},
            },
        ],
        "relations": [
            {
                "source": "S1",
                "target": "D1",
                "relation": "is_symptom_of",
                "evidence": "Depressed mood is a symptom of Depressive disorder",
            }
        ],
        }
        self.assertEqual(
            validate_generated_graph(
                graph,
                source_context=text,
                source_title="Depressive disorder",
                source_code="6A70",
            ),
            [],
        )


    def test_validator_rejects_old_labels_wrong_source_module_and_ungrounded_evidence(self) -> None:
        graph = {
        "entities": [
            {
                "id": "D1",
                "label": "Disease",
                "name": "Disorder",
                "properties": {"ICD-11 Code": "6A70", "Unknown": "x"},
            },
            {
                "id": "S1",
                "label": "Patient Information",
                "name": "adult",
                "properties": {},
            },
        ],
        "relations": [
            {
                "source": "D1",
                "target": "S1",
                "relation": "is_symptom_of",
                "evidence": "invented evidence",
            }
        ],
        }
        errors = validate_generated_graph(
            graph,
            source_context="Disorder in an adult.",
            source_title="Disorder",
            source_code="6A70",
        )
        self.assertTrue(any("unsupported properties" in error for error in errors))
        self.assertTrue(any("label is not allowed" in error for error in errors))
        self.assertTrue(any("source module mismatch" in error for error in errors))
        self.assertTrue(any("not an exact source quote" in error for error in errors))

    def test_validator_enforces_workbook_target_label_constraints(self) -> None:
        text = "Depressed mood is a core symptom linked to clinical assessment."
        graph = {
            "entities": [
                {
                    "id": "S1",
                    "label": "Symptom",
                    "name": "Depressed mood",
                    "properties": {"Name": "Depressed mood"},
                },
                {
                    "id": "A1",
                    "label": "Assessment",
                    "name": "clinical assessment",
                    "properties": {"Assessment Type": "clinical assessment"},
                },
            ],
            "relations": [
                {
                    "source": "S1",
                    "target": "A1",
                    "relation": "is_symptom_of",
                    "evidence": text,
                }
            ],
        }
        self.assertTrue(any('target module mismatch' in error for error in validate_generated_graph(graph, source_context=text)))

    def test_validator_rejects_ungrounded_property_values(self) -> None:
        graph = {
            "entities": [
                {
                    "id": "D1",
                    "label": "Disease",
                    "name": "Disorder",
                    "properties": {
                        "ICD-11 Code": "6A70",
                        "Prognosis": "usually improves with treatment",
                    },
                }
            ],
            "relations": [],
        }
        errors = validate_generated_graph(
            graph,
            source_context="Disorder.",
            source_title="Disorder",
            source_code="6A70",
        )
        self.assertTrue(any("Prognosis" in error and "not grounded" in error for error in errors))

    def test_typographic_realign_requires_one_unique_source_span(self) -> None:
        graph = {
            "entities": [
                {
                    "id": "D1",
                    "label": "Disease",
                    "name": "Disorder",
                    "properties": {
                        "ICD-11 Code": "6A70",
                        "Definition": "range 0.003 - 0.1 percentile",
                    },
                }
            ],
            "relations": [],
        }
        corrections = realign_typographic_source_spans(
            graph,
            source_context="Disorder has range 0.003 – 0.1 percentile.",
            source_title="Disorder",
            source_code="6A70",
        )
        self.assertEqual(
            graph["entities"][0]["properties"]["Definition"],
            "range 0.003 – 0.1 percentile",
        )
        self.assertEqual(len(corrections), 1)
        self.assertEqual(corrections[0]["path"], "entities[0].properties[Definition]")

    def test_positive_functional_capability_is_not_a_symptom(self) -> None:
        graph = {
            "entities": [
                {
                    "id": "D1",
                    "label": "Disease",
                    "name": "Disorder",
                    "properties": {"ICD-11 Code": "6A70"},
                },
                {
                    "id": "S1",
                    "label": "Symptom",
                    "name": "may acquire basic self-care skills",
                    "properties": {},
                },
            ],
            "relations": [],
        }
        errors = validate_generated_graph(
            graph,
            source_context="People may acquire basic self-care skills.",
            source_title="Disorder",
            source_code="6A70",
        )
        self.assertTrue(any("positive functional capability" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
