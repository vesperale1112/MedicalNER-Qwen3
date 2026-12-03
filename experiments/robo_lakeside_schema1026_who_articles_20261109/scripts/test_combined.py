import copy
import unittest

import build_combined as pipeline
from balance_and_audit import select_articles


class CombinedSchemaTests(unittest.TestCase):
    def setUp(self):
        self.context = {"source_context": "Low mood is a symptom. Persistent low mood is required.", "source_title": "Example disorder", "source_code": "6A00"}
        self.graph = {"entities": [
            {"id": "D1", "label": "Disease", "name": "Example disorder", "properties": {"ICD-11 Code": "6A00"}},
            {"id": "S1", "label": "Symptom", "name": "Low mood", "properties": {}},
            {"id": "C1", "label": "Diagnostic Criterion", "name": "Persistent low mood", "properties": {}},
        ], "relations": []}

    def test_criterion_direction_and_name_are_migrated_together(self):
        self.graph["relations"] = [{"source": "D1", "target": "C1", "relation": "has_diagnostic_criterion", "evidence": "Persistent low mood is required."}]
        graph, changes = pipeline.migrate_graph(self.graph, self.context)
        self.assertEqual(graph["relations"][0]["source"], "C1")
        self.assertEqual(graph["relations"][0]["target"], "D1")
        self.assertEqual(graph["relations"][0]["relation"], "required_for")
        self.assertEqual(pipeline.graph_errors(graph, self.context), [])
        self.assertTrue(changes)

    def test_core_and_associated_coarsening_deduplicates_identical_edges(self):
        self.graph["entities"][1]["properties"]["Category"] = "Core"
        for name in ("is_core_symptom_of", "is_associated_symptom_of"):
            self.graph["relations"].append({"source": "S1", "target": "D1", "relation": name, "evidence": "Low mood is a symptom."})
        graph, changes = pipeline.migrate_graph(self.graph, self.context)
        self.assertEqual(len(graph["relations"]), 1)
        self.assertEqual(graph["relations"][0]["relation"], "is_symptom_of")
        self.assertNotIn("Category", graph["entities"][1]["properties"])
        self.assertTrue(any(c["kind"] == "removed_schema_classification_property" for c in changes))

    def test_unsupported_causal_relation_is_flagged_not_guessed(self):
        self.graph["entities"].append({"id": "D2", "label": "Disease", "name": "low mood", "properties": {}})
        self.graph["relations"] = [{"source": "D1", "target": "D2", "relation": "causes", "evidence": "Low mood is a symptom."}]
        graph, _ = pipeline.migrate_graph(self.graph, self.context)
        self.assertEqual(graph["relations"][0]["relation"], "causes")
        self.assertTrue(any("not allowed" in e for e in pipeline.graph_errors(graph, self.context)))

    def test_review_cannot_drop_an_already_valid_fact(self):
        self.graph["relations"] = [{"source": "S1", "target": "D1", "relation": "is_symptom_of", "evidence": "Low mood is a symptom."}]
        changed = copy.deepcopy(self.graph)
        changed["relations"] = []
        with self.assertRaisesRegex(AssertionError, "valid relation"):
            pipeline.retained_valid_facts(self.graph, changed)

    def test_clinical_word_repair_preserves_json_null_and_real_null_words(self):
        changes = []
        data = {"clinical": "Predominulltly affects pregnullcy", "browser_link": None, "literal": "null", "normal": "annulled null result"}
        fixed = pipeline.repair_clinical_words(data, changes)
        self.assertEqual(fixed["clinical"], "Predominantly affects pregnancy")
        self.assertIsNone(fixed["browser_link"])
        self.assertEqual(fixed["literal"], "null")
        self.assertEqual(fixed["normal"], data["normal"])
        self.assertEqual(len(changes), 2)

    def test_shared_prompt_and_target_use_only_current_schema_and_output(self):
        row = pipeline.target_row("source text", self.graph)
        self.assertIn("medical-kg-extraction-v3.2.0", row["messages"][0]["content"])
        self.assertNotIn("is_core_symptom_of", row["messages"][0]["content"])
        self.assertNotIn("<think>", row["messages"][-1]["content"])
        self.assertEqual(pipeline.parse_target(row), self.graph)

    def test_paper_draw_preserves_rare_labels_and_uses_distinct_groups(self):
        records = []
        for index, label in enumerate(("Disease", "Disease", "Disease", "Communication Strategy")):
            graph = {"entities": [{"id": "E1", "label": label, "name": str(index), "properties": {}}], "relations": []}
            records.append({"row": pipeline.target_row("text", graph), "meta": {"group_id": "same" if index < 2 else str(index)}})
        chosen, coverage = select_articles(records, 2, 42)
        self.assertEqual(len({r["meta"]["group_id"] for r in chosen}), 2)
        self.assertEqual(coverage["uncovered_features"], [])
        again, _ = select_articles(records, 2, 42)
        self.assertEqual(chosen, again)


if __name__ == "__main__":
    unittest.main()
