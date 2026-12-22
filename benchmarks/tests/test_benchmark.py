from copy import deepcopy
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.alignment import DEFAULT_CLOSURE_RULES, OntologyClosureRules
from framework.evaluate import evaluate
from framework.formats import FORMAT, import_mdiec, import_project, read_json
from framework.review import sample_evidence, summarize_evidence
from framework.semantic import run_semantic, semantic_mentions


def annotated_document():
    return {
        "id": "d1", "text": "Alpha A Beta.", "status": "complete",
        "graph": {
            "entities": [
                {"id": "x", "label": "Disease", "name": "Alpha", "concept_id": "C:1",
                 "mentions": [{"id": "m1", "section": "text", "start": 0, "end": 5, "text": "Alpha"}]},
                {"id": "y", "label": "Drug", "name": "Beta", "concept_id": "C:2",
                 "mentions": [{"id": "m1", "section": "text", "start": 8, "end": 12, "text": "Beta"}]},
            ],
            "relations": [{"source": "x", "target": "y", "relation": "treated_by"}],
        },
    }


def dataset(documents, kind="gold", tasks=None):
    return {"format": FORMAT, "dataset_id": "sample", "kind": kind,
            "tasks": tasks or ["graph", "ner", "nel", "m_re", "c_re"], "records": documents}


def micro(result, metric):
    return result["metrics"][metric]["micro"]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def test_four_layers_distinguish_span_surface_and_concept(self):
        gold = annotated_document()
        pred = deepcopy(gold)
        pred["graph"]["entities"][0]["mentions"][0].update(start=6, end=7, text="A")
        result = evaluate(dataset([gold]), dataset([pred], "prediction"), ["ner", "nel", "m_re", "c_re"])
        self.assertEqual([micro(result, "ner")[k] for k in ("tp", "fp", "fn")], [1, 1, 1])
        self.assertEqual([micro(result, "nel")[k] for k in ("tp", "fp", "fn")], [1, 1, 1])
        self.assertEqual([micro(result, "m_re")[k] for k in ("tp", "fp", "fn")], [0, 1, 1])
        self.assertEqual([micro(result, "c_re")[k] for k in ("tp", "fp", "fn")], [1, 0, 0])

    def test_relation_direction_and_type_are_not_partial_credit(self):
        gold = annotated_document()
        pred = deepcopy(gold)
        pred["graph"]["relations"][0].update(source="y", target="x")
        result = evaluate(dataset([gold]), dataset([pred], "prediction"), ["graph", "m_re", "c_re"])
        for metric in ("graph_relation", "m_re", "c_re"):
            self.assertEqual([micro(result, metric)[k] for k in ("tp", "fp", "fn")], [0, 1, 1])
        self.assertEqual(result["metrics"]["c_re"]["macro_f1"], 0)

    def test_deduplicates_within_each_document_and_counts_no_relation_documents(self):
        gold = annotated_document()
        pred = deepcopy(gold)
        pred["graph"]["relations"] *= 2
        gold2, pred2 = deepcopy(gold), deepcopy(pred)
        gold2["id"] = pred2["id"] = "d2"
        pred2["graph"]["relations"] = []
        empty = {"id": "d3", "text": "No findings.", "graph": {"entities": [], "relations": []}}
        result = evaluate(dataset([gold, gold2, empty]), dataset([pred, pred2, empty], "prediction"), ["graph"])
        self.assertEqual(result["documents"], 3)
        self.assertEqual([micro(result, "graph_relation")[k] for k in ("tp", "fp", "fn")], [1, 0, 1])

    def test_unavailable_fields_cannot_be_silently_claimed_as_scores(self):
        gold = annotated_document()
        pred = deepcopy(gold)
        gold["graph"]["entities"][0].pop("concept_id")
        with self.assertRaisesRegex(ValueError, "concept ID"):
            evaluate(dataset([gold]), dataset([pred], "prediction"), ["nel"])
        with self.assertRaisesRegex(ValueError, "prediction tasks"):
            evaluate(dataset([annotated_document()]), dataset([pred], "prediction", ["graph"]), ["ner"])
        with self.assertRaisesRegex(ValueError, "reference tasks"):
            evaluate(dataset([gold], tasks=["graph"]), dataset([pred], "prediction"), ["c_re"])

    def test_invalid_prediction_items_count_as_fp_and_reference_remains_fn(self):
        gold = annotated_document()
        pred = deepcopy(gold)
        pred["graph"]["entities"][0]["mentions"][0]["start"] = 1
        pred["graph"]["relations"][0]["target"] = "unknown"
        result = evaluate(dataset([gold]), dataset([pred], "prediction"), ["ner", "m_re"], include_errors=True)
        self.assertEqual([micro(result, "ner")[k] for k in ("tp", "fp", "fn")], [1, 1, 1])
        self.assertEqual([micro(result, "m_re")[k] for k in ("tp", "fp", "fn")], [0, 1, 1])
        self.assertEqual(result["per_document"][0]["metrics"]["m_re"]["false_positives"][0][0], "invalid")

    def test_multiple_mentions_need_an_explicit_relation_endpoint(self):
        gold = annotated_document()
        gold["graph"]["entities"][0]["mentions"].append({"id": "m2", "section": "text", "start": 6, "end": 7, "text": "A"})
        with self.assertRaisesRegex(ValueError, "explicit, valid mention"):
            evaluate(dataset([gold]), dataset([gold], "prediction"), ["m_re"])
        gold["graph"]["relations"][0]["source_mention"] = "m2"
        result = evaluate(dataset([gold]), dataset([deepcopy(gold)], "prediction"), ["m_re"])
        self.assertEqual(micro(result, "m_re")["tp"], 1)

    def test_mention_relation_ignores_location_but_ner_does_not(self):
        gold = annotated_document()
        gold["text"] = "Alpha A Beta. Alpha"
        pred = deepcopy(gold)
        pred["graph"]["entities"][0]["mentions"][0].update(start=14, end=19)
        result = evaluate(dataset([gold]), dataset([pred], "prediction"), ["ner", "m_re"])
        self.assertEqual([micro(result, "ner")[k] for k in ("tp", "fp", "fn")], [1, 1, 1])
        self.assertEqual(micro(result, "m_re")["tp"], 1)

    def test_missing_failed_and_mismatched_inputs(self):
        gold1 = annotated_document()
        gold2 = deepcopy(gold1)
        gold2["id"] = "d2"
        failed = {"id": "d1", "text": gold1["text"], "status": "failed", "graph": gold1["graph"]}
        result = evaluate(dataset([gold1, gold2], "silver"), dataset([failed], "prediction"), ["graph"])
        self.assertEqual(result["reference_kind"], "silver")
        self.assertEqual(result["prediction_status"], {"failed": 1, "missing": 1})
        self.assertEqual([micro(result, "graph_relation")[k] for k in ("tp", "fp", "fn")], [0, 0, 2])
        failed["text"] = "different text"
        with self.assertRaisesRegex(ValueError, "differs from reference"):
            evaluate(dataset([gold1]), dataset([failed], "prediction"), ["graph"])

    def test_project_export_conversion_preserves_only_existing_graph_data(self):
        path = self.path / "project.json"
        path.write_text(json.dumps([{"article_index": 7, "input": "complete", "input_used": "truncated",
                                    "output": {"entities": [{"id": "a", "label": "Disease", "name": "Foo"}], "relations": []},
                                    "success": True}]), encoding="utf-8")
        result = import_project(path, dataset_id="project", kind="silver")
        self.assertEqual(result["tasks"], ["graph"])
        self.assertEqual(result["records"][0]["text"], "truncated")
        self.assertNotIn("mentions", result["records"][0]["graph"]["entities"][0])
        self.assertNotIn("concept_id", result["records"][0]["graph"]["entities"][0])

    def test_mdiec_import_records_source_text_disagreement(self):
        (self.path / "123.txt").write_text("Alpha Beta", encoding="utf-8")
        (self.path / "123.ann").write_text("T1\tdisease 0 5\tALPHA\nT2\tdrug 6 10\tBeta\nR1\ttreats Arg1:T2 Arg2:T1\n", encoding="utf-8")
        result = import_mdiec(self.path, dataset_id="mdiec")
        self.assertEqual(result["tasks"], ["ner", "m_re"])
        self.assertEqual(result["import_issues"][0]["annotation_text"], "ALPHA")
        self.assertEqual(result["records"][0]["graph"]["entities"][0]["mentions"][0]["text"], "Alpha")
        self.assertEqual(micro(evaluate(result, result, ["ner", "m_re"]), "m_re")["tp"], 1)

    def test_real_semantic_entrypoint_structured_and_failed_free_text(self):
        structured = {"id": "structured", "text": json.dumps({"title": "Alpha", "code": "QA"}),
                      "graph": {"entities": [{"id": "private", "label": "Disease", "name": "SECRET_GOLD"}], "relations": []}}
        free_text = {"id": "missing-model", "text": "Alpha has a symptom.", "graph": {"entities": [], "relations": []}}
        result = run_semantic(dataset([structured, free_text]), self.path / "run")
        self.assertEqual([r["status"] for r in result["records"]], ["complete", "failed"])
        self.assertEqual(result["tasks"], ["graph"])
        self.assertNotIn("SECRET_GOLD", json.dumps(result))
        self.assertEqual(read_json(self.path / "run" / "predictions.json"), result)
        self.assertTrue((self.path / "run" / "outputs" / "00001.json.trace.json").exists())

    def test_mentions_come_from_actual_semantic_trace_not_canonical_names(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
        import run_semantic_pipeline

        class FakeGenerator:
            batch_size = 2
            receipts = {"entities": {"stage": "entities", "variant": "full_source", "data_sha256": "test"},
                        "relations": {"stage": "relations", "variant": "full_source"}}
            weight_verification = {}

            def __init__(self, *args, **kwargs):
                pass

            def generate_many(self, prompts, stage, **kwargs):
                output = ("Disease\tAlpha\tAlpha\nSymptom\tbeta\tbeta\n" if stage == "entities" else
                          "Symptom\tbeta\tis_associated_symptom_of\tDisease\tAlpha\tAlpha has beta.\n")
                return [{"completion_text": output, "trace": {"complete": True, "eos_observed": True,
                        "budget_exhausted": False, "deadline_exhausted": False}} for _ in prompts]

        source = self.path / "source.txt"
        source.write_text("Alpha has beta. Alpha has beta.", encoding="utf-8")
        args = argparse.Namespace(source_file=str(source), output=str(self.path / "out.json"),
            base_model="base", entity_adapter="entity", relation_adapter="relation", variant="full_source",
            entity_variant="full_source", source_group_id=None, title_source_file=None,
            max_input_tokens=1024, max_new_tokens=1024, batch_size=2, short_chars=2400, timeout_seconds=None)
        envelope, trace, status = run_semantic_pipeline.execute(args, generator_factory=FakeGenerator)
        self.assertEqual(status, 0)
        graph = semantic_mentions(envelope["graph"], trace)
        alpha = next(e for e in graph["entities"] if e["name"] == "Alpha")
        self.assertEqual(len(alpha["mentions"]), 2)
        for mention in alpha["mentions"]:
            self.assertEqual(source.read_text()[mention["start"]:mention["end"]], mention["text"])
        self.assertNotIn("concept_id", alpha)

    def test_manual_evidence_review_keeps_uncertain_and_unreviewed_separate(self):
        doc = annotated_document()
        doc["graph"]["relations"] *= 2
        sheet = sample_evidence(dataset([doc], "prediction"), sample_size=5, seed=42)
        self.assertEqual(sheet["population_relations"], 1)
        self.assertIsNone(summarize_evidence(sheet)["support_rate_among_decided"])
        sheet["records"][0]["verdict"] = "uncertain"
        self.assertEqual(summarize_evidence(sheet)["uncertain"], 1)
        sheet["records"][0]["verdict"] = "supported"
        self.assertEqual(summarize_evidence(sheet)["support_rate_among_decided"], 1.0)

    def test_l2_aligns_abbreviations_codes_and_plurals_while_preserving_qualifiers(self):
        text = (
            "SPN-812 (viloxazine extended-release) was tested in treatment-resistant depression (TRD) "
            "and electroconvulsive therapy (ECT). Patients had depressive symptoms, NDWG (≥4%), "
            "disturbance of consciousness (loss of consciousness), and disturbance of consciousness (twilight state). "
            "Difficult-to-treat obsessive-compulsive disorder (OCD) is a subtype of obsessive-compulsive disorder (OCD)."
        )
        ref = {
            "id": "d1", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "m1", "label": "Medication", "name": "SPN-812 (viloxazine extended-release)"},
                    {"id": "d1", "label": "Disease", "name": "treatment-resistant depression (TRD)"},
                    {"id": "s1", "label": "Symptom", "name": "depressive symptom"},
                    {"id": "s2", "label": "Symptom", "name": "disturbance of consciousness (loss of consciousness)"},
                    {"id": "s3", "label": "Symptom", "name": "disturbance of consciousness (twilight state)"},
                    {"id": "d2", "label": "Disease", "name": "difficult-to-treat obsessive-compulsive disorder (OCD)"},
                    {"id": "d3", "label": "Disease", "name": "obsessive-compulsive disorder (OCD)"},
                ],
                "relations": [
                    {"source": "m1", "target": "d1", "relation": "investigational_treatment_for"},
                    {"source": "s1", "target": "d1", "relation": "is_symptom_of"},
                ],
            },
        }
        pred = {
            "id": "d1", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "pm1", "label": "Medication", "name": "viloxazine extended-release"},
                    {"id": "pd1", "label": "Disease", "name": "Treatment-resistant depression, TRD"},
                    {"id": "ps1", "label": "Symptom", "name": "depressive symptoms"},
                    # Must NOT match either distinct subtype qualifier:
                    {"id": "ps2", "label": "Symptom", "name": "disturbance of consciousness"},
                    # Must match ONLY d3 ("obsessive-compulsive disorder"), NOT d2 ("difficult-to-treat ..."):
                    {"id": "pd3", "label": "Disease", "name": "obsessive-compulsive disorder"},
                ],
                "relations": [
                    {"source": "pm1", "target": "pd1", "relation": "investigational_treatment_for"},
                    {"source": "ps1", "target": "pd1", "relation": "is_symptom_of"},
                ],
            },
        }
        result = evaluate(
            dataset([ref], tasks=["graph"]),
            dataset([pred], "prediction", tasks=["graph"]),
            ["graph", "graph_aligned"],
            include_errors=True,
        )
        # Strict L1 misses everything; L2 aligns m1, d1, s1, d3 (4 TP) while rejecting qualifier & subtype collisions.
        self.assertEqual(micro(result, "graph_entity")["tp"], 0)
        self.assertEqual(micro(result, "graph_relation")["tp"], 0)
        self.assertEqual([micro(result, "graph_aligned_entity")[k] for k in ("tp", "fp", "fn")], [4, 1, 3])
        self.assertEqual([micro(result, "graph_aligned_relation")[k] for k in ("tp", "fp", "fn")], [2, 0, 0])

    def test_l2_hungarian_prevents_double_credit_and_supports_external_alias_map(self):
        text = "KarXT combines xanomeline and trospium for schizophrenia."
        ref = {
            "id": "d1", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "e1", "label": "Medication", "name": "xanomeline-trospium chloride (KarXT)"},
                ],
                "relations": [],
            },
        }
        pred = {
            "id": "d1", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "p1", "label": "Medication", "name": "KarXT: xanomeline-trospium chloride"},
                ],
                "relations": [],
            },
        }
        res = evaluate(dataset([ref], tasks=["graph"]), dataset([pred], "prediction", tasks=["graph"]), ["graph_aligned"])
        self.assertEqual(micro(res, "graph_aligned_entity")["tp"], 1)

        # External frozen alias map aligns arbitrary reviewed synonyms without mutating strict graph scores.
        ref2 = {"id": "d2", "text": "Combination plan.", "status": "complete",
                "graph": {"entities": [{"id": "t1", "label": "Treatment Plan", "name": "drug A with drug B"}], "relations": []}}
        pred2 = {"id": "d2", "text": "Combination plan.", "status": "complete",
                 "graph": {"entities": [{"id": "t1", "label": "Treatment Plan", "name": "drug A in conjunction with drug B"}], "relations": []}}
        alias_map = {"documents": {"d2": {"Treatment Plan": [["drug A with drug B", "drug A in conjunction with drug B"]]}}}
        res2 = evaluate(dataset([ref2], tasks=["graph"]), dataset([pred2], "prediction", tasks=["graph"]),
                        ["graph", "graph_aligned"], alias_map=alias_map)
        self.assertEqual(micro(res2, "graph_entity")["tp"], 0)
        self.assertEqual(micro(res2, "graph_aligned_entity")["tp"], 1)

    def test_l3_closure_handles_subsymptom_symmetry_inverse_and_keeps_medical_red_lines(self):
        text = "Psychiatric symptoms in Parkinson's disease include apathy and anxiety. KarXT combines xanomeline and trospium."
        ref = {
            "id": "d1", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "pd", "label": "Disease", "name": "Parkinson's disease"},
                    {"id": "dep", "label": "Disease", "name": "depression"},
                    {"id": "psy", "label": "Symptom", "name": "psychiatric symptoms"},
                    {"id": "apa", "label": "Symptom", "name": "apathy"},
                    {"id": "anx", "label": "Symptom", "name": "anxiety"},
                    {"id": "plan", "label": "Treatment Plan", "name": "KarXT"},
                    {"id": "tr", "label": "Medication", "name": "trospium chloride"},
                    {"id": "sz", "label": "Disease", "name": "schizophrenia"},
                ],
                "relations": [
                    {"source": "psy", "target": "pd", "relation": "is_symptom_of"},
                    {"source": "psy", "target": "apa", "relation": "has_subsymptom"},
                    {"source": "psy", "target": "anx", "relation": "has_subsymptom"},
                    {"source": "pd", "target": "dep", "relation": "co_occurs_with"},
                    {"source": "anx", "target": "apa", "relation": "precedes"},
                    {"source": "plan", "target": "tr", "relation": "consists_of_medication"},
                    {"source": "plan", "target": "sz", "relation": "therapeutically_indicated_for"},
                ],
            },
        }
        pred = {
            "id": "d1", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "pd", "label": "Disease", "name": "Parkinson's disease"},
                    {"id": "dep", "label": "Disease", "name": "depression"},
                    {"id": "apa", "label": "Symptom", "name": "apathy"},
                    {"id": "anx", "label": "Symptom", "name": "anxiety"},
                    {"id": "tr", "label": "Medication", "name": "trospium chloride"},
                    {"id": "sz", "label": "Disease", "name": "schizophrenia"},
                ],
                "relations": [
                    # Flat 1-hop matches ref's 2-hop has_subsymptom + is_symptom_of:
                    {"source": "apa", "target": "pd", "relation": "is_symptom_of"},
                    {"source": "anx", "target": "pd", "relation": "is_symptom_of"},
                    # Reversed symmetric relation:
                    {"source": "dep", "target": "pd", "relation": "co_occurs_with"},
                    # Exact inverse relation (follows <-> precedes):
                    {"source": "apa", "target": "anx", "relation": "follows"},
                    # Medical red line: auxiliary ingredient must NOT inherit Treatment Plan indication!
                    {"source": "tr", "target": "sz", "relation": "therapeutically_indicated_for"},
                ],
            },
        }
        res = evaluate(
            dataset([ref], tasks=["graph"]),
            dataset([pred], "prediction", tasks=["graph"]),
            ["graph", "graph_aligned", "graph_closure"],
            include_errors=True,
        )
        # Strict/L2 match 0 relations; L3 matches 4 (apathy->pd, anxiety->pd, co_occurs_with, precedes/follows)
        # while rejecting the unsafe trospium -> schizophrenia edge (1 FP).
        self.assertEqual(micro(res, "graph_aligned_relation")["tp"], 0)
        self.assertEqual([micro(res, "graph_closure_relation")[k] for k in ("tp", "fp", "fn")], [4, 1, 3])

        # Verify symmetry of L3 F1 when swapping reference and prediction.
        res_rev = evaluate(
            dataset([pred], tasks=["graph"]),
            dataset([ref], "prediction", tasks=["graph"]),
            ["graph_closure"],
        )
        self.assertAlmostEqual(
            micro(res, "graph_closure_relation")["f1"],
            micro(res_rev, "graph_closure_relation")["f1"],
            places=12,
        )

    def test_l2_rule_20261221_wrappers_brackets_pharma_moiety_and_non_contrast_guard(self):
        text = (
            "Concentrated exposure and response prevention (ERP) was studied. "
            "17-item Hamilton Depression Rating Scale [HDRS-17] and 36-item Short Form Survey, version 2 [SF-36v2] were used. "
            "KarXT combines xanomeline with trospium chloride; xanomeline-trospium reduced psychosis. "
            "Esketamine nasal spray monotherapy was tested alongside prior oral antidepressant history."
        )
        ref = {
            "id": "d_l2_new", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "as1", "label": "Assessment Scale", "name": "Clinical Global Impression-Severity score"},
                    {"id": "as2", "label": "Assessment Scale", "name": "General Well‐Being Schedule scores"},
                    {"id": "as3", "label": "Assessment Scale", "name": "17-item Hamilton Depression Rating Scale [HDRS-17]"},
                    {"id": "as4", "label": "Assessment Scale", "name": "36-item Short Form Survey, version 2 [SF-36v2]"},
                    {"id": "as5", "label": "Assessment Scale", "name": "Positive and Negative Syndrome Scale (PANSS)"},
                    {"id": "ad1", "label": "Assessment Dimension", "name": "General mental state endpoint scores"},
                    {"id": "t1", "label": "Treatment", "name": "concentrated exposure and response prevention (ERP)"},
                    {"id": "tp1", "label": "Treatment Plan", "name": "brexpiprazole and sertraline combination treatment"},
                    {"id": "m1", "label": "Medication", "name": "xanomeline-trospium chloride (KarXT)"},
                    {"id": "m2", "label": "Medication", "name": "trospium chloride"},
                    {"id": "m3", "label": "Medication", "name": "esketamine nasal spray"},
                    {"id": "m4", "label": "Medication", "name": "oral antidepressant"},
                ],
                "relations": [
                    {"source": "m1", "target": "as1", "relation": "dummy_efficacy"},
                    {"source": "m1", "target": "as2", "relation": "dummy_side_effect"},
                    {"source": "m3", "target": "ad1", "relation": "dummy_esketamine"},
                ],
            },
        }
        pred = {
            "id": "d_l2_new", "text": text, "status": "complete",
            "graph": {
                "entities": [
                    {"id": "pas1", "label": "Assessment Scale", "name": "Clinical Global Impression-Severity"},
                    {"id": "pas2", "label": "Assessment Scale", "name": "General Well-Being Schedule"},
                    {"id": "pas3", "label": "Assessment Scale", "name": "17-item Hamilton Depression Rating Scale"},
                    {"id": "pas4", "label": "Assessment Scale", "name": "SF-36v2"},
                    # Subscale must NOT merge with full PANSS scale:
                    {"id": "pas5", "label": "Assessment Scale", "name": "PANSS positive subscale"},
                    {"id": "pad1", "label": "Assessment Dimension", "name": "General mental state"},
                    {"id": "pt1", "label": "Treatment", "name": "concentrated ERP"},
                    {"id": "ptp1", "label": "Treatment Plan", "name": "brexpiprazole + sertraline"},
                    # Split nodes for KarXT in prediction must merge into one slot and align with m1:
                    {"id": "pm1a", "label": "Medication", "name": "xanomeline-trospium chloride"},
                    {"id": "pm1b", "label": "Medication", "name": "xanomeline-trospium"},
                    {"id": "pm2", "label": "Medication", "name": "trospium chloride"},
                    # Split nodes for esketamine must merge and align with esketamine nasal spray:
                    {"id": "pm3a", "label": "Medication", "name": "esketamine"},
                    {"id": "pm3b", "label": "Medication", "name": "fixed-dose intranasal esketamine"},
                    # Generic class "antidepressant" must NOT merge with "oral antidepressant":
                    {"id": "pm4", "label": "Medication", "name": "antidepressant"},
                ],
                "relations": [
                    {"source": "pm1a", "target": "pas1", "relation": "dummy_efficacy"},
                    {"source": "pm1b", "target": "pas2", "relation": "dummy_side_effect"},
                    {"source": "pm3a", "target": "pad1", "relation": "dummy_esketamine"},
                ],
            },
        }
        res = evaluate(dataset([ref], tasks=["graph"]), dataset([pred], "prediction", tasks=["graph"]), ["graph_aligned"])
        # 10 matched entities (as1..as4, ad1, t1, tp1, m1, m2, m3); as5/pas5 and m4/pm4 stay distinct (2 FP, 2 FN).
        self.assertEqual([micro(res, "graph_aligned_entity")[k] for k in ("tp", "fp", "fn")], [10, 2, 2])
        # Both split KarXT edges and esketamine edge align cleanly (3 TP, 0 FP, 0 FN).
        self.assertEqual([micro(res, "graph_aligned_relation")[k] for k in ("tp", "fp", "fn")], [3, 0, 0])

        # Non-contrast guard: competing routes of the same active moiety in one document must NOT merge.
        contrast_ref = {
            "id": "d_contrast", "text": "Oral ketorolac versus intranasal ketorolac.", "status": "complete",
            "graph": {"entities": [{"id": "a", "label": "Medication", "name": "oral ketorolac"}], "relations": []},
        }
        contrast_pred = {
            "id": "d_contrast", "text": "Oral ketorolac versus intranasal ketorolac.", "status": "complete",
            "graph": {"entities": [{"id": "b", "label": "Medication", "name": "intranasal ketorolac"}], "relations": []},
        }
        res_c = evaluate(
            dataset([contrast_ref], tasks=["graph"]),
            dataset([contrast_pred], "prediction", tasks=["graph"]),
            ["graph_aligned"],
        )
        self.assertEqual(micro(res_c, "graph_aligned_entity")["tp"], 0)

    def test_l3_rule_20261221_multihop_redundancy_and_strict_medication_symptom_separation(self):
        text = "Cariprazine improved depressive symptoms on MADRS in bipolar I depression."
        base_entities = [
            {"id": "as", "label": "Assessment Scale", "name": "MADRS"},
            {"id": "sym", "label": "Symptom", "name": "depressive symptoms"},
            {"id": "dis", "label": "Disease", "name": "bipolar I depression"},
            {"id": "med", "label": "Medication", "name": "cariprazine"},
        ]
        # Pred has BOTH 2-hop (MADRS->sym + sym->dis) AND redundant 1-hop (MADRS->dis),
        # plus Medication -> Symptom indication and Medication -> Disease indication.
        pred = {
            "id": "214128_like", "text": text, "status": "complete",
            "graph": {
                "entities": deepcopy(base_entities),
                "relations": [
                    {"source": "as", "target": "sym", "relation": "evaluates"},
                    {"source": "sym", "target": "dis", "relation": "is_symptom_of"},
                    {"source": "as", "target": "dis", "relation": "evaluates"},
                    {"source": "med", "target": "sym", "relation": "therapeutically_indicated_for"},
                    {"source": "med", "target": "dis", "relation": "therapeutically_indicated_for"},
                ],
            },
        }
        # Ref A (Annotator style): 2-hop MADRS->sym + sym->dis, Symptom --relieved_by--> Med, investigational -> Disease.
        ref_fine = {
            "id": "214128_like", "text": text, "status": "complete",
            "graph": {
                "entities": deepcopy(base_entities),
                "relations": [
                    {"source": "as", "target": "sym", "relation": "evaluates"},
                    {"source": "sym", "target": "dis", "relation": "is_symptom_of"},
                    {"source": "sym", "target": "med", "relation": "relieved_by"},
                    {"source": "med", "target": "dis", "relation": "investigational_treatment_for"},
                ],
            },
        }
        res_fine = evaluate(
            dataset([ref_fine], tasks=["graph"]),
            dataset([pred], "prediction", tasks=["graph"]),
            ["graph_closure"],
        )
        # Redundant 1-hop MADRS->dis is NOT penalized as FP (2 TP: MADRS->sym, sym->dis);
        # Med->Sym does NOT align with Sym--relieved_by-->Med, and therapeutically_indicated_for
        # does NOT align with investigational_treatment_for (2 TP, 2 FP, 2 FN).
        self.assertEqual([micro(res_fine, "graph_closure_relation")[k] for k in ("tp", "fp", "fn")], [2, 2, 2])

        # Ref B (Youya coarse style): only 1-hop MADRS->dis and therapeutically_indicated_for -> Disease.
        ref_coarse = {
            "id": "214128_like", "text": text, "status": "complete",
            "graph": {
                "entities": [e for e in deepcopy(base_entities) if e["id"] != "sym"],
                "relations": [
                    {"source": "as", "target": "dis", "relation": "evaluates"},
                    {"source": "med", "target": "dis", "relation": "therapeutically_indicated_for"},
                ],
            },
        }
        res_coarse = evaluate(
            dataset([ref_coarse], tasks=["graph"]),
            dataset([pred], "prediction", tasks=["graph"]),
            ["graph_closure"],
        )
        # MADRS->sym folds into MADRS->dis (TP), Med->dis matches (TP);
        # Med->sym is NOT folded into Med->dis, and sym->dis stays extra (2 TP, 2 FP, 0 FN).
        self.assertEqual([micro(res_coarse, "graph_closure_relation")[k] for k in ("tp", "fp", "fn")], [2, 2, 0])

        # Verify relieved_by aligns ONLY when both graphs explicitly assert relieved_by.
        pred_explicit_relief = deepcopy(pred)
        pred_explicit_relief["graph"]["relations"][3] = {"source": "sym", "target": "med", "relation": "relieved_by"}
        res_explicit = evaluate(
            dataset([ref_fine], tasks=["graph"]),
            dataset([pred_explicit_relief], "prediction", tasks=["graph"]),
            ["graph_closure"],
        )
        self.assertEqual([micro(res_explicit, "graph_closure_relation")[k] for k in ("tp", "fp", "fn")], [3, 1, 1])

        # Verify symmetry of L3 F1 on cross-granularity pairs.
        res_coarse_rev = evaluate(
            dataset([pred], tasks=["graph"]),
            dataset([ref_coarse], "prediction", tasks=["graph"]),
            ["graph_closure"],
        )
        self.assertAlmostEqual(
            micro(res_coarse, "graph_closure_relation")["f1"],
            micro(res_coarse_rev, "graph_closure_relation")["f1"],
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
