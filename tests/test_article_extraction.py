from __future__ import annotations

import gzip
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kg_lora.article_extraction import (
    MODEL, RateLimiter, connect, exported_record, export_results, extract_one,
    iter_records, metadata_context, model_input, packed, save_result, scope_clause,
)
from kg_lora.deepseek_repair import DeepSeekConfig
from kg_lora.extraction_schema import validate_generated_graph


class ArticleExtractionTests(unittest.TestCase):
    def setUp(self):
        self.article = {"index": 7, "source": "pubmed", "disease_codes": ["F32"],
                        "title": "A randomized trial", "doi": "10.1000/example",
                        "abstract": "Depressed mood is a symptom of depression."}
        self.graph = {"entities": [
            {"id": "S1", "label": "Symptom", "name": "Depressed mood", "properties": {}},
            {"id": "D1", "label": "Disease", "name": "depression", "properties": {}}],
            "relations": [{"source": "S1", "target": "D1", "relation": "is_symptom_of",
                           "evidence": self.article["abstract"]}]}

    def test_stream_reader_preserves_long_abstracts_and_braces(self):
        record = {"index": 1, "abstract": 'quotes, braces } [ and 中文 ' * 70000}
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "articles.json"
            for value in [[record], {"summary": {"embedded": "records [ false"}, "records": [record], "conflicts": []}]:
                p.write_text(json.dumps(value, ensure_ascii=False))
                self.assertEqual(list(iter_records(p)), [record])

    def test_api_uses_full_abstract_current_model_and_no_classifier_codes(self):
        bodies = []
        def transport(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"model": MODEL, "id": "test", "usage": {"total_tokens": 90},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(self.graph)}}]})
        row = {"payload": packed(self.article), "attempts": 0}
        args = SimpleNamespace(max_tokens=8192, max_attempts=1)
        with httpx.Client(transport=httpx.MockTransport(transport)) as client:
            result = extract_one(row, client, DeepSeekConfig(api_key="test-key"), args,
                                 RateLimiter(1000), threading.Event())
        self.assertEqual(result["status"], "success")
        self.assertEqual(bodies[0]["model"], "deepseek-flash")
        self.assertEqual(bodies[0]["thinking"], {"type": "disabled"})
        source = json.loads(bodies[0]["messages"][1]["content"])
        self.assertEqual(source["abstract"], self.article["abstract"])
        self.assertNotIn("F32", json.dumps(source))
        self.assertTrue(result["meta"]["abstract_complete"])

    def test_wrong_target_is_retained_for_review_and_never_accepted(self):
        graph = json.loads(json.dumps(self.graph))
        graph["entities"][1]["label"] = "Assessment"
        def transport(request):
            return httpx.Response(200, json={"model": MODEL, "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(graph)}}]})
        with httpx.Client(transport=httpx.MockTransport(transport)) as client:
            result = extract_one({"payload": packed(self.article), "attempts": 0}, client,
                DeepSeekConfig(api_key="test-key"), SimpleNamespace(max_tokens=8192,max_attempts=1),
                RateLimiter(1000), threading.Event())
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("target module mismatch", result["error"])
        self.assertIn("invalid_response", result["attempts"][0])

    def test_article_title_is_not_forced_into_a_disease(self):
        self.assertEqual(validate_generated_graph(self.graph, source_context=self.article["abstract"],
                         metadata_context=metadata_context(self.article)), [])
        self.assertNotIn("disease_codes", model_input(self.article))

    def test_title_expansion_dimension_as_symptom_and_null_indication_are_rejected(self):
        graph = {"entities":[{"id":"D1","label":"Disease","name":"major depressive disorder","properties":{}},
                             {"id":"S1","label":"Symptom","name":"memory","properties":{}}],"relations":[]}
        errors = validate_generated_graph(graph,source_context="MDD and memory were assessed.",
                                         metadata_context="major depressive disorder")
        self.assertTrue(any("exact abstract span" in e for e in errors))
        self.assertTrue(any("dimension" in e for e in errors))
        graph={"entities":[{"id":"M1","label":"Medication","name":"Drug","properties":{}},
                            {"id":"D1","label":"Disease","name":"depression","properties":{}}],
               "relations":[{"source":"M1","target":"D1","relation":"therapeutically_indicated_for",
                              "evidence":"Drug was not effective for depression."}]}
        errors=validate_generated_graph(graph,source_context="Drug was not effective for depression.",metadata_context="Trial")
        self.assertTrue(any("negative or null-effect" in e for e in errors))

    def test_rescreen_decision_overrides_initial_without_dropping_source_indices(self):
        with tempfile.TemporaryDirectory() as folder:
            db = connect(Path(folder))
            for index, initial, final in [(0,"KEEP","DROP"),(1,"REVIEW","KEEP"),(2,"KEEP","REVIEW"),(3,"DROP",None)]:
                db.execute("INSERT INTO articles(article_index,source,screening_decision,rescreen_decision,input_sha256,payload) VALUES(?,?,?,?,?,?)",
                           (index,"pubmed",initial,final,str(index),packed(self.article)))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM articles WHERE " + scope_clause("all")).fetchone()[0],4)
            self.assertEqual(db.execute("SELECT article_index FROM articles WHERE " + scope_clause("keep")).fetchone()[0],1)
            self.assertEqual([r[0] for r in db.execute("SELECT article_index FROM articles WHERE " + scope_clause("keep-review"))],[1,2])
            db.close()

    def test_compressed_export_keeps_abstract_provenance_and_individual_records(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            db = connect(run_dir)
            db.execute("INSERT INTO articles(article_index,source,screening_decision,input_sha256,payload) VALUES(?,?,?,?,?)",
                       (7,"pubmed","KEEP","abc",packed(self.article)))
            save_result(db,7,{"status":"success","attempts":[],"graph":self.graph,
                             "meta":{"entity_count":2,"relation_count":1}})
            export_results(db,run_dir,"all")
            with gzip.open(run_dir / "knowledge_graphs.jsonl.gz","rt") as handle:
                rows=[json.loads(line) for line in handle]
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["abstract"],self.article["abstract"])
            self.assertEqual(rows[0]["source_disease_codes"],["F32"])
            self.assertFalse(rows[0]["provenance"]["merge_with_existing_data"])
            self.assertEqual(rows[0]["graph"],self.graph)
            db.close()


if __name__ == "__main__":
    unittest.main()
